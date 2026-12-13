//! Pure-Zig Blackwell `sm_120a` Kernels for:
//! 1. `M = D^2` Product-Key Sparse Householder Resolvent (`top-8 x top-8 = 64` active slots out of `D^2`,
//!    `0` atomics, `0` `H_hist` VRAM via exact algebraic reverse un-update `H_{t-1} = H_t - w_a delta^T`).
//! 2. Rational Depth-Wise Residual Routing (`alpha_k = s_k^2 / (sum_j s_j^2 + eps)`, zero `exp`).

const L2_EPS: f32 = 1.0e-6;
const TOPK_1D: u32 = 8;
const K_SLOTS: u32 = 64; // 8 x 8 = 64 distinct active slots per token

inline fn tidX() u32 {
    return asm ("mov.u32 %[ret], %tid.x;" : [ret] "=r" (-> u32));
}
inline fn ctaidX() u32 {
    return asm ("mov.u32 %[ret], %ctaid.x;" : [ret] "=r" (-> u32));
}
inline fn ctaidY() u32 {
    return asm ("mov.u32 %[ret], %ctaid.y;" : [ret] "=r" (-> u32));
}
inline fn barSync() void {
    asm volatile ("bar.sync 0;");
}
inline fn syncWarp() void {
    asm volatile ("bar.warp.sync 0xffffffff;");
}
inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
    return asm ("fma.rn.f32 %[ret], %[a], %[b], %[c];"
        : [ret] "=f" (-> f32)
        : [a] "f" (a), [b] "f" (b), [c] "f" (c),
    );
}
inline fn rsqrtExactF32(x: f32) f32 {
    var ret: f32 = undefined;
    var s: f32 = undefined;
    asm volatile ("sqrt.rn.f32 %[s], %[x]; rcp.rn.f32 %[ret], %[s];"
        : [ret] "=f" (ret),
          [s] "=&f" (s),
        : [x] "f" (x),
    );
    return ret;
}
inline fn rcpExactF32(x: f32) f32 {
    return asm ("rcp.rn.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn f32ToBf16Bits(x: f32) u16 {
    var out_u16: u16 = undefined;
    asm volatile ("cvt.rn.bf16.f32 %[ret], %[v];"
        : [ret] "=h" (out_u16)
        : [v] "f" (x),
    );
    return out_u16;
}
inline fn shflXorF32(val: f32, mask: u32) f32 {
    return asm ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 31, 0xffffffff;"
        : [ret] "=f" (-> f32)
        : [v] "f" (val), [m] "r" (mask),
    );
}
inline fn shflXorU32(val: u32, mask: u32) u32 {
    return asm ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 31, 0xffffffff;"
        : [ret] "=r" (-> u32)
        : [v] "r" (val), [m] "r" (mask),
    );
}
inline fn shflIdxF32(val: f32, src_lane: u32) f32 {
    return asm ("shfl.sync.idx.b32 %[ret], %[v], %[s], 31, 0xffffffff;"
        : [ret] "=f" (-> f32)
        : [v] "f" (val), [s] "r" (src_lane),
    );
}
inline fn warpSumF32(val: f32) f32 {
    var v = val;
    v += shflXorF32(v, 16);
    v += shflXorF32(v, 8);
    v += shflXorF32(v, 4);
    v += shflXorF32(v, 2);
    v += shflXorF32(v, 1);
    return v;
}

var sm_pk_red_q: [4 * 64]f32 align(16) addrspace(.shared) = undefined;
var sm_pk_red_a: [4 * 64]f32 align(16) addrspace(.shared) = undefined;
var sm_pk_db: [4]f32 align(16) addrspace(.shared) = undefined;

inline fn smemPtrRedQ() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_pk_red_q)));
}
inline fn smemPtrRedA() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_pk_red_a)));
}
inline fn smemPtrDb() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_pk_db)));
}
inline fn ldSharedF32(base: u32, idx: u32) f32 {
    return asm ("ld.shared.f32 %[ret], [%[addr]];" : [ret] "=f" (-> f32) : [addr] "r" (base + idx * 4));
}
inline fn stSharedF32(base: u32, idx: u32, val: f32) void {
    asm volatile ("st.shared.f32 [%[addr]], %[v];" :: [addr] "r" (base + idx * 4), [v] "f" (val));
}

/// Warp-cooperative top-8 by magnitude (`|v|`) over `src[0..D]`.
/// Writes `out_idx[0..8]` and `out_val[0..8]` on lane 0, and returns the winning `(idx, val)` broadcast.
inline fn warpTop8Abs(
    src: [*]addrspace(.global) const f32,
    D: u32,
    lane: u32,
    out_idx: *[8]u32,
    out_val: *[8]f32,
) void {
    var k: u32 = 0;
    while (k < TOPK_1D) : (k += 1) {
        var best_abs: f32 = -1.0;
        var best_val: f32 = 0.0;
        var best_i: u32 = 0;
        var j: u32 = lane;
        while (j < D) : (j += 32) {
            var used = false;
            var prev: u32 = 0;
            while (prev < k) : (prev += 1) {
                if (out_idx[prev] == j) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const v = src[j];
                const av = @abs(v);
                if (av > best_abs) {
                    best_abs = av;
                    best_val = v;
                    best_i = j;
                }
            }
        }
        // Warp reduction for max `best_abs` (tie-break by smaller index)
        var offset: u32 = 16;
        while (offset > 0) : (offset >>= 1) {
            const o_abs = shflXorF32(best_abs, offset);
            const o_val = shflXorF32(best_val, offset);
            const o_i = shflXorU32(best_i, offset);
            if (o_abs > best_abs or (o_abs == best_abs and o_i < best_i)) {
                best_abs = o_abs;
                best_val = o_val;
                best_i = o_i;
            }
        }
        out_idx[k] = best_i;
        out_val[k] = best_val;
    }
}

/// 1. `pk_prep_fwd`: Splits `P_f32 [T, 6*D]` into `U [T, D]`, Product-Key `top-8 x top-8 = 64` sparse
///    unit-L2 address/query tuples `(idx_a, wa)`, `(idx_q, wq)`, and rational gate `beta = 2g^2/(1+g^2)`.
///    Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)` (`1` warp per token).
export fn pk_prep_fwd(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U: [*]addrspace(.global) f32,
    out_a_ir: [*]addrspace(.global) u32,
    out_a_ic: [*]addrspace(.global) u32,
    out_a_vr: [*]addrspace(.global) f32,
    out_a_vc: [*]addrspace(.global) f32,
    out_idx_a: [*]addrspace(.global) u32,
    out_wa: [*]addrspace(.global) f32,
    out_a_rstd: [*]addrspace(.global) f32,
    out_q_ir: [*]addrspace(.global) u32,
    out_q_ic: [*]addrspace(.global) u32,
    out_q_vr: [*]addrspace(.global) f32,
    out_q_vc: [*]addrspace(.global) f32,
    out_idx_q: [*]addrspace(.global) u32,
    out_wq: [*]addrspace(.global) f32,
    out_q_rstd: [*]addrspace(.global) f32,
    out_beta: [*]addrspace(.global) f32,
    out_g: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const d_usz: usize = D;
    const p_base: usize = @as(usize, t) * 6 * d_usz;
    const u_base: usize = @as(usize, t) * d_usz;
    const k8_base: usize = @as(usize, t) * 8;
    const k64_base: usize = @as(usize, t) * 64;

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        out_U[u_base + d] = P_f32[p_base + d];
    }

    var a_ir: [8]u32 = undefined;
    var a_ic: [8]u32 = undefined;
    var a_vr: [8]f32 = undefined;
    var a_vc: [8]f32 = undefined;
    warpTop8Abs(P_f32 + p_base + d_usz, D, lane, &a_ir, &a_vr);
    warpTop8Abs(P_f32 + p_base + 2 * d_usz, D, lane, &a_ic, &a_vc);

    var q_ir: [8]u32 = undefined;
    var q_ic: [8]u32 = undefined;
    var q_vr: [8]f32 = undefined;
    var q_vc: [8]f32 = undefined;
    warpTop8Abs(P_f32 + p_base + 3 * d_usz, D, lane, &q_ir, &q_vr);
    warpTop8Abs(P_f32 + p_base + 4 * d_usz, D, lane, &q_ic, &q_vc);

    if (lane < 8) {
        out_a_ir[k8_base + lane] = a_ir[lane];
        out_a_ic[k8_base + lane] = a_ic[lane];
        out_a_vr[k8_base + lane] = a_vr[lane];
        out_a_vc[k8_base + lane] = a_vc[lane];
        out_q_ir[k8_base + lane] = q_ir[lane];
        out_q_ic[k8_base + lane] = q_ic[lane];
        out_q_vr[k8_base + lane] = q_vr[lane];
        out_q_vc[k8_base + lane] = q_vc[lane];
    }

    // 32 lanes compute 64 outer-product entries (2 per lane) and unit-L2 normalize!
    const s0 = lane;
    const s1 = lane + 32;
    const ar0 = a_vr[s0 >> 3] * a_vc[s0 & 7];
    const ar1 = a_vr[s1 >> 3] * a_vc[s1 & 7];
    const a_rstd = rsqrtExactF32(warpSumF32(fmaF32(ar0, ar0, ar1 * ar1)) + L2_EPS);
    out_idx_a[k64_base + s0] = a_ir[s0 >> 3] * D + a_ic[s0 & 7];
    out_idx_a[k64_base + s1] = a_ir[s1 >> 3] * D + a_ic[s1 & 7];
    out_wa[k64_base + s0] = ar0 * a_rstd;
    out_wa[k64_base + s1] = ar1 * a_rstd;

    const qr0 = q_vr[s0 >> 3] * q_vc[s0 & 7];
    const qr1 = q_vr[s1 >> 3] * q_vc[s1 & 7];
    const q_rstd = rsqrtExactF32(warpSumF32(fmaF32(qr0, qr0, qr1 * qr1)) + L2_EPS);
    out_idx_q[k64_base + s0] = q_ir[s0 >> 3] * D + q_ic[s0 & 7];
    out_idx_q[k64_base + s1] = q_ir[s1 >> 3] * D + q_ic[s1 & 7];
    out_wq[k64_base + s0] = qr0 * q_rstd;
    out_wq[k64_base + s1] = qr1 * q_rstd;

    if (lane == 0) {
        out_a_rstd[t] = a_rstd;
        out_q_rstd[t] = q_rstd;
        const g = P_f32[p_base + 5 * d_usz] + b_g_f32[0];
        const g2 = g * g;
        out_g[t] = g;
        out_beta[t] = (2.0 * g2) * rcpExactF32(1.0 + g2);
    }
}

/// 2. `pk_sparse_householder_fwd`: Exact `O(64 * D)` sparse Householder state scan over `M = D^2` slots.
///    Updates `H [B, M, D]` in place, emits `k_saved [T, D]`, `Y_f32 [T, D]`, `Y_bf16 [T, D]`.
///    Launch: `grid = (D / 4, B, 1)`, `block = (128, 1, 1)` (`4` warps = `4` columns `d` per CTA, 2x SM occupancy).
export fn pk_sparse_householder_fwd(
    U_f32: [*]addrspace(.global) const f32,
    idx_a: [*]addrspace(.global) const u32,
    wa_f32: [*]addrspace(.global) const f32,
    idx_q: [*]addrspace(.global) const u32,
    wq_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    out_k_f32: [*]addrspace(.global) f32,
    out_Y_f32: [*]addrspace(.global) f32,
    out_Y_bf16: [*]addrspace(.global) u16,
    C: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const d = ctaidX() * 4 + warp;
    const b = ctaidY();
    if (d >= D) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);

    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const k_base = t * 64;
        const ai0: usize = idx_a[k_base + lane];
        const ai1: usize = idx_a[k_base + lane + 32];
        const w0 = wa_f32[k_base + lane];
        const w1 = wa_f32[k_base + lane + 32];
        const off0 = h_base + ai0 * d_usz + d;
        const off1 = h_base + ai1 * d_usz + d;
        const h0 = H_f32[off0];
        const h1 = H_f32[off1];
        const k_td = warpSumF32(fmaF32(w0, h0, w1 * h1));
        const u_td = U_f32[t * d_usz + d];
        const delta = beta_f32[t] * (u_td - k_td);
        H_f32[off0] = fmaF32(w0, delta, h0);
        H_f32[off1] = fmaF32(w1, delta, h1);
        syncWarp();

        const qi0: usize = idx_q[k_base + lane];
        const qi1: usize = idx_q[k_base + lane + 32];
        const qw0 = wq_f32[k_base + lane];
        const qw1 = wq_f32[k_base + lane + 32];
        const y_td = warpSumF32(fmaF32(qw0, H_f32[h_base + qi0 * d_usz + d], qw1 * H_f32[h_base + qi1 * d_usz + d]));
        if (lane == 0) {
            out_k_f32[t * d_usz + d] = k_td;
            out_Y_f32[t * d_usz + d] = y_td;
            out_Y_bf16[t * d_usz + d] = f32ToBf16Bits(y_td);
        }
    }
}

/// 3. `pk_sparse_householder_bwd`: Zero-`H_hist`, zero-atomic reversible backward (`t = C-1 .. 0`).
///    Uses contiguous `[n_ctas, T, 64]` partial layout + single `barSync` per token + `D / 4` CTAs.
///    Launch: `grid = (D / 4, B, 1)`, `block = (128, 1, 1)`.
export fn pk_sparse_householder_bwd(
    U_f32: [*]addrspace(.global) const f32,
    k_saved_f32: [*]addrspace(.global) const f32,
    idx_a: [*]addrspace(.global) const u32,
    wa_f32: [*]addrspace(.global) const f32,
    idx_q: [*]addrspace(.global) const u32,
    wq_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    dH_f32: [*]addrspace(.global) f32,
    out_dU: [*]addrspace(.global) f32,
    part_dwq: [*]addrspace(.global) f32,
    part_dwa: [*]addrspace(.global) f32,
    part_dbeta: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    M: u32,
    T_total: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const cta = ctaidX();
    const d = cta * 4 + warp;
    const b = ctaidY();
    if (d >= D) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const cta_t_base: usize = @as(usize, cta) * @as(usize, T_total);
    const sm_rq = smemPtrRedQ();
    const sm_ra = smemPtrRedA();
    const sm_db = smemPtrDb();

    var step: u32 = 0;
    while (step < C) : (step += 1) {
        const t = t0_b + (C - 1 - step);
        const k_base = t * 64;
        const dy = dY_f32[t * d_usz + d];

        const qi0: usize = idx_q[k_base + lane];
        const qi1: usize = idx_q[k_base + lane + 32];
        const qw0 = wq_f32[k_base + lane];
        const qw1 = wq_f32[k_base + lane + 32];
        const qoff0 = h_base + qi0 * d_usz + d;
        const qoff1 = h_base + qi1 * d_usz + d;
        const hq0 = H_f32[qoff0];
        const hq1 = H_f32[qoff1];
        dH_f32[qoff0] = fmaF32(qw0, dy, dH_f32[qoff0]);
        dH_f32[qoff1] = fmaF32(qw1, dy, dH_f32[qoff1]);
        syncWarp();

        stSharedF32(sm_rq, warp * 64 + lane, dy * hq0);
        stSharedF32(sm_rq, warp * 64 + lane + 32, dy * hq1);

        const ai0: usize = idx_a[k_base + lane];
        const ai1: usize = idx_a[k_base + lane + 32];
        const w0 = wa_f32[k_base + lane];
        const w1 = wa_f32[k_base + lane + 32];
        const aoff0 = h_base + ai0 * d_usz + d;
        const aoff1 = h_base + ai1 * d_usz + d;

        const u_td = U_f32[t * d_usz + d];
        const k_td = k_saved_f32[t * d_usz + d];
        const bt = beta_f32[t];
        const diff = u_td - k_td;
        const delta = bt * diff;

        // Exact algebraic reverse: `H_{t-1} = H_t - w_a * delta`
        const ha0 = fmaF32(-w0, delta, H_f32[aoff0]);
        const ha1 = fmaF32(-w1, delta, H_f32[aoff1]);
        H_f32[aoff0] = ha0;
        H_f32[aoff1] = ha1;

        const dh0 = dH_f32[aoff0];
        const dh1 = dH_f32[aoff1];
        const d_delta = warpSumF32(fmaF32(w0, dh0, w1 * dh1));
        const du_td = bt * d_delta;
        const dk_td = -du_td;
        if (lane == 0) {
            out_dU[t * d_usz + d] = du_td;
            stSharedF32(sm_db, warp, d_delta * diff);
        }
        dH_f32[aoff0] = fmaF32(w0, dk_td, dh0);
        dH_f32[aoff1] = fmaF32(w1, dk_td, dh1);

        stSharedF32(sm_ra, warp * 64 + lane, fmaF32(dh0, delta, dk_td * ha0));
        stSharedF32(sm_ra, warp * 64 + lane + 32, fmaF32(dh1, delta, dk_td * ha1));
        barSync();

        if (warp == 0) {
            const p_off = (cta_t_base + t) * 64;
            var sq0: f32 = 0.0;
            var sq1: f32 = 0.0;
            var sa0: f32 = 0.0;
            var sa1: f32 = 0.0;
            inline for (0..4) |w| {
                const wb: u32 = @as(u32, @intCast(w)) * 64;
                sq0 += ldSharedF32(sm_rq, wb + lane);
                sq1 += ldSharedF32(sm_rq, wb + lane + 32);
                sa0 += ldSharedF32(sm_ra, wb + lane);
                sa1 += ldSharedF32(sm_ra, wb + lane + 32);
            }
            part_dwq[p_off + lane] = sq0;
            part_dwq[p_off + lane + 32] = sq1;
            part_dwa[p_off + lane] = sa0;
            part_dwa[p_off + lane + 32] = sa1;
            if (lane == 0) {
                var sdb: f32 = 0.0;
                inline for (0..4) |w| sdb += ldSharedF32(sm_db, @as(u32, @intCast(w)));
                part_dbeta[cta_t_base + t] = sdb;
            }
        }
        barSync();
    }
}

/// 4. `pk_sparse_reapply_fwd`: Restores `H_0 -> H_C` after reversible backward (`0` extra VRAM!).
///    Launch: `grid = (D / 4, B, 1)`, `block = (128, 1, 1)`.
export fn pk_sparse_reapply_fwd(
    U_f32: [*]addrspace(.global) const f32,
    k_saved_f32: [*]addrspace(.global) const f32,
    idx_a: [*]addrspace(.global) const u32,
    wa_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const d = ctaidX() * 4 + warp;
    const b = ctaidY();
    if (d >= D) return;
    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const k_base = t * 64;
        const delta = beta_f32[t] * (U_f32[t * d_usz + d] - k_saved_f32[t * d_usz + d]);
        const ai0: usize = idx_a[k_base + lane];
        const ai1: usize = idx_a[k_base + lane + 32];
        const off0 = h_base + ai0 * d_usz + d;
        const off1 = h_base + ai1 * d_usz + d;
        H_f32[off0] = fmaF32(wa_f32[k_base + lane], delta, H_f32[off0]);
        H_f32[off1] = fmaF32(wa_f32[k_base + lane + 32], delta, H_f32[off1]);
        syncWarp();
    }
}

/// 5. `pk_prep_bwd`: Deterministically reduces `part_dwq`, `part_dwa`, `part_dbeta`, chains through
///    unit-L2 norm + `top-8 x top-8` Product Keys, and writes `dP_bf16 [T, 6*D]` + `dg_out [T]`.
///    Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)` (`1` warp per token).
export fn pk_prep_bwd(
    dU_f32: [*]addrspace(.global) const f32,
    part_dwq: [*]addrspace(.global) const f32,
    part_dwa: [*]addrspace(.global) const f32,
    part_dbeta: [*]addrspace(.global) const f32,
    a_ir: [*]addrspace(.global) const u32,
    a_ic: [*]addrspace(.global) const u32,
    a_vr: [*]addrspace(.global) const f32,
    a_vc: [*]addrspace(.global) const f32,
    wa_f32: [*]addrspace(.global) const f32,
    a_rstd_f32: [*]addrspace(.global) const f32,
    q_ir: [*]addrspace(.global) const u32,
    q_ic: [*]addrspace(.global) const u32,
    q_vr: [*]addrspace(.global) const f32,
    q_vc: [*]addrspace(.global) const f32,
    wq_f32: [*]addrspace(.global) const f32,
    q_rstd_f32: [*]addrspace(.global) const f32,
    g_f32: [*]addrspace(.global) const f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dg_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    n_ctas: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const d_usz: usize = D;
    const p_base: usize = @as(usize, t) * 6 * d_usz;
    const u_base: usize = @as(usize, t) * d_usz;
    const k8_base: usize = @as(usize, t) * 8;
    const k64_base: usize = @as(usize, t) * 64;

    // Copy dU into `dP[0..D]` and zero `dP[D..6*D]`
    var d: u32 = lane;
    while (d < D) : (d += 32) {
        out_dP_bf16[p_base + d] = f32ToBf16Bits(dU_f32[u_base + d]);
        out_dP_bf16[p_base + d_usz + d] = 0;
        out_dP_bf16[p_base + 2 * d_usz + d] = 0;
        out_dP_bf16[p_base + 3 * d_usz + d] = 0;
        out_dP_bf16[p_base + 4 * d_usz + d] = 0;
        out_dP_bf16[p_base + 5 * d_usz + d] = 0;
    }

    // Reduce `part_dwa`, `part_dwq` across `n_ctas` (layout `[n_ctas, T, 64]`, 2 slots per lane)
    var dwa0: f32 = 0.0;
    var dwa1: f32 = 0.0;
    var dwq0: f32 = 0.0;
    var dwq1: f32 = 0.0;
    var c: u32 = 0;
    while (c < n_ctas) : (c += 1) {
        const off = (@as(usize, c) * @as(usize, T) + @as(usize, t)) * 64;
        dwa0 += part_dwa[off + lane];
        dwa1 += part_dwa[off + lane + 32];
        dwq0 += part_dwq[off + lane];
        dwq1 += part_dwq[off + lane + 32];
    }

    // Chain through unit-L2 normalization
    const wa0 = wa_f32[k64_base + lane];
    const wa1 = wa_f32[k64_base + lane + 32];
    const dot_a = warpSumF32(fmaF32(dwa0, wa0, dwa1 * wa1));
    const ars = a_rstd_f32[t];
    const dar0 = ars * fmaF32(-wa0, dot_a, dwa0);
    const dar1 = ars * fmaF32(-wa1, dot_a, dwa1);

    const wq0 = wq_f32[k64_base + lane];
    const wq1 = wq_f32[k64_base + lane + 32];
    const dot_q = warpSumF32(fmaF32(dwq0, wq0, dwq1 * wq1));
    const qrs = q_rstd_f32[t];
    const dqr0 = qrs * fmaF32(-wq0, dot_q, dwq0);
    const dqr1 = qrs * fmaF32(-wq1, dot_q, dwq1);

    // Chain `8x8` outer product back to `a_vr[0..8], a_vc[0..8], q_vr[0..8], q_vc[0..8]`
    // Lane `l` holds `s0 = l` (row `l>>3`, col `l&7`) and `s1 = l+32` (row `4+(l>>3)`, col `l&7`).
    var i: u32 = 0;
    while (i < 8) : (i += 1) {
        const avr_i = a_vr[k8_base + i];
        const avc_i = a_vc[k8_base + i];
        const qvr_i = q_vr[k8_base + i];
        const qvc_i = q_vc[k8_base + i];
        // Sum over `j` for row `i` (`d_avr[i]`) and over `r` for col `i` (`d_avc[i]`)
        const m_ar0: f32 = if ((lane >> 3) == i) dar0 * a_vc[k8_base + (lane & 7)] else 0.0;
        const m_ar1: f32 = if ((4 + (lane >> 3)) == i) dar1 * a_vc[k8_base + (lane & 7)] else 0.0;
        const d_avr_i = warpSumF32(m_ar0 + m_ar1);

        const m_ac0: f32 = if ((lane & 7) == i) dar0 * a_vr[k8_base + (lane >> 3)] else 0.0;
        const m_ac1: f32 = if ((lane & 7) == i) dar1 * a_vr[k8_base + 4 + (lane >> 3)] else 0.0;
        const d_avc_i = warpSumF32(m_ac0 + m_ac1);

        const m_qr0: f32 = if ((lane >> 3) == i) dqr0 * q_vc[k8_base + (lane & 7)] else 0.0;
        const m_qr1: f32 = if ((4 + (lane >> 3)) == i) dqr1 * q_vc[k8_base + (lane & 7)] else 0.0;
        const d_qvr_i = warpSumF32(m_qr0 + m_qr1);

        const m_qc0: f32 = if ((lane & 7) == i) dqr0 * q_vr[k8_base + (lane >> 3)] else 0.0;
        const m_qc1: f32 = if ((lane & 7) == i) dqr1 * q_vr[k8_base + 4 + (lane >> 3)] else 0.0;
        const d_qvc_i = warpSumF32(m_qc0 + m_qc1);
        _ = avr_i;
        _ = avc_i;
        _ = qvr_i;
        _ = qvc_i;

        if (lane == 0) {
            out_dP_bf16[p_base + d_usz + a_ir[k8_base + i]] = f32ToBf16Bits(d_avr_i);
            out_dP_bf16[p_base + 2 * d_usz + a_ic[k8_base + i]] = f32ToBf16Bits(d_avc_i);
            out_dP_bf16[p_base + 3 * d_usz + q_ir[k8_base + i]] = f32ToBf16Bits(d_qvr_i);
            out_dP_bf16[p_base + 4 * d_usz + q_ic[k8_base + i]] = f32ToBf16Bits(d_qvc_i);
        }
    }

    if (lane == 0) {
        var dbeta: f32 = 0.0;
        var cc: u32 = 0;
        while (cc < n_ctas) : (cc += 1) dbeta += part_dbeta[@as(usize, cc) * @as(usize, T) + @as(usize, t)];
        const g = g_f32[t];
        const denom = 1.0 + g * g;
        const inv_d = rcpExactF32(denom);
        const dg = dbeta * (4.0 * g * inv_d * inv_d);
        out_dP_bf16[p_base + 5 * d_usz] = f32ToBf16Bits(dg);
        out_dg_f32[t] = dg;
    }
}

/// 6. `depth_res_fwd`: Purely rational depth-wise residual routing (zero `exp`).
///    Mixes `K` block checkpoints `B_in [K, T, D]` with `w_depth [D]` via
///    `s_k = (1/sqrt(D)) * dot(w_depth, B_in[k, t])`, `alpha_k = s_k^2 / (sum_j s_j^2 + 1e-6)`.
///    Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)` (`1` warp per token, `K <= 16`).
export fn depth_res_fwd(
    B_in: [*]addrspace(.global) const f32,
    w_depth: [*]addrspace(.global) const f32,
    out_X_mix: [*]addrspace(.global) f32,
    out_s: [*]addrspace(.global) f32,
    out_alpha: [*]addrspace(.global) f32,
    K: u32,
    T: u32,
    D: u32,
    inv_sqrt_D: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const d_usz: usize = D;
    const td_usz: usize = @as(usize, T) * d_usz;
    var s_arr: [16]f32 = undefined;
    var sum_sq: f32 = L2_EPS;
    var k: u32 = 0;
    while (k < K) : (k += 1) {
        const b_off = @as(usize, k) * td_usz + @as(usize, t) * d_usz;
        var acc: f32 = 0.0;
        var d: u32 = lane;
        while (d < D) : (d += 32) {
            acc = fmaF32(w_depth[d], B_in[b_off + d], acc);
        }
        const sk = warpSumF32(acc) * inv_sqrt_D;
        s_arr[k] = sk;
        sum_sq = fmaF32(sk, sk, sum_sq);
    }
    const inv_sum = rcpExactF32(sum_sq);
    var alpha: [16]f32 = undefined;
    k = 0;
    while (k < K) : (k += 1) {
        alpha[k] = (s_arr[k] * s_arr[k]) * inv_sum;
        if (lane == 0) {
            out_s[@as(usize, t) * @as(usize, K) + k] = s_arr[k];
            out_alpha[@as(usize, t) * @as(usize, K) + k] = alpha[k];
        }
    }
    var d: u32 = lane;
    while (d < D) : (d += 32) {
        var mix: f32 = 0.0;
        k = 0;
        while (k < K) : (k += 1) {
            mix = fmaF32(alpha[k], B_in[@as(usize, k) * td_usz + @as(usize, t) * d_usz + d], mix);
        }
        out_X_mix[@as(usize, t) * d_usz + d] = mix;
    }
}

/// 7. `depth_res_bwd`: Exact backward for rational depth-wise residual routing.
///    Accumulates into `dB_in [K, T, D]` and emits per-token `d_w_part [T, D]`.
///    Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)`.
export fn depth_res_bwd(
    B_in: [*]addrspace(.global) const f32,
    w_depth: [*]addrspace(.global) const f32,
    s_saved: [*]addrspace(.global) const f32,
    alpha_saved: [*]addrspace(.global) const f32,
    dX_mix: [*]addrspace(.global) const f32,
    dB_in: [*]addrspace(.global) f32,
    out_dw_tok: [*]addrspace(.global) f32,
    K: u32,
    T: u32,
    D: u32,
    inv_sqrt_D: f32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const d_usz: usize = D;
    const td_usz: usize = @as(usize, T) * d_usz;
    var s_arr: [16]f32 = undefined;
    var a_arr: [16]f32 = undefined;
    var da_arr: [16]f32 = undefined;
    var sum_sq: f32 = L2_EPS;
    var dot_a_da: f32 = 0.0;
    var k: u32 = 0;
    while (k < K) : (k += 1) {
        const sk = s_saved[@as(usize, t) * @as(usize, K) + k];
        const ak = alpha_saved[@as(usize, t) * @as(usize, K) + k];
        s_arr[k] = sk;
        a_arr[k] = ak;
        sum_sq = fmaF32(sk, sk, sum_sq);

        const b_off = @as(usize, k) * td_usz + @as(usize, t) * d_usz;
        var acc: f32 = 0.0;
        var d: u32 = lane;
        while (d < D) : (d += 32) {
            acc = fmaF32(dX_mix[@as(usize, t) * d_usz + d], B_in[b_off + d], acc);
        }
        const dak = warpSumF32(acc);
        da_arr[k] = dak;
        dot_a_da = fmaF32(ak, dak, dot_a_da);
    }
    const inv_sum = rcpExactF32(sum_sq);
    var ds_arr: [16]f32 = undefined;
    k = 0;
    while (k < K) : (k += 1) {
        ds_arr[k] = (2.0 * s_arr[k] * inv_sum) * (da_arr[k] - dot_a_da) * inv_sqrt_D;
    }

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        const dx_d = dX_mix[@as(usize, t) * d_usz + d];
        const wd_d = w_depth[d];
        var dw_acc: f32 = 0.0;
        k = 0;
        while (k < K) : (k += 1) {
            const b_off = @as(usize, k) * td_usz + @as(usize, t) * d_usz + d;
            dB_in[b_off] += fmaF32(a_arr[k], dx_d, ds_arr[k] * wd_d);
            dw_acc = fmaF32(ds_arr[k], B_in[b_off], dw_acc);
        }
        out_dw_tok[@as(usize, t) * d_usz + d] = dw_acc;
    }
}
