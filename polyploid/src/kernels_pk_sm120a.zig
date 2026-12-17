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
inline fn ctaidZ() u32 {
    return asm ("mov.u32 %[ret], %ctaid.z;" : [ret] "=r" (-> u32));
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
    return asm volatile ("ld.shared.f32 %[ret], [%[addr]];" : [ret] "=f" (-> f32) : [addr] "r" (base + idx * 4));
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

// ============================================================================
// 8. Complex Cayley 1D Resolvent (`mu = (1 - g^2 - i*w) / (1 + g^2 + i*w)`)
//    Covers the ENTIRE closed complex unit disk {|mu| <= 1} with 0 exp/sin/cos,
//    0 extra params (`u[D], g[D/2], w[D/2] = 2*D`), 0 extra state VRAM!
//    128-token parallel associative complex scan (`n_tc = ceil(C / 128)`).
// ============================================================================
const C1D_CH: u32 = 128;

inline fn complexCayleyMu(g: f32, w: f32) struct { mr: f32, mi: f32, inv: f32, p: f32 } {
    const g2 = g * g;
    const p = 1.0 + g2;
    const inv = rcpExactF32(fmaF32(p, p, w * w));
    const mr = (1.0 - g2 * g2 - w * w) * inv;
    const mi = (-2.0 * w) * inv;
    return .{ .mr = mr, .mi = mi, .inv = inv, .p = p };
}

export fn complex_1d_fwd_pass1(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    cA: [*]addrspace(.global) f32,
    cB: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const half_d = D >> 1;
    const k = ctaidX() * 64 + tidX();
    if (k >= half_d) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_w = bg_f32[half_d + k];

    var ar: f32 = 1.0;
    var ai: f32 = 0.0;
    var br: f32 = 0.0;
    var bi: f32 = 0.0;

    var t_loc: u32 = t_start;
    while (t_loc < t_end) : (t_loc += 1) {
        const ug = (t0_b + t_loc) * 2 * d_usz;
        const ur = UG_f32[ug + 2 * k];
        const ui = UG_f32[ug + 2 * k + 1];
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const w = UG_f32[ug + d_usz + half_d + k] + bg_w;
        const m = complexCayleyMu(g, w);
        const cr = fmaF32(1.0 - m.mr, ur, m.mi * ui);
        const ci = fmaF32(1.0 - m.mr, ui, -m.mi * ur);
        const nar = fmaF32(m.mr, ar, -m.mi * ai);
        const nai = fmaF32(m.mr, ai, m.mi * ar);
        const nbr = fmaF32(m.mr, br, fmaF32(-m.mi, bi, cr));
        const nbi = fmaF32(m.mr, bi, fmaF32(m.mi, br, ci));
        ar = nar;
        ai = nai;
        br = nbr;
        bi = nbi;
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 2 * @as(usize, k);
    cA[c_off] = ar;
    cA[c_off + 1] = ai;
    cB[c_off] = br;
    cB[c_off + 1] = bi;
}

export fn complex_1d_fwd_interchunk(
    cA: [*]addrspace(.global) const f32,
    cB: [*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    cIn: [*]addrspace(.global) f32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const half_d = D >> 1;
    const k = ctaidX() * 64 + tidX();
    if (k >= half_d) return;
    const b = ctaidY();
    const d_usz: usize = D;
    const h_off = @as(usize, b) * d_usz + 2 * @as(usize, k);
    var hr = h_state[h_off];
    var hi = h_state[h_off + 1];
    var tc: u32 = 0;
    while (tc < n_tc) : (tc += 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 2 * @as(usize, k);
        cIn[c_off] = hr;
        cIn[c_off + 1] = hi;
        const ar = cA[c_off];
        const ai = cA[c_off + 1];
        const nhr = fmaF32(ar, hr, fmaF32(-ai, hi, cB[c_off]));
        const nhi = fmaF32(ar, hi, fmaF32(ai, hr, cB[c_off + 1]));
        hr = nhr;
        hi = nhi;
    }
    h_state[h_off] = hr;
    h_state[h_off + 1] = hi;
}

export fn complex_1d_fwd_emit(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    cIn: [*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    out_H_f32: [*]addrspace(.global) f32,
    out_Y_bf16: [*]addrspace(.global) u16,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const half_d = D >> 1;
    const k = ctaidX() * 64 + tidX();
    if (k >= half_d) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_w = bg_f32[half_d + k];

    const h_off = @as(usize, b) * d_usz + 2 * @as(usize, k);
    var hr: f32 = undefined;
    var hi: f32 = undefined;
    if (n_tc > 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 2 * @as(usize, k);
        hr = cIn[c_off];
        hi = cIn[c_off + 1];
    } else {
        hr = h_state[h_off];
        hi = h_state[h_off + 1];
    }

    var t_loc: u32 = t_start;
    while (t_loc < t_end) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const ur = UG_f32[ug + 2 * k];
        const ui = UG_f32[ug + 2 * k + 1];
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const w = UG_f32[ug + d_usz + half_d + k] + bg_w;
        const m = complexCayleyMu(g, w);
        const dr = hr - ur;
        const di = hi - ui;
        hr = fmaF32(m.mr, dr, fmaF32(-m.mi, di, ur));
        hi = fmaF32(m.mr, di, fmaF32(m.mi, dr, ui));
        const y_off = t * d_usz + 2 * @as(usize, k);
        out_H_f32[y_off] = hr;
        out_H_f32[y_off + 1] = hi;
        out_Y_bf16[y_off] = f32ToBf16Bits(hr);
        out_Y_bf16[y_off + 1] = f32ToBf16Bits(hi);
    }
    if (n_tc == 1) {
        h_state[h_off] = hr;
        h_state[h_off + 1] = hi;
    }
}

export fn complex_1d_bwd_pass1(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    cA: [*]addrspace(.global) f32,
    cB: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const half_d = D >> 1;
    const k = ctaidX() * 64 + tidX();
    if (k >= half_d) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_w = bg_f32[half_d + k];

    var ar: f32 = 1.0;
    var ai: f32 = 0.0;
    var br: f32 = 0.0;
    var bi: f32 = 0.0;

    var t_loc: u32 = t_end;
    while (t_loc > t_start) {
        t_loc -= 1;
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const w = UG_f32[ug + d_usz + half_d + k] + bg_w;
        const m = complexCayleyMu(g, w);
        // `conj(mu) = (mr, -mi)`
        const cmr = m.mr;
        const cmi = -m.mi;
        const y_off = t * d_usz + 2 * @as(usize, k);
        const sbr = br + dY_f32[y_off];
        const sbi = bi + dY_f32[y_off + 1];
        const nar = fmaF32(cmr, ar, -cmi * ai);
        const nai = fmaF32(cmr, ai, cmi * ar);
        const nbr = fmaF32(cmr, sbr, -cmi * sbi);
        const nbi = fmaF32(cmr, sbi, cmi * sbr);
        ar = nar;
        ai = nai;
        br = nbr;
        bi = nbi;
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 2 * @as(usize, k);
    cA[c_off] = ar;
    cA[c_off + 1] = ai;
    cB[c_off] = br;
    cB[c_off + 1] = bi;
}

export fn complex_1d_bwd_interchunk(
    cA: [*]addrspace(.global) const f32,
    cB: [*]addrspace(.global) const f32,
    cIn: [*]addrspace(.global) f32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const half_d = D >> 1;
    const k = ctaidX() * 64 + tidX();
    if (k >= half_d) return;
    const b = ctaidY();
    const d_usz: usize = D;
    var cr: f32 = 0.0;
    var ci: f32 = 0.0;
    var tc: u32 = n_tc;
    while (tc > 0) {
        tc -= 1;
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 2 * @as(usize, k);
        cIn[c_off] = cr;
        cIn[c_off + 1] = ci;
        const ar = cA[c_off];
        const ai = cA[c_off + 1];
        const ncr = fmaF32(ar, cr, fmaF32(-ai, ci, cB[c_off]));
        const nci = fmaF32(ar, ci, fmaF32(ai, cr, cB[c_off + 1]));
        cr = ncr;
        ci = nci;
    }
}

export fn complex_1d_bwd_emit(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) const f32,
    h_init: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    cIn: [*]addrspace(.global) const f32,
    out_dUG_bf16: [*]addrspace(.global) u16,
    out_db_part: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const half_d = D >> 1;
    const k = ctaidX() * 64 + tidX();
    if (k >= half_d) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_w = bg_f32[half_d + k];

    var cr: f32 = 0.0;
    var ci: f32 = 0.0;
    if (n_tc > 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 2 * @as(usize, k);
        cr = cIn[c_off];
        ci = cIn[c_off + 1];
    }

    var sum_dg: f32 = 0.0;
    var sum_dw: f32 = 0.0;
    var t_loc: u32 = t_end;
    while (t_loc > t_start) {
        t_loc -= 1;
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const ur = UG_f32[ug + 2 * k];
        const ui = UG_f32[ug + 2 * k + 1];
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const w = UG_f32[ug + d_usz + half_d + k] + bg_w;
        const m = complexCayleyMu(g, w);

        const y_off = t * d_usz + 2 * @as(usize, k);
        const ghr = dY_f32[y_off] + cr;
        const ghi = dY_f32[y_off + 1] + ci;
        // `carry_prev = conj(mu) * gh`
        const ncr = fmaF32(m.mr, ghr, m.mi * ghi);
        const nci = fmaF32(m.mr, ghi, -m.mi * ghr);

        out_dUG_bf16[ug + 2 * k] = f32ToBf16Bits(ghr - ncr);
        out_dUG_bf16[ug + 2 * k + 1] = f32ToBf16Bits(ghi - nci);

        var hpr: f32 = undefined;
        var hpi: f32 = undefined;
        if (t_loc > 0) {
            const p_off = (t - 1) * d_usz + 2 * @as(usize, k);
            hpr = H_f32[p_off];
            hpi = H_f32[p_off + 1];
        } else {
            const hi_off = @as(usize, b) * d_usz + 2 * @as(usize, k);
            hpr = h_init[hi_off];
            hpi = h_init[hi_off + 1];
        }
        const dr = hpr - ur;
        const di = hpi - ui;
        const dmr = fmaF32(ghr, dr, ghi * di);
        const dmi = fmaF32(ghi, dr, -ghr * di);

        // Holomorphic Cauchy-Riemann chain rule: `dmu/dz = -2 / (p + i*w)^2`
        const inv2 = m.inv * m.inv;
        const j_re = -2.0 * (m.p * m.p - w * w) * inv2;
        const j_im = 4.0 * m.p * w * inv2;
        const dzr = fmaF32(dmr, j_re, dmi * j_im);
        const dzi = fmaF32(dmr, -j_im, dmi * j_re);
        const dg = 2.0 * g * dzr;
        const dw = dzi;

        out_dUG_bf16[ug + d_usz + k] = f32ToBf16Bits(dg);
        out_dUG_bf16[ug + d_usz + half_d + k] = f32ToBf16Bits(dw);
        sum_dg += dg;
        sum_dw += dw;

        cr = ncr;
        ci = nci;
    }
    const p_base = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz;
    out_db_part[p_base + k] = sum_dg;
    out_db_part[p_base + half_d + k] = sum_dw;
}

export fn complex_1d_reduce_dbg(
    db_part: [*]addrspace(.global) const f32,
    grad_bg: [*]addrspace(.global) f32,
    D: u32,
    total_chunks: u32,
) callconv(.nvptx_kernel) void {
    const d = ctaidX() * 256 + tidX();
    if (d >= D) return;
    const d_usz: usize = D;
    var acc: f32 = 0.0;
    var c: u32 = 0;
    while (c < total_chunks) : (c += 1) {
        acc += db_part[@as(usize, c) * d_usz + d];
    }
    grad_bg[d] += acc;
}

// ============================================================================
// 9. Complex Unitary 2D Householder (`M = 64` slots, `D / 2` complex columns)
//    `H_t = (I - beta_t a_t a_t^T) H_{t-1} + beta_t a_t u_t^T`, `y_t = q_t^T H_t`
//    with complex Cayley gate `beta_t = 2(g_t^2 + i*w_t) / (1 + g_t^2 + i*w_t)`.
//    Holds `H` 100% in registers (`0` H global traffic, `0` H_hist VRAM via exact reverse!).
// ============================================================================
var sm_c2d_red: [4 * 64]f32 align(16) addrspace(.shared) = undefined;
var sm_c2d_red2: [4 * 64]f32 align(16) addrspace(.shared) = undefined;
var sm_c2d_sc: [4 * 4]f32 align(16) addrspace(.shared) = undefined;

inline fn smemPtrC2d1() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_c2d_red)));
}
inline fn smemPtrC2d2() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_c2d_red2)));
}
inline fn smemPtrC2dSc() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_c2d_sc)));
}

export fn c2d_prep_fwd(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U: [*]addrspace(.global) f32,
    out_A: [*]addrspace(.global) f32,
    out_Q: [*]addrspace(.global) f32,
    out_a_rstd: [*]addrspace(.global) f32,
    out_q_rstd: [*]addrspace(.global) f32,
    out_g: [*]addrspace(.global) f32,
    out_w: [*]addrspace(.global) f32,
    out_br: [*]addrspace(.global) f32,
    out_bi: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        out_U[u_base + d] = P_f32[p_base + d];
    }

    var a_sq: f32 = 0.0;
    var q_sq: f32 = 0.0;
    var m: u32 = lane;
    while (m < M) : (m += 32) {
        const av = P_f32[p_base + D + m];
        const qv = P_f32[p_base + D + M + m];
        a_sq = fmaF32(av, av, a_sq);
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const a_rstd = rsqrtExactF32(warpSumF32(a_sq) + L2_EPS);
    const q_rstd = rsqrtExactF32(warpSumF32(q_sq) + L2_EPS);
    m = lane;
    while (m < M) : (m += 32) {
        out_A[m_base + m] = P_f32[p_base + D + m] * a_rstd;
        out_Q[m_base + m] = P_f32[p_base + D + M + m] * q_rstd;
    }

    if (lane == 0) {
        out_a_rstd[t] = a_rstd;
        out_q_rstd[t] = q_rstd;
        const g = P_f32[p_base + D + 2 * M] + b_g_f32[0];
        const w = P_f32[p_base + D + 2 * M + 1] + b_g_f32[1];
        const cm = complexCayleyMu(g, w);
        out_g[t] = g;
        out_w[t] = w;
        out_br[t] = 1.0 - cm.mr;
        out_bi[t] = -cm.mi;
    }
}

/// `c2d_fwd`: Holds `H [M=64, 4 complex cols]` in registers (`grid = (D / 8, B, 1)`, `block = (256, 1, 1)`).
export fn c2d_fwd(
    U_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    br_f32: [*]addrspace(.global) const f32,
    bi_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    out_k_f32: [*]addrspace(.global) f32,
    out_Y_f32: [*]addrspace(.global) f32,
    out_Y_bf16: [*]addrspace(.global) u16,
    C: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const grp = tid >> 6; // 0..3 (4 complex columns per CTA)
    const m = tid & 63; // 0..63 (slot index, M == 64)
    const half_w = (m >> 5); // 0 or 1
    const lane = m & 31;
    const k = ctaidX() * 4 + grp;
    const b = ctaidY();
    if (2 * k >= D or m >= M) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const h_off = h_base + @as(usize, m) * d_usz + 2 * @as(usize, k);
    const sm_sc = smemPtrC2dSc();

    var hr = H_f32[h_off];
    var hi = H_f32[h_off + 1];

    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const m_off = t * @as(usize, M) + m;
        const am = A_f32[m_off];
        const qm = Q_f32[m_off];

        const kr_w = warpSumF32(am * hr);
        const ki_w = warpSumF32(am * hi);
        if (lane == 0) {
            stSharedF32(sm_sc, grp * 4 + half_w * 2, kr_w);
            stSharedF32(sm_sc, grp * 4 + half_w * 2 + 1, ki_w);
        }
        barSync();
        const kr = ldSharedF32(sm_sc, grp * 4) + ldSharedF32(sm_sc, grp * 4 + 2);
        const ki = ldSharedF32(sm_sc, grp * 4 + 1) + ldSharedF32(sm_sc, grp * 4 + 3);

        const td = t * d_usz + 2 * @as(usize, k);
        const dr = U_f32[td] - kr;
        const di = U_f32[td + 1] - ki;
        const br = br_f32[t];
        const bi = bi_f32[t];
        const dltr = fmaF32(br, dr, -bi * di);
        const dlti = fmaF32(br, di, bi * dr);

        hr = fmaF32(am, dltr, hr);
        hi = fmaF32(am, dlti, hi);

        const yr_w = warpSumF32(qm * hr);
        const yi_w = warpSumF32(qm * hi);
        barSync();
        if (lane == 0) {
            stSharedF32(sm_sc, grp * 4 + half_w * 2, yr_w);
            stSharedF32(sm_sc, grp * 4 + half_w * 2 + 1, yi_w);
        }
        barSync();
        if (m == 0) {
            const yr = ldSharedF32(sm_sc, grp * 4) + ldSharedF32(sm_sc, grp * 4 + 2);
            const yi = ldSharedF32(sm_sc, grp * 4 + 1) + ldSharedF32(sm_sc, grp * 4 + 3);
            out_k_f32[td] = kr;
            out_k_f32[td + 1] = ki;
            out_Y_f32[td] = yr;
            out_Y_f32[td + 1] = yi;
            out_Y_bf16[td] = f32ToBf16Bits(yr);
            out_Y_bf16[td + 1] = f32ToBf16Bits(yi);
        }
        barSync();
    }
    H_f32[h_off] = hr;
    H_f32[h_off + 1] = hi;
}

/// `c2d_bwd`: Register-resident exact reversible backward (`grid = (D / 8, B, 1)`, `block = (256, 1, 1)`).
export fn c2d_bwd(
    U_f32: [*]addrspace(.global) const f32,
    k_saved: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    br_f32: [*]addrspace(.global) const f32,
    bi_f32: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    out_dU: [*]addrspace(.global) f32,
    part_dQ: [*]addrspace(.global) f32,
    part_dA: [*]addrspace(.global) f32,
    part_dbr: [*]addrspace(.global) f32,
    part_dbi: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    M: u32,
    T_total: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const grp = tid >> 6;
    const m = tid & 63;
    const half_w = (m >> 5);
    const lane = m & 31;
    const cta = ctaidX();
    const k = cta * 4 + grp;
    const b = ctaidY();
    if (2 * k >= D or m >= M) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const cta_t_base: usize = @as(usize, cta) * @as(usize, T_total);
    const h_off = h_base + @as(usize, m) * d_usz + 2 * @as(usize, k);
    const sm_rq = smemPtrC2d1();
    const sm_ra = smemPtrC2d2();
    const sm_sc = smemPtrC2dSc();

    var hr = H_f32[h_off];
    var hi = H_f32[h_off + 1];
    var dhr: f32 = 0.0;
    var dhi: f32 = 0.0;

    var step: u32 = 0;
    while (step < C) : (step += 1) {
        const t = t0_b + (C - 1 - step);
        const td = t * d_usz + 2 * @as(usize, k);
        const m_off = t * @as(usize, M) + m;
        const am = A_f32[m_off];
        const qm = Q_f32[m_off];
        const dyr = dY_f32[td];
        const dyi = dY_f32[td + 1];

        dhr = fmaF32(qm, dyr, dhr);
        dhi = fmaF32(qm, dyi, dhi);
        stSharedF32(sm_rq, grp * 64 + m, fmaF32(dyr, hr, dyi * hi));

        const dr = U_f32[td] - k_saved[td];
        const di = U_f32[td + 1] - k_saved[td + 1];
        const br = br_f32[t];
        const bi = bi_f32[t];
        const dltr = fmaF32(br, dr, -bi * di);
        const dlti = fmaF32(br, di, bi * dr);

        // Exact reverse: `H_{t-1} = H_t - a_m * delta`
        const hpr = fmaF32(-am, dltr, hr);
        const hpi = fmaF32(-am, dlti, hi);

        const ddr_w = warpSumF32(am * dhr);
        const ddi_w = warpSumF32(am * dhi);
        if (lane == 0) {
            stSharedF32(sm_sc, grp * 4 + half_w * 2, ddr_w);
            stSharedF32(sm_sc, grp * 4 + half_w * 2 + 1, ddi_w);
        }
        barSync();
        const ddr = ldSharedF32(sm_sc, grp * 4) + ldSharedF32(sm_sc, grp * 4 + 2);
        const ddi = ldSharedF32(sm_sc, grp * 4 + 1) + ldSharedF32(sm_sc, grp * 4 + 3);

        // `d_diff = conj(beta) * d_delta`
        const dur = fmaF32(br, ddr, bi * ddi);
        const dui = fmaF32(br, ddi, -bi * ddr);
        const dkr = -dur;
        const dki = -dui;

        if (m == 0) {
            out_dU[td] = dur;
            out_dU[td + 1] = dui;
        }
        stSharedF32(sm_ra, grp * 64 + m, fmaF32(dhr, dltr, fmaF32(dhi, dlti, fmaF32(dkr, hpr, dki * hpi))));
        dhr = fmaF32(am, dkr, dhr);
        dhi = fmaF32(am, dki, dhi);
        hr = hpr;
        hi = hpi;
        barSync();
        if (m == 0) {
            stSharedF32(sm_sc, grp * 2, fmaF32(ddr, dr, ddi * di));
            stSharedF32(sm_sc, grp * 2 + 1, fmaF32(ddi, dr, -ddr * di));
        }
        barSync();

        if (grp == 0) {
            const p_off = (cta_t_base + t) * @as(usize, M) + m;
            part_dQ[p_off] = ldSharedF32(sm_rq, m) + ldSharedF32(sm_rq, 64 + m) + ldSharedF32(sm_rq, 128 + m) + ldSharedF32(sm_rq, 192 + m);
            part_dA[p_off] = ldSharedF32(sm_ra, m) + ldSharedF32(sm_ra, 64 + m) + ldSharedF32(sm_ra, 128 + m) + ldSharedF32(sm_ra, 192 + m);
            if (m == 0) {
                part_dbr[cta_t_base + t] = ldSharedF32(sm_sc, 0) + ldSharedF32(sm_sc, 2) + ldSharedF32(sm_sc, 4) + ldSharedF32(sm_sc, 6);
                part_dbi[cta_t_base + t] = ldSharedF32(sm_sc, 1) + ldSharedF32(sm_sc, 3) + ldSharedF32(sm_sc, 5) + ldSharedF32(sm_sc, 7);
            }
        }
        barSync();
    }
    H_f32[h_off] = hr;
    H_f32[h_off + 1] = hi;
}

/// `c2d_reapply`: Restores `H_0 -> H_C` in registers (`grid = (D / 8, B, 1)`, `block = (256, 1, 1)`).
export fn c2d_reapply(
    U_f32: [*]addrspace(.global) const f32,
    k_saved: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    br_f32: [*]addrspace(.global) const f32,
    bi_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const grp = tid >> 6;
    const m = tid & 63;
    const k = ctaidX() * 4 + grp;
    const b = ctaidY();
    if (2 * k >= D or m >= M) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const h_off = h_base + @as(usize, m) * d_usz + 2 * @as(usize, k);
    var hr = H_f32[h_off];
    var hi = H_f32[h_off + 1];
    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const td = t * d_usz + 2 * @as(usize, k);
        const am = A_f32[t * @as(usize, M) + m];
        const dr = U_f32[td] - k_saved[td];
        const di = U_f32[td + 1] - k_saved[td + 1];
        const br = br_f32[t];
        const bi = bi_f32[t];
        hr = fmaF32(am, fmaF32(br, dr, -bi * di), hr);
        hi = fmaF32(am, fmaF32(br, di, bi * dr), hi);
    }
    H_f32[h_off] = hr;
    H_f32[h_off + 1] = hi;
}

/// `c2d_prep_bwd`: Reduces `part_dQ`, `part_dA`, `part_dbr`, `part_dbi`, chains unit-L2 & complex Cayley gate,
/// emits `dP_bf16 [T, P_stride]`, `dg [T]`, `dw [T]`. Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)`.
export fn c2d_prep_bwd(
    dU_f32: [*]addrspace(.global) const f32,
    part_dQ: [*]addrspace(.global) const f32,
    part_dA: [*]addrspace(.global) const f32,
    part_dbr: [*]addrspace(.global) const f32,
    part_dbi: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    a_rstd_f32: [*]addrspace(.global) const f32,
    q_rstd_f32: [*]addrspace(.global) const f32,
    g_f32: [*]addrspace(.global) const f32,
    w_f32: [*]addrspace(.global) const f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dg: [*]addrspace(.global) f32,
    out_dw: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
    n_ctas: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        out_dP_bf16[p_base + d] = f32ToBf16Bits(dU_f32[u_base + d]);
    }
    var zp: u32 = D + 2 * M + lane;
    while (zp < P_stride) : (zp += 32) {
        out_dP_bf16[p_base + zp] = 0;
    }

    var da: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var dq: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const n_w: u32 = (M + 31) >> 5; // 1..8 (supports M <= 256)
    var c: u32 = 0;
    while (c < n_ctas) : (c += 1) {
        const off = (@as(usize, c) * @as(usize, T) + @as(usize, t)) * @as(usize, M);
        inline for (0..8) |mi| {
            if (@as(u32, @intCast(mi)) < n_w) {
                const slot = @as(u32, @intCast(mi)) * 32 + lane;
                if (slot < M) {
                    da[mi] += part_dA[off + slot];
                    dq[mi] += part_dQ[off + slot];
                }
            }
        }
    }
    var a_v: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var q_v: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var dot_a_s: f32 = 0.0;
    var dot_q_s: f32 = 0.0;
    inline for (0..8) |mi| {
        if (@as(u32, @intCast(mi)) < n_w) {
            const slot = @as(u32, @intCast(mi)) * 32 + lane;
            if (slot < M) {
                const av = A_f32[m_base + slot];
                const qv = Q_f32[m_base + slot];
                a_v[mi] = av;
                q_v[mi] = qv;
                dot_a_s = fmaF32(da[mi], av, dot_a_s);
                dot_q_s = fmaF32(dq[mi], qv, dot_q_s);
            }
        }
    }
    const dot_a = warpSumF32(dot_a_s);
    const dot_q = warpSumF32(dot_q_s);
    const ars = a_rstd_f32[t];
    const qrs = q_rstd_f32[t];
    inline for (0..8) |mi| {
        if (@as(u32, @intCast(mi)) < n_w) {
            const slot = @as(u32, @intCast(mi)) * 32 + lane;
            if (slot < M) {
                out_dP_bf16[p_base + D + slot] = f32ToBf16Bits(ars * fmaF32(-a_v[mi], dot_a, da[mi]));
                out_dP_bf16[p_base + D + M + slot] = f32ToBf16Bits(qrs * fmaF32(-q_v[mi], dot_q, dq[mi]));
            }
        }
    }

    if (lane == 0) {
        var dbr: f32 = 0.0;
        var dbi: f32 = 0.0;
        var cc: u32 = 0;
        while (cc < n_ctas) : (cc += 1) {
            dbr += part_dbr[@as(usize, cc) * @as(usize, T) + @as(usize, t)];
            dbi += part_dbi[@as(usize, cc) * @as(usize, T) + @as(usize, t)];
        }
        const g = g_f32[t];
        const w = w_f32[t];
        const cm = complexCayleyMu(g, w);
        const inv2 = cm.inv * cm.inv;
        // `beta = 1 - mu => d(beta)/dz = +2 / (p + i*w)^2`
        const j_re = 2.0 * (cm.p * cm.p - w * w) * inv2;
        const j_im = -4.0 * cm.p * w * inv2;
        const dzr = fmaF32(dbr, j_re, dbi * j_im);
        const dzi = fmaF32(dbr, -j_im, dbi * j_re);
        const dg = 2.0 * g * dzr;
        const dw = dzi;
        out_dP_bf16[p_base + D + 2 * M] = f32ToBf16Bits(dg);
        out_dP_bf16[p_base + D + 2 * M + 1] = f32ToBf16Bits(dw);
        out_dg[t] = dg;
        out_dw[t] = dw;
    }
}

// ============================================================================
// 10. Quaternion Cayley 1D Resolvent (`H` — 4D non-commutative associative limit!)
//     `mu = (1 - g^2 - i*wx - j*wy - k*wz) / (1 + g^2 + i*wx + j*wy + k*wz)`
//     Covers the ENTIRE 4D unit ball {|mu| <= 1} with 3D SO(3) rotations (AB != BA!),
//     0 extra params (`u[D], g[D/4], wx[D/4], wy[D/4], wz[D/4] = 2*D`), 0 extra state VRAM,
//     0 exp/sin/cos, 100% associative 128-chunk parallel GPU scan!
// ============================================================================
const Quat = struct { r: f32, x: f32, y: f32, z: f32 };

inline fn qMul(a: Quat, b: Quat) Quat {
    return .{
        .r = a.r * b.r - a.x * b.x - a.y * b.y - a.z * b.z,
        .x = a.r * b.x + a.x * b.r + a.y * b.z - a.z * b.y,
        .y = a.r * b.y - a.x * b.z + a.y * b.r + a.z * b.x,
        .z = a.r * b.z + a.x * b.y - a.y * b.x + a.z * b.r,
    };
}
inline fn qConj(a: Quat) Quat {
    return .{ .r = a.r, .x = -a.x, .y = -a.y, .z = -a.z };
}
inline fn qAdd(a: Quat, b: Quat) Quat {
    return .{ .r = a.r + b.r, .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
}
inline fn qSub(a: Quat, b: Quat) Quat {
    return .{ .r = a.r - b.r, .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
}
inline fn quatCayleyMu(g: f32, wx: f32, wy: f32, wz: f32) struct { mu: Quat, inv: f32, p: f32 } {
    const g2 = g * g;
    const p = 1.0 + g2;
    const w2 = fmaF32(wx, wx, fmaF32(wy, wy, wz * wz));
    const inv = rcpExactF32(fmaF32(p, p, w2));
    return .{
        .mu = .{
            .r = fmaF32(2.0 * p, inv, -1.0),
            .x = (-2.0 * wx) * inv,
            .y = (-2.0 * wy) * inv,
            .z = (-2.0 * wz) * inv,
        },
        .inv = inv,
        .p = p,
    };
}

export fn quat_1d_fwd_pass1(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    cA: [*]addrspace(.global) f32,
    cB: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];

    var a = Quat{ .r = 1.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var bb = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };

    var t_loc: u32 = t_start;
    while (t_loc < t_end) : (t_loc += 1) {
        const ug = (t0_b + t_loc) * 2 * d_usz;
        const u = Quat{ .r = UG_f32[ug + 4 * k], .x = UG_f32[ug + 4 * k + 1], .y = UG_f32[ug + 4 * k + 2], .z = UG_f32[ug + 4 * k + 3] };
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const wx = UG_f32[ug + d_usz + qd + k] + bg_x;
        const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_y;
        const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_z;
        const m = quatCayleyMu(g, wx, wy, wz);
        const one_m = Quat{ .r = 1.0 - m.mu.r, .x = -m.mu.x, .y = -m.mu.y, .z = -m.mu.z };
        const c = qMul(one_m, u);
        a = qMul(m.mu, a);
        bb = qAdd(qMul(m.mu, bb), c);
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
    cA[c_off] = a.r;
    cA[c_off + 1] = a.x;
    cA[c_off + 2] = a.y;
    cA[c_off + 3] = a.z;
    cB[c_off] = bb.r;
    cB[c_off + 1] = bb.x;
    cB[c_off + 2] = bb.y;
    cB[c_off + 3] = bb.z;
}

export fn quat_1d_fwd_interchunk(
    cA: [*]addrspace(.global) const f32,
    cB: [*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    cIn: [*]addrspace(.global) f32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const d_usz: usize = D;
    const h_off = @as(usize, b) * d_usz + 4 * @as(usize, k);
    var h = Quat{ .r = h_state[h_off], .x = h_state[h_off + 1], .y = h_state[h_off + 2], .z = h_state[h_off + 3] };
    var tc: u32 = 0;
    while (tc < n_tc) : (tc += 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        cIn[c_off] = h.r;
        cIn[c_off + 1] = h.x;
        cIn[c_off + 2] = h.y;
        cIn[c_off + 3] = h.z;
        const a = Quat{ .r = cA[c_off], .x = cA[c_off + 1], .y = cA[c_off + 2], .z = cA[c_off + 3] };
        const bb = Quat{ .r = cB[c_off], .x = cB[c_off + 1], .y = cB[c_off + 2], .z = cB[c_off + 3] };
        h = qAdd(qMul(a, h), bb);
    }
    h_state[h_off] = h.r;
    h_state[h_off + 1] = h.x;
    h_state[h_off + 2] = h.y;
    h_state[h_off + 3] = h.z;
}

export fn quat_1d_fwd_emit(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    cIn: [*]addrspace(.global) const f32,
    h_state: [*]addrspace(.global) f32,
    out_H_f32: [*]addrspace(.global) f32,
    out_Y_bf16: [*]addrspace(.global) u16,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];

    const h_off = @as(usize, b) * d_usz + 4 * @as(usize, k);
    var h: Quat = undefined;
    if (n_tc > 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        h = .{ .r = cIn[c_off], .x = cIn[c_off + 1], .y = cIn[c_off + 2], .z = cIn[c_off + 3] };
    } else {
        h = .{ .r = h_state[h_off], .x = h_state[h_off + 1], .y = h_state[h_off + 2], .z = h_state[h_off + 3] };
    }

    var t_loc: u32 = t_start;
    while (t_loc < t_end) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const u = Quat{ .r = UG_f32[ug + 4 * k], .x = UG_f32[ug + 4 * k + 1], .y = UG_f32[ug + 4 * k + 2], .z = UG_f32[ug + 4 * k + 3] };
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const wx = UG_f32[ug + d_usz + qd + k] + bg_x;
        const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_y;
        const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_z;
        const m = quatCayleyMu(g, wx, wy, wz);
        h = qAdd(u, qMul(m.mu, qSub(h, u)));
        const y_off = t * d_usz + 4 * @as(usize, k);
        out_H_f32[y_off] = h.r;
        out_H_f32[y_off + 1] = h.x;
        out_H_f32[y_off + 2] = h.y;
        out_H_f32[y_off + 3] = h.z;
        out_Y_bf16[y_off] = f32ToBf16Bits(h.r);
        out_Y_bf16[y_off + 1] = f32ToBf16Bits(h.x);
        out_Y_bf16[y_off + 2] = f32ToBf16Bits(h.y);
        out_Y_bf16[y_off + 3] = f32ToBf16Bits(h.z);
    }
    if (n_tc == 1) {
        h_state[h_off] = h.r;
        h_state[h_off + 1] = h.x;
        h_state[h_off + 2] = h.y;
        h_state[h_off + 3] = h.z;
    }
}

export fn quat_1d_bwd_pass1(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    cA: [*]addrspace(.global) f32,
    cB: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];

    var a = Quat{ .r = 1.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var bb = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };

    var t_loc: u32 = t_end;
    while (t_loc > t_start) {
        t_loc -= 1;
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const wx = UG_f32[ug + d_usz + qd + k] + bg_x;
        const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_y;
        const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_z;
        const cmu = qConj(quatCayleyMu(g, wx, wy, wz).mu);
        const y_off = t * d_usz + 4 * @as(usize, k);
        const dy = Quat{ .r = dY_f32[y_off], .x = dY_f32[y_off + 1], .y = dY_f32[y_off + 2], .z = dY_f32[y_off + 3] };
        a = qMul(cmu, a);
        bb = qMul(cmu, qAdd(bb, dy));
    }
    const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
    cA[c_off] = a.r;
    cA[c_off + 1] = a.x;
    cA[c_off + 2] = a.y;
    cA[c_off + 3] = a.z;
    cB[c_off] = bb.r;
    cB[c_off + 1] = bb.x;
    cB[c_off + 2] = bb.y;
    cB[c_off + 3] = bb.z;
}

export fn quat_1d_bwd_interchunk(
    cA: [*]addrspace(.global) const f32,
    cB: [*]addrspace(.global) const f32,
    cIn: [*]addrspace(.global) f32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const d_usz: usize = D;
    var c = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var tc: u32 = n_tc;
    while (tc > 0) {
        tc -= 1;
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        cIn[c_off] = c.r;
        cIn[c_off + 1] = c.x;
        cIn[c_off + 2] = c.y;
        cIn[c_off + 3] = c.z;
        const a = Quat{ .r = cA[c_off], .x = cA[c_off + 1], .y = cA[c_off + 2], .z = cA[c_off + 3] };
        const bb = Quat{ .r = cB[c_off], .x = cB[c_off + 1], .y = cB[c_off + 2], .z = cB[c_off + 3] };
        c = qAdd(qMul(a, c), bb);
    }
}

export fn quat_1d_bwd_emit(
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) const f32,
    h_init: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    cIn: [*]addrspace(.global) const f32,
    out_dUG_bf16: [*]addrspace(.global) u16,
    out_db_part: [*]addrspace(.global) f32,
    out_dh0: ?[*]addrspace(.global) f32,
    C: u32,
    D: u32,
    n_tc: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const k = ctaidX() * 64 + tidX();
    if (k >= qd) return;
    const b = ctaidY();
    const tc = ctaidZ();
    const t_start = tc * C1D_CH;
    if (t_start >= C) return;
    const t_end = if (t_start + C1D_CH < C) t_start + C1D_CH else C;

    const d_usz: usize = D;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const bg_g = bg_f32[k];
    const bg_x = bg_f32[qd + k];
    const bg_y = bg_f32[2 * qd + k];
    const bg_z = bg_f32[3 * qd + k];

    var carry = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    if (n_tc > 1) {
        const c_off = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz + 4 * @as(usize, k);
        carry = .{ .r = cIn[c_off], .x = cIn[c_off + 1], .y = cIn[c_off + 2], .z = cIn[c_off + 3] };
    }

    var sum_dg: f32 = 0.0;
    var sum_dx: f32 = 0.0;
    var sum_dy: f32 = 0.0;
    var sum_dz: f32 = 0.0;
    var t_loc: u32 = t_end;
    while (t_loc > t_start) {
        t_loc -= 1;
        const t = t0_b + t_loc;
        const ug = t * 2 * d_usz;
        const u = Quat{ .r = UG_f32[ug + 4 * k], .x = UG_f32[ug + 4 * k + 1], .y = UG_f32[ug + 4 * k + 2], .z = UG_f32[ug + 4 * k + 3] };
        const g = UG_f32[ug + d_usz + k] + bg_g;
        const wx = UG_f32[ug + d_usz + qd + k] + bg_x;
        const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_y;
        const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_z;
        const m = quatCayleyMu(g, wx, wy, wz);

        const y_off = t * d_usz + 4 * @as(usize, k);
        const dy = Quat{ .r = dY_f32[y_off], .x = dY_f32[y_off + 1], .y = dY_f32[y_off + 2], .z = dY_f32[y_off + 3] };
        const gh = qAdd(dy, carry);
        const next_carry = qMul(qConj(m.mu), gh);
        const du = qSub(gh, next_carry);

        out_dUG_bf16[ug + 4 * k] = f32ToBf16Bits(du.r);
        out_dUG_bf16[ug + 4 * k + 1] = f32ToBf16Bits(du.x);
        out_dUG_bf16[ug + 4 * k + 2] = f32ToBf16Bits(du.y);
        out_dUG_bf16[ug + 4 * k + 3] = f32ToBf16Bits(du.z);

        var hp: Quat = undefined;
        if (t_loc > 0) {
            const p_off = (t - 1) * d_usz + 4 * @as(usize, k);
            hp = .{ .r = H_f32[p_off], .x = H_f32[p_off + 1], .y = H_f32[p_off + 2], .z = H_f32[p_off + 3] };
        } else {
            const hi_off = @as(usize, b) * d_usz + 4 * @as(usize, k);
            hp = .{ .r = h_init[hi_off], .x = h_init[hi_off + 1], .y = h_init[hi_off + 2], .z = h_init[hi_off + 3] };
        }
        const dmu = qMul(gh, qConj(qSub(hp, u)));

        // Exact chain rule through `mu_r = 2p*inv - 1`, `mu_v = -2w*inv`, `inv = 1/(p^2 + |w|^2)`
        const d_inv = 2.0 * (m.p * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z);
        const d_den = -(m.inv * m.inv) * d_inv;
        const dp = fmaF32(2.0 * m.inv, dmu.r, 2.0 * m.p * d_den);
        const dg = 2.0 * g * dp;
        const dwx = fmaF32(-2.0 * m.inv, dmu.x, 2.0 * wx * d_den);
        const dwy = fmaF32(-2.0 * m.inv, dmu.y, 2.0 * wy * d_den);
        const dwz = fmaF32(-2.0 * m.inv, dmu.z, 2.0 * wz * d_den);

        out_dUG_bf16[ug + d_usz + k] = f32ToBf16Bits(dg);
        out_dUG_bf16[ug + d_usz + qd + k] = f32ToBf16Bits(dwx);
        out_dUG_bf16[ug + d_usz + 2 * qd + k] = f32ToBf16Bits(dwy);
        out_dUG_bf16[ug + d_usz + 3 * qd + k] = f32ToBf16Bits(dwz);
        sum_dg += dg;
        sum_dx += dwx;
        sum_dy += dwy;
        sum_dz += dwz;

        carry = next_carry;
    }
    const p_base = (@as(usize, b) * @as(usize, n_tc) + @as(usize, tc)) * d_usz;
    out_db_part[p_base + k] = sum_dg;
    if (tc == 0) {
        if (out_dh0) |dhp| {
            const ho = @as(usize, b) * d_usz + 4 * @as(usize, k);
            dhp[ho] = carry.r;
            dhp[ho + 1] = carry.x;
            dhp[ho + 2] = carry.y;
            dhp[ho + 3] = carry.z;
        }
    }
    out_db_part[p_base + qd + k] = sum_dx;
    out_db_part[p_base + 2 * qd + k] = sum_dy;
    out_db_part[p_base + 3 * qd + k] = sum_dz;
}

// ============================================================================
// 11. Quaternion Unitary 2D Householder (`M = 64` slots, `D / 4` quaternions)
//     `H_t = H_{t-1} + a_t (beta_t * (u_t - a_t^T H_{t-1}))^T`, `y_t = q_t^T H_t`
//     with quaternion Cayley gate `beta_t = 1 - mu_t = 2(g^2 + i*wx + j*wy + k*wz)/(1 + g^2 + w)`.
//     Uses 4 of the 8 spare scalars in `P`, 0 extra state VRAM, exact register-resident reverse!
// ============================================================================
var sm_q2d_rq: [2 * 64]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_ra: [2 * 64]f32 align(16) addrspace(.shared) = undefined;
var sm_q2d_sc: [2 * 8]f32 align(16) addrspace(.shared) = undefined;

inline fn smemPtrQ2dQ() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_q2d_rq)));
}
inline fn smemPtrQ2dA() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_q2d_ra)));
}
inline fn smemPtrQ2dSc() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_q2d_sc)));
}
inline fn qDot4(a: Quat, b: Quat) f32 {
    return fmaF32(a.r, b.r, fmaF32(a.x, b.x, fmaF32(a.y, b.y, a.z * b.z)));
}

export fn q2d_prep_fwd(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U: [*]addrspace(.global) f32,
    out_A: [*]addrspace(.global) f32,
    out_Q: [*]addrspace(.global) f32,
    out_a_rstd: [*]addrspace(.global) f32,
    out_q_rstd: [*]addrspace(.global) f32,
    out_gw: [*]addrspace(.global) f32, // [T, 4]: g, wx, wy, wz
    out_beta: [*]addrspace(.global) f32, // [T, 4]: br, bx, by, bz
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        out_U[u_base + d] = P_f32[p_base + d];
    }

    var a_sq: f32 = 0.0;
    var q_sq: f32 = 0.0;
    var m: u32 = lane;
    while (m < M) : (m += 32) {
        const av = P_f32[p_base + D + m];
        const qv = P_f32[p_base + D + M + m];
        a_sq = fmaF32(av, av, a_sq);
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const a_rstd = rsqrtExactF32(warpSumF32(a_sq) + L2_EPS);
    const q_rstd = rsqrtExactF32(warpSumF32(q_sq) + L2_EPS);
    m = lane;
    while (m < M) : (m += 32) {
        out_A[m_base + m] = P_f32[p_base + D + m] * a_rstd;
        out_Q[m_base + m] = P_f32[p_base + D + M + m] * q_rstd;
    }

    if (lane == 0) {
        out_a_rstd[t] = a_rstd;
        out_q_rstd[t] = q_rstd;
        const g = P_f32[p_base + D + 2 * M] + b_g_f32[0];
        const wx = P_f32[p_base + D + 2 * M + 1] + b_g_f32[1];
        const wy = P_f32[p_base + D + 2 * M + 2] + b_g_f32[2];
        const wz = P_f32[p_base + D + 2 * M + 3] + b_g_f32[3];
        const qm = quatCayleyMu(g, wx, wy, wz);
        const t4 = @as(usize, t) * 4;
        out_gw[t4] = g;
        out_gw[t4 + 1] = wx;
        out_gw[t4 + 2] = wy;
        out_gw[t4 + 3] = wz;
        out_beta[t4] = 1.0 - qm.mu.r;
        out_beta[t4 + 1] = -qm.mu.x;
        out_beta[t4 + 2] = -qm.mu.y;
        out_beta[t4 + 3] = -qm.mu.z;
    }
}

/// `q2d_fwd`: `grid = (D / 8, B, 1)`, `block = (128, 1, 1)` (`2` quaternion cols per CTA, `M = 64` slots).
export fn q2d_fwd(
    U_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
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
    const grp = tid >> 6; // 0..1 (2 quaternion cols per CTA)
    const m = tid & 63;
    const half_w = m >> 5;
    const lane = m & 31;
    const k = ctaidX() * 2 + grp;
    const b = ctaidY();
    if (4 * k >= D) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const sm_sc = smemPtrQ2dSc();
    const n_mb: u32 = (M + 63) >> 6; // 1 for M<=64, 2 for M=128, 4 for M=256

    var h: [4]Quat = undefined;
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const h_off = h_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            h[mb] = .{ .r = H_f32[h_off], .x = H_f32[h_off + 1], .y = H_f32[h_off + 2], .z = H_f32[h_off + 3] };
        } else {
            h[mb] = .{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
        }
    }

    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const m_base = t * @as(usize, M);
        var am_v: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var qm_v: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var kr_s: f32 = 0.0;
        var kx_s: f32 = 0.0;
        var ky_s: f32 = 0.0;
        var kz_s: f32 = 0.0;
        inline for (0..4) |mb| {
            if (@as(u32, @intCast(mb)) < n_mb) {
                const slot = @as(u32, @intCast(mb)) * 64 + m;
                if (slot < M) {
                    const am = A_f32[m_base + slot];
                    am_v[mb] = am;
                    qm_v[mb] = Q_f32[m_base + slot];
                    kr_s = fmaF32(am, h[mb].r, kr_s);
                    kx_s = fmaF32(am, h[mb].x, kx_s);
                    ky_s = fmaF32(am, h[mb].y, ky_s);
                    kz_s = fmaF32(am, h[mb].z, kz_s);
                }
            }
        }

        const kr_w = warpSumF32(kr_s);
        const kx_w = warpSumF32(kx_s);
        const ky_w = warpSumF32(ky_s);
        const kz_w = warpSumF32(kz_s);
        if (lane == 0) {
            const sb = grp * 8 + half_w * 4;
            stSharedF32(sm_sc, sb, kr_w);
            stSharedF32(sm_sc, sb + 1, kx_w);
            stSharedF32(sm_sc, sb + 2, ky_w);
            stSharedF32(sm_sc, sb + 3, kz_w);
        }
        barSync();
        const gb = grp * 8;
        const kv = Quat{
            .r = ldSharedF32(sm_sc, gb) + ldSharedF32(sm_sc, gb + 4),
            .x = ldSharedF32(sm_sc, gb + 1) + ldSharedF32(sm_sc, gb + 5),
            .y = ldSharedF32(sm_sc, gb + 2) + ldSharedF32(sm_sc, gb + 6),
            .z = ldSharedF32(sm_sc, gb + 3) + ldSharedF32(sm_sc, gb + 7),
        };

        const td = t * d_usz + 4 * @as(usize, k);
        const u = Quat{ .r = U_f32[td], .x = U_f32[td + 1], .y = U_f32[td + 2], .z = U_f32[td + 3] };
        const t4 = t * 4;
        const bt = Quat{ .r = beta_f32[t4], .x = beta_f32[t4 + 1], .y = beta_f32[t4 + 2], .z = beta_f32[t4 + 3] };
        const dlt = qMul(bt, qSub(u, kv));

        var yr_s: f32 = 0.0;
        var yx_s: f32 = 0.0;
        var yy_s: f32 = 0.0;
        var yz_s: f32 = 0.0;
        inline for (0..4) |mb| {
            if (@as(u32, @intCast(mb)) < n_mb) {
                const am = am_v[mb];
                const qm = qm_v[mb];
                h[mb].r = fmaF32(am, dlt.r, h[mb].r);
                h[mb].x = fmaF32(am, dlt.x, h[mb].x);
                h[mb].y = fmaF32(am, dlt.y, h[mb].y);
                h[mb].z = fmaF32(am, dlt.z, h[mb].z);
                yr_s = fmaF32(qm, h[mb].r, yr_s);
                yx_s = fmaF32(qm, h[mb].x, yx_s);
                yy_s = fmaF32(qm, h[mb].y, yy_s);
                yz_s = fmaF32(qm, h[mb].z, yz_s);
            }
        }

        const yr_w = warpSumF32(yr_s);
        const yx_w = warpSumF32(yx_s);
        const yy_w = warpSumF32(yy_s);
        const yz_w = warpSumF32(yz_s);
        barSync();
        if (lane == 0) {
            const sb = grp * 8 + half_w * 4;
            stSharedF32(sm_sc, sb, yr_w);
            stSharedF32(sm_sc, sb + 1, yx_w);
            stSharedF32(sm_sc, sb + 2, yy_w);
            stSharedF32(sm_sc, sb + 3, yz_w);
        }
        barSync();
        if (m == 0) {
            const yr = ldSharedF32(sm_sc, gb) + ldSharedF32(sm_sc, gb + 4);
            const yx = ldSharedF32(sm_sc, gb + 1) + ldSharedF32(sm_sc, gb + 5);
            const yy = ldSharedF32(sm_sc, gb + 2) + ldSharedF32(sm_sc, gb + 6);
            const yz = ldSharedF32(sm_sc, gb + 3) + ldSharedF32(sm_sc, gb + 7);
            out_k_f32[td] = kv.r;
            out_k_f32[td + 1] = kv.x;
            out_k_f32[td + 2] = kv.y;
            out_k_f32[td + 3] = kv.z;
            out_Y_f32[td] = yr;
            out_Y_f32[td + 1] = yx;
            out_Y_f32[td + 2] = yy;
            out_Y_f32[td + 3] = yz;
            out_Y_bf16[td] = f32ToBf16Bits(yr);
            out_Y_bf16[td + 1] = f32ToBf16Bits(yx);
            out_Y_bf16[td + 2] = f32ToBf16Bits(yy);
            out_Y_bf16[td + 3] = f32ToBf16Bits(yz);
        }
        barSync();
    }
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const h_off = h_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            H_f32[h_off] = h[mb].r;
            H_f32[h_off + 1] = h[mb].x;
            H_f32[h_off + 2] = h[mb].y;
            H_f32[h_off + 3] = h[mb].z;
        }
    }
}

/// `q2d_bwd`: Register-resident exact reversible backward (`grid = (D / 8, B, 1)`, `block = (128, 1, 1)`).
export fn q2d_bwd(
    U_f32: [*]addrspace(.global) const f32,
    k_saved: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    out_dU: [*]addrspace(.global) f32,
    part_dQ: [*]addrspace(.global) f32,
    part_dA: [*]addrspace(.global) f32,
    part_dbeta: [*]addrspace(.global) f32, // [n_ctas, T, 4]
    out_dH0: ?[*]addrspace(.global) f32,
    C: u32,
    D: u32,
    M: u32,
    T_total: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const grp = tid >> 6;
    const m = tid & 63;
    const half_w = m >> 5;
    const lane = m & 31;
    const cta = ctaidX();
    const k = cta * 2 + grp;
    const b = ctaidY();
    if (4 * k >= D) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const cta_t_base: usize = @as(usize, cta) * @as(usize, T_total);
    const sm_rq = smemPtrQ2dQ();
    const sm_ra = smemPtrQ2dA();
    const sm_sc = smemPtrQ2dSc();

    var h: [4]Quat = undefined;
    var dh: [4]Quat = undefined;
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const h_off = h_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            h[mb] = .{ .r = H_f32[h_off], .x = H_f32[h_off + 1], .y = H_f32[h_off + 2], .z = H_f32[h_off + 3] };
        } else {
            h[mb] = .{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
        }
        dh[mb] = .{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    }

    var step: u32 = 0;
    while (step < C) : (step += 1) {
        const t = t0_b + (C - 1 - step);
        const td = t * d_usz + 4 * @as(usize, k);
        const m_base = t * @as(usize, M);
        const dy = Quat{ .r = dY_f32[td], .x = dY_f32[td + 1], .y = dY_f32[td + 2], .z = dY_f32[td + 3] };

        const diff = Quat{
            .r = U_f32[td] - k_saved[td],
            .x = U_f32[td + 1] - k_saved[td + 1],
            .y = U_f32[td + 2] - k_saved[td + 2],
            .z = U_f32[td + 3] - k_saved[td + 3],
        };
        const t4 = t * 4;
        const bt = Quat{ .r = beta_f32[t4], .x = beta_f32[t4 + 1], .y = beta_f32[t4 + 2], .z = beta_f32[t4 + 3] };
        const dlt = qMul(bt, diff);

        var am_v: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var dq_v: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var ddr_s: f32 = 0.0;
        var ddx_s: f32 = 0.0;
        var ddy_s: f32 = 0.0;
        var ddz_s: f32 = 0.0;

        inline for (0..4) |mb| {
            const slot = @as(u32, @intCast(mb)) * 64 + m;
            const am: f32 = if (slot < M) A_f32[m_base + slot] else 0.0;
            const qm: f32 = if (slot < M) Q_f32[m_base + slot] else 0.0;
            am_v[mb] = am;
            dh[mb].r = fmaF32(qm, dy.r, dh[mb].r);
            dh[mb].x = fmaF32(qm, dy.x, dh[mb].x);
            dh[mb].y = fmaF32(qm, dy.y, dh[mb].y);
            dh[mb].z = fmaF32(qm, dy.z, dh[mb].z);
            dq_v[mb] = qDot4(dy, h[mb]);
            ddr_s = fmaF32(am, dh[mb].r, ddr_s);
            ddx_s = fmaF32(am, dh[mb].x, ddx_s);
            ddy_s = fmaF32(am, dh[mb].y, ddy_s);
            ddz_s = fmaF32(am, dh[mb].z, ddz_s);
        }

        const ddr_w = warpSumF32(ddr_s);
        const ddx_w = warpSumF32(ddx_s);
        const ddy_w = warpSumF32(ddy_s);
        const ddz_w = warpSumF32(ddz_s);
        if (lane == 0) {
            const sb = grp * 8 + half_w * 4;
            stSharedF32(sm_sc, sb, ddr_w);
            stSharedF32(sm_sc, sb + 1, ddx_w);
            stSharedF32(sm_sc, sb + 2, ddy_w);
            stSharedF32(sm_sc, sb + 3, ddz_w);
        }
        barSync();
        const gb = grp * 8;
        const dd = Quat{
            .r = ldSharedF32(sm_sc, gb) + ldSharedF32(sm_sc, gb + 4),
            .x = ldSharedF32(sm_sc, gb + 1) + ldSharedF32(sm_sc, gb + 5),
            .y = ldSharedF32(sm_sc, gb + 2) + ldSharedF32(sm_sc, gb + 6),
            .z = ldSharedF32(sm_sc, gb + 3) + ldSharedF32(sm_sc, gb + 7),
        };

        const du = qMul(qConj(bt), dd);
        const dk = Quat{ .r = -du.r, .x = -du.x, .y = -du.y, .z = -du.z };
        barSync();
        if (m == 0) {
            out_dU[td] = du.r;
            out_dU[td + 1] = du.x;
            out_dU[td + 2] = du.y;
            out_dU[td + 3] = du.z;
            const dbt = qMul(dd, qConj(diff));
            stSharedF32(sm_sc, grp * 4, dbt.r);
            stSharedF32(sm_sc, grp * 4 + 1, dbt.x);
            stSharedF32(sm_sc, grp * 4 + 2, dbt.y);
            stSharedF32(sm_sc, grp * 4 + 3, dbt.z);
        }
        barSync();
        if (grp == 0 and m < 4) {
            part_dbeta[(cta_t_base + t) * 4 + m] = ldSharedF32(sm_sc, m) + ldSharedF32(sm_sc, 4 + m);
        }

        inline for (0..4) |mb| {
            const slot = @as(u32, @intCast(mb)) * 64 + m;
            const am = am_v[mb];
            const hp_q = Quat{
                .r = fmaF32(-am, dlt.r, h[mb].r),
                .x = fmaF32(-am, dlt.x, h[mb].x),
                .y = fmaF32(-am, dlt.y, h[mb].y),
                .z = fmaF32(-am, dlt.z, h[mb].z),
            };
            stSharedF32(sm_rq, grp * 64 + m, dq_v[mb]);
            stSharedF32(sm_ra, grp * 64 + m, qDot4(dh[mb], dlt) + qDot4(dk, hp_q));
            dh[mb].r = fmaF32(am, dk.r, dh[mb].r);
            dh[mb].x = fmaF32(am, dk.x, dh[mb].x);
            dh[mb].y = fmaF32(am, dk.y, dh[mb].y);
            dh[mb].z = fmaF32(am, dk.z, dh[mb].z);
            h[mb] = hp_q;
            barSync();
            if (grp == 0 and slot < M) {
                const p_off = (cta_t_base + t) * @as(usize, M) + slot;
                part_dQ[p_off] = ldSharedF32(sm_rq, m) + ldSharedF32(sm_rq, 64 + m);
                part_dA[p_off] = ldSharedF32(sm_ra, m) + ldSharedF32(sm_ra, 64 + m);
            }
            barSync();
        }
    }
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const h_off = h_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            H_f32[h_off] = h[mb].r;
            H_f32[h_off + 1] = h[mb].x;
            H_f32[h_off + 2] = h[mb].y;
            H_f32[h_off + 3] = h[mb].z;
            if (out_dH0) |dhp| {
                dhp[h_off] = dh[mb].r;
                dhp[h_off + 1] = dh[mb].x;
                dhp[h_off + 2] = dh[mb].y;
                dhp[h_off + 3] = dh[mb].z;
            }
        }
    }
}

/// `q2d_reapply`: Restores `H_0 -> H_C` in registers (`grid = (D / 8, B, 1)`, `block = (128, 1, 1)`).
export fn q2d_reapply(
    U_f32: [*]addrspace(.global) const f32,
    k_saved: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    H_f32: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const grp = tid >> 6;
    const m = tid & 63;
    const k = ctaidX() * 2 + grp;
    const b = ctaidY();
    if (4 * k >= D) return;

    const d_usz: usize = D;
    const h_base: usize = @as(usize, b) * @as(usize, M) * d_usz;
    const t0_b: usize = @as(usize, b) * @as(usize, C);
    const n_mb: u32 = (M + 63) >> 6;
    var h: [4]Quat = undefined;
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const h_off = h_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            h[mb] = .{ .r = H_f32[h_off], .x = H_f32[h_off + 1], .y = H_f32[h_off + 2], .z = H_f32[h_off + 3] };
        } else {
            h[mb] = .{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
        }
    }
    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = t0_b + t_loc;
        const td = t * d_usz + 4 * @as(usize, k);
        const m_base = t * @as(usize, M);
        const diff = Quat{
            .r = U_f32[td] - k_saved[td],
            .x = U_f32[td + 1] - k_saved[td + 1],
            .y = U_f32[td + 2] - k_saved[td + 2],
            .z = U_f32[td + 3] - k_saved[td + 3],
        };
        const t4 = t * 4;
        const bt = Quat{ .r = beta_f32[t4], .x = beta_f32[t4 + 1], .y = beta_f32[t4 + 2], .z = beta_f32[t4 + 3] };
        const dlt = qMul(bt, diff);
        inline for (0..4) |mb| {
            if (@as(u32, @intCast(mb)) < n_mb) {
                const slot = @as(u32, @intCast(mb)) * 64 + m;
                if (slot < M) {
                    const am = A_f32[m_base + slot];
                    h[mb].r = fmaF32(am, dlt.r, h[mb].r);
                    h[mb].x = fmaF32(am, dlt.x, h[mb].x);
                    h[mb].y = fmaF32(am, dlt.y, h[mb].y);
                    h[mb].z = fmaF32(am, dlt.z, h[mb].z);
                }
            }
        }
    }
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const h_off = h_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            H_f32[h_off] = h[mb].r;
            H_f32[h_off + 1] = h[mb].x;
            H_f32[h_off + 2] = h[mb].y;
            H_f32[h_off + 3] = h[mb].z;
        }
    }
}

/// `q2d_prep_bwd`: Reduces `part_dQ`, `part_dA`, `part_dbeta`, chains unit-L2 & quaternion Cayley gate,
/// emits `dP_bf16 [T, P_stride]` and `out_dgw [T, 4]`. Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)`.
export fn q2d_prep_bwd(
    dU_f32: [*]addrspace(.global) const f32,
    part_dQ: [*]addrspace(.global) const f32,
    part_dA: [*]addrspace(.global) const f32,
    part_dbeta: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    a_rstd_f32: [*]addrspace(.global) const f32,
    q_rstd_f32: [*]addrspace(.global) const f32,
    gw_f32: [*]addrspace(.global) const f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dgw: [*]addrspace(.global) f32, // [T, 4]
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
    n_ctas: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        out_dP_bf16[p_base + d] = f32ToBf16Bits(dU_f32[u_base + d]);
    }
    var zp: u32 = D + 2 * M + lane;
    while (zp < P_stride) : (zp += 32) {
        out_dP_bf16[p_base + zp] = 0;
    }

    var da: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var dq: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const n_w: u32 = (M + 31) >> 5; // 1..8 (supports M <= 256)
    var c: u32 = 0;
    while (c < n_ctas) : (c += 1) {
        const off = (@as(usize, c) * @as(usize, T) + @as(usize, t)) * @as(usize, M);
        inline for (0..8) |mi| {
            if (@as(u32, @intCast(mi)) < n_w) {
                const slot = @as(u32, @intCast(mi)) * 32 + lane;
                if (slot < M) {
                    da[mi] += part_dA[off + slot];
                    dq[mi] += part_dQ[off + slot];
                }
            }
        }
    }
    var a_v: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var q_v: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var dot_a_s: f32 = 0.0;
    var dot_q_s: f32 = 0.0;
    inline for (0..8) |mi| {
        if (@as(u32, @intCast(mi)) < n_w) {
            const slot = @as(u32, @intCast(mi)) * 32 + lane;
            if (slot < M) {
                const av = A_f32[m_base + slot];
                const qv = Q_f32[m_base + slot];
                a_v[mi] = av;
                q_v[mi] = qv;
                dot_a_s = fmaF32(da[mi], av, dot_a_s);
                dot_q_s = fmaF32(dq[mi], qv, dot_q_s);
            }
        }
    }
    const dot_a = warpSumF32(dot_a_s);
    const dot_q = warpSumF32(dot_q_s);
    const ars = a_rstd_f32[t];
    const qrs = q_rstd_f32[t];
    inline for (0..8) |mi| {
        if (@as(u32, @intCast(mi)) < n_w) {
            const slot = @as(u32, @intCast(mi)) * 32 + lane;
            if (slot < M) {
                out_dP_bf16[p_base + D + slot] = f32ToBf16Bits(ars * fmaF32(-a_v[mi], dot_a, da[mi]));
                out_dP_bf16[p_base + D + M + slot] = f32ToBf16Bits(qrs * fmaF32(-q_v[mi], dot_q, dq[mi]));
            }
        }
    }

    if (lane == 0) {
        var dbr: f32 = 0.0;
        var dbx: f32 = 0.0;
        var dby: f32 = 0.0;
        var dbz: f32 = 0.0;
        var cc: u32 = 0;
        while (cc < n_ctas) : (cc += 1) {
            const bo = (@as(usize, cc) * @as(usize, T) + @as(usize, t)) * 4;
            dbr += part_dbeta[bo];
            dbx += part_dbeta[bo + 1];
            dby += part_dbeta[bo + 2];
            dbz += part_dbeta[bo + 3];
        }
        const t4 = @as(usize, t) * 4;
        const g = gw_f32[t4];
        const wx = gw_f32[t4 + 1];
        const wy = gw_f32[t4 + 2];
        const wz = gw_f32[t4 + 3];
        const qm = quatCayleyMu(g, wx, wy, wz);
        // `beta = 1 - mu => dmu = -dbeta`
        const dmu = Quat{ .r = -dbr, .x = -dbx, .y = -dby, .z = -dbz };
        const d_inv = 2.0 * (qm.p * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z);
        const d_den = -(qm.inv * qm.inv) * d_inv;
        const dp = fmaF32(2.0 * qm.inv, dmu.r, 2.0 * qm.p * d_den);
        const dg = 2.0 * g * dp;
        const dwx = fmaF32(-2.0 * qm.inv, dmu.x, 2.0 * wx * d_den);
        const dwy = fmaF32(-2.0 * qm.inv, dmu.y, 2.0 * wy * d_den);
        const dwz = fmaF32(-2.0 * qm.inv, dmu.z, 2.0 * wz * d_den);
        out_dP_bf16[p_base + D + 2 * M] = f32ToBf16Bits(dg);
        out_dP_bf16[p_base + D + 2 * M + 1] = f32ToBf16Bits(dwx);
        out_dP_bf16[p_base + D + 2 * M + 2] = f32ToBf16Bits(dwy);
        out_dP_bf16[p_base + D + 2 * M + 3] = f32ToBf16Bits(dwz);
        out_dgw[t4] = dg;
        out_dgw[t4 + 1] = dwx;
        out_dgw[t4 + 2] = dwy;
        out_dgw[t4 + 3] = dwz;
    }
}

// ============================================================================
// 12. Decoupled Tensor-Core Chunked WY Quaternion 2D Householder (`C_CHUNK = 32, M = 64`)
//     100% parallel intra-chunk cuBLAS Tensor Core GEMMs via exact 4x4 left-mult L(T_inv)
//     (using L(q)^T = L(conj(q)) for exact adjoint!) + 16 KiB SMEM `q2d_chunk_scan_64`.
// ============================================================================
var sm_q2d_ti: [8256]f32 align(16) addrspace(.shared) = undefined; // 32 KiB for build_T_inv_L
var sm_q2d_scan: [4160]f32 align(16) addrspace(.shared) = undefined; // 16.25 KiB for chunk_scan_64 (16-tile)

inline fn smemPtrQ2dTi() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_q2d_ti)));
}
inline fn smemPtrQ2dScan() u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(&sm_q2d_scan)));
}
inline fn qShflIdx(q: Quat, src_lane: u32) Quat {
    return .{
        .r = shflIdxF32(q.r, src_lane),
        .x = shflIdxF32(q.x, src_lane),
        .y = shflIdxF32(q.y, src_lane),
        .z = shflIdxF32(q.z, src_lane),
    };
}

/// 12a. Prep forward for WY Quaternion 2D:
///      Emits planar `out_U [T, 4, D/4]`, `out_A [T, M]`, `out_Q [T, M]`, `out_gw [T, 4]`,
///      `out_beta [T, 4]`, `out_A_sc [T, 4, M] = beta * A`, `out_U_sc [T, 4, D/4] = beta * U`.
///      Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)`.
export fn q2d_prep_fwd_wy(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U: [*]addrspace(.global) f32,
    out_A: [*]addrspace(.global) f32,
    out_Q: [*]addrspace(.global) f32,
    out_a_rstd: [*]addrspace(.global) f32,
    out_q_rstd: [*]addrspace(.global) f32,
    out_gw: [*]addrspace(.global) f32,
    out_beta: [*]addrspace(.global) f32,
    out_A_sc: [*]addrspace(.global) f32,
    out_U_sc: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);
    const qd: u32 = D >> 2;
    const qd_u: usize = qd;
    const m_u: usize = M;

    const g = P_f32[p_base + D + 2 * M] + b_g_f32[0];
    const wx = P_f32[p_base + D + 2 * M + 1] + b_g_f32[1];
    const wy = P_f32[p_base + D + 2 * M + 2] + b_g_f32[2];
    const wz = P_f32[p_base + D + 2 * M + 3] + b_g_f32[3];
    const qm = quatCayleyMu(g, wx, wy, wz);
    const bt = Quat{ .r = 1.0 - qm.mu.r, .x = -qm.mu.x, .y = -qm.mu.y, .z = -qm.mu.z };

    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const u = Quat{
            .r = P_f32[p_base + 4 * k],
            .x = P_f32[p_base + 4 * k + 1],
            .y = P_f32[p_base + 4 * k + 2],
            .z = P_f32[p_base + 4 * k + 3],
        };
        const bu = qMul(bt, u);
        out_U[u_base + k] = u.r;
        out_U[u_base + qd_u + k] = u.x;
        out_U[u_base + 2 * qd_u + k] = u.y;
        out_U[u_base + 3 * qd_u + k] = u.z;
        out_U_sc[u_base + k] = bu.r;
        out_U_sc[u_base + qd_u + k] = bu.x;
        out_U_sc[u_base + 2 * qd_u + k] = bu.y;
        out_U_sc[u_base + 3 * qd_u + k] = bu.z;
    }

    var a_sq: f32 = 0.0;
    var q_sq: f32 = 0.0;
    var m: u32 = lane;
    while (m < M) : (m += 32) {
        const av = P_f32[p_base + D + m];
        const qv = P_f32[p_base + D + M + m];
        a_sq = fmaF32(av, av, a_sq);
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const a_rstd = rsqrtExactF32(warpSumF32(a_sq) + L2_EPS);
    const q_rstd = rsqrtExactF32(warpSumF32(q_sq) + L2_EPS);
    const asc_base: usize = @as(usize, t) * 4 * m_u;
    m = lane;
    while (m < M) : (m += 32) {
        const an = P_f32[p_base + D + m] * a_rstd;
        out_A[m_base + m] = an;
        out_Q[m_base + m] = P_f32[p_base + D + M + m] * q_rstd;
        out_A_sc[asc_base + m] = bt.r * an;
        out_A_sc[asc_base + m_u + m] = bt.x * an;
        out_A_sc[asc_base + 2 * m_u + m] = bt.y * an;
        out_A_sc[asc_base + 3 * m_u + m] = bt.z * an;
    }

    if (lane == 0) {
        out_a_rstd[t] = a_rstd;
        out_q_rstd[t] = q_rstd;
        const t4 = @as(usize, t) * 4;
        out_gw[t4] = g;
        out_gw[t4 + 1] = wx;
        out_gw[t4 + 2] = wy;
        out_gw[t4 + 3] = wz;
        out_beta[t4] = bt.r;
        out_beta[t4 + 1] = bt.x;
        out_beta[t4 + 2] = bt.y;
        out_beta[t4 + 3] = bt.z;
    }
}

/// 12b. Builds `AA_strict [NC, 32, 32]`, `QA_tril [NC, 32, 32]`, and exact real `4x4`-blocked
///      left-multiplication matrix `Tinv_L [NC, 128, 128]` for `T_inv = (I + tril_strict(beta A A^T))^{-1}`.
///      Launch: `grid = (NC, 1, 1)`, `block = (256, 1, 1)`.
export fn q2d_build_T_inv_L_and_QA(
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    out_Tinv_L: [*]addrspace(.global) f32,
    out_QA_tril_f32: [*]addrspace(.global) f32,
    out_AA_strict_f32: [*]addrspace(.global) f32,
    NC: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;

    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t0: usize = @as(usize, ch) * 32;
    const m_usz: usize = M;
    const sm = smemPtrQ2dTi();
    const t_off: u32 = 0;
    const ti_off: u32 = 4128;

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        var aa: f32 = 0.0;
        var qa: f32 = 0.0;
        if (i >= j) {
            const ai_base = (t0 + @as(usize, i)) * m_usz;
            const aj_base = (t0 + @as(usize, j)) * m_usz;
            var k: u32 = 0;
            while (k < M) : (k += 1) {
                const aj = A_f32[aj_base + k];
                qa = fmaF32(Q_f32[ai_base + k], aj, qa);
                if (i > j) aa = fmaF32(A_f32[ai_base + k], aj, aa);
            }
        }
        const out_idx = @as(usize, ch) * 1024 + @as(usize, i) * 32 + @as(usize, j);
        out_QA_tril_f32[out_idx] = if (i >= j) qa else 0.0;
        out_AA_strict_f32[out_idx] = if (i > j) aa else 0.0;

        const sm_ij = i * 129 + j * 4;
        if (i == j) {
            stSharedF32(sm, t_off + sm_ij, 1.0);
            stSharedF32(sm, t_off + sm_ij + 1, 0.0);
            stSharedF32(sm, t_off + sm_ij + 2, 0.0);
            stSharedF32(sm, t_off + sm_ij + 3, 0.0);
            stSharedF32(sm, ti_off + sm_ij, 1.0);
            stSharedF32(sm, ti_off + sm_ij + 1, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 2, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 3, 0.0);
        } else if (i > j) {
            const bi = (t0 + @as(usize, i)) * 4;
            stSharedF32(sm, t_off + sm_ij, beta_f32[bi] * aa);
            stSharedF32(sm, t_off + sm_ij + 1, beta_f32[bi + 1] * aa);
            stSharedF32(sm, t_off + sm_ij + 2, beta_f32[bi + 2] * aa);
            stSharedF32(sm, t_off + sm_ij + 3, beta_f32[bi + 3] * aa);
            stSharedF32(sm, ti_off + sm_ij, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 1, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 2, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 3, 0.0);
        } else {
            stSharedF32(sm, t_off + sm_ij, 0.0);
            stSharedF32(sm, t_off + sm_ij + 1, 0.0);
            stSharedF32(sm, t_off + sm_ij + 2, 0.0);
            stSharedF32(sm, t_off + sm_ij + 3, 0.0);
            stSharedF32(sm, ti_off + sm_ij, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 1, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 2, 0.0);
            stSharedF32(sm, ti_off + sm_ij + 3, 0.0);
        }
    }
    barSync();

    if (tid < 32) {
        const j = tid;
        var i: u32 = 1;
        while (i < 32) : (i += 1) {
            if (j < i) {
                var acc = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
                var k: u32 = j;
                while (k < i) : (k += 1) {
                    const tik_o = t_off + i * 129 + k * 4;
                    const tkj_o = ti_off + k * 129 + j * 4;
                    const tik = Quat{
                        .r = ldSharedF32(sm, tik_o),
                        .x = ldSharedF32(sm, tik_o + 1),
                        .y = ldSharedF32(sm, tik_o + 2),
                        .z = ldSharedF32(sm, tik_o + 3),
                    };
                    const tkj = Quat{
                        .r = ldSharedF32(sm, tkj_o),
                        .x = ldSharedF32(sm, tkj_o + 1),
                        .y = ldSharedF32(sm, tkj_o + 2),
                        .z = ldSharedF32(sm, tkj_o + 3),
                    };
                    acc = qAdd(acc, qMul(tik, tkj));
                }
                const dst_o = ti_off + i * 129 + j * 4;
                stSharedF32(sm, dst_o, -acc.r);
                stSharedF32(sm, dst_o + 1, -acc.x);
                stSharedF32(sm, dst_o + 2, -acc.y);
                stSharedF32(sm, dst_o + 3, -acc.z);
            }
        }
    }
    barSync();

    // Emit exact 4x4 left-multiplication matrix L(T_inv[i, j]) into [NC, 128, 128]
    const ch_base: usize = @as(usize, ch) * 16384;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const src_o = ti_off + i * 129 + j * 4;
        const qr = ldSharedF32(sm, src_o);
        const qx = ldSharedF32(sm, src_o + 1);
        const qy = ldSharedF32(sm, src_o + 2);
        const qz = ldSharedF32(sm, src_o + 3);
        const r0: usize = ch_base + @as(usize, 4 * i) * 128 + @as(usize, 4 * j);
        out_Tinv_L[r0] = qr;
        out_Tinv_L[r0 + 1] = -qx;
        out_Tinv_L[r0 + 2] = -qy;
        out_Tinv_L[r0 + 3] = -qz;
        const r1 = r0 + 128;
        out_Tinv_L[r1] = qx;
        out_Tinv_L[r1 + 1] = qr;
        out_Tinv_L[r1 + 2] = -qz;
        out_Tinv_L[r1 + 3] = qy;
        const r2 = r1 + 128;
        out_Tinv_L[r2] = qy;
        out_Tinv_L[r2 + 1] = qz;
        out_Tinv_L[r2 + 2] = qr;
        out_Tinv_L[r2 + 3] = -qx;
        const r3 = r2 + 128;
        out_Tinv_L[r3] = qz;
        out_Tinv_L[r3 + 1] = -qy;
        out_Tinv_L[r3 + 2] = qx;
        out_Tinv_L[r3 + 3] = qr;
    }
}

/// 12c. Expands `M_c [NC, 64_r, 4_comp, 64_c]` into exact real `256x256` left-multiplication
///      matrix `A [NC, 256, 256]`:
///      - `is_bwd == 0`: `A = I + L(M_c)`
///      - `is_bwd == 1`: `A = I + L(M_c)^T = I + L(M_c^H)`
///      Launch: `grid = (NC * 16, 1, 1)`, `block = (256, 1, 1)` (`1` thread per `(r, c)` block).
export fn q2d_expand_M_to_A256(
    M_mats_f32: [*]addrspace(.global) const f32,
    out_A256: [*]addrspace(.global) f32,
    NC: u32,
    is_bwd: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX() >> 4;
    if (ch >= NC) return;
    const local_idx = ((ctaidX() & 15) << 8) + tidX(); // 0..4095
    const r: u32 = local_idx >> 6; // 0..63
    const c: u32 = local_idx & 63; // 0..63

    const m_base: usize = @as(usize, ch) * 16384 + @as(usize, r) * 256 + @as(usize, c);
    var qr = M_mats_f32[m_base];
    var qx = M_mats_f32[m_base + 64];
    var qy = M_mats_f32[m_base + 128];
    var qz = M_mats_f32[m_base + 192];
    if (r == c) qr += 1.0;

    var br: u32 = r;
    var bc: u32 = c;
    if (is_bwd != 0) {
        br = c;
        bc = r;
        qx = -qx;
        qy = -qy;
        qz = -qz;
    }

    const a_base: usize = @as(usize, ch) * 65536 + @as(usize, 4 * br) * 256 + @as(usize, 4 * bc);
    out_A256[a_base] = qr;
    out_A256[a_base + 1] = -qx;
    out_A256[a_base + 2] = -qy;
    out_A256[a_base + 3] = -qz;
    const a1 = a_base + 256;
    out_A256[a1] = qx;
    out_A256[a1 + 1] = qr;
    out_A256[a1 + 2] = -qz;
    out_A256[a1 + 3] = qy;
    const a2 = a1 + 256;
    out_A256[a2] = qy;
    out_A256[a2 + 1] = qz;
    out_A256[a2 + 2] = qr;
    out_A256[a2 + 3] = -qx;
    const a3 = a2 + 256;
    out_A256[a3] = qz;
    out_A256[a3 + 1] = -qy;
    out_A256[a3 + 2] = qx;
    out_A256[a3 + 3] = qr;
}

/// 12d. Elementwise quaternion ops on planar `[T, 4, D/4]`:
///      - `mode == 0`: `out = beta * (A - B)`
///      - `mode == 1`: `out = conj(beta) * A`
///      - `mode == 2`: `out = A - B - C_in` (diff = U - AH0 - AA_W)
///      Launch: `grid = ((T * (D / 4) + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
export fn q2d_elem_op(
    A_f32: [*]addrspace(.global) const f32,
    B_f32: [*]addrspace(.global) const f32,
    C_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    out_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    mode: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const base: usize = @as(usize, t) * @as(usize, D) + @as(usize, k);
    const qd_u: usize = qd;

    const a = Quat{ .r = A_f32[base], .x = A_f32[base + qd_u], .y = A_f32[base + 2 * qd_u], .z = A_f32[base + 3 * qd_u] };
    var res: Quat = undefined;
    if (mode == 0) {
        const b = Quat{ .r = B_f32[base], .x = B_f32[base + qd_u], .y = B_f32[base + 2 * qd_u], .z = B_f32[base + 3 * qd_u] };
        const t4 = @as(usize, t) * 4;
        const bt = Quat{ .r = beta_f32[t4], .x = beta_f32[t4 + 1], .y = beta_f32[t4 + 2], .z = beta_f32[t4 + 3] };
        res = qMul(bt, qSub(a, b));
    } else if (mode == 1) {
        const t4 = @as(usize, t) * 4;
        const bt = Quat{ .r = beta_f32[t4], .x = beta_f32[t4 + 1], .y = beta_f32[t4 + 2], .z = beta_f32[t4 + 3] };
        res = qMul(qConj(bt), a);
    } else {
        const b = Quat{ .r = B_f32[base], .x = B_f32[base + qd_u], .y = B_f32[base + 2 * qd_u], .z = B_f32[base + 3 * qd_u] };
        const c = Quat{ .r = C_f32[base], .x = C_f32[base + qd_u], .y = C_f32[base + 2 * qd_u], .z = C_f32[base + 3 * qd_u] };
        res = qSub(qSub(a, b), c);
    }
    out_f32[base] = res.r;
    out_f32[base + qd_u] = res.x;
    out_f32[base + 2 * qd_u] = res.y;
    out_f32[base + 3 * qd_u] = res.z;
}

/// 12e. Planar `[T, 4, D/4]` <-> Interleaved `[T, D]` conversion:
///      - `to_interleaved == 1`: `src [T, 4, D/4]` -> `dst_f32 [T, D]` + `dst_bf16 [T, D]`
///      - `to_interleaved == 0`: `src [T, D]` -> `dst_f32 [T, 4, D/4]`
///      Launch: `grid = ((T * (D / 4) + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
export fn q2d_planar_interleave(
    src_f32: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    dst_bf16: [*]addrspace(.global) u16,
    T: u32,
    D: u32,
    to_interleaved: u32,
) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * qd) return;
    const t = idx / qd;
    const k = idx - t * qd;
    const qd_u: usize = qd;
    const p_base: usize = @as(usize, t) * @as(usize, D) + @as(usize, k);
    const i_base: usize = @as(usize, t) * @as(usize, D) + 4 * @as(usize, k);
    if (to_interleaved != 0) {
        const r = src_f32[p_base];
        const x = src_f32[p_base + qd_u];
        const y = src_f32[p_base + 2 * qd_u];
        const z = src_f32[p_base + 3 * qd_u];
        dst_f32[i_base] = r;
        dst_f32[i_base + 1] = x;
        dst_f32[i_base + 2] = y;
        dst_f32[i_base + 3] = z;
        if (to_interleaved == 1) {
            dst_bf16[i_base] = f32ToBf16Bits(r);
            dst_bf16[i_base + 1] = f32ToBf16Bits(x);
            dst_bf16[i_base + 2] = f32ToBf16Bits(y);
            dst_bf16[i_base + 3] = f32ToBf16Bits(z);
        }
    } else {
        dst_f32[p_base] = src_f32[i_base];
        dst_f32[p_base + qd_u] = src_f32[i_base + 1];
        dst_f32[p_base + 2 * qd_u] = src_f32[i_base + 2];
        dst_f32[p_base + 3 * qd_u] = src_f32[i_base + 3];
    }
}

/// 12f. Masks `dQA [NC, 32, 32]` to lower triangle (`i >= j`) and symmetrizes strictly-lower
///      `dAA [NC, 32, 32]` into `tril_strict(dAA) + tril_strict(dAA)^T` in-place.
///      Launch: `grid = (NC, 1, 1)`, `block = (256, 1, 1)`.
export fn q2d_mask_dQA_dAA(
    inout_dQA: [*]addrspace(.global) f32,
    inout_dAA: [*]addrspace(.global) f32,
    NC: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const base: usize = @as(usize, ch) * 1024;
    var vals: [4]f32 = undefined;
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const idx = base + @as(usize, i) * 32 + @as(usize, j);
        if (i < j) inout_dQA[idx] = 0.0;
        vals[r] = if (i > j) inout_dAA[idx] else if (i < j) inout_dAA[base + @as(usize, j) * 32 + @as(usize, i)] else 0.0;
    }
    barSync();
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        inout_dAA[base + @as(usize, i) * 32 + @as(usize, j)] = vals[r];
    }
}

/// 12g. Backward prep for WY `q2d`: reads planar `dU, dB, diff [T, 4, D/4]`, reduces
///      `dbeta = sum_k dB_k * conj(diff_k)`, chains unit-L2 `dA`/`dQ` & quaternion Cayley,
///      and emits interleaved `out_dP_bf16 [T, P_stride]` + `out_dgw [T, 4]`.
///      Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)`.
export fn q2d_chunk_prep_bwd(
    dU_f32: [*]addrspace(.global) const f32,
    dA_f32: [*]addrspace(.global) const f32,
    dQ_f32: [*]addrspace(.global) const f32,
    dB_f32: [*]addrspace(.global) const f32,
    U_f32: [*]addrspace(.global) const f32,
    saved_AH0_f32: [*]addrspace(.global) const f32,
    AAW_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    a_rstd_f32: [*]addrspace(.global) const f32,
    q_rstd_f32: [*]addrspace(.global) const f32,
    gw_f32: [*]addrspace(.global) const f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dgw: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P_stride: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base: usize = @as(usize, t) * @as(usize, P_stride);
    const u_base: usize = @as(usize, t) * @as(usize, D);
    const m_base: usize = @as(usize, t) * @as(usize, M);
    const qd: u32 = D >> 2;
    const qd_u: usize = qd;

    var acc = Quat{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const po = u_base + k;
        out_dP_bf16[p_base + 4 * k] = f32ToBf16Bits(dU_f32[po]);
        out_dP_bf16[p_base + 4 * k + 1] = f32ToBf16Bits(dU_f32[po + qd_u]);
        out_dP_bf16[p_base + 4 * k + 2] = f32ToBf16Bits(dU_f32[po + 2 * qd_u]);
        out_dP_bf16[p_base + 4 * k + 3] = f32ToBf16Bits(dU_f32[po + 3 * qd_u]);
        const db = Quat{ .r = dB_f32[po], .x = dB_f32[po + qd_u], .y = dB_f32[po + 2 * qd_u], .z = dB_f32[po + 3 * qd_u] };
        const df = Quat{
            .r = U_f32[po] - saved_AH0_f32[po] - AAW_f32[po],
            .x = U_f32[po + qd_u] - saved_AH0_f32[po + qd_u] - AAW_f32[po + qd_u],
            .y = U_f32[po + 2 * qd_u] - saved_AH0_f32[po + 2 * qd_u] - AAW_f32[po + 2 * qd_u],
            .z = U_f32[po + 3 * qd_u] - saved_AH0_f32[po + 3 * qd_u] - AAW_f32[po + 3 * qd_u],
        };
        acc = qAdd(acc, qMul(db, qConj(df)));
    }
    var zp: u32 = D + 2 * M + lane;
    while (zp < P_stride) : (zp += 32) {
        out_dP_bf16[p_base + zp] = 0;
    }

    const da0 = dA_f32[m_base + lane];
    const da1 = dA_f32[m_base + lane + 32];
    const a0 = A_f32[m_base + lane];
    const a1 = A_f32[m_base + lane + 32];
    const dot_a = warpSumF32(fmaF32(da0, a0, da1 * a1));
    const ars = a_rstd_f32[t];
    out_dP_bf16[p_base + D + lane] = f32ToBf16Bits(ars * fmaF32(-a0, dot_a, da0));
    out_dP_bf16[p_base + D + lane + 32] = f32ToBf16Bits(ars * fmaF32(-a1, dot_a, da1));

    const dq0 = dQ_f32[m_base + lane];
    const dq1 = dQ_f32[m_base + lane + 32];
    const q0 = Q_f32[m_base + lane];
    const q1 = Q_f32[m_base + lane + 32];
    const dot_q = warpSumF32(fmaF32(dq0, q0, dq1 * q1));
    const qrs = q_rstd_f32[t];
    out_dP_bf16[p_base + D + M + lane] = f32ToBf16Bits(qrs * fmaF32(-q0, dot_q, dq0));
    out_dP_bf16[p_base + D + M + lane + 32] = f32ToBf16Bits(qrs * fmaF32(-q1, dot_q, dq1));

    const dbr = warpSumF32(acc.r);
    const dbx = warpSumF32(acc.x);
    const dby = warpSumF32(acc.y);
    const dbz = warpSumF32(acc.z);

    if (lane == 0) {
        const t4 = @as(usize, t) * 4;
        const g = gw_f32[t4];
        const wx = gw_f32[t4 + 1];
        const wy = gw_f32[t4 + 2];
        const wz = gw_f32[t4 + 3];
        const qm = quatCayleyMu(g, wx, wy, wz);
        const dmu = Quat{ .r = -dbr, .x = -dbx, .y = -dby, .z = -dbz };
        const d_inv = 2.0 * (qm.p * dmu.r - wx * dmu.x - wy * dmu.y - wz * dmu.z);
        const d_den = -(qm.inv * qm.inv) * d_inv;
        const dp = fmaF32(2.0 * qm.inv, dmu.r, 2.0 * qm.p * d_den);
        const dg = 2.0 * g * dp;
        const dwx = fmaF32(-2.0 * qm.inv, dmu.x, 2.0 * wx * d_den);
        const dwy = fmaF32(-2.0 * qm.inv, dmu.y, 2.0 * wy * d_den);
        const dwz = fmaF32(-2.0 * qm.inv, dmu.z, 2.0 * wz * d_den);
        out_dP_bf16[p_base + D + 2 * M] = f32ToBf16Bits(dg);
        out_dP_bf16[p_base + D + 2 * M + 1] = f32ToBf16Bits(dwx);
        out_dP_bf16[p_base + D + 2 * M + 2] = f32ToBf16Bits(dwy);
        out_dP_bf16[p_base + D + 2 * M + 3] = f32ToBf16Bits(dwz);
        out_dgw[t4] = dg;
        out_dgw[t4 + 1] = dwx;
        out_dgw[t4 + 2] = dwy;
        out_dgw[t4 + 3] = dwz;
    }
}

// ============================================================================
// 13. Dendritic Coincidence Readout (`y = h * (1 + u / (1 + |u|))`, 0 params, 0 exp)
//     Logical AND / VETO / confirmation between persistent memory `h` and input `u`.
// ============================================================================
inline fn bf16BitsToF32(bits: u16) f32 {
    const u32_bits: u32 = @as(u32, bits) << 16;
    return @bitCast(u32_bits);
}

export fn dendritic_1d_fwd(
    H_f32: [*]addrspace(.global) const f32,
    UG_f32: [*]addrspace(.global) const f32,
    out_Y_bf16: [*]addrspace(.global) u16,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * D) return;
    const t = idx / D;
    const d = idx - t * D;
    const u = UG_f32[@as(usize, t) * 2 * @as(usize, D) + @as(usize, d)];
    const inv = rcpExactF32(1.0 + @abs(u));
    const gate = fmaF32(u, inv, 1.0);
    out_Y_bf16[idx] = f32ToBf16Bits(H_f32[idx] * gate);
}

export fn dendritic_1d_bwd_dy(
    inout_dY_f32: [*]addrspace(.global) f32,
    H_f32: [*]addrspace(.global) const f32,
    UG_f32: [*]addrspace(.global) const f32,
    out_dU_dend: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * D) return;
    const t = idx / D;
    const d = idx - t * D;
    const u = UG_f32[@as(usize, t) * 2 * @as(usize, D) + @as(usize, d)];
    const inv = rcpExactF32(1.0 + @abs(u));
    const gate = fmaF32(u, inv, 1.0);
    const dy = inout_dY_f32[idx];
    out_dU_dend[idx] = dy * H_f32[idx] * (inv * inv);
    inout_dY_f32[idx] = dy * gate;
}

export fn dendritic_1d_add_du_bf16(
    dU_dend: [*]addrspace(.global) const f32,
    inout_dUG_bf16: [*]addrspace(.global) u16,
    T: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= T * D) return;
    const t = idx / D;
    const d = idx - t * D;
    const ug_idx = @as(usize, t) * 2 * @as(usize, D) + @as(usize, d);
    inout_dUG_bf16[ug_idx] = f32ToBf16Bits(bf16BitsToF32(inout_dUG_bf16[ug_idx]) + dU_dend[idx]);
}

// ============================================================================
// 14. Resolvent Muon Optimizer Kernels (Nesterov + 5-step Quintic Newton-Schulz)
//     Orthogonalizes all [D, D] weight updates via BF16 Tensor Cores (FP32 acc).
// ============================================================================
var sm_muon_sq: [8]f32 addrspace(.shared) = undefined;

export fn muon_nesterov_sq(
    grad_f32: [*]addrspace(.global) f32,
    m_f32: [*]addrspace(.global) f32,
    scale_and_norm_f32: [*]addrspace(.global) const f32,
    mat_offs: [*]addrspace(.global) const u64,
    out_X_f32: [*]addrspace(.global) f32,
    out_part_sq: [*]addrspace(.global) f32,
    mat_elems: u32,
    beta1: f32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const s = scale_and_norm_f32[0];
    const src_base: usize = @intCast(mat_offs[mat]);
    const dst_base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const stride: u32 = 16 * 256;
    var i: u32 = blk * 256 + tid;
    var acc: f32 = 0.0;
    while (i < mat_elems) : (i += stride) {
        const sidx = src_base + @as(usize, i);
        const didx = dst_base + @as(usize, i);
        const g = grad_f32[sidx] * s;
        grad_f32[sidx] = 0.0;
        const m_new = fmaF32(beta1, m_f32[sidx], (1.0 - beta1) * g);
        m_f32[sidx] = m_new;
        const b = fmaF32(beta1, m_new, g);
        out_X_f32[didx] = b;
        acc = fmaF32(b, b, acc);
    }
    const ws = warpSumF32(acc);
    if (lane == 0) sm_muon_sq[warp] = ws;
    barSync();
    if (tid == 0) {
        var tot: f32 = 0.0;
        inline for (0..8) |w| tot += sm_muon_sq[w];
        out_part_sq[@as(usize, mat) * 16 + @as(usize, blk)] = tot;
    }
}

export fn muon_norm_to_bf16(
    X_f32: [*]addrspace(.global) const f32,
    part_sq: [*]addrspace(.global) const f32,
    out_X_bf16: [*]addrspace(.global) u16,
    mat_elems: u32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    var tot: f32 = 0.0;
    const pbase: usize = @as(usize, mat) * 16;
    inline for (0..16) |k| tot += part_sq[pbase + k];
    const inv_n = rsqrtExactF32(tot + 1.0e-14);
    const base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const stride: u32 = 16 * 256;
    var i: u32 = blk * 256 + tid;
    while (i < mat_elems) : (i += stride) {
        const idx = base + @as(usize, i);
        out_X_bf16[idx] = f32ToBf16Bits(X_f32[idx] * inv_n);
    }
}

export fn muon_ns_combine(
    A_f32: [*]addrspace(.global) const f32,
    A2_f32: [*]addrspace(.global) const f32,
    out_B_bf16: [*]addrspace(.global) u16,
    n_elems: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n_elems) return;
    const val = fmaF32(-4.7750, A_f32[idx], 2.0315 * A2_f32[idx]);
    out_B_bf16[idx] = f32ToBf16Bits(val);
}

export fn muon_ns_step_bf16(
    X_bf16: [*]addrspace(.global) u16,
    XB_f32: [*]addrspace(.global) const f32,
    n_elems: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * 256 + tidX();
    if (idx >= n_elems) return;
    const x = bf16BitsToF32(X_bf16[idx]);
    X_bf16[idx] = f32ToBf16Bits(fmaF32(3.4445, x, XB_f32[idx]));
}

export fn muon_apply_update(
    W_f32: [*]addrspace(.global) f32,
    W_bf16: [*]addrspace(.global) u16,
    mat_offs: [*]addrspace(.global) const u64,
    mat_mults: [*]addrspace(.global) const f32,
    X_bf16: [*]addrspace(.global) const u16,
    mat_elems: u32,
    lr_muon: f32,
    lr_wd: f32,
) callconv(.nvptx_kernel) void {
    const mat = ctaidX();
    const blk = ctaidY();
    const tid = tidX();
    const dst_base: usize = @intCast(mat_offs[mat]);
    const mult = mat_mults[mat];
    const lm = lr_muon * mult;
    const lw = lr_wd * mult;
    const src_base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const stride: u32 = 16 * 256;
    var i: u32 = blk * 256 + tid;
    while (i < mat_elems) : (i += stride) {
        const didx = dst_base + @as(usize, i);
        const sidx = src_base + @as(usize, i);
        var w = W_f32[didx];
        w = fmaF32(-lw, w, w);
        w = fmaF32(-lm, bf16BitsToF32(X_bf16[sidx]), w);
        W_f32[didx] = w;
        W_bf16[didx] = f32ToBf16Bits(w);
    }
}

export fn muon_radam_emb_bias(
    W_f32: [*]addrspace(.global) f32,
    W_bf16: [*]addrspace(.global) u16,
    grad_f32: [*]addrspace(.global) f32,
    m_f32: [*]addrspace(.global) f32,
    r_state: [*]addrspace(.global) const f32,
    c_state: [*]addrspace(.global) const f32,
    inv_mean_c: [*]addrspace(.global) const f32,
    vb_state: [*]addrspace(.global) f32,
    scale_and_norm_f32: [*]addrspace(.global) const f32,
    n_emb: u32,
    n_decay: u32,
    n_bias: u32,
    log2_D: u32,
    lr_e: f32,
    lr_b: f32,
    beta1: f32,
    beta2: f32,
    sigma0_sq: f32,
    wd: f32,
    emb_mult: f32,
    layer_mults: [*]addrspace(.global) const f32,
) callconv(.nvptx_kernel) void {
    const tid_g = ctaidX() * 256 + tidX();
    if (tid_g >= n_emb + n_bias) return;
    const s = scale_and_norm_f32[0];
    const sh: u5 = @intCast(log2_D);
    if (tid_g < n_emb) {
        const idx = tid_g;
        const g = grad_f32[idx] * s;
        grad_f32[idx] = 0.0;
        const m_new = fmaF32(beta1, m_f32[idx], (1.0 - beta1) * g);
        m_f32[idx] = m_new;
        const d_mask: u32 = (@as(u32, 1) << sh) - 1;
        const row = idx >> sh;
        const j = idx & d_mask;
        const v = r_state[row] * (c_state[j] * inv_mean_c[0]);
        const step = m_new * rsqrtExactF32(fmaF32(m_new, m_new, v + sigma0_sq));
        const lr_e_eff = lr_e * emb_mult;
        var w = W_f32[idx];
        w = fmaF32(-lr_e_eff * wd, w, w);
        w = fmaF32(-lr_e_eff, step, w);
        W_f32[idx] = w;
        W_bf16[idx] = f32ToBf16Bits(w);
    } else {
        const b = tid_g - n_emb;
        const idx = n_decay + b;
        const g = grad_f32[idx] * s;
        grad_f32[idx] = 0.0;
        const m_new = fmaF32(beta1, m_f32[idx], (1.0 - beta1) * g);
        m_f32[idx] = m_new;
        const v = fmaF32(beta2, vb_state[b], (1.0 - beta2) * (g * g));
        vb_state[b] = v;
        const step = m_new * rsqrtExactF32(fmaF32(m_new, m_new, v + sigma0_sq));
        const lr_b_eff = lr_b * layer_mults[b >> sh];
        var w = W_f32[idx];
        w = fmaF32(-lr_b_eff, step, w);
        W_f32[idx] = w;
    }
}

// ============================================================================
// Blackwell Native FP8 (E4M3) Per-Tensor Dynamic Quantization & Fused Transpose
// ============================================================================

inline fn bf16ToF32Bits(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn warpMaxF32(val: f32) f32 {
    var v = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |m| {
        const o = shflXorF32(v, m);
        if (o > v) v = o;
    }
    return v;
}

inline fn f32PairToE4M3x2(lo: f32, hi: f32) u16 {
    var out_u16: u16 = undefined;
    asm volatile ("cvt.rn.satfinite.e4m3x2.f32 %[ret], %[hi], %[lo];"
        : [ret] "=h" (out_u16)
        : [hi] "f" (hi), [lo] "f" (lo),
    );
    return out_u16;
}

inline fn f32ToE4M3(v: f32) u8 {
    return @truncate(f32PairToE4M3x2(v, 0.0));
}

inline fn f32PairToE5M2x2(lo: f32, hi: f32) u16 {
    var out_u16: u16 = undefined;
    asm volatile ("cvt.rn.satfinite.e5m2x2.f32 %[ret], %[hi], %[lo];"
        : [ret] "=h" (out_u16)
        : [hi] "f" (hi), [lo] "f" (lo),
    );
    return out_u16;
}

inline fn f32ToE5M2(v: f32) u8 {
    return @truncate(f32PairToE5M2x2(v, 0.0));
}


// ============================================================================
// Blackwell Native MXFP8 (VEC32_UE8M0) Single-Launch Quantize & Fused Transpose
// ============================================================================

inline fn computeUe8m0Scale(amax: f32, mode: u32) struct { e_byte: u8, inv_s: f32 } {
    const inv_max: f32 = if (mode != 0) (1.0 / 57344.0) else (1.0 / 448.0);
    const q = amax * inv_max;
    const bits: u32 = @bitCast(q);
    const exp_raw: u32 = (bits >> 23) & 0xFF;
    const mant: u32 = bits & 0x7FFFFF;
    var e: u32 = if (exp_raw == 0) 1 else (if (mant != 0) exp_raw + 1 else exp_raw);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    const inv_bits: u32 = (254 - e) << 23;
    return .{ .e_byte = @truncate(e), .inv_s = @bitCast(inv_bits) };
}

inline fn swizzleUe8m0Offset(r: u32, bk: u32, n_tk: u32) u32 {
    const tr = r >> 7;
    const r_in = r & 127;
    const g = r_in >> 5;
    const r32 = r_in & 31;
    const tk = bk >> 2;
    const k_in = bk & 3;
    return (tr * n_tk + tk) * 512 + r32 * 16 + g * 4 + k_in;
}

/// Single-launch MXFP8 (`VEC32_UE8M0`) quantization: `src[rows, cols] (BF16) -> dst[rows, cols] (FP8)` + swizzled `UE8M0` scales.
/// Each warp (32 lanes) quantizes one 32-element block along `cols` (`cols % 32 == 0`).
/// Launch with grid `(((rows * (cols / 32)) + 7) / 8, 1, 1)`, block `(256, 1, 1)`.
export fn mxfp8_quant_bf16(
    src: [*]addrspace(.global) const u16,
    dst_fp8: [*]addrspace(.global) u8,
    d_scale_sw: [*]addrspace(.global) u8,
    rows: u32,
    cols: u32,
    mode: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane = tid & 31;
    const warp = tid >> 5;
    const n_bk = cols >> 5;
    const n_tk = (n_bk + 3) >> 2;
    const total_blks = rows * n_bk;
    const blk_id = ctaidX() * 8 + warp;
    if (blk_id >= total_blks) return;

    const r = blk_id / n_bk;
    const bk = blk_id - r * n_bk;
    const idx = r * cols + (bk << 5) + lane;
    const v = bf16ToF32Bits(src[idx]);
    const amax = warpMaxF32(@abs(v));
    const sc = computeUe8m0Scale(amax, mode);
    if (lane == 0) {
        d_scale_sw[swizzleUe8m0Offset(r, bk, n_tk)] = sc.e_byte;
    }
    const vs = v * sc.inv_s;
    dst_fp8[idx] = if (mode != 0) f32ToE5M2(vs) else f32ToE4M3(vs);
}

var sm_mx_tr: [32 * 33]u16 align(16) addrspace(.shared) = undefined;

/// Single-launch fused MXFP8 (`VEC32_UE8M0`) quantize + transpose:
/// `src[rows, cols] (BF16) -> dst[cols, rows] (FP8)` + swizzled `UE8M0` scales along `rows` (`rows % 32 == 0`).
/// Launch with grid `((cols + 31) / 32, rows / 32, 1)`, block `(256, 1, 1)`.
export fn mxfp8_quant_transpose_bf16(
    src: [*]addrspace(.global) const u16,
    dst_fp8: [*]addrspace(.global) u8,
    d_scale_sw: [*]addrspace(.global) u8,
    rows: u32,
    cols: u32,
    mode: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const lane = tid & 31;
    const warp = tid >> 5;
    const col_base = ctaidX() * 32;
    const bk = ctaidY();
    const row_base = bk * 32;
    const n_bk = rows >> 5;
    const n_tk = (n_bk + 3) >> 2;

    // 1. Coalesced 32x32 BF16 load into padded SMEM tile
    var j: u32 = warp;
    while (j < 32) : (j += 8) {
        const in_r = row_base + j;
        const in_c = col_base + lane;
        const bits: u16 = if (in_r < rows and in_c < cols) src[in_r * cols + in_c] else 0;
        sm_mx_tr[j * 33 + lane] = bits;
    }
    barSync();

    // 2. Each warp quantizes 4 transposed rows (each 32 elements = 1 MXFP8 block)
    var r_off: u32 = warp;
    while (r_off < 32) : (r_off += 8) {
        const out_r = col_base + r_off;
        if (out_r < cols) {
            const v = bf16ToF32Bits(sm_mx_tr[lane * 33 + r_off]);
            const amax = warpMaxF32(@abs(v));
            const sc = computeUe8m0Scale(amax, mode);
            if (lane == 0) {
                d_scale_sw[swizzleUe8m0Offset(out_r, bk, n_tk)] = sc.e_byte;
            }
            const vs = v * sc.inv_s;
            dst_fp8[out_r * rows + row_base + lane] = if (mode != 0) f32ToE5M2(vs) else f32ToE4M3(vs);
        }
    }
}

// ============================================================================
// Blackwell Native NVFP4 (VEC16_UE4M3) Single-Launch Block-16 Quantization
// ============================================================================

inline fn halfWarpMaxF32(val: f32) f32 {
    var v = val;
    inline for (.{ 8, 4, 2, 1 }) |m| {
        const o = shflXorF32(v, m);
        if (o > v) v = o;
    }
    return v;
}

inline fn f32PairToE2M1x2(lo: f32, hi: f32) u8 {
    var out_u16: u16 = undefined;
    asm volatile ("{ .reg .b8 %q; cvt.rn.satfinite.e2m1x2.f32 %q, %[hi], %[lo]; cvt.u16.u8 %[ret], %q; }"
        : [ret] "=h" (out_u16)
        : [hi] "f" (hi), [lo] "f" (lo),
    );
    return @truncate(out_u16);
}

inline fn e4m3ToF32(bits: u8) f32 {
    const exp_u: u32 = (@as(u32, bits) >> 3) & 0xF;
    const mant_u: u32 = @as(u32, bits) & 0x7;
    if (exp_u == 0) {
        return @as(f32, @floatFromInt(mant_u)) * (1.0 / 512.0);
    }
    const f_bits: u32 = ((exp_u + 120) << 23) | (mant_u << 20);
    return @bitCast(f_bits);
}

/// Single-launch Blackwell NVFP4 (`VEC16_UE4M3`) quantization:
/// `src[rows, cols] (BF16) -> dst_fp4[rows, cols/2] (packed E2M1x2)` + swizzled `UE4M3` block-16 scales.
/// Each half-warp (16 lanes) quantizes one 16-element block along `cols` (`cols % 16 == 0`).
/// Launch with grid `(((rows * (cols / 16)) + 15) / 16, 1, 1)`, block `(256, 1, 1)`.
export fn nvfp4_quant_bf16(
    src: [*]addrspace(.global) const u16,
    dst_fp4: [*]addrspace(.global) u8,
    d_scale_sw: [*]addrspace(.global) u8,
    rows: u32,
    cols: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const hlane = tid & 15;
    const hwarp = tid >> 4; // 0..15 half-warps per 256-thread CTA
    const n_bk = cols >> 4;
    const n_tk = (n_bk + 3) >> 2;
    const total_blks = rows * n_bk;
    const blk_id = ctaidX() * 16 + hwarp;
    if (blk_id >= total_blks) return;

    const r = blk_id / n_bk;
    const bk = blk_id - r * n_bk;
    const idx = r * cols + (bk << 4) + hlane;
    const v = bf16ToF32Bits(src[idx]);
    const amax = halfWarpMaxF32(@abs(v));
    // Max representable E2M1 value is 6.0; store block scale in UE4M3
    const raw_s = @max(amax * (1.0 / 6.0), 1.0 / 512.0);
    const s_byte = f32ToE4M3(raw_s);
    const s_val = @max(e4m3ToF32(s_byte), 1.0 / 512.0);
    if (hlane == 0) {
        d_scale_sw[swizzleUe8m0Offset(r, bk, n_tk)] = s_byte;
    }
    const vs = v / s_val;
    const vs_hi = shflXorF32(vs, 1);
    if ((hlane & 1) == 0) {
        dst_fp4[(r * cols + (bk << 4) + hlane) >> 1] = f32PairToE2M1x2(vs, vs_hi);
    }
}

// ============================================================================
// Blackwell GPU-Native All-Layer O(D) q1d + q2d Unitary-UORO (C = infinity!)
// ============================================================================

var sm_uoro_red: [8]f32 align(16) addrspace(.shared) = undefined;

inline fn blockSum256(val: f32) f32 {
    const tid = tidX();
    const lane = tid & 31;
    const warp = tid >> 5;
    const ws = warpSumF32(val);
    if (lane == 0) sm_uoro_red[warp] = ws;
    barSync();
    var tot: f32 = if (tid < 8) sm_uoro_red[tid] else 0.0;
    tot = warpSumF32(tot);
    if (tid == 0) sm_uoro_red[0] = tot;
    barSync();
    const res = sm_uoro_red[0];
    barSync();
    return res;
}

inline fn uoroSign(seed: u32, b: u32, t: u32) f32 {
    var h: u32 = seed ^ (b *% 0x9e3779b1) ^ (t *% 0x85ebca77);
    h ^= h >> 16;
    h *%= 0x7feb352d;
    h ^= h >> 15;
    return if ((h & 1) == 0) 1.0 else -1.0;
}

/// Advance q1d O(D) Unitary-UORO trace `(a[B, D], b[B, D])` across a C-byte tile (`grid=(B,1,1)`, `block=(256,1,1)`).
export fn uoro_q1d_advance(
    Xn_bf16: [*]addrspace(.global) const u16,
    UG_f32: [*]addrspace(.global) const f32,
    bg_f32: [*]addrspace(.global) const f32,
    a_f32: [*]addrspace(.global) f32,
    b_f32: [*]addrspace(.global) f32,
    C: u32,
    D: u32,
    seed: u32,
) callconv(.nvptx_kernel) void {
    const b = ctaidX();
    const tid = tidX();
    const qd = D >> 2;
    const d_usz: usize = D;
    const ab_base: usize = @as(usize, b) * d_usz;

    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = @as(usize, b) * @as(usize, C) + @as(usize, t_loc);
        const nu = uoroSign(seed, b, t_loc);

        // Pass 1: compute norms ||mu*a||^2, ||1-mu||^2, ||b||^2, ||x||^2
        var na_s: f32 = 0.0;
        var nk_s: f32 = 0.0;
        var k: u32 = tid;
        while (k < qd) : (k += 256) {
            const ug = t * (2 * d_usz);
            const g = UG_f32[ug + d_usz + k] + bg_f32[k];
            const wx = UG_f32[ug + d_usz + qd + k] + bg_f32[qd + k];
            const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_f32[2 * qd + k];
            const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_f32[3 * qd + k];
            const m = quatCayleyMu(g, wx, wy, wz);
            const ak = Quat{
                .r = a_f32[ab_base + 4 * k],
                .x = a_f32[ab_base + 4 * k + 1],
                .y = a_f32[ab_base + 4 * k + 2],
                .z = a_f32[ab_base + 4 * k + 3],
            };
            const ma = qMul(m.mu, ak);
            const om = Quat{ .r = 1.0 - m.mu.r, .x = -m.mu.x, .y = -m.mu.y, .z = -m.mu.z };
            na_s += qDot4(ma, ma);
            nk_s += qDot4(om, om);
        }
        var nb_s: f32 = 0.0;
        var nx_s: f32 = 0.0;
        var j: u32 = tid;
        while (j < D) : (j += 256) {
            const bv = b_f32[ab_base + j];
            const xv = bf16ToF32Bits(Xn_bf16[t * d_usz + j]);
            nb_s = fmaF32(bv, bv, nb_s);
            nx_s = fmaF32(xv, xv, nx_s);
        }
        const na_tot = blockSum256(na_s) + 1.0e-8;
        const nk_tot = blockSum256(nk_s) + 1.0e-8;
        const nb_tot = blockSum256(nb_s) + 1.0e-8;
        const nx_tot = blockSum256(nx_s) + 1.0e-8;
        const rho0 = @sqrt(@sqrt(nb_tot / na_tot));
        const rho1 = @sqrt(@sqrt(nx_tot / nk_tot));
        const ir0 = 1.0 / rho0;
        const ir1 = 1.0 / rho1;

        // Pass 2: update a[b, D] and b[b, D] in-place
        k = tid;
        while (k < qd) : (k += 256) {
            const ug = t * (2 * d_usz);
            const g = UG_f32[ug + d_usz + k] + bg_f32[k];
            const wx = UG_f32[ug + d_usz + qd + k] + bg_f32[qd + k];
            const wy = UG_f32[ug + d_usz + 2 * qd + k] + bg_f32[2 * qd + k];
            const wz = UG_f32[ug + d_usz + 3 * qd + k] + bg_f32[3 * qd + k];
            const m = quatCayleyMu(g, wx, wy, wz);
            const ak = Quat{
                .r = a_f32[ab_base + 4 * k],
                .x = a_f32[ab_base + 4 * k + 1],
                .y = a_f32[ab_base + 4 * k + 2],
                .z = a_f32[ab_base + 4 * k + 3],
            };
            const ma = qMul(m.mu, ak);
            const r1nu = rho1 * nu;
            a_f32[ab_base + 4 * k] = fmaF32(rho0, ma.r, r1nu * (1.0 - m.mu.r));
            a_f32[ab_base + 4 * k + 1] = fmaF32(rho0, ma.x, -r1nu * m.mu.x);
            a_f32[ab_base + 4 * k + 2] = fmaF32(rho0, ma.y, -r1nu * m.mu.y);
            a_f32[ab_base + 4 * k + 3] = fmaF32(rho0, ma.z, -r1nu * m.mu.z);
        }
        j = tid;
        while (j < D) : (j += 256) {
            const xv = bf16ToF32Bits(Xn_bf16[t * d_usz + j]);
            b_f32[ab_base + j] = fmaF32(ir0, b_f32[ab_base + j], ir1 * nu * xv);
        }
        barSync();
    }
}

/// Compute q1d UORO left-factor `out_s[B, D]`: `<dh0[b, k], a_pre[b, k] * e_c>` (`grid=((B*(D/4)+255)/256, 1, 1)`).
export fn uoro_q1d_dot(
    dh0_f32: [*]addrspace(.global) const f32,
    a_pre_f32: [*]addrspace(.global) const f32,
    out_s_f32: [*]addrspace(.global) f32,
    B: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * qd) return;
    const off: usize = @as(usize, idx) * 4;
    const d0 = dh0_f32[off];
    const d1 = dh0_f32[off + 1];
    const d2 = dh0_f32[off + 2];
    const d3 = dh0_f32[off + 3];
    const ar = a_pre_f32[off];
    const ax = a_pre_f32[off + 1];
    const ay = a_pre_f32[off + 2];
    const az = a_pre_f32[off + 3];
    out_s_f32[off] = d0 * ar + d1 * ax + d2 * ay + d3 * az;
    out_s_f32[off + 1] = -d0 * ax + d1 * ar + d2 * az - d3 * ay;
    out_s_f32[off + 2] = -d0 * ay - d1 * az + d2 * ar + d3 * ax;
    out_s_f32[off + 3] = -d0 * az + d1 * ay - d2 * ax + d3 * ar;
}

/// Advance q2d UORO right-factor `b2d[B, D]` across C bytes + compute tile `rho0[B]` (`grid=(B,1,1)`, `block=(256,1,1)`).
export fn uoro_q2d_b_advance(
    Xn_bf16: [*]addrspace(.global) const u16,
    bt_f32: [*]addrspace(.global) const f32,
    b2d_f32: [*]addrspace(.global) f32,
    norm_a: [*]addrspace(.global) f32, // [B] (read previous ||a2d||^2, then zeroed for next CTA atomic add)
    norm_b: [*]addrspace(.global) f32, // [B] (read previous ||b2d||^2, then updated with new ||b2d||^2)
    rho0_out: [*]addrspace(.global) f32, // [B] (written for uoro_q2d_advance_reg)
    C: u32,
    D: u32,
    seed: u32,
) callconv(.nvptx_kernel) void {
    const b = ctaidX();
    const tid = tidX();
    const d_usz: usize = D;
    const b2_base: usize = @as(usize, b) * d_usz;

    const na_prev = norm_a[b];
    const nb_prev = norm_b[b];
    const rho0: f32 = if (na_prev > 1.0e-12 and nb_prev > 1.0e-12) @sqrt(@sqrt(nb_prev / na_prev)) else 1.0;
    const ir0: f32 = 1.0 / rho0;
    if (tid == 0) {
        rho0_out[b] = rho0;
        norm_a[b] = 0.0;
    }

    // Apply tile-boundary rebalance `b2d /= rho0` once before advancing C bytes
    var j: u32 = tid;
    while (j < D) : (j += 256) {
        b2d_f32[b2_base + j] *= ir0;
    }
    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = @as(usize, b) * @as(usize, C) + @as(usize, t_loc);
        const nu = uoroSign(seed, b, t_loc);
        const bt = Quat{ .r = bt_f32[t * 4], .x = bt_f32[t * 4 + 1], .y = bt_f32[t * 4 + 2], .z = bt_f32[t * 4 + 3] };
        const rho1 = @sqrt(@sqrt(4.0 / (qDot4(bt, bt) + 1.0e-8)));
        const ir1_nu = nu / rho1;
        j = tid;
        while (j < D) : (j += 256) {
            const xv = bf16ToF32Bits(Xn_bf16[t * d_usz + j]);
            b2d_f32[b2_base + j] = fmaF32(ir1_nu, xv, b2d_f32[b2_base + j]);
        }
    }
    var nb_s: f32 = 0.0;
    j = tid;
    while (j < D) : (j += 256) {
        const bv = b2d_f32[b2_base + j];
        nb_s = fmaF32(bv, bv, nb_s);
    }
    const nb_tot = blockSum256(nb_s);
    if (tid == 0) norm_b[b] = nb_tot;
}

/// Register-resident q2d UORO left-factor `a2d[B, M, D]` advance across C bytes (`grid=(D/8, B, 1)`, `block=(128, 1, 1)`).
/// 32x less VRAM bandwidth than global-memory loop; saturates all 170 Blackwell SMs!
export fn uoro_q2d_advance_reg(
    A_f32: [*]addrspace(.global) const f32,
    bt_f32: [*]addrspace(.global) const f32,
    a2d_f32: [*]addrspace(.global) f32,
    rho0_in: [*]addrspace(.global) const f32, // [B]
    norm_a_out: [*]addrspace(.global) f32, // [B] (zeroed by uoro_q2d_b_advance, accumulated via red.global.add)
    C: u32,
    D: u32,
    M: u32,
    seed: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const grp = tid >> 6; // 0 or 1 (2 quaternion columns per CTA)
    const m = tid & 63; // 0..63
    const half_w = m >> 5;
    const lane = m & 31;
    const k = ctaidX() * 2 + grp;
    const qd = D >> 2;
    if (k >= qd) return;
    const b = ctaidY();
    const d_usz: usize = D;
    const m_usz: usize = M;
    const a2_base: usize = @as(usize, b) * m_usz * d_usz;
    const n_mb: u32 = (M + 63) >> 6;
    const sm_sc = smemPtrQ2dSc();

    const rho0 = rho0_in[b];
    var a: [4]Quat = undefined;
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            a[mb] = .{
                .r = a2d_f32[o] * rho0,
                .x = a2d_f32[o + 1] * rho0,
                .y = a2d_f32[o + 2] * rho0,
                .z = a2d_f32[o + 3] * rho0,
            };
        } else {
            a[mb] = .{ .r = 0.0, .x = 0.0, .y = 0.0, .z = 0.0 };
        }
    }

    var t_loc: u32 = 0;
    while (t_loc < C) : (t_loc += 1) {
        const t = @as(usize, b) * @as(usize, C) + @as(usize, t_loc);
        const m_base = t * m_usz;
        var am_v: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
        var kr_s: f32 = 0.0;
        var kx_s: f32 = 0.0;
        var ky_s: f32 = 0.0;
        var kz_s: f32 = 0.0;
        inline for (0..4) |mb| {
            if (@as(u32, @intCast(mb)) < n_mb) {
                const slot = @as(u32, @intCast(mb)) * 64 + m;
                if (slot < M) {
                    const am = A_f32[m_base + slot];
                    am_v[mb] = am;
                    kr_s = fmaF32(am, a[mb].r, kr_s);
                    kx_s = fmaF32(am, a[mb].x, kx_s);
                    ky_s = fmaF32(am, a[mb].y, ky_s);
                    kz_s = fmaF32(am, a[mb].z, kz_s);
                }
            }
        }
        const kr_w = warpSumF32(kr_s);
        const kx_w = warpSumF32(kx_s);
        const ky_w = warpSumF32(ky_s);
        const kz_w = warpSumF32(kz_s);
        if (lane == 0) {
            const sb = grp * 8 + half_w * 4;
            stSharedF32(sm_sc, sb, kr_w);
            stSharedF32(sm_sc, sb + 1, kx_w);
            stSharedF32(sm_sc, sb + 2, ky_w);
            stSharedF32(sm_sc, sb + 3, kz_w);
        }
        barSync();
        const gb = grp * 8;
        const kv = Quat{
            .r = ldSharedF32(sm_sc, gb) + ldSharedF32(sm_sc, gb + 4),
            .x = ldSharedF32(sm_sc, gb + 1) + ldSharedF32(sm_sc, gb + 5),
            .y = ldSharedF32(sm_sc, gb + 2) + ldSharedF32(sm_sc, gb + 6),
            .z = ldSharedF32(sm_sc, gb + 3) + ldSharedF32(sm_sc, gb + 7),
        };
        const t4 = t * 4;
        const bt = Quat{ .r = bt_f32[t4], .x = bt_f32[t4 + 1], .y = bt_f32[t4 + 2], .z = bt_f32[t4 + 3] };
        const nu = uoroSign(seed, b, t_loc);
        const rho1 = @sqrt(@sqrt(4.0 / (qDot4(bt, bt) + 1.0e-8)));
        const r1_nu = rho1 * nu;
        // dlt = bt * (r1_nu - kv) = r1_nu * bt - bt * kv
        const ka = qMul(bt, kv);
        const dlt = Quat{
            .r = fmaF32(r1_nu, bt.r, -ka.r),
            .x = fmaF32(r1_nu, bt.x, -ka.x),
            .y = fmaF32(r1_nu, bt.y, -ka.y),
            .z = fmaF32(r1_nu, bt.z, -ka.z),
        };
        inline for (0..4) |mb| {
            if (@as(u32, @intCast(mb)) < n_mb) {
                const am = am_v[mb];
                a[mb].r = fmaF32(am, dlt.r, a[mb].r);
                a[mb].x = fmaF32(am, dlt.x, a[mb].x);
                a[mb].y = fmaF32(am, dlt.y, a[mb].y);
                a[mb].z = fmaF32(am, dlt.z, a[mb].z);
            }
        }
        barSync();
    }

    var na_s: f32 = 0.0;
    inline for (0..4) |mb| {
        const slot = @as(u32, @intCast(mb)) * 64 + m;
        if (slot < M) {
            const o = a2_base + @as(usize, slot) * d_usz + 4 * @as(usize, k);
            a2d_f32[o] = a[mb].r;
            a2d_f32[o + 1] = a[mb].x;
            a2d_f32[o + 2] = a[mb].y;
            a2d_f32[o + 3] = a[mb].z;
            na_s += qDot4(a[mb], a[mb]);
        }
    }
    const na_w = warpSumF32(na_s);
    if (lane == 0) {
        const dst_ptr = @intFromPtr(&norm_a_out[b]);
        asm volatile ("red.global.add.f32 [%[ptr]], %[val];"
            :
            : [ptr] "l" (dst_ptr),
              [val] "f" (na_w),
            : .{ .memory = true }
        );
    }
}

/// Compute q2d UORO left-factor `out_s[B, D]`: `sum_m <dH0[b, m, k], a2d_pre[b, m, k] * e_c>` (`grid=((B*(D/4)+255)/256, 1, 1)`).
export fn uoro_q2d_dot(
    dH0_f32: [*]addrspace(.global) const f32,
    a2d_pre_f32: [*]addrspace(.global) const f32,
    out_s_f32: [*]addrspace(.global) f32,
    B: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const qd = D >> 2;
    const idx = ctaidX() * 256 + tidX();
    if (idx >= B * qd) return;
    const b = idx / qd;
    const k = idx - b * qd;
    const d_usz: usize = D;
    const m_usz: usize = M;
    const h_base: usize = @as(usize, b) * m_usz * d_usz;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var mi: u32 = 0;
    while (mi < M) : (mi += 1) {
        const o = h_base + @as(usize, mi) * d_usz + 4 * k;
        const d0 = dH0_f32[o];
        const d1 = dH0_f32[o + 1];
        const d2 = dH0_f32[o + 2];
        const d3 = dH0_f32[o + 3];
        const ar = a2d_pre_f32[o];
        const ax = a2d_pre_f32[o + 1];
        const ay = a2d_pre_f32[o + 2];
        const az = a2d_pre_f32[o + 3];
        s0 += d0 * ar + d1 * ax + d2 * ay + d3 * az;
        s1 += -d0 * ax + d1 * ar + d2 * az - d3 * ay;
        s2 += -d0 * ay - d1 * az + d2 * ar + d3 * ax;
        s3 += -d0 * az + d1 * ay - d2 * ax + d3 * ar;
    }
    const so: usize = @as(usize, idx) * 4;
    out_s_f32[so] = s0;
    out_s_f32[so + 1] = s1;
    out_s_f32[so + 2] = s2;
    out_s_f32[so + 3] = s3;
}

// ============================================================================
// Single-Launch Row-Wise FP8 (OUTER_VEC_32F) Quantization & Fused Transpose
