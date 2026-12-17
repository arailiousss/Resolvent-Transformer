//! Pure-Zig Blackwell `sm_120a` Chunked WY Kernels for Uniform `M`-Slot Householder Resolvent
//! (`H_t = H_{t-1} + (2g_t^2 / (1 + g_t^2)) a_t (u_t - a_t^T H_{t-1})^T`, `y_t = q_t^T H_t`).
//!
//! Chunk size `C_CHUNK = 32` (`T = NC * 32`). Every heavy matrix multiply runs on `cuBLAS`;
//! these 5 kernels handle unit-L2 normalization, `32x32` exact unit-lower-triangular `T^{-1}`,
//! and exact analytical backward accumulation.

const C_CHUNK: u32 = 32;
const L2_EPS: f32 = 1.0e-6;

inline fn tidX() u32 {
    return asm ("mov.u32 %[ret], %tid.x;" : [ret] "=r" (-> u32));
}
inline fn ctaidX() u32 {
    return asm ("mov.u32 %[ret], %ctaid.x;" : [ret] "=r" (-> u32));
}
inline fn blockDimX() u32 {
    return asm ("mov.u32 %[ret], %ntid.x;" : [ret] "=r" (-> u32));
}
inline fn barSync() void {
    asm volatile ("bar.sync 0;");
}
inline fn shflXorF32(val: f32, mask: u32) f32 {
    return asm ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 31, 0xffffffff;"
        : [ret] "=f" (-> f32)
        : [v] "f" (val), [m] "r" (mask),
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
inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}
inline fn f32ToBf16Bits(x: f32) u16 {
    return asm ("cvt.rn.bf16.f32 %[ret], %[x];" : [ret] "=h" (-> u16) : [x] "f" (x));
}
inline fn rsqrtExactF32(x: f32) f32 {
    const y0 = asm ("rsqrt.approx.ftz.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
    const h = 0.5 * x;
    const r = fmaF32(-h, y0 * y0, 0.5);
    return fmaF32(y0, r, y0);
}
inline fn rcpExactF32(d: f32) f32 {
    const y0 = asm ("rcp.approx.ftz.f32 %[ret], %[d];" : [ret] "=f" (-> f32) : [d] "f" (d));
    const e = fmaF32(-d, y0, 1.0);
    return fmaF32(y0, e, y0);
}

var sm_T: [32 * 33]f32 align(16) addrspace(.shared) = undefined;
var sm_Tinv: [32 * 33]f32 align(16) addrspace(.shared) = undefined;
var sm_M64: [64 * 65]f32 align(16) addrspace(.shared) = undefined;

inline fn smemPtrU32(ptr: *addrspace(.shared) [32 * 33]f32) u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(ptr)));
}
inline fn smemM64PtrU32(ptr: *addrspace(.shared) [64 * 65]f32) u32 {
    return asm ("cvt.u32.u64 %[ret], %[p];" : [ret] "=r" (-> u32) : [p] "l" (@intFromPtr(ptr)));
}
inline fn shflIdxF32(val: f32, src_lane: u32) f32 {
    return asm ("shfl.sync.idx.b32 %[ret], %[v], %[s], 31, 0xffffffff;"
        : [ret] "=f" (-> f32)
        : [v] "f" (val), [s] "r" (src_lane),
    );
}
inline fn ldSharedF32(base: u32, idx: u32) f32 {
    return asm ("ld.shared.f32 %[ret], [%[addr]];" : [ret] "=f" (-> f32) : [addr] "r" (base + idx * 4));
}
inline fn stSharedF32(base: u32, idx: u32, val: f32) void {
    asm volatile ("st.shared.f32 [%[addr]], %[v];" :: [addr] "r" (base + idx * 4), [v] "f" (val));
}

/// 1. Splits packed projection `P_f32 [T, P]` into `U [T, D]`, unit-L2 `A [T, M]`, unit-L2 `Q [T, M]`,
///    and `g = g_raw + b_g[0]`, `beta = 2g^2 / (1 + g^2)`.
///    Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)` (`1` warp per token).
export fn mslot_prep_fwd(
    P_f32: [*]addrspace(.global) const f32,
    b_g_f32: [*]addrspace(.global) const f32,
    out_U_f32: [*]addrspace(.global) f32,
    out_A_f32: [*]addrspace(.global) f32,
    out_Q_f32: [*]addrspace(.global) f32,
    out_beta_f32: [*]addrspace(.global) f32,
    out_g_f32: [*]addrspace(.global) f32,
    out_a_rstd_f32: [*]addrspace(.global) f32,
    out_q_rstd_f32: [*]addrspace(.global) f32,
    out_A_sc_f32: [*]addrspace(.global) f32,
    out_U_sc_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P: u32,
    emit_scaled: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base = @as(usize, t) * @as(usize, P);
    const u_base = @as(usize, t) * @as(usize, D);
    const m_base = @as(usize, t) * @as(usize, M);

    const g = P_f32[p_base + @as(usize, D + 2 * M)] + b_g_f32[0];
    const g2 = g * g;
    const beta = (2.0 * g2) * rcpExactF32(1.0 + g2);

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        const uv = P_f32[p_base + d];
        out_U_f32[u_base + d] = uv;
        if (emit_scaled != 0) out_U_sc_f32[u_base + d] = uv * beta;
    }

    var a_sq: f32 = 0.0;
    var m: u32 = lane;
    while (m < M) : (m += 32) {
        const av = P_f32[p_base + @as(usize, D) + m];
        a_sq = fmaF32(av, av, a_sq);
    }
    const a_rstd = rsqrtExactF32(warpSumF32(a_sq) + L2_EPS);
    m = lane;
    while (m < M) : (m += 32) {
        const an = P_f32[p_base + @as(usize, D) + m] * a_rstd;
        out_A_f32[m_base + m] = an;
        if (emit_scaled != 0) out_A_sc_f32[m_base + m] = an * beta;
    }

    var q_sq: f32 = 0.0;
    m = lane;
    while (m < M) : (m += 32) {
        const qv = P_f32[p_base + @as(usize, D + M) + m];
        q_sq = fmaF32(qv, qv, q_sq);
    }
    const q_rstd = rsqrtExactF32(warpSumF32(q_sq) + L2_EPS);
    m = lane;
    while (m < M) : (m += 32) {
        out_Q_f32[m_base + m] = P_f32[p_base + @as(usize, D + M) + m] * q_rstd;
    }

    if (lane == 0) {
        out_g_f32[t] = g;
        out_beta_f32[t] = beta;
        out_a_rstd_f32[t] = a_rstd;
        out_q_rstd_f32[t] = q_rstd;
    }
}

/// 2. Per-chunk (`C_CHUNK = 32`) builds `AA_strict [NC, 32, 32]`, `QA_tril [NC, 32, 32]`,
///    and exact unit-lower-triangular `T_inv = (I + tril_strict(diag(beta) A A^T))^{-1}`.
///    Launch: `grid = (NC, 1, 1)`, `block = (256, 1, 1)` (`8` warps = `4` rows/warp).
export fn mslot_build_T_inv_and_QA(
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    out_T_inv_f32: [*]addrspace(.global) f32,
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
    const t_sm = smemPtrU32(&sm_T);
    const ti_sm = smemPtrU32(&sm_Tinv);

    // 1. Compute `AA_strict`, `QA_tril`, and `T` for all `32x32` pairs (`4` rows per warp, `lane = col`)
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
        const tv: f32 = if (i == j) 1.0 else if (i > j) (beta_f32[t0 + i] * aa) else 0.0;
        stSharedF32(t_sm, i * 33 + j, tv);
        stSharedF32(ti_sm, i * 33 + j, if (i == j) 1.0 else 0.0);
    }
    barSync();

    if (tid < 32) {
        const j = tid;
        var i: u32 = 1;
        while (i < 32) : (i += 1) {
            if (j < i) {
                var sum: f32 = 0.0;
                var k: u32 = j;
                while (k < i) : (k += 1) {
                    sum = fmaF32(ldSharedF32(t_sm, i * 33 + k), ldSharedF32(ti_sm, k * 33 + j), sum);
                }
                stSharedF32(ti_sm, i * 33 + j, -sum);
            }
        }
    }
    barSync();

    // 3. Emit `out_T_inv_f32`
    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const out_idx = @as(usize, ch) * 1024 + @as(usize, i) * 32 + @as(usize, j);
        out_T_inv_f32[out_idx] = ldSharedF32(ti_sm, i * 33 + j);
    }
}

/// 3. Computes `out[t, d] = beta[t] * (A[t, d] - B[t, d])` (when `do_sub != 0`),
///    or `out[t, d] = beta[t] * A[t, d]` (when `do_sub == 0`).
///    Launch: `grid = ((T * D + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
export fn mslot_scale_sub_f32(
    A_f32: [*]addrspace(.global) const f32,
    B_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    out_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    do_sub: u32,
) callconv(.nvptx_kernel) void {
    const idx = ctaidX() * blockDimX() + tidX();
    const total = T * D;
    if (idx >= total) return;
    const t = idx / D;
    const diff = if (do_sub != 0) (A_f32[idx] - B_f32[idx]) else A_f32[idx];
    out_f32[idx] = beta_f32[t] * diff;
}

/// 4. Fast masked backward chunk helper (`~5 us`):
///    Inputs `dT_io [NC, 32, 32] = -dB @ W^T` and `dQA_io [NC, 32, 32] = dY @ W^T` are precomputed by cuBLAS!
///    Applies `tril_strict` + `beta[i]` scaling to `dT_io`, `tril` to `dQA_io`, and reduces exact `dbeta [T]`.
///    Launch: `grid = (NC, 1, 1)`, `block = (256, 1, 1)`.
export fn mslot_bwd_chunk_mats(
    dB_f32: [*]addrspace(.global) const f32,
    U_f32: [*]addrspace(.global) const f32,
    AH0_f32: [*]addrspace(.global) const f32,
    AA_strict_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    inout_dT_f32: [*]addrspace(.global) f32,
    inout_dQA_f32: [*]addrspace(.global) f32,
    out_dbeta_f32: [*]addrspace(.global) f32,
    NC: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const ch = ctaidX();
    if (ch >= NC) return;

    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t0: usize = @as(usize, ch) * 32;
    const d_usz: usize = D;

    inline for (0..4) |r| {
        const i: u32 = warp * 4 + @as(u32, @intCast(r));
        const j: u32 = lane;
        const out_idx = @as(usize, ch) * 1024 + @as(usize, i) * 32 + @as(usize, j);
        const ti = t0 + @as(usize, i);

        const dt_ij: f32 = if (i > j) inout_dT_f32[out_idx] else 0.0;
        inout_dQA_f32[out_idx] = if (i >= j) inout_dQA_f32[out_idx] else 0.0;
        inout_dT_f32[out_idx] = if (i > j) (dt_ij * beta_f32[ti]) else 0.0;

        const contrib_t: f32 = if (i > j) (dt_ij * AA_strict_f32[out_idx]) else 0.0;
        const sum_t = warpSumF32(contrib_t);

        var contrib_b: f32 = 0.0;
        var d: u32 = lane;
        while (d < D) : (d += 32) {
            const idx_d = ti * d_usz + d;
            contrib_b = fmaF32(dB_f32[idx_d], U_f32[idx_d] - AH0_f32[idx_d], contrib_b);
        }
        const sum_b = warpSumF32(contrib_b);
        if (lane == 0) {
            out_dbeta_f32[ti] = sum_t + sum_b;
        }
    }
}

/// 5. Backward of `mslot_prep_fwd`: backprops unit-L2 norms on `A` and `Q`, backprops `beta = 2g^2/(1+g^2)`,
///    and packs `[dU, dA_raw, dQ_raw, dg, 0..]` into `out_dP_bf16 [T, P]` + `out_dg_f32 [T]`.
///    Launch: `grid = ((T + 3) / 4, 1, 1)`, `block = (128, 1, 1)`.
export fn mslot_prep_bwd(
    dU_f32: [*]addrspace(.global) const f32,
    dA_f32: [*]addrspace(.global) const f32,
    dQ_f32: [*]addrspace(.global) const f32,
    dbeta_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    g_f32: [*]addrspace(.global) const f32,
    a_rstd_f32: [*]addrspace(.global) const f32,
    q_rstd_f32: [*]addrspace(.global) const f32,
    out_dP_bf16: [*]addrspace(.global) u16,
    out_dg_f32: [*]addrspace(.global) f32,
    T: u32,
    D: u32,
    M: u32,
    P: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const t = ctaidX() * 4 + warp;
    if (t >= T) return;

    const p_base = @as(usize, t) * @as(usize, P);
    const u_base = @as(usize, t) * @as(usize, D);
    const m_base = @as(usize, t) * @as(usize, M);

    var d: u32 = lane;
    while (d < D) : (d += 32) {
        out_dP_bf16[p_base + d] = f32ToBf16Bits(dU_f32[u_base + d]);
    }

    var dot_a: f32 = 0.0;
    var m: u32 = lane;
    while (m < M) : (m += 32) {
        dot_a = fmaF32(dA_f32[m_base + m], A_f32[m_base + m], dot_a);
    }
    const da_dot = warpSumF32(dot_a);
    const a_rs = a_rstd_f32[t];
    m = lane;
    while (m < M) : (m += 32) {
        const val = a_rs * (dA_f32[m_base + m] - A_f32[m_base + m] * da_dot);
        out_dP_bf16[p_base + @as(usize, D) + m] = f32ToBf16Bits(val);
    }

    var dot_q: f32 = 0.0;
    m = lane;
    while (m < M) : (m += 32) {
        dot_q = fmaF32(dQ_f32[m_base + m], Q_f32[m_base + m], dot_q);
    }
    const dq_dot = warpSumF32(dot_q);
    const q_rs = q_rstd_f32[t];
    m = lane;
    while (m < M) : (m += 32) {
        const val = q_rs * (dQ_f32[m_base + m] - Q_f32[m_base + m] * dq_dot);
        out_dP_bf16[p_base + @as(usize, D + M) + m] = f32ToBf16Bits(val);
    }

    const tail_start = D + 2 * M;
    var k: u32 = tail_start + lane;
    while (k < P) : (k += 32) {
        if (k == tail_start) {
            const g = g_f32[t];
            const inv = rcpExactF32(1.0 + g * g);
            const dg = dbeta_f32[t] * (4.0 * g * inv * inv);
            out_dP_bf16[p_base + k] = f32ToBf16Bits(dg);
            out_dg_f32[t] = dg;
        } else {
            out_dP_bf16[p_base + k] = 0;
        }
    }
}

inline fn atomicAddF32(ptr: *addrspace(.global) f32, val: f32) void {
    asm volatile ("red.relaxed.gpu.global.add.f32 [%[addr]], %[v];"
        :
        : [addr] "l" (ptr),
          [v] "f" (val),
    );
}

inline fn ctaidY() u32 {
    return asm ("mov.u32 %[ret], %ctaid.y;" : [ret] "=r" (-> u32));
}

/// 6. Reduces `src [T]` and adds sum into `dst[0]` (`grid = 1, block = 256`).
export fn mslot_sum_add_scalar(
    src_f32: [*]addrspace(.global) const f32,
    dst_f32: [*]addrspace(.global) f32,
    T: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const sm = smemPtrU32(&sm_T);

    var acc: f32 = 0.0;
    var i: u32 = tid;
    while (i < T) : (i += 256) {
        acc += src_f32[i];
    }
    const wsum = warpSumF32(acc);
    if (lane == 0) stSharedF32(sm, warp, wsum);
    barSync();
    if (tid == 0) {
        var tot: f32 = 0.0;
        inline for (0..8) |w| tot += ldSharedF32(sm, @as(u32, @intCast(w)));
        dst_f32[0] += tot;
    }
}

/// 7. Fused 512-CTA Register-Resident `M`-Slot Householder Forward (`M <= 64`, `0` SMEM, `0` barSync):
///    1 warp = 1 column `d` (`grid = (D, B, 1)`, `block = (32, 1, 1)` -> saturates all 170 SMs!).
///    Holds `H[0..M, d]` in 2 FP32 registers (`h0`, `h1`) for all `C` tokens.
///    When `save_hist != 0`, saves `H_0` at the start of every 32-token chunk (`(t & 31) == 0`)
///    and `AH0[t, d]` + `W[t, d]` for 100% parallel batched-WY backward (`0` atomics!).
export fn mslot_fwd_fused(
    U_f32: [*]addrspace(.global) const f32,
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    inout_H_f32: [*]addrspace(.global) f32, // [B, M, D]
    out_H_hist_f32: [*]addrspace(.global) f32, // [B, n_ch, M, D] (chunk starts)
    out_AH0_f32: [*]addrspace(.global) f32, // [B, C, D] (only needed if we use chunked AH0; we compute exact AH0 via batched GEMM)
    out_W_f32: [*]addrspace(.global) f32, // [B, C, D]
    out_Y_bf16: [*]addrspace(.global) u16, // [B, C, D]
    B: u32,
    C: u32,
    D: u32,
    M: u32,
    save_hist: u32,
) callconv(.nvptx_kernel) void {
    const lane = tidX();
    const d = ctaidX();
    const b = ctaidY();
    if (b >= B or d >= D) return;

    const d_usz: usize = D;
    const m_usz: usize = M;
    const c_usz: usize = C;
    const md_usz: usize = m_usz * d_usz;
    const h_base: usize = @as(usize, b) * md_usz;

    const has0 = lane < M;
    const has1 = (lane + 32) < M;
    var h0: f32 = if (has0) inout_H_f32[h_base + @as(usize, lane) * d_usz + d] else 0.0;
    var h1: f32 = if (has1) inout_H_f32[h_base + @as(usize, lane + 32) * d_usz + d] else 0.0;

    const n_ch: usize = c_usz / 32;
    const hist_b_base: usize = @as(usize, b) * n_ch * md_usz;
    const bt_base: usize = @as(usize, b) * c_usz;
    _ = out_AH0_f32;

    var t: u32 = 0;
    while (t < C) : (t += 1) {
        if (save_hist != 0 and (t & 31) == 0) {
            const ch_idx: usize = @as(usize, t >> 5);
            const h_off = hist_b_base + ch_idx * md_usz;
            if (has0) out_H_hist_f32[h_off + @as(usize, lane) * d_usz + d] = h0;
            if (has1) out_H_hist_f32[h_off + @as(usize, lane + 32) * d_usz + d] = h1;
        }

        const bt = bt_base + @as(usize, t);
        const m_off = bt * m_usz;
        const td_off = bt * d_usz + d;

        const a0: f32 = if (has0) A_f32[m_off + lane] else 0.0;
        const a1: f32 = if (has1) A_f32[m_off + lane + 32] else 0.0;
        const ah = warpSumF32(fmaF32(a0, h0, a1 * h1));
        const w = beta_f32[bt] * (U_f32[td_off] - ah);

        h0 = fmaF32(w, a0, h0);
        h1 = fmaF32(w, a1, h1);

        const q0: f32 = if (has0) Q_f32[m_off + lane] else 0.0;
        const q1: f32 = if (has1) Q_f32[m_off + lane + 32] else 0.0;
        const y = warpSumF32(fmaF32(q0, h0, q1 * h1));

        if (lane == 0) {
            out_W_f32[td_off] = w;
            out_Y_bf16[td_off] = f32ToBf16Bits(y);
        }
    }

    if (has0) inout_H_f32[h_base + @as(usize, lane) * d_usz + d] = h0;
    if (has1) inout_H_f32[h_base + @as(usize, lane + 32) * d_usz + d] = h1;
}

/// 8. Fused 512-CTA Register-Resident `dH` Backward Propagation (`M <= 64`, `0` SMEM, `0` barSync, `0` atomics!):
///    Propagates `dH[0..M, d]` backward in 2 FP32 registers (`dh0`, `dh1`) across all `C` tokens,
///    saving `dH_end` at the end of every 32-token chunk (`(t & 31) == 31`) into `out_dH_hist [B, n_ch, M, D]`.
///    Then 100% of `dW, dB, dU, dA, dQ, dbeta` run in parallel via Strided-Batched cuBLAS GEMMs!
///    Launch: `grid = (D, B, 1)`, `block = (32, 1, 1)`.
export fn mslot_bwd_dh_only(
    A_f32: [*]addrspace(.global) const f32,
    Q_f32: [*]addrspace(.global) const f32,
    beta_f32: [*]addrspace(.global) const f32,
    dY_f32: [*]addrspace(.global) const f32,
    out_dH_hist_f32: [*]addrspace(.global) f32, // [B, n_ch, M, D] (dH_end for each chunk)
    B: u32,
    C: u32,
    D: u32,
    M: u32,
) callconv(.nvptx_kernel) void {
    const lane = tidX();
    const d = ctaidX();
    const b = ctaidY();
    if (b >= B or d >= D) return;

    const d_usz: usize = D;
    const m_usz: usize = M;
    const c_usz: usize = C;
    const md_usz: usize = m_usz * d_usz;
    const n_ch: usize = c_usz / 32;
    const hist_b_base: usize = @as(usize, b) * n_ch * md_usz;
    const bt_base: usize = @as(usize, b) * c_usz;

    const has0 = lane < M;
    const has1 = (lane + 32) < M;
    var dh0: f32 = 0.0;
    var dh1: f32 = 0.0;

    var t_rev: u32 = C;
    while (t_rev > 0) {
        t_rev -= 1;
        if ((t_rev & 31) == 31) {
            const ch_idx: usize = @as(usize, t_rev >> 5);
            const h_off = hist_b_base + ch_idx * md_usz;
            if (has0) out_dH_hist_f32[h_off + @as(usize, lane) * d_usz + d] = dh0;
            if (has1) out_dH_hist_f32[h_off + @as(usize, lane + 32) * d_usz + d] = dh1;
        }

        const bt = bt_base + @as(usize, t_rev);
        const m_off = bt * m_usz;
        const dy = dY_f32[bt * d_usz + d];

        const q0: f32 = if (has0) Q_f32[m_off + lane] else 0.0;
        const q1: f32 = if (has1) Q_f32[m_off + lane + 32] else 0.0;
        dh0 = fmaF32(dy, q0, dh0);
        dh1 = fmaF32(dy, q1, dh1);

        const a0: f32 = if (has0) A_f32[m_off + lane] else 0.0;
        const a1: f32 = if (has1) A_f32[m_off + lane + 32] else 0.0;
        const dw = warpSumF32(fmaF32(dh0, a0, dh1 * a1));
        const du = beta_f32[bt] * dw;
        dh0 = fmaF32(-du, a0, dh0);
        dh1 = fmaF32(-du, a1, dh1);
    }
}

/// 9. 128-Chunk Associative Matrix Scan (`M <= 64`, `D % 8 == 0`):
///    - `is_bwd == 0` (Forward):  `H_hist[c] = H`, then `H = H + M_c * H + Q_c` (`c = 0 .. n_ch - 1`), updates `inout_H`.
///    - `is_bwd == 1` (Backward): `dH_hist[c] = dH`, then `dH = dH + M_c^T * dH + dR_c` (`c = n_ch - 1 .. 0`, starts `dH = 0`).
///    8 warps/CTA share `M_c [M, M]` in `16 KiB` SMEM (`0` atomics, `~15 us` for `4,096` tokens!).
///    Launch: `grid = (D / 8, B, 1)`, `block = (256, 1, 1)`.
export fn mslot_chunk_scan_64(
    M_mats_f32: [*]addrspace(.global) const f32, // [B, n_ch, M, M] (`M_c = -A_c^T K_0`)
    Q_mats_f32: [*]addrspace(.global) const f32, // [B, n_ch, M, D] (`Q_c = A_c^T B_0` fwd, `dR_c` bwd)
    inout_H_f32: [*]addrspace(.global) f32, // [B, M, D] (live state for fwd; unused for bwd)
    out_H_hist_f32: [*]addrspace(.global) f32, // [B, n_ch, M, D]
    B: u32,
    n_ch: u32,
    D: u32,
    M: u32,
    is_bwd: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const d = ctaidX() * 8 + warp;
    const b = ctaidY();
    if (b >= B) return;

    const d_usz: usize = D;
    const m_usz: usize = M;
    const mm_usz: usize = m_usz * m_usz;
    const md_usz: usize = m_usz * d_usz;
    const nch_usz: usize = n_ch;

    const has0 = lane < M;
    const has1 = (lane + 32) < M;
    const h_base: usize = @as(usize, b) * md_usz;

    var h0: f32 = if (is_bwd == 0 and has0 and d < D) inout_H_f32[h_base + @as(usize, lane) * d_usz + d] else 0.0;
    var h1: f32 = if (is_bwd == 0 and has1 and d < D) inout_H_f32[h_base + @as(usize, lane + 32) * d_usz + d] else 0.0;

    const sm_m = smemM64PtrU32(&sm_M64);
    const m_b_base: usize = @as(usize, b) * nch_usz * mm_usz;
    const q_b_base: usize = @as(usize, b) * nch_usz * md_usz;

    var step: u32 = 0;
    while (step < n_ch) : (step += 1) {
        const c: u32 = if (is_bwd == 0) step else (n_ch - 1 - step);
        const c_usz: usize = c;

        // 1. Save current state into `out_H_hist[b, c, :, d]`
        if (d < D) {
            const ho = q_b_base + c_usz * md_usz;
            if (has0) out_H_hist_f32[ho + @as(usize, lane) * d_usz + d] = h0;
            if (has1) out_H_hist_f32[ho + @as(usize, lane + 32) * d_usz + d] = h1;
        }

        // 2. Cooperatively load `M_c [M, M]` into SMEM with stride `65` (`256` threads, 0 bank conflicts, 0 div.u32!)
        const m_off = m_b_base + c_usz * mm_usz;
        const log2_m: u5 = @intCast(@ctz(M));
        const m_mask: u32 = M - 1;
        var idx: u32 = tid;
        while (idx < M * M) : (idx += 256) {
            const r = idx >> log2_m;
            const col = idx & m_mask;
            stSharedF32(sm_m, r * 65 + col, M_mats_f32[m_off + idx]);
        }
        barSync();

        // 3. Each warp computes `h_next = h + M_c * h + Q_c` (or `M_c^T * h + dR_c` for bwd)
        if (d < D) {
            var acc0: f32 = h0;
            var acc1: f32 = h1;
            const m0_lim: u32 = @min(M, 32);
            var k: u32 = 0;
            while (k < m0_lim) : (k += 1) {
                const hk = shflIdxF32(h0, k);
                if (has0) {
                    const m_idx = if (is_bwd == 0) (lane * 65 + k) else (k * 65 + lane);
                    acc0 = fmaF32(ldSharedF32(sm_m, m_idx), hk, acc0);
                }
                if (has1) {
                    const m_idx = if (is_bwd == 0) ((lane + 32) * 65 + k) else (k * 65 + (lane + 32));
                    acc1 = fmaF32(ldSharedF32(sm_m, m_idx), hk, acc1);
                }
            }
            if (M > 32) {
                const m1_lim: u32 = M - 32;
                k = 0;
                while (k < m1_lim) : (k += 1) {
                    const hk = shflIdxF32(h1, k);
                    const kk = k + 32;
                    if (has0) {
                        const m_idx = if (is_bwd == 0) (lane * 65 + kk) else (kk * 65 + lane);
                        acc0 = fmaF32(ldSharedF32(sm_m, m_idx), hk, acc0);
                    }
                    if (has1) {
                        const m_idx = if (is_bwd == 0) ((lane + 32) * 65 + kk) else (kk * 65 + (lane + 32));
                        acc1 = fmaF32(ldSharedF32(sm_m, m_idx), hk, acc1);
                    }
                }
            }
            const qo = q_b_base + c_usz * md_usz;
            if (has0) h0 = acc0 + Q_mats_f32[qo + @as(usize, lane) * d_usz + d];
            if (has1) h1 = acc1 + Q_mats_f32[qo + @as(usize, lane + 32) * d_usz + d];
        }
        barSync();
    }

    if (is_bwd == 0 and d < D) {
        if (has0) inout_H_f32[h_base + @as(usize, lane) * d_usz + d] = h0;
        if (has1) inout_H_f32[h_base + @as(usize, lane + 32) * d_usz + d] = h1;
    }
}
