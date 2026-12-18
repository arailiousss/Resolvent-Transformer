//! Pure-Zig Blackwell `sm_120a` Parallel 1,024-Embryo Nyquist Mega-Hatchery Kernels
//! (`src/kernels_arena256_sm120a.zig`).
//!
//! 1 CUDA block (256 threads, tid = 0..255) = 1 independent D=256 L=2 M=32 (414,208 params, 1.66 MB) embryo.
//! Layout matches `hxh_engine.zig` `RTRANCKP` v2 (`tight_2d = true`, P = 336) 100% byte-identically:
//!   - E_in    : off =      0, [256 x 256] =  65,536
//!   - W_in_0  : off =  65536, [512 x 256] = 131,072 (1D SO(3))
//!   - W_in_1  : off = 196608, [336 x 256] =  86,016 (2D Householder, rows 0..323 active)
//!   - W_out_0 : off = 282624, [256 x 256] =  65,536
//!   - W_out_1 : off = 348160, [256 x 256] =  65,536
//!   - b_g     : off = 413696, [  2 x 256] =     512
//!   - N_TOTAL = 414,208 floats (1.66 MB)

const D: u32 = 256;
const TWO_D: u32 = 2 * D;
const QD: u32 = 64;
const M_SLOTS: u32 = 32;
const MD: u32 = M_SLOTS * D; // 8,192
const ROWS1: u32 = D + 2 * M_SLOTS + 4; // 324
const EXTRA1: u32 = ROWS1 - D; // 68
const OFF_WIN0: u32 = 65536;
const OFF_WIN1: u32 = 196608;
const OFF_WOUT0: u32 = 282624;
const OFF_WOUT1: u32 = 348160;
const OFF_BG0: u32 = 413696;
const OFF_BG1: u32 = 413952;
const N_TOTAL: u32 = 414208;
const L2_EPS: f32 = 1.0e-6;
const RMS_EPS: f32 = 1.0e-5;
const INV_LN2: f32 = 1.4426950408889634;
const INV_D: f32 = 1.0 / 256.0;
const T_LEN: u32 = 32;
const INV_T: f32 = 1.0 / @as(f32, @floatFromInt(T_LEN));

// Exact comptime BPTT scratch layout per embryo (T = 128 -> ~6.15 MB/embryo -> 6.3 GB for 1,024 embryos!)
const SCR_X0: u32 = 0;
const SCR_XN0: u32 = SCR_X0 + T_LEN * D;
const SCR_RSTD0: u32 = SCR_XN0 + T_LEN * D;
const SCR_H0P: u32 = SCR_RSTD0 + T_LEN;
const SCR_UG0: u32 = SCR_H0P + T_LEN * D;
const SCR_Y0: u32 = SCR_UG0 + T_LEN * TWO_D;
const SCR_X1: u32 = SCR_Y0 + T_LEN * D;
const SCR_XN1: u32 = SCR_X1 + T_LEN * D;
const SCR_RSTD1: u32 = SCR_XN1 + T_LEN * D;
const SCR_H1Q: u32 = SCR_RSTD1 + T_LEN;
const SCR_UG1: u32 = SCR_H1Q + T_LEN * MD;
const SCR_A1: u32 = SCR_UG1 + T_LEN * ROWS1;
const SCR_Q1: u32 = SCR_A1 + T_LEN * M_SLOTS;
const SCR_ARS1: u32 = SCR_Q1 + T_LEN * M_SLOTS;
const SCR_QRS1: u32 = SCR_ARS1 + T_LEN;
const SCR_KV1: u32 = SCR_QRS1 + T_LEN;
const SCR_Y1: u32 = SCR_KV1 + T_LEN * D;
const SCR_X2: u32 = SCR_Y1 + T_LEN * D;
const SCR_XN2: u32 = SCR_X2 + T_LEN * D;
const SCR_RSTD2: u32 = SCR_XN2 + T_LEN * D;
const SCR_DLOG: u32 = SCR_RSTD2 + T_LEN;
const SCR_DH1: u32 = SCR_DLOG + T_LEN * 256;
const SCR_UA1_PRE: u32 = SCR_DH1 + MD;
const SCR_UB1_PRE: u32 = SCR_UA1_PRE + D;
const SCR_BT1: u32 = SCR_UB1_PRE + D;
const SCR_STRIDE: u32 = SCR_BT1 + T_LEN * 4;

// Persistent recurrent state + all-layer q1d+q2d Unitary-UORO state per embryo (17,424 floats = 69.7 KB/embryo = 71.4 MB total)
const U_H0: u32 = 0;
const U_H1: u32 = U_H0 + D;
const U_A1: u32 = U_H1 + MD;
const U_B1: u32 = U_A1 + D;
const U_A2: u32 = U_B1 + D;
const U_B2: u32 = U_A2 + MD;
const U_NA2: u32 = U_B2 + D;
const U_NB2: u32 = U_NA2 + 1;
const UORO_STRIDE: u32 = 17424;

// Optimizer scratch per embryo: X[512*256] + XB[512*256] + A[256*256] + B[256*256] = 393,216 floats (1.57 MB)
const OPT_X_LEN: u32 = TWO_D * D; // 131,072
const OPT_AB_LEN: u32 = D * D; // 65,536
const OPT_SCR_STRIDE: u32 = 2 * OPT_X_LEN + 2 * OPT_AB_LEN; // 393,216

inline fn tidX() u32 {
    return asm ("mov.u32 %[ret], %tid.x;" : [ret] "=r" (-> u32));
}
inline fn ctaidX() u32 {
    return asm ("mov.u32 %[ret], %ctaid.x;" : [ret] "=r" (-> u32));
}
inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}
inline fn shflXorF32(val: f32, mask: u32) f32 {
    return asm ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 31, 0xffffffff;"
        : [ret] "=f" (-> f32)
        : [v] "f" (val), [m] "r" (mask),
    );
}
inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
    return asm ("fma.rn.f32 %[ret], %[a], %[b], %[c];"
        : [ret] "=f" (-> f32)
        : [a] "f" (a), [b] "f" (b), [c] "f" (c),
    );
}
inline fn rsqrtF32(x: f32) f32 {
    var ret: f32 = undefined;
    var s: f32 = undefined;
    asm volatile ("sqrt.rn.f32 %[s], %[x]; rcp.rn.f32 %[ret], %[s];"
        : [ret] "=f" (ret),
          [s] "=&f" (s),
        : [x] "f" (x),
    );
    return ret;
}
inline fn sqrtF32(x: f32) f32 {
    return asm ("sqrt.rn.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn uoroSign(seed: u32, e: u32, t: u32) f32 {
    var h: u32 = seed ^ (e *% 2654435761) ^ (t *% 2246822519);
    h ^= h >> 16;
    h *%= 0x85ebca6b;
    h ^= h >> 13;
    h *%= 0xc2b2ae35;
    h ^= h >> 16;
    return if ((h & 1) == 0) 1.0 else -1.0;
}
inline fn rcpF32(x: f32) f32 {
    return asm ("rcp.rn.f32 %[ret], %[x];" : [ret] "=f" (-> f32) : [x] "f" (x));
}
inline fn expF32(x: f32) f32 {
    const x2 = x * INV_LN2;
    return asm ("ex2.approx.f32 %[ret], %[a];" : [ret] "=f" (-> f32) : [a] "f" (x2));
}
inline fn logF32(x: f32) f32 {
    const l2 = asm ("lg2.approx.f32 %[ret], %[a];" : [ret] "=f" (-> f32) : [a] "f" (x));
    return l2 * 0.6931471805599453;
}

inline fn qMul(ar: f32, ax: f32, ay: f32, az: f32, br: f32, bx: f32, by: f32, bz: f32) [4]f32 {
    return .{
        ar * br - ax * bx - ay * by - az * bz,
        ar * bx + ax * br + ay * bz - az * by,
        ar * by - ax * bz + ay * br + az * bx,
        ar * bz + ax * by - ay * bx + az * br,
    };
}

inline fn qMulBwd(
    ar: f32, ax: f32, ay: f32, az: f32,
    br: f32, bx: f32, by: f32, bz: f32,
    dr: f32, dx: f32, dy: f32, dz: f32,
) struct { da: [4]f32, db: [4]f32 } {
    return .{
        .da = .{
            dr * br + dx * bx + dy * by + dz * bz,
            -dr * bx + dx * br - dy * bz + dz * by,
            -dr * by + dx * bz + dy * br - dz * bx,
            -dr * bz - dx * by + dy * bx + dz * br,
        },
        .db = .{
            dr * ar + dx * ax + dy * ay + dz * az,
            -dr * ax + dx * ar + dy * az - dz * ay,
            -dr * ay - dx * az + dy * ar + dz * ax,
            -dr * az + dx * ay - dy * ax + dz * ar,
        },
    };
}

// Branchless block-wide sum/max reduction over 256 threads (8 warps)
inline fn blockSum256(val: f32, sbuf: [*]addrspace(.shared) f32, tid: u32) f32 {
    var v = val;
    v += shflXorF32(v, 16);
    v += shflXorF32(v, 8);
    v += shflXorF32(v, 4);
    v += shflXorF32(v, 2);
    v += shflXorF32(v, 1);
    if ((tid & 31) == 0) sbuf[tid >> 5] = v;
    barSync();
    const res = sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3] + sbuf[4] + sbuf[5] + sbuf[6] + sbuf[7];
    barSync();
    return res;
}

inline fn blockMax256(val: f32, sbuf: [*]addrspace(.shared) f32, tid: u32) f32 {
    var v = val;
    inline for ([5]u32{ 16, 8, 4, 2, 1 }) |m| {
        const o = shflXorF32(v, m);
        if (o > v) v = o;
    }
    if ((tid & 31) == 0) sbuf[tid >> 5] = v;
    barSync();
    var res = sbuf[0];
    inline for (1..8) |wi| {
        if (sbuf[wi] > res) res = sbuf[wi];
    }
    barSync();
    return res;
}

/// 1. Fast Parallel Validation BPB Kernel (1 block = 256 threads = 1 embryo; 40.5 KB SMEM)
export fn arena_eval_bpb(
    W_all: [*]addrspace(.global) const f32,
    seqs: [*]addrspace(.global) const u8,
    seq_stride: u32,
    eval_len: u32,
    out_bpb: [*]addrspace(.global) f32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const W = W_all + @as(usize, e) * N_TOTAL;
    const seq = seqs + @as(usize, e) * seq_stride;

    const smem = struct {
        var red: [8]f32 addrspace(.shared) = undefined;
        var x: [D]f32 addrspace(.shared) = undefined;
        var xn: [D]f32 addrspace(.shared) = undefined;
        var h0: [D]f32 addrspace(.shared) = undefined;
        var ug: [TWO_D]f32 addrspace(.shared) = undefined;
        var y: [D]f32 addrspace(.shared) = undefined;
        var H1: [MD]f32 addrspace(.shared) = undefined; // 32 x 256 = 32 KB
        var kv: [D]f32 addrspace(.shared) = undefined;
        var a: [M_SLOTS]f32 addrspace(.shared) = undefined;
        var q: [M_SLOTS]f32 addrspace(.shared) = undefined;
        var logits: [256]f32 addrspace(.shared) = undefined;
    };

    smem.h0[tid] = 0.0;
    for (0..M_SLOTS) |mi| smem.H1[mi * D + tid] = 0.0;
    barSync();

    var nll_sum: f32 = 0.0;
    const n_trans = eval_len - 1;
    for (0..n_trans) |t| {
        const tok: u32 = seq[t];
        const tgt: u32 = seq[t + 1];
        smem.x[tid] = W[tok * D + tid];
        barSync();

        // L0: RMSNorm + 1D SO(3) + W_out_0
        const sq0 = blockSum256(smem.x[tid] * smem.x[tid], &smem.red, tid);
        const rstd0 = rsqrtF32(sq0 * INV_D + RMS_EPS);
        smem.xn[tid] = smem.x[tid] * rstd0;
        barSync();

        var acc_u: f32 = 0.0;
        var acc_g: f32 = 0.0;
        const w0_r0 = W + OFF_WIN0 + tid * D;
        const w0_r1 = W + OFF_WIN0 + (D + tid) * D;
        for (0..D) |c| {
            const xnc = smem.xn[c];
            acc_u = fmaF32(w0_r0[c], xnc, acc_u);
            acc_g = fmaF32(w0_r1[c], xnc, acc_g);
        }
        smem.ug[tid] = acc_u;
        smem.ug[D + tid] = acc_g;
        barSync();

        if (tid < QD) {
            const k = tid;
            const g = smem.ug[D + k] + W[OFF_BG0 + k];
            const wx = smem.ug[D + QD + k] + W[OFF_BG0 + QD + k];
            const wy = smem.ug[D + 2 * QD + k] + W[OFF_BG0 + 2 * QD + k];
            const wz = smem.ug[D + 3 * QD + k] + W[OFF_BG0 + 3 * QD + k];
            const pv = 1.0 + g * g;
            const inv = rcpF32(pv * pv + wx * wx + wy * wy + wz * wz);
            const mr = 2.0 * pv * inv - 1.0;
            const mx = -2.0 * wx * inv;
            const my = -2.0 * wy * inv;
            const mz = -2.0 * wz * inv;
            const mh = qMul(mr, mx, my, mz, smem.h0[4 * k], smem.h0[4 * k + 1], smem.h0[4 * k + 2], smem.h0[4 * k + 3]);
            const omu = qMul(1.0 - mr, -mx, -my, -mz, smem.ug[4 * k], smem.ug[4 * k + 1], smem.ug[4 * k + 2], smem.ug[4 * k + 3]);
            smem.h0[4 * k] = mh[0] + omu[0];
            smem.h0[4 * k + 1] = mh[1] + omu[1];
            smem.h0[4 * k + 2] = mh[2] + omu[2];
            smem.h0[4 * k + 3] = mh[3] + omu[3];
        }
        barSync();

        var wo0: f32 = 0.0;
        const wo0_row = W + OFF_WOUT0 + tid * D;
        for (0..D) |c| wo0 = fmaF32(wo0_row[c], smem.h0[c], wo0);
        smem.x[tid] += wo0;
        barSync();

        // L1: RMSNorm + 2D Householder + W_out_1
        const sq1 = blockSum256(smem.x[tid] * smem.x[tid], &smem.red, tid);
        const rstd1 = rsqrtF32(sq1 * INV_D + RMS_EPS);
        smem.xn[tid] = smem.x[tid] * rstd1;
        barSync();

        var u1_a: f32 = 0.0;
        const w1_r0 = W + OFF_WIN1 + tid * D;
        for (0..D) |c| u1_a = fmaF32(w1_r0[c], smem.xn[c], u1_a);
        smem.ug[tid] = u1_a;
        if (tid < EXTRA1) {
            var u1_b: f32 = 0.0;
            const w1_r1 = W + OFF_WIN1 + (D + tid) * D;
            for (0..D) |c| u1_b = fmaF32(w1_r1[c], smem.xn[c], u1_b);
            smem.ug[D + tid] = u1_b;
        }
        barSync();

        if (tid == 0) {
            var asq: f32 = 0.0;
            var qsq: f32 = 0.0;
            for (0..M_SLOTS) |mi| {
                asq = fmaF32(smem.ug[D + mi], smem.ug[D + mi], asq);
                qsq = fmaF32(smem.ug[D + M_SLOTS + mi], smem.ug[D + M_SLOTS + mi], qsq);
            }
            const ars = rsqrtF32(asq + L2_EPS);
            const qrs = rsqrtF32(qsq + L2_EPS);
            for (0..M_SLOTS) |mi| {
                smem.a[mi] = smem.ug[D + mi] * ars;
                smem.q[mi] = smem.ug[D + M_SLOTS + mi] * qrs;
            }
        }
        barSync();

        var kv_d: f32 = 0.0;
        for (0..M_SLOTS) |mi| kv_d = fmaF32(smem.a[mi], smem.H1[mi * D + tid], kv_d);
        smem.kv[tid] = kv_d;
        barSync();

        if (tid < QD) {
            const k = tid;
            const g = smem.ug[D + 2 * M_SLOTS] + W[OFF_BG1 + 0];
            const wx = smem.ug[D + 2 * M_SLOTS + 1] + W[OFF_BG1 + 1];
            const wy = smem.ug[D + 2 * M_SLOTS + 2] + W[OFF_BG1 + 2];
            const wz = smem.ug[D + 2 * M_SLOTS + 3] + W[OFF_BG1 + 3];
            const pv = 1.0 + g * g;
            const inv = rcpF32(pv * pv + wx * wx + wy * wy + wz * wz);
            const br = 2.0 - 2.0 * pv * inv;
            const bx = 2.0 * wx * inv;
            const by = 2.0 * wy * inv;
            const bz = 2.0 * wz * inv;
            const dlt = qMul(
                br, bx, by, bz,
                smem.ug[4 * k] - smem.kv[4 * k],
                smem.ug[4 * k + 1] - smem.kv[4 * k + 1],
                smem.ug[4 * k + 2] - smem.kv[4 * k + 2],
                smem.ug[4 * k + 3] - smem.kv[4 * k + 3],
            );
            var y0v: f32 = 0.0;
            var y1v: f32 = 0.0;
            var y2v: f32 = 0.0;
            var y3v: f32 = 0.0;
            for (0..M_SLOTS) |mi| {
                const am = smem.a[mi];
                const qm = smem.q[mi];
                const base = mi * D + 4 * k;
                const h0n = fmaF32(am, dlt[0], smem.H1[base]);
                const h1n = fmaF32(am, dlt[1], smem.H1[base + 1]);
                const h2n = fmaF32(am, dlt[2], smem.H1[base + 2]);
                const h3n = fmaF32(am, dlt[3], smem.H1[base + 3]);
                smem.H1[base] = h0n;
                smem.H1[base + 1] = h1n;
                smem.H1[base + 2] = h2n;
                smem.H1[base + 3] = h3n;
                y0v = fmaF32(qm, h0n, y0v);
                y1v = fmaF32(qm, h1n, y1v);
                y2v = fmaF32(qm, h2n, y2v);
                y3v = fmaF32(qm, h3n, y3v);
            }
            smem.y[4 * k] = y0v;
            smem.y[4 * k + 1] = y1v;
            smem.y[4 * k + 2] = y2v;
            smem.y[4 * k + 3] = y3v;
        }
        barSync();

        var wo1: f32 = 0.0;
        const wo1_row = W + OFF_WOUT1 + tid * D;
        for (0..D) |c| wo1 = fmaF32(wo1_row[c], smem.y[c], wo1);
        smem.x[tid] += wo1;
        barSync();

        // Final RMSNorm + 256-way logits (1 logit per thread!)
        const sq2 = blockSum256(smem.x[tid] * smem.x[tid], &smem.red, tid);
        const rstd2 = rsqrtF32(sq2 * INV_D + RMS_EPS);
        smem.xn[tid] = smem.x[tid] * rstd2;
        barSync();

        var lv: f32 = 0.0;
        const erow = W + tid * D;
        for (0..D) |c| lv = fmaF32(erow[c], smem.xn[c], lv);
        smem.logits[tid] = lv;
        const max_l = blockMax256(lv, &smem.red, tid);
        const ex = expF32(lv - max_l);
        const sum_e = blockSum256(ex, &smem.red, tid);
        if (tid == 0) {
            const logp = (smem.logits[tgt] - max_l) - logF32(sum_e);
            nll_sum -= logp;
        }
        barSync();
    }
    if (tid == 0) {
        out_bpb[e] = nll_sum * INV_LN2 / @as(f32, @floatFromInt(n_trans));
    }
}

/// Chunk-parallel GEMM: Y[t, r] = sum_c W[r, c] * X[t, c] for all t in [0..T_LEN), r in [0..R).
/// Loads every weight W[r, c] ONCE from GDDR7 and reuses it across 16 time steps in registers (works for any T_LEN >= 32!).
inline fn chunkGemmFwd(
    W: [*]addrspace(.global) const f32,
    X: [*]addrspace(.global) const f32, // [T_LEN x D]
    Y: [*]addrspace(.global) f32, // [T_LEN x R_stride]
    tile_x: [*]addrspace(.shared) f32, // [16 x D] = 16 KB SMEM
    tid: u32,
    R: u32,
    R_stride: u32,
) void {
    var t0: u32 = 0;
    while (t0 < T_LEN) : (t0 += 16) {
        for (0..16) |dt| tile_x[dt * D + tid] = X[(t0 + @as(u32, @intCast(dt))) * D + tid];
        barSync();
        var r: u32 = tid;
        while (r < R) : (r += D) {
            var acc: [16]f32 = @splat(0.0);
            const wrow = W + r * D;
            for (0..D) |c| {
                const wv = wrow[c];
                inline for (0..16) |dt| acc[dt] = fmaF32(wv, tile_x[dt * D + c], acc[dt]);
            }
            inline for (0..16) |dt| Y[(t0 + @as(u32, @intCast(dt))) * R_stride + r] = acc[dt];
        }
        barSync();
    }
}

/// Chunk-parallel transpose GEMM: dX[t, tid] = sum_r dY[t, r] * W[r, tid] for all t in [0..T_LEN).
/// Loads every W[r, tid] ONCE from GDDR7 and reuses it across 16 time steps in registers!
inline fn chunkGemmBwdX(
    W: [*]addrspace(.global) const f32, // [R x D]
    dY: [*]addrspace(.global) const f32, // [T_LEN x R_stride]
    dX: [*]addrspace(.global) f32, // [T_LEN x D]
    tile_dy: [*]addrspace(.shared) f32, // [16 x 32] = 2 KB SMEM chunk
    tid: u32,
    R: u32,
    R_stride: u32,
) void {
    var t0: u32 = 0;
    while (t0 < T_LEN) : (t0 += 16) {
        var acc: [16]f32 = @splat(0.0);
        var r0: u32 = 0;
        while (r0 < R) : (r0 += 32) {
            const r_lim: u32 = @min(32, R - r0);
            if (tid < r_lim) {
                inline for (0..16) |dt| tile_dy[dt * 32 + tid] = dY[(t0 + @as(u32, @intCast(dt))) * R_stride + r0 + tid];
            }
            barSync();
            for (0..r_lim) |dr| {
                const wv = W[(r0 + @as(u32, @intCast(dr))) * D + tid];
                inline for (0..16) |dt| acc[dt] = fmaF32(tile_dy[dt * 32 + dr], wv, acc[dt]);
            }
            barSync();
        }
        inline for (0..16) |dt| dX[(t0 + @as(u32, @intCast(dt))) * D + tid] = acc[dt];
    }
}

/// 2. Exact Analytical BPTT Forward + Backward Accumulator (T = 32 bytes, Persistent State + All-Layer q1d+q2d Unitary-UORO!)
/// flags: bit 0 = carry persistent (h0, H1) across chunks; bit 1 = all-layer q1d+q2d Unitary-UORO cross-chunk RTRL.
export fn arena_bptt_accum(
    W_all: [*]addrspace(.global) const f32,
    grad_all: [*]addrspace(.global) f32,
    scr_all: [*]addrspace(.global) f32,
    uoro_state_all: [*]addrspace(.global) f32,
    seqs: [*]addrspace(.global) const u8, // [N_EMBRYOS * (T_LEN + 1)]
    scale: f32,
    zero_grad: u32,
    flags: u32,
    uoro_seed: u32,
    out_bpb: [*]addrspace(.global) f32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const W = W_all + @as(usize, e) * N_TOTAL;
    const G = grad_all + @as(usize, e) * N_TOTAL;
    const S = scr_all + @as(usize, e) * SCR_STRIDE;
    const U = uoro_state_all + @as(usize, e) * UORO_STRIDE;
    const seq = seqs + @as(usize, e) * (T_LEN + 1);
    const carry_state = (flags & 1) != 0;
    const use_uoro = (flags & 2) != 0;

    if (zero_grad != 0) {
        var idx: u32 = tid;
        while (idx < N_TOTAL) : (idx += D) G[idx] = 0.0;
        barSync();
    }

    const smem = struct {
        var red: [8]f32 addrspace(.shared) = undefined;
        var h0: [D]f32 addrspace(.shared) = undefined;
        var ug: [TWO_D]f32 addrspace(.shared) = undefined;
        var y: [D]f32 addrspace(.shared) = undefined;
        var H1: [MD]f32 addrspace(.shared) = undefined; // 32 KB (also aliased as 16x256 GEMM tile before/after L1!)
        var kv: [D]f32 addrspace(.shared) = undefined;
        var a: [M_SLOTS]f32 addrspace(.shared) = undefined;
        var q: [M_SLOTS]f32 addrspace(.shared) = undefined;
        var logits: [256]f32 addrspace(.shared) = undefined;
        var dh0: [D]f32 addrspace(.shared) = undefined;
        var dug: [TWO_D]f32 addrspace(.shared) = undefined;
        var ddlt: [D]f32 addrspace(.shared) = undefined;
        var dkv: [D]f32 addrspace(.shared) = undefined;
        var da: [M_SLOTS]f32 addrspace(.shared) = undefined;
        var dq: [M_SLOTS]f32 addrspace(.shared) = undefined;
        var ars: f32 addrspace(.shared) = undefined;
        var qrs: f32 addrspace(.shared) = undefined;
    };

    var loss_sum: f32 = 0.0;
    const T: u32 = T_LEN;
    const coeff: f32 = scale * INV_T;

    // ---- STAGE 1: Embedding + RMSNorm0 (all T bytes) + Chunk-Parallel W_in_0 GEMM (16x weight reuse!) ----
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const tok: u32 = seq[t];
        const x0v = W[tok * D + tid];
        S[SCR_X0 + t * D + tid] = x0v;
        const sq0 = blockSum256(x0v * x0v, &smem.red, tid);
        const rstd0 = rsqrtF32(sq0 * INV_D + RMS_EPS);
        S[SCR_XN0 + t * D + tid] = x0v * rstd0;
        if (tid == 0) S[SCR_RSTD0 + t] = rstd0;
    }
    barSync();
    chunkGemmFwd(W + OFF_WIN0, S + SCR_XN0, S + SCR_UG0, &smem.H1, tid, TWO_D, TWO_D);

    // ---- STAGE 2: Pure-SMEM Sequential L0 1D SU(2) Rotor Scan (ZERO weight reads!) ----
    smem.h0[tid] = if (carry_state) U[U_H0 + tid] else 0.0;
    barSync();
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        S[SCR_H0P + t * D + tid] = smem.h0[tid];
        smem.ug[tid] = S[SCR_UG0 + t * TWO_D + tid];
        smem.ug[D + tid] = S[SCR_UG0 + t * TWO_D + D + tid];
        barSync();
        if (tid < QD) {
            const k = tid;
            const g = smem.ug[D + k] + W[OFF_BG0 + k];
            const wx = smem.ug[D + QD + k] + W[OFF_BG0 + QD + k];
            const wy = smem.ug[D + 2 * QD + k] + W[OFF_BG0 + 2 * QD + k];
            const wz = smem.ug[D + 3 * QD + k] + W[OFF_BG0 + 3 * QD + k];
            const pv = 1.0 + g * g;
            const inv = rcpF32(pv * pv + wx * wx + wy * wy + wz * wz);
            const mr = 2.0 * pv * inv - 1.0;
            const mx = -2.0 * wx * inv;
            const my = -2.0 * wy * inv;
            const mz = -2.0 * wz * inv;
            const mh = qMul(mr, mx, my, mz, smem.h0[4 * k], smem.h0[4 * k + 1], smem.h0[4 * k + 2], smem.h0[4 * k + 3]);
            const omu = qMul(1.0 - mr, -mx, -my, -mz, smem.ug[4 * k], smem.ug[4 * k + 1], smem.ug[4 * k + 2], smem.ug[4 * k + 3]);
            smem.h0[4 * k] = mh[0] + omu[0];
            smem.h0[4 * k + 1] = mh[1] + omu[1];
            smem.h0[4 * k + 2] = mh[2] + omu[2];
            smem.h0[4 * k + 3] = mh[3] + omu[3];
        }
        barSync();
        S[SCR_Y0 + t * D + tid] = smem.h0[tid];
    }
    if (carry_state) U[U_H0 + tid] = smem.h0[tid];
    // L0 q1d Unitary-UORO: snapshot pre-chunk (ua1, ub1) for backward dot, then advance across T bytes while SCR_UG0 is intact
    if (use_uoro) {
        const ua1_0 = U[U_A1 + tid];
        const ub1_0 = U[U_B1 + tid];
        S[SCR_UA1_PRE + tid] = ua1_0;
        S[SCR_UB1_PRE + tid] = ub1_0;
        smem.h0[tid] = ua1_0;
        smem.y[tid] = ub1_0;
        barSync();
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            const nu = uoroSign(uoro_seed, e, t);
            smem.ug[D + tid] = S[SCR_UG0 + t * TWO_D + D + tid];
            barSync();
            var na_s: f32 = 0.0;
            var nk_s: f32 = 0.0;
            var mr: f32 = 0.0;
            var mx: f32 = 0.0;
            var my: f32 = 0.0;
            var mz: f32 = 0.0;
            var ma: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
            if (tid < QD) {
                const k = tid;
                const g = smem.ug[D + k] + W[OFF_BG0 + k];
                const wx = smem.ug[D + QD + k] + W[OFF_BG0 + QD + k];
                const wy = smem.ug[D + 2 * QD + k] + W[OFF_BG0 + 2 * QD + k];
                const wz = smem.ug[D + 3 * QD + k] + W[OFF_BG0 + 3 * QD + k];
                const pv = 1.0 + g * g;
                const inv = rcpF32(pv * pv + wx * wx + wy * wy + wz * wz);
                mr = 2.0 * pv * inv - 1.0;
                mx = -2.0 * wx * inv;
                my = -2.0 * wy * inv;
                mz = -2.0 * wz * inv;
                ma = qMul(mr, mx, my, mz, smem.h0[4 * k], smem.h0[4 * k + 1], smem.h0[4 * k + 2], smem.h0[4 * k + 3]);
                na_s = ma[0] * ma[0] + ma[1] * ma[1] + ma[2] * ma[2] + ma[3] * ma[3];
                const omr = 1.0 - mr;
                nk_s = omr * omr + mx * mx + my * my + mz * mz;
            }
            const bv = smem.y[tid];
            const xv = S[SCR_XN0 + t * D + tid];
            const na_tot = blockSum256(na_s, &smem.red, tid) + 1.0e-8;
            const nk_tot = blockSum256(nk_s, &smem.red, tid) + 1.0e-8;
            const nb_tot = blockSum256(bv * bv, &smem.red, tid) + 1.0e-8;
            const nx_tot = blockSum256(xv * xv, &smem.red, tid) + 1.0e-8;
            const rho0 = sqrtF32(sqrtF32(nb_tot / na_tot));
            const rho1 = sqrtF32(sqrtF32(nx_tot / nk_tot));
            const ir0 = rcpF32(rho0);
            const ir1 = rcpF32(rho1);
            if (tid < QD) {
                const k = tid;
                const r1nu = rho1 * nu;
                smem.h0[4 * k] = fmaF32(rho0, ma[0], r1nu * (1.0 - mr));
                smem.h0[4 * k + 1] = fmaF32(rho0, ma[1], -r1nu * mx);
                smem.h0[4 * k + 2] = fmaF32(rho0, ma[2], -r1nu * my);
                smem.h0[4 * k + 3] = fmaF32(rho0, ma[3], -r1nu * mz);
            }
            smem.y[tid] = fmaF32(ir0, bv, ir1 * nu * xv);
            barSync();
        }
        U[U_A1 + tid] = smem.h0[tid];
        U[U_B1 + tid] = smem.y[tid];
        barSync();
    }

    // ---- STAGE 3: Chunk-Parallel W_out_0 GEMM + Residual + RMSNorm1 + Chunk-Parallel W_in_1 GEMM ----
    chunkGemmFwd(W + OFF_WOUT0, S + SCR_Y0, S + SCR_X1, &smem.H1, tid, D, D);
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const x1v = S[SCR_X0 + t * D + tid] + S[SCR_X1 + t * D + tid];
        S[SCR_X1 + t * D + tid] = x1v;
        const sq1 = blockSum256(x1v * x1v, &smem.red, tid);
        const rstd1 = rsqrtF32(sq1 * INV_D + RMS_EPS);
        S[SCR_XN1 + t * D + tid] = x1v * rstd1;
        if (tid == 0) S[SCR_RSTD1 + t] = rstd1;
    }
    barSync();
    chunkGemmFwd(W + OFF_WIN1, S + SCR_XN1, S + SCR_UG1, &smem.H1, tid, ROWS1, ROWS1);

    // ---- STAGE 4: Pure-SMEM Sequential L1 2D Householder Scan (ZERO weight reads!) ----
    if (carry_state) {
        for (0..M_SLOTS) |mi| smem.H1[mi * D + tid] = U[U_H1 + mi * D + tid];
    } else {
        for (0..M_SLOTS) |mi| smem.H1[mi * D + tid] = 0.0;
    }
    barSync();
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        smem.ug[tid] = S[SCR_UG1 + t * ROWS1 + tid];
        if (tid < EXTRA1) smem.ug[D + tid] = S[SCR_UG1 + t * ROWS1 + D + tid];
        barSync();
        if (tid == 0) {
            var asq: f32 = 0.0;
            var qsq: f32 = 0.0;
            for (0..M_SLOTS) |mi| {
                asq = fmaF32(smem.ug[D + mi], smem.ug[D + mi], asq);
                qsq = fmaF32(smem.ug[D + M_SLOTS + mi], smem.ug[D + M_SLOTS + mi], qsq);
            }
            const ars = rsqrtF32(asq + L2_EPS);
            const qrs = rsqrtF32(qsq + L2_EPS);
            S[SCR_ARS1 + t] = ars;
            S[SCR_QRS1 + t] = qrs;
            for (0..M_SLOTS) |mi| {
                smem.a[mi] = smem.ug[D + mi] * ars;
                smem.q[mi] = smem.ug[D + M_SLOTS + mi] * qrs;
                S[SCR_A1 + t * M_SLOTS + mi] = smem.a[mi];
                S[SCR_Q1 + t * M_SLOTS + mi] = smem.q[mi];
            }
        }
        barSync();
        var kv_d: f32 = 0.0;
        for (0..M_SLOTS) |mi| kv_d = fmaF32(smem.a[mi], smem.H1[mi * D + tid], kv_d);
        smem.kv[tid] = kv_d;
        S[SCR_KV1 + t * D + tid] = kv_d;
        barSync();
        if (tid < QD) {
            const k = tid;
            const g = smem.ug[D + 2 * M_SLOTS] + W[OFF_BG1 + 0];
            const wx = smem.ug[D + 2 * M_SLOTS + 1] + W[OFF_BG1 + 1];
            const wy = smem.ug[D + 2 * M_SLOTS + 2] + W[OFF_BG1 + 2];
            const wz = smem.ug[D + 2 * M_SLOTS + 3] + W[OFF_BG1 + 3];
            const pv = 1.0 + g * g;
            const inv = rcpF32(pv * pv + wx * wx + wy * wy + wz * wz);
            const br = 2.0 - 2.0 * pv * inv;
            const bx = 2.0 * wx * inv;
            const by = 2.0 * wy * inv;
            const bz = 2.0 * wz * inv;
            if (k == 0) {
                S[SCR_BT1 + t * 4 + 0] = br;
                S[SCR_BT1 + t * 4 + 1] = bx;
                S[SCR_BT1 + t * 4 + 2] = by;
                S[SCR_BT1 + t * 4 + 3] = bz;
            }
            const dlt = qMul(
                br, bx, by, bz,
                smem.ug[4 * k] - smem.kv[4 * k],
                smem.ug[4 * k + 1] - smem.kv[4 * k + 1],
                smem.ug[4 * k + 2] - smem.kv[4 * k + 2],
                smem.ug[4 * k + 3] - smem.kv[4 * k + 3],
            );
            var y0v: f32 = 0.0;
            var y1v: f32 = 0.0;
            var y2v: f32 = 0.0;
            var y3v: f32 = 0.0;
            for (0..M_SLOTS) |mi| {
                const am = smem.a[mi];
                const qm = smem.q[mi];
                const base = mi * D + 4 * k;
                const h0n = fmaF32(am, dlt[0], smem.H1[base]);
                const h1n = fmaF32(am, dlt[1], smem.H1[base + 1]);
                const h2n = fmaF32(am, dlt[2], smem.H1[base + 2]);
                const h3n = fmaF32(am, dlt[3], smem.H1[base + 3]);
                smem.H1[base] = h0n;
                smem.H1[base + 1] = h1n;
                smem.H1[base + 2] = h2n;
                smem.H1[base + 3] = h3n;
                y0v = fmaF32(qm, h0n, y0v);
                y1v = fmaF32(qm, h1n, y1v);
                y2v = fmaF32(qm, h2n, y2v);
                y3v = fmaF32(qm, h3n, y3v);
            }
            smem.y[4 * k] = y0v;
            smem.y[4 * k + 1] = y1v;
            smem.y[4 * k + 2] = y2v;
            smem.y[4 * k + 3] = y3v;
        }
        barSync();
        for (0..M_SLOTS) |mi| S[SCR_H1Q + t * MD + mi * D + tid] = smem.H1[mi * D + tid];
        S[SCR_Y1 + t * D + tid] = smem.y[tid];
    }

    // ---- STAGE 5: Chunk-Parallel W_out_1 GEMM + RMSNorm2 + Chunk-Parallel Head Logits + Softmax ----
    chunkGemmFwd(W + OFF_WOUT1, S + SCR_Y1, S + SCR_X2, &smem.H1, tid, D, D);
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const x2v = S[SCR_X1 + t * D + tid] + S[SCR_X2 + t * D + tid];
        S[SCR_X2 + t * D + tid] = x2v;
        const sq2 = blockSum256(x2v * x2v, &smem.red, tid);
        const rstd2 = rsqrtF32(sq2 * INV_D + RMS_EPS);
        S[SCR_XN2 + t * D + tid] = x2v * rstd2;
        if (tid == 0) S[SCR_RSTD2 + t] = rstd2;
    }
    barSync();
    chunkGemmFwd(W, S + SCR_XN2, S + SCR_DLOG, &smem.H1, tid, 256, 256);
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const tgt: u32 = seq[t + 1];
        const lv = S[SCR_DLOG + t * 256 + tid];
        const max_l = blockMax256(lv, &smem.red, tid);
        const ex = expF32(lv - max_l);
        smem.logits[tid] = ex;
        const sum_e = blockSum256(ex, &smem.red, tid);
        const inv_s = rcpF32(sum_e);
        const p = ex * inv_s;
        const ind: f32 = if (tid == tgt) 1.0 else 0.0;
        S[SCR_DLOG + t * 256 + tid] = coeff * (p - ind);
        if (tid == 0) loss_sum -= logF32(smem.logits[tgt] * inv_s + 1.0e-30);
        barSync();
    }
    if (tid == 0) out_bpb[e] = loss_sum * INV_LN2 * INV_T;

    // ---- BACKWARD STAGE 1: Chunk-Parallel Head^T + RMSNorm2 + Chunk-Parallel W_out_1^T ----
    // Use S + SCR_DH1? No, compute d_xn2 into S + SCR_H0P? Wait: SCR_H0P is needed for L0 bwd!
    // Use S + SCR_KV1? Needed for L1 bwd! Use S + SCR_X2 in-place after RMSNorm2!
    // First compute d_xn2 -> temp in S + SCR_Y1? No, SCR_Y1 needed for dW_out_1!
    // We have 32 KB smem.H1 free during chunkGemmBwdX! Store dx2 directly into S + SCR_X2 (overwrite x2)
    // and dy1 directly into S + SCR_Y0? No, SCR_Y0 needed for dW_out_0!
    // Solution: compute d_xn2 into smem.H1? 32*256 = 8192 floats = EXACTLY smem.H1! Wait: for T > 32, loop over 16-step tiles!
    // Even cleaner: add SCR_TMP1 [T*D] in scratch (only 32 KB/embryo!) — wait, we already have SCR_DH1[8192] = 32 KB!
    // For T=32, 32*256 = 8192 floats fits inside SCR_DH1 before L1 backward zeroes SCR_DH1!
    chunkGemmBwdX(W, S + SCR_DLOG, S + SCR_DH1, &smem.H1, tid, 256, 256);
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const x2_d = S[SCR_X2 + t * D + tid];
        const dxn2_d = S[SCR_DH1 + t * D + tid];
        const rstd2 = S[SCR_RSTD2 + t];
        const dot2 = blockSum256(x2_d * dxn2_d, &smem.red, tid);
        S[SCR_X2 + t * D + tid] = rstd2 * dxn2_d - (rstd2 * rstd2 * rstd2 * INV_D * dot2) * x2_d;
    }
    barSync();
    // dy1[t, tid] -> S + SCR_DH1 (wait: L1 backward needs SCR_DH1 for dH1, so store dy1 in smem.H1[t*D+tid]?! YES! 32*256 = 8192 = MD, wait: L1 backward DOES NOT use smem.H1 at all! smem.H1 is 100% FREE during L1 backward!!)
    chunkGemmBwdX(W + OFF_WOUT1, S + SCR_X2, S + SCR_DH1, &smem.H1, tid, D, D);
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        smem.H1[t * D + tid] = S[SCR_DH1 + t * D + tid];
    }
    for (0..M_SLOTS) |mi| S[SCR_DH1 + mi * D + tid] = 0.0;
    barSync();

    // ---- BACKWARD STAGE 2: Pure-SMEM Sequential L1 2D Householder Backward (ZERO weight reads!) ----
    var t_rem: u32 = T;
    while (t_rem > 0) {
        t_rem -= 1;
        const t = t_rem;
        const dy1_d = smem.H1[t * D + tid];
        if (tid < M_SLOTS) {
            smem.a[tid] = S[SCR_A1 + t * M_SLOTS + tid];
            smem.q[tid] = S[SCR_Q1 + t * M_SLOTS + tid];
        }
        smem.ug[tid] = S[SCR_UG1 + t * ROWS1 + tid];
        if (tid < EXTRA1) smem.ug[D + tid] = S[SCR_UG1 + t * ROWS1 + D + tid];
        smem.kv[tid] = S[SCR_KV1 + t * D + tid];
        if (tid == 0) {
            smem.ars = S[SCR_ARS1 + t];
            smem.qrs = S[SCR_QRS1 + t];
        }
        barSync();

        for (0..M_SLOTS) |mi| {
            const hp_v = S[SCR_H1Q + t * MD + mi * D + tid];
            S[SCR_DH1 + mi * D + tid] = fmaF32(smem.q[mi], dy1_d, S[SCR_DH1 + mi * D + tid]);
            const dq_m = blockSum256(hp_v * dy1_d, &smem.red, tid);
            if (tid == 0) smem.dq[mi] = dq_m;
        }
        barSync();

        const g1 = smem.ug[D + 2 * M_SLOTS] + W[OFF_BG1 + 0];
        const wx1 = smem.ug[D + 2 * M_SLOTS + 1] + W[OFF_BG1 + 1];
        const wy1 = smem.ug[D + 2 * M_SLOTS + 2] + W[OFF_BG1 + 2];
        const wz1 = smem.ug[D + 2 * M_SLOTS + 3] + W[OFF_BG1 + 3];
        const pv1 = 1.0 + g1 * g1;
        const inv1 = rcpF32(pv1 * pv1 + wx1 * wx1 + wy1 * wy1 + wz1 * wz1);
        const br1 = 2.0 - 2.0 * pv1 * inv1;
        const bx1 = 2.0 * wx1 * inv1;
        const by1 = 2.0 * wy1 * inv1;
        const bz1 = 2.0 * wz1 * inv1;

        if (tid < QD) {
            const k = tid;
            const dlt = qMul(
                br1, bx1, by1, bz1,
                smem.ug[4 * k] - smem.kv[4 * k],
                smem.ug[4 * k + 1] - smem.kv[4 * k + 1],
                smem.ug[4 * k + 2] - smem.kv[4 * k + 2],
                smem.ug[4 * k + 3] - smem.kv[4 * k + 3],
            );
            smem.y[4 * k] = dlt[0];
            smem.y[4 * k + 1] = dlt[1];
            smem.y[4 * k + 2] = dlt[2];
            smem.y[4 * k + 3] = dlt[3];
        }
        barSync();

        var ddlt_d: f32 = 0.0;
        for (0..M_SLOTS) |mi| {
            const dh_v = S[SCR_DH1 + mi * D + tid];
            ddlt_d = fmaF32(smem.a[mi], dh_v, ddlt_d);
            const da_m = blockSum256(dh_v * smem.y[tid], &smem.red, tid);
            if (tid == 0) smem.da[mi] = da_m;
        }
        smem.ddlt[tid] = ddlt_d;
        barSync();

        var l_dbr: f32 = 0.0;
        var l_dbx: f32 = 0.0;
        var l_dby: f32 = 0.0;
        var l_dbz: f32 = 0.0;
        if (tid < QD) {
            const k = tid;
            const bq = qMulBwd(
                br1, bx1, by1, bz1,
                smem.ug[4 * k] - smem.kv[4 * k],
                smem.ug[4 * k + 1] - smem.kv[4 * k + 1],
                smem.ug[4 * k + 2] - smem.kv[4 * k + 2],
                smem.ug[4 * k + 3] - smem.kv[4 * k + 3],
                smem.ddlt[4 * k], smem.ddlt[4 * k + 1], smem.ddlt[4 * k + 2], smem.ddlt[4 * k + 3],
            );
            l_dbr = bq.da[0];
            l_dbx = bq.da[1];
            l_dby = bq.da[2];
            l_dbz = bq.da[3];
            for (0..4) |c| {
                smem.dug[4 * k + c] = bq.db[c];
                smem.dkv[4 * k + c] = -bq.db[c];
            }
        }
        const dbr = blockSum256(l_dbr, &smem.red, tid);
        const dbx = blockSum256(l_dbx, &smem.red, tid);
        const dby = blockSum256(l_dby, &smem.red, tid);
        const dbz = blockSum256(l_dbz, &smem.red, tid);
        if (tid == 0) {
            const d_inv = -2.0 * pv1 * dbr + 2.0 * wx1 * dbx + 2.0 * wy1 * dby + 2.0 * wz1 * dbz;
            const d_denom = -d_inv * inv1 * inv1;
            const d_p = -2.0 * inv1 * dbr + 2.0 * pv1 * d_denom;
            const dg = 2.0 * g1 * d_p;
            const dwx = 2.0 * inv1 * dbx + 2.0 * wx1 * d_denom;
            const dwy = 2.0 * inv1 * dby + 2.0 * wy1 * d_denom;
            const dwz = 2.0 * inv1 * dbz + 2.0 * wz1 * d_denom;
            smem.dug[D + 2 * M_SLOTS] = dg;
            smem.dug[D + 2 * M_SLOTS + 1] = dwx;
            smem.dug[D + 2 * M_SLOTS + 2] = dwy;
            smem.dug[D + 2 * M_SLOTS + 3] = dwz;
            G[OFF_BG1 + 0] += dg;
            G[OFF_BG1 + 1] += dwx;
            G[OFF_BG1 + 2] += dwy;
            G[OFF_BG1 + 3] += dwz;
        }
        barSync();

        const dkv_d = smem.dkv[tid];
        for (0..M_SLOTS) |mi| {
            const hp_v: f32 = if (t > 0) S[SCR_H1Q + (t - 1) * MD + mi * D + tid] else (if (carry_state) U[U_H1 + mi * D + tid] else 0.0);
            S[SCR_DH1 + mi * D + tid] = fmaF32(smem.a[mi], dkv_d, S[SCR_DH1 + mi * D + tid]);
            const da_kv = blockSum256(hp_v * dkv_d, &smem.red, tid);
            if (tid == 0) smem.da[mi] += da_kv;
        }
        barSync();

        if (tid == 0) {
            var dad: f32 = 0.0;
            var dqd: f32 = 0.0;
            for (0..M_SLOTS) |mi| {
                dad = fmaF32(smem.a[mi], smem.da[mi], dad);
                dqd = fmaF32(smem.q[mi], smem.dq[mi], dqd);
            }
            for (0..M_SLOTS) |mi| {
                smem.dug[D + mi] = smem.ars * (smem.da[mi] - smem.a[mi] * dad);
                smem.dug[D + M_SLOTS + mi] = smem.qrs * (smem.dq[mi] - smem.q[mi] * dqd);
            }
        }
        barSync();

        S[SCR_UG1 + t * ROWS1 + tid] = smem.dug[tid];
        if (tid < EXTRA1) S[SCR_UG1 + t * ROWS1 + D + tid] = smem.dug[D + tid];
        barSync();
    }

    // Commit persistent L1 2D state H1 (now that t=0 backward has finished reading pre-chunk U[U_H1])
    if (carry_state) {
        for (0..M_SLOTS) |mi| U[U_H1 + mi * D + tid] = S[SCR_H1Q + (T - 1) * MD + mi * D + tid];
    }
    // L1 q2d Unitary-UORO: exact rank-1 outer product into dW_in_1[0..D, 0..D] + advance (ua2, ub2) in smem.H1!
    if (use_uoro) {
        for (0..M_SLOTS) |mi| smem.H1[mi * D + tid] = U[U_A2 + mi * D + tid];
        barSync();
        // 1. uoro_q2d_dot: s2[k, 0..3] = sum_m <dH0[m, k], a2_pre[m, k] * e_c>
        if (tid < QD) {
            const k = tid;
            var s0: f32 = 0.0;
            var s1: f32 = 0.0;
            var s2: f32 = 0.0;
            var s3: f32 = 0.0;
            for (0..M_SLOTS) |mi| {
                const o = mi * D + 4 * k;
                const d0 = S[SCR_DH1 + o];
                const d1 = S[SCR_DH1 + o + 1];
                const d2 = S[SCR_DH1 + o + 2];
                const d3 = S[SCR_DH1 + o + 3];
                const ar = smem.H1[o];
                const ax = smem.H1[o + 1];
                const ay = smem.H1[o + 2];
                const az = smem.H1[o + 3];
                s0 += d0 * ar + d1 * ax + d2 * ay + d3 * az;
                s1 += -d0 * ax + d1 * ar + d2 * az - d3 * ay;
                s2 += -d0 * ay - d1 * az + d2 * ar + d3 * ax;
                s3 += -d0 * az + d1 * ay - d2 * ax + d3 * ar;
            }
            smem.y[4 * k] = s0;
            smem.y[4 * k + 1] = s1;
            smem.y[4 * k + 2] = s2;
            smem.y[4 * k + 3] = s3;
        }
        const ub2_pre = U[U_B2 + tid];
        barSync();
        // 2. Accumulate dW_in_1[0..D, 0..D] += s2^T @ ub2_pre
        for (0..D) |r_us| {
            const r: u32 = @intCast(r_us);
            G[OFF_WIN1 + r * D + tid] += smem.y[r] * ub2_pre;
        }
        // 3. Rebalance & advance (ua2 in smem.H1, ub2 in reg) across T bytes (exact match to kernels_pk_sm120a.zig!)
        const na_prev = U[U_NA2];
        const nb_prev = U[U_NB2];
        const rho0: f32 = if (na_prev > 1.0e-12 and nb_prev > 1.0e-12) sqrtF32(sqrtF32(nb_prev / na_prev)) else 1.0;
        const ir0: f32 = rcpF32(rho0);
        for (0..M_SLOTS) |mi| smem.H1[mi * D + tid] *= rho0;
        var ub2_cur: f32 = ub2_pre * ir0;
        barSync();
        const seed2 = uoro_seed +% 1013904223;
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            if (tid < M_SLOTS) smem.a[tid] = S[SCR_A1 + t * M_SLOTS + tid];
            barSync();
            const bt0 = S[SCR_BT1 + t * 4 + 0];
            const bt1 = S[SCR_BT1 + t * 4 + 1];
            const bt2 = S[SCR_BT1 + t * 4 + 2];
            const bt3 = S[SCR_BT1 + t * 4 + 3];
            const nu = uoroSign(seed2, e, t);
            const bt_sq = bt0 * bt0 + bt1 * bt1 + bt2 * bt2 + bt3 * bt3;
            const rho1 = sqrtF32(sqrtF32(4.0 / (bt_sq + 1.0e-8)));
            const r1_nu = rho1 * nu;
            ub2_cur = fmaF32(nu * rcpF32(rho1), S[SCR_XN1 + t * D + tid], ub2_cur);
            var kv_d: f32 = 0.0;
            for (0..M_SLOTS) |mi| kv_d = fmaF32(smem.a[mi], smem.H1[mi * D + tid], kv_d);
            smem.kv[tid] = kv_d;
            barSync();
            if (tid < QD) {
                const k = tid;
                const ka = qMul(bt0, bt1, bt2, bt3, smem.kv[4 * k], smem.kv[4 * k + 1], smem.kv[4 * k + 2], smem.kv[4 * k + 3]);
                const d0 = fmaF32(r1_nu, bt0, -ka[0]);
                const d1 = fmaF32(r1_nu, bt1, -ka[1]);
                const d2 = fmaF32(r1_nu, bt2, -ka[2]);
                const d3 = fmaF32(r1_nu, bt3, -ka[3]);
                for (0..M_SLOTS) |mi| {
                    const am = smem.a[mi];
                    const o = mi * D + 4 * k;
                    smem.H1[o] = fmaF32(am, d0, smem.H1[o]);
                    smem.H1[o + 1] = fmaF32(am, d1, smem.H1[o + 1]);
                    smem.H1[o + 2] = fmaF32(am, d2, smem.H1[o + 2]);
                    smem.H1[o + 3] = fmaF32(am, d3, smem.H1[o + 3]);
                }
            }
            barSync();
        }
        var na_s: f32 = 0.0;
        for (0..M_SLOTS) |mi| {
            const v = smem.H1[mi * D + tid];
            U[U_A2 + mi * D + tid] = v;
            na_s = fmaF32(v, v, na_s);
        }
        U[U_B2 + tid] = ub2_cur;
        const na_tot = blockSum256(na_s, &smem.red, tid);
        const nb_tot = blockSum256(ub2_cur * ub2_cur, &smem.red, tid);
        if (tid == 0) {
            U[U_NA2] = na_tot;
            U[U_NB2] = nb_tot;
        }
        barSync();
    }

    // ---- BACKWARD STAGE 3: Chunk-Parallel W_in_1^T + RMSNorm1 + Chunk-Parallel W_out_0^T ----
    chunkGemmBwdX(W + OFF_WIN1, S + SCR_UG1, S + SCR_DH1, &smem.H1, tid, ROWS1, ROWS1);
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const x1_d = S[SCR_X1 + t * D + tid];
        const dxn1_d = S[SCR_DH1 + t * D + tid];
        const rstd1 = S[SCR_RSTD1 + t];
        const dot1 = blockSum256(x1_d * dxn1_d, &smem.red, tid);
        S[SCR_X1 + t * D + tid] = S[SCR_X2 + t * D + tid] + rstd1 * dxn1_d - (rstd1 * rstd1 * rstd1 * INV_D * dot1) * x1_d;
    }
    barSync();
    chunkGemmBwdX(W + OFF_WOUT0, S + SCR_X1, S + SCR_DH1, &smem.H1, tid, D, D);
    barSync();

    // ---- BACKWARD STAGE 4: Pure-SMEM Sequential L0 1D SU(2) Backward (ZERO weight reads!) ----
    smem.dh0[tid] = 0.0;
    barSync();
    t_rem = T;
    while (t_rem > 0) {
        t_rem -= 1;
        const t = t_rem;
        smem.y[tid] = S[SCR_DH1 + t * D + tid]; // dy0[t]
        smem.ug[tid] = S[SCR_UG0 + t * TWO_D + tid];
        smem.ug[D + tid] = S[SCR_UG0 + t * TWO_D + D + tid];
        smem.h0[tid] = S[SCR_H0P + t * D + tid];
        barSync();

        if (tid < QD) {
            const k = tid;
            const g = smem.ug[D + k] + W[OFF_BG0 + k];
            const wx = smem.ug[D + QD + k] + W[OFF_BG0 + QD + k];
            const wy = smem.ug[D + 2 * QD + k] + W[OFF_BG0 + 2 * QD + k];
            const wz = smem.ug[D + 3 * QD + k] + W[OFF_BG0 + 3 * QD + k];
            const pv = 1.0 + g * g;
            const inv = rcpF32(pv * pv + wx * wx + wy * wy + wz * wz);
            const mr = 2.0 * pv * inv - 1.0;
            const mx = -2.0 * wx * inv;
            const my = -2.0 * wy * inv;
            const mz = -2.0 * wz * inv;

            const dhr = smem.y[4 * k] + smem.dh0[4 * k];
            const dhx = smem.y[4 * k + 1] + smem.dh0[4 * k + 1];
            const dhy = smem.y[4 * k + 2] + smem.dh0[4 * k + 2];
            const dhz = smem.y[4 * k + 3] + smem.dh0[4 * k + 3];

            const b1 = qMulBwd(
                mr, mx, my, mz,
                smem.h0[4 * k] - smem.ug[4 * k],
                smem.h0[4 * k + 1] - smem.ug[4 * k + 1],
                smem.h0[4 * k + 2] - smem.ug[4 * k + 2],
                smem.h0[4 * k + 3] - smem.ug[4 * k + 3],
                dhr, dhx, dhy, dhz,
            );
            smem.dh0[4 * k] = b1.db[0];
            smem.dh0[4 * k + 1] = b1.db[1];
            smem.dh0[4 * k + 2] = b1.db[2];
            smem.dh0[4 * k + 3] = b1.db[3];
            smem.dug[4 * k] = dhr - b1.db[0];
            smem.dug[4 * k + 1] = dhx - b1.db[1];
            smem.dug[4 * k + 2] = dhy - b1.db[2];
            smem.dug[4 * k + 3] = dhz - b1.db[3];

            const d_inv = 2.0 * pv * b1.da[0] - 2.0 * wx * b1.da[1] - 2.0 * wy * b1.da[2] - 2.0 * wz * b1.da[3];
            const d_denom = -d_inv * inv * inv;
            const d_p = 2.0 * inv * b1.da[0] + 2.0 * pv * d_denom;
            const dg = 2.0 * g * d_p;
            const dwx = -2.0 * inv * b1.da[1] + 2.0 * wx * d_denom;
            const dwy = -2.0 * inv * b1.da[2] + 2.0 * wy * d_denom;
            const dwz = -2.0 * inv * b1.da[3] + 2.0 * wz * d_denom;

            smem.dug[D + k] = dg;
            smem.dug[D + QD + k] = dwx;
            smem.dug[D + 2 * QD + k] = dwy;
            smem.dug[D + 3 * QD + k] = dwz;
            G[OFF_BG0 + k] += dg;
            G[OFF_BG0 + QD + k] += dwx;
            G[OFF_BG0 + 2 * QD + k] += dwy;
            G[OFF_BG0 + 3 * QD + k] += dwz;
        }
        barSync();

        S[SCR_UG0 + t * TWO_D + tid] = smem.dug[tid];
        S[SCR_UG0 + t * TWO_D + D + tid] = smem.dug[D + tid];
        barSync();
    }

    // L0 q1d Unitary-UORO: exact rank-1 outer product dW_in_0[0..D, 0..D] += s1^T @ ub1_pre!
    if (use_uoro) {
        smem.h0[tid] = S[SCR_UA1_PRE + tid];
        const ub1_pre = S[SCR_UB1_PRE + tid];
        barSync();
        if (tid < QD) {
            const k = tid;
            const d0 = smem.dh0[4 * k];
            const d1 = smem.dh0[4 * k + 1];
            const d2 = smem.dh0[4 * k + 2];
            const d3 = smem.dh0[4 * k + 3];
            const ar = smem.h0[4 * k];
            const ax = smem.h0[4 * k + 1];
            const ay = smem.h0[4 * k + 2];
            const az = smem.h0[4 * k + 3];
            smem.y[4 * k] = d0 * ar + d1 * ax + d2 * ay + d3 * az;
            smem.y[4 * k + 1] = -d0 * ax + d1 * ar + d2 * az - d3 * ay;
            smem.y[4 * k + 2] = -d0 * ay - d1 * az + d2 * ar + d3 * ax;
            smem.y[4 * k + 3] = -d0 * az + d1 * ay - d2 * ax + d3 * ar;
        }
        barSync();
        for (0..D) |r_us| {
            const r: u32 = @intCast(r_us);
            G[OFF_WIN0 + r * D + tid] += smem.y[r] * ub1_pre;
        }
        barSync();
    }

    // ---- BACKWARD STAGE 5: Chunk-Parallel W_in_0^T + RMSNorm0 -> Embed Grad ----
    chunkGemmBwdX(W + OFF_WIN0, S + SCR_UG0, S + SCR_DH1, &smem.H1, tid, TWO_D, TWO_D);
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const x0_d = S[SCR_X0 + t * D + tid];
        const dxn0_d = S[SCR_DH1 + t * D + tid];
        const rstd0 = S[SCR_RSTD0 + t];
        const dot0 = blockSum256(x0_d * dxn0_d, &smem.red, tid);
        const dx0_d = S[SCR_X1 + t * D + tid] + rstd0 * dxn0_d - (rstd0 * rstd0 * rstd0 * INV_D * dot0) * x0_d;
        const tok: u32 = seq[t];
        G[tok * D + tid] += dx0_d;
    }
    barSync();

    // ---- REGISTER-ACCUMULATED dW EPILOGUE ----
    for (0..256) |v_us| {
        const v: u32 = @intCast(v_us);
        var acc: f32 = 0.0;
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            acc = fmaF32(S[SCR_DLOG + t * 256 + v], S[SCR_XN2 + t * D + tid], acc);
        }
        G[v * D + tid] += acc;
    }
    for (0..D) |r_us| {
        const r: u32 = @intCast(r_us);
        var acc: f32 = 0.0;
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            acc = fmaF32(S[SCR_X2 + t * D + r], S[SCR_Y1 + t * D + tid], acc);
        }
        G[OFF_WOUT1 + r * D + tid] += acc;
    }
    for (0..ROWS1) |r_us| {
        const r: u32 = @intCast(r_us);
        var acc: f32 = 0.0;
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            acc = fmaF32(S[SCR_UG1 + t * ROWS1 + r], S[SCR_XN1 + t * D + tid], acc);
        }
        G[OFF_WIN1 + r * D + tid] += acc;
    }
    for (0..D) |r_us| {
        const r: u32 = @intCast(r_us);
        var acc: f32 = 0.0;
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            acc = fmaF32(S[SCR_X1 + t * D + r], S[SCR_Y0 + t * D + tid], acc);
        }
        G[OFF_WOUT0 + r * D + tid] += acc;
    }
    for (0..TWO_D) |r_us| {
        const r: u32 = @intCast(r_us);
        var acc: f32 = 0.0;
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            acc = fmaF32(S[SCR_UG0 + t * TWO_D + r], S[SCR_XN0 + t * D + tid], acc);
        }
        G[OFF_WIN0 + r * D + tid] += acc;
    }
}

/// 3A. Global grad clip + Resolvent Adam (E_in & b_g), saving clip[e] into out_clip[e]
export fn arena_opt_radam_clip(
    W_all: [*]addrspace(.global) f32,
    G_all: [*]addrspace(.global) const f32,
    M_all: [*]addrspace(.global) f32,
    V_all: [*]addrspace(.global) f32,
    lr_arr: [*]addrspace(.global) const f32,
    out_clip: [*]addrspace(.global) f32,
    wd: f32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const lr = lr_arr[e];
    if (lr <= 0.0) {
        if (tid == 0) out_clip[e] = 0.0;
        return;
    }
    const W = W_all + @as(usize, e) * N_TOTAL;
    const G = G_all + @as(usize, e) * N_TOTAL;
    const M = M_all + @as(usize, e) * N_TOTAL;
    const V = V_all + @as(usize, e) * N_TOTAL;
    const smem = struct {
        var red: [8]f32 addrspace(.shared) = undefined;
    };
    var l_sq: f32 = 0.0;
    var idx: u32 = tid;
    while (idx < N_TOTAL) : (idx += D) {
        const g = G[idx];
        l_sq = fmaF32(g, g, l_sq);
    }
    const tot_sq = blockSum256(l_sq, &smem.red, tid);
    const clip: f32 = if (tot_sq > 1.0) rsqrtF32(tot_sq) else 1.0;
    if (tid == 0) out_clip[e] = clip;

    // Exact Spectral uP (matching mslot_model.zig): E_in -> lr / sqrt(D), b_g -> lr / sqrt(L)
    const lr_e: f32 = lr * (1.0 / 16.0);
    const lr_b: f32 = lr * 0.70710678;
    idx = tid;
    while (idx < OFF_WIN0) : (idx += D) {
        const g = G[idx] * clip;
        const mn = fmaF32(0.9, M[idx], 0.1 * g);
        const vn = fmaF32(0.999, V[idx], 0.001 * g * g);
        M[idx] = mn;
        V[idx] = vn;
        const step = mn * rsqrtF32(fmaF32(mn, mn, vn + 1.0e-8));
        W[idx] = fmaF32(-lr_e, step, W[idx] * (1.0 - lr_e * wd));
    }
    idx = OFF_BG0 + tid;
    while (idx < N_TOTAL) : (idx += D) {
        const g = G[idx] * clip;
        const mn = fmaF32(0.9, M[idx], 0.1 * g);
        const vn = fmaF32(0.999, V[idx], 0.001 * g * g);
        M[idx] = mn;
        V[idx] = vn;
        const step = mn * rsqrtF32(fmaF32(mn, mn, vn + 1.0e-8));
        W[idx] = fmaF32(-lr_b, step, W[idx] * (1.0 - lr_b * wd));
    }
}

/// 3B. Nesterov momentum + Frobenius normalize matrix (off, R x D) into X_scr[e * OPT_SCR_STRIDE]
export fn arena_opt_mat_prep(
    G_all: [*]addrspace(.global) const f32,
    M_all: [*]addrspace(.global) f32,
    X_scr: [*]addrspace(.global) f32,
    clip_arr: [*]addrspace(.global) const f32,
    off: u32,
    R: u32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const clip = clip_arr[e];
    const X = X_scr + @as(usize, e) * OPT_SCR_STRIDE;
    const n = R * D;
    if (clip <= 0.0) {
        var i: u32 = tid;
        while (i < n) : (i += D) X[i] = 0.0;
        return;
    }
    const G = G_all + @as(usize, e) * N_TOTAL + off;
    const M = M_all + @as(usize, e) * N_TOTAL + off;
    const smem = struct {
        var red: [8]f32 addrspace(.shared) = undefined;
    };
    var m_sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < n) : (i += D) {
        const g = G[i] * clip;
        const mn = fmaF32(0.95, M[i], g);
        M[i] = mn;
        const nes = fmaF32(0.95, mn, g);
        X[i] = nes;
        m_sq = fmaF32(nes, nes, m_sq);
    }
    const fsq = blockSum256(m_sq, &smem.red, tid);
    const inv_f = rsqrtF32(fsq + 1.0e-12);
    i = tid;
    while (i < n) : (i += D) X[i] *= inv_f;
}

/// 3C. Elementwise linear combine inside X_scr: dst[i] = a * dst[i] + b * src[i]
export fn arena_opt_axpby(
    X_scr: [*]addrspace(.global) f32,
    dst_off: u32,
    src_off: u32,
    a: f32,
    b: f32,
    n: u32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const base = X_scr + @as(usize, e) * OPT_SCR_STRIDE;
    const dst = base + dst_off;
    const src = base + src_off;
    var i: u32 = tid;
    while (i < n) : (i += D) dst[i] = fmaF32(a, dst[i], b * src[i]);
}

/// 3D. Apply orthogonalized Muon update to W[off..off+R*D]
export fn arena_opt_mat_apply(
    W_all: [*]addrspace(.global) f32,
    X_scr: [*]addrspace(.global) const f32,
    lr_arr: [*]addrspace(.global) const f32,
    off: u32,
    R: u32,
    lr_scale: f32,
    wd: f32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const lr = lr_arr[e];
    if (lr <= 0.0) return;
    const W = W_all + @as(usize, e) * N_TOTAL + off;
    const X = X_scr + @as(usize, e) * OPT_SCR_STRIDE;
    const lr_m = lr * lr_scale;
    const decay = 1.0 - lr_m * wd; // 1:1 locked decoupled WD (||W||_op,eq = 1/wd, matches mslot_model.zig!)
    const n = R * D;
    var i: u32 = tid;
    while (i < n) : (i += D) W[i] = fmaF32(-lr_m, X[i], W[i] * decay);
}

/// Legacy single-kernel fallback (kept so symbol exists)
export fn arena_opt_muon_radam(
    W_all: [*]addrspace(.global) f32,
    G_all: [*]addrspace(.global) const f32,
    M_all: [*]addrspace(.global) f32,
    V_all: [*]addrspace(.global) f32,
    X_scr: [*]addrspace(.global) f32,
    lr_arr: [*]addrspace(.global) const f32,
    wd: f32,
) callconv(.nvptx_kernel) void {
    _ = W_all;
    _ = G_all;
    _ = M_all;
    _ = V_all;
    _ = X_scr;
    _ = lr_arr;
    _ = wd;
}
