//! Pure-Zig Blackwell `sm_120a` Parallel 1,024/2,048-Embryo Mega-Hatchery Kernels
//! (`src/kernels_arena_sm120a.zig`).
//!
//! 1 CUDA block (64 threads, tid = 0..63) = 1 independent D=64 L=2 M=8 (39,040 params, 152.5 KB) embryo.
//! Layout matches `hxh_engine.zig` `RTRANCKP` v2 (`tight_2d = true`, P = 96) 100% byte-identically:
//!   - E_in    : off =     0, [256 x 64] = 16,384
//!   - W_in_0  : off = 16384, [128 x 64] =  8,192 (1D SO(3))
//!   - W_in_1  : off = 24576, [ 96 x 64] =  6,144 (2D Householder, rows 0..83 active)
//!   - W_out_0 : off = 30720, [ 64 x 64] =  4,096
//!   - W_out_1 : off = 34816, [ 64 x 64] =  4,096
//!   - b_g     : off = 38912, [  2 x 64] =    128
//!   - N_TOTAL = 39,040 floats (152.5 KB)

const D: u32 = 64;
const QD: u32 = 16;
const M_SLOTS: u32 = 8;
const ROWS1: u32 = 84; // D + 2*M + 4
const OFF_WIN0: u32 = 16384;
const OFF_WIN1: u32 = 24576;
const OFF_WOUT0: u32 = 30720;
const OFF_WOUT1: u32 = 34816;
const OFF_BG0: u32 = 38912;
const OFF_BG1: u32 = 38976;
const N_TOTAL: u32 = 39040;
const L2_EPS: f32 = 1.0e-6;
const RMS_EPS: f32 = 1.0e-5;
const INV_LN2: f32 = 1.4426950408889634;

// Per-embryo BPTT scratch layout for T = 128 tokens (total = 178,432 floats ~ 697 KB/embryo):
//   x0[128*64]      =  8,192 (off 0)
//   xn0[128*64]     =  8,192 (off 8192)
//   rstd0[128]      =    128 (off 16384)
//   h0_prev[128*64] =  8,192 (off 16512)
//   ug0[128*128]    = 16,384 (off 24704)
//   y0[128*64]      =  8,192 (off 41088)
//   x1[128*64]      =  8,192 (off 49280)
//   xn1[128*64]     =  8,192 (off 57472)
//   rstd1[128]      =    128 (off 65664)
//   H1_prev[128*512]= 65,536 (off 65792)  (only need H1_post; H1_prev = H1_post - a * dlt^T? Store both? No, 128*512 = 65536 is tiny!)
//   H1_post[128*512]= 65,536 (off 131328)
//   ug1[128*84]     = 10,752 (off 196864)
//   a1[128*8]       =  1,024 (off 207616)
//   q1[128*8]       =  1,024 (off 208640)
//   ars1[128]       =    128 (off 209664)
//   qrs1[128]       =    128 (off 209792)
//   kv1[128*64]     =  8,192 (off 209920)
//   y1[128*64]      =  8,192 (off 218112)
//   x2[128*64]      =  8,192 (off 226304)
//   xn2[128*64]     =  8,192 (off 234496)
//   rstd2[128]      =    128 (off 242688)
//   d_logits[128*256]=32,768 (off 242816)
//   TOTAL = 275,584 floats (~1.05 MB / embryo -> 1,024 embryos = 1.08 GB VRAM out of 32 GB!)
const SCR_X0: u32 = 0;
const SCR_XN0: u32 = 8192;
const SCR_RSTD0: u32 = 16384;
const SCR_H0P: u32 = 16512;
const SCR_UG0: u32 = 24704;
const SCR_Y0: u32 = 41088;
const SCR_X1: u32 = 49280;
const SCR_XN1: u32 = 57472;
const SCR_RSTD1: u32 = 65664;
// SCR_H1P deleted! H1_prev[t] == (t > 0 ? H1_post[t-1] : 0) -> saves 256 KB/embryo + 2x fewer H1 writes!
const SCR_H1Q: u32 = 65792;
const SCR_UG1: u32 = 131328;
const SCR_A1: u32 = 142080;
const SCR_Q1: u32 = 143104;
const SCR_ARS1: u32 = 144128;
const SCR_QRS1: u32 = 144256;
const SCR_KV1: u32 = 144384;
const SCR_Y1: u32 = 152576;
const SCR_X2: u32 = 160768;
const SCR_XN2: u32 = 168960;
const SCR_RSTD2: u32 = 177152;
const SCR_DLOG: u32 = 177280;
const SCR_STRIDE: u32 = 210048;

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

// Branchless block-wide sum/max reduction over 64 threads (2 warps) via warp shuffle + 2 unconditional barriers
inline fn blockSum64(val: f32, sbuf: [*]addrspace(.shared) f32, tid: u32) f32 {
    var v = val;
    v += shflXorF32(v, 16);
    v += shflXorF32(v, 8);
    v += shflXorF32(v, 4);
    v += shflXorF32(v, 2);
    v += shflXorF32(v, 1);
    sbuf[tid] = v;
    barSync();
    const res = sbuf[0] + sbuf[32];
    barSync();
    return res;
}

inline fn blockMax64(val: f32, sbuf: [*]addrspace(.shared) f32, tid: u32) f32 {
    var v = val;
    inline for ([5]u32{ 16, 8, 4, 2, 1 }) |m| {
        const o = shflXorF32(v, m);
        if (o > v) v = o;
    }
    sbuf[tid] = v;
    barSync();
    const res = if (sbuf[32] > sbuf[0]) sbuf[32] else sbuf[0];
    barSync();
    return res;
}

/// 1. Fast Parallel Validation BPB Kernel (1 block = 64 threads = 1 embryo)
export fn arena_eval_bpb(
    W_all: [*]addrspace(.global) const f32,
    seqs: [*]addrspace(.global) const u8, // [N_EMBRYOS * seq_stride]
    seq_stride: u32,
    eval_len: u32, // number of bytes (evals eval_len - 1 transitions)
    out_bpb: [*]addrspace(.global) f32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const W = W_all + @as(usize, e) * N_TOTAL;
    const seq = seqs + @as(usize, e) * seq_stride;

    const smem = struct {
        var red: [64]f32 addrspace(.shared) = undefined;
        var x: [64]f32 addrspace(.shared) = undefined;
        var xn: [64]f32 addrspace(.shared) = undefined;
        var h0: [64]f32 addrspace(.shared) = undefined;
        var ug: [128]f32 addrspace(.shared) = undefined;
        var y: [64]f32 addrspace(.shared) = undefined;
        var H1: [512]f32 addrspace(.shared) = undefined; // 8 x 64
        var kv: [64]f32 addrspace(.shared) = undefined;
        var a: [8]f32 addrspace(.shared) = undefined;
        var q: [8]f32 addrspace(.shared) = undefined;
        var logits: [256]f32 addrspace(.shared) = undefined;
        var wo0: [4096]f32 addrspace(.shared) = undefined;
        var wo1: [4096]f32 addrspace(.shared) = undefined;
    };

    for (0..D) |r_us| {
        const r: u32 = @intCast(r_us);
        smem.wo0[r * D + tid] = W[OFF_WOUT0 + r * D + tid];
        smem.wo1[r * D + tid] = W[OFF_WOUT1 + r * D + tid];
    }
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
        const sq0 = blockSum64(smem.x[tid] * smem.x[tid], &smem.red, tid);
        const rstd0 = rsqrtF32(sq0 * (1.0 / 64.0) + RMS_EPS);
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
        const wo0_row = @as([*]addrspace(.shared) f32, &smem.wo0) + tid * D;
        for (0..D) |c| wo0 = fmaF32(wo0_row[c], smem.h0[c], wo0);
        smem.x[tid] += wo0;
        barSync();

        // L1: RMSNorm + 2D Householder + W_out_1
        const sq1 = blockSum64(smem.x[tid] * smem.x[tid], &smem.red, tid);
        const rstd1 = rsqrtF32(sq1 * (1.0 / 64.0) + RMS_EPS);
        smem.xn[tid] = smem.x[tid] * rstd1;
        barSync();

        var u1_a: f32 = 0.0;
        const w1_r0 = W + OFF_WIN1 + tid * D;
        for (0..D) |c| u1_a = fmaF32(w1_r0[c], smem.xn[c], u1_a);
        smem.ug[tid] = u1_a;
        if (tid < 20) {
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
        const wo1_row = @as([*]addrspace(.shared) f32, &smem.wo1) + tid * D;
        for (0..D) |c| wo1 = fmaF32(wo1_row[c], smem.y[c], wo1);
        smem.x[tid] += wo1;
        barSync();

        // Final RMSNorm + 256-way logits
        const sq2 = blockSum64(smem.x[tid] * smem.x[tid], &smem.red, tid);
        const rstd2 = rsqrtF32(sq2 * (1.0 / 64.0) + RMS_EPS);
        smem.xn[tid] = smem.x[tid] * rstd2;
        barSync();

        var local_max: f32 = -1.0e30;
        for (0..4) |vi| {
            const v = tid * 4 + @as(u32, @intCast(vi));
            var lv: f32 = 0.0;
            const erow = W + v * D;
            for (0..D) |c| lv = fmaF32(erow[c], smem.xn[c], lv);
            smem.logits[v] = lv;
            if (lv > local_max) local_max = lv;
        }
        const max_l = blockMax64(local_max, &smem.red, tid);
        var local_sum: f32 = 0.0;
        for (0..4) |vi| {
            const v = tid * 4 + @as(u32, @intCast(vi));
            local_sum += expF32(smem.logits[v] - max_l);
        }
        const sum_e = blockSum64(local_sum, &smem.red, tid);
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

/// 2. Exact Analytical BPTT Forward + Backward Accumulator (T = 128 bytes per chunk)
export fn arena_bptt_accum(
    W_all: [*]addrspace(.global) const f32,
    grad_all: [*]addrspace(.global) f32,
    scr_all: [*]addrspace(.global) f32, // [N_EMBRYOS * SCR_STRIDE]
    seqs: [*]addrspace(.global) const u8, // [N_EMBRYOS * 129]
    scale: f32,
    zero_grad: u32,
    out_bpb: [*]addrspace(.global) f32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const W = W_all + @as(usize, e) * N_TOTAL;
    const G = grad_all + @as(usize, e) * N_TOTAL;
    const S = scr_all + @as(usize, e) * SCR_STRIDE;
    const seq = seqs + @as(usize, e) * 129;

    if (zero_grad != 0) {
        var idx: u32 = tid;
        while (idx < N_TOTAL) : (idx += D) G[idx] = 0.0;
        barSync();
    }

    const smem = struct {
        var red: [64]f32 addrspace(.shared) = undefined;
        var x: [64]f32 addrspace(.shared) = undefined;
        var xn: [64]f32 addrspace(.shared) = undefined;
        var h0: [64]f32 addrspace(.shared) = undefined;
        var ug: [128]f32 addrspace(.shared) = undefined;
        var y: [64]f32 addrspace(.shared) = undefined;
        var H1: [512]f32 addrspace(.shared) = undefined;
        var kv: [64]f32 addrspace(.shared) = undefined;
        var a: [8]f32 addrspace(.shared) = undefined;
        var q: [8]f32 addrspace(.shared) = undefined;
        var logits: [256]f32 addrspace(.shared) = undefined;
        var dx: [64]f32 addrspace(.shared) = undefined;
        var dxn: [64]f32 addrspace(.shared) = undefined;
        var dy: [64]f32 addrspace(.shared) = undefined;
        var dh0: [64]f32 addrspace(.shared) = undefined;
        var dH1: [512]f32 addrspace(.shared) = undefined;
        var dug: [128]f32 addrspace(.shared) = undefined;
        var ddlt: [64]f32 addrspace(.shared) = undefined;
        var dkv: [64]f32 addrspace(.shared) = undefined;
        var da: [8]f32 addrspace(.shared) = undefined;
        var dq: [8]f32 addrspace(.shared) = undefined;
        var ars: f32 addrspace(.shared) = undefined;
        var qrs: f32 addrspace(.shared) = undefined;
        // SMEM-resident W_out_0 & W_out_1 (32 KB total -> 43 KB static SMEM < 48 KB limit!)
        var wo0: [4096]f32 addrspace(.shared) = undefined;
        var wo1: [4096]f32 addrspace(.shared) = undefined;
    };

    for (0..D) |r_us| {
        const r: u32 = @intCast(r_us);
        smem.wo0[r * D + tid] = W[OFF_WOUT0 + r * D + tid];
        smem.wo1[r * D + tid] = W[OFF_WOUT1 + r * D + tid];
    }
    smem.h0[tid] = 0.0;
    smem.dh0[tid] = 0.0;
    for (0..M_SLOTS) |mi| {
        smem.H1[mi * D + tid] = 0.0;
        smem.dH1[mi * D + tid] = 0.0;
    }
    barSync();

    var loss_sum: f32 = 0.0;
    const T: u32 = 128;
    const coeff: f32 = scale * (1.0 / 128.0);

    // ---- FORWARD PASS (t = 0..127) ----
    for (0..T) |t_us| {
        const t: u32 = @intCast(t_us);
        const tok: u32 = seq[t];
        const tgt: u32 = seq[t + 1];

        const x0v = W[tok * D + tid];
        smem.x[tid] = x0v;
        S[SCR_X0 + t * D + tid] = x0v;
        barSync();

        const sq0 = blockSum64(x0v * x0v, &smem.red, tid);
        const rstd0 = rsqrtF32(sq0 * (1.0 / 64.0) + RMS_EPS);
        smem.xn[tid] = x0v * rstd0;
        S[SCR_XN0 + t * D + tid] = smem.xn[tid];
        if (tid == 0) S[SCR_RSTD0 + t] = rstd0;
        S[SCR_H0P + t * D + tid] = smem.h0[tid];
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
        S[SCR_UG0 + t * 128 + tid] = acc_u;
        S[SCR_UG0 + t * 128 + D + tid] = acc_g;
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

        var wo0: f32 = 0.0;
        const wo0_row = @as([*]addrspace(.shared) f32, &smem.wo0) + tid * D;
        for (0..D) |c| wo0 = fmaF32(wo0_row[c], smem.h0[c], wo0);
        const x1v = x0v + wo0;
        smem.x[tid] = x1v;
        S[SCR_X1 + t * D + tid] = x1v;
        barSync();

        // L1 Forward
        const sq1 = blockSum64(x1v * x1v, &smem.red, tid);
        const rstd1 = rsqrtF32(sq1 * (1.0 / 64.0) + RMS_EPS);
        smem.xn[tid] = x1v * rstd1;
        S[SCR_XN1 + t * D + tid] = smem.xn[tid];
        if (tid == 0) S[SCR_RSTD1 + t] = rstd1;
        barSync();

        var u1_a: f32 = 0.0;
        const w1_r0 = W + OFF_WIN1 + tid * D;
        for (0..D) |c| u1_a = fmaF32(w1_r0[c], smem.xn[c], u1_a);
        smem.ug[tid] = u1_a;
        S[SCR_UG1 + t * ROWS1 + tid] = u1_a;
        if (tid < 20) {
            var u1_b: f32 = 0.0;
            const w1_r1 = W + OFF_WIN1 + (D + tid) * D;
            for (0..D) |c| u1_b = fmaF32(w1_r1[c], smem.xn[c], u1_b);
            smem.ug[D + tid] = u1_b;
            S[SCR_UG1 + t * ROWS1 + D + tid] = u1_b;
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
        for (0..M_SLOTS) |mi| S[SCR_H1Q + t * 512 + mi * D + tid] = smem.H1[mi * D + tid];
        S[SCR_Y1 + t * D + tid] = smem.y[tid];

        var wo1: f32 = 0.0;
        const wo1_row = @as([*]addrspace(.shared) f32, &smem.wo1) + tid * D;
        for (0..D) |c| wo1 = fmaF32(wo1_row[c], smem.y[c], wo1);
        const x2v = x1v + wo1;
        smem.x[tid] = x2v;
        S[SCR_X2 + t * D + tid] = x2v;
        barSync();

        // Final RMSNorm + Softmax d_logits
        const sq2 = blockSum64(x2v * x2v, &smem.red, tid);
        const rstd2 = rsqrtF32(sq2 * (1.0 / 64.0) + RMS_EPS);
        smem.xn[tid] = x2v * rstd2;
        S[SCR_XN2 + t * D + tid] = smem.xn[tid];
        if (tid == 0) S[SCR_RSTD2 + t] = rstd2;
        barSync();

        var local_max: f32 = -1.0e30;
        for (0..4) |vi| {
            const v = tid * 4 + @as(u32, @intCast(vi));
            var lv: f32 = 0.0;
            const erow = W + v * D;
            for (0..D) |c| lv = fmaF32(erow[c], smem.xn[c], lv);
            smem.logits[v] = lv;
            if (lv > local_max) local_max = lv;
        }
        const max_l = blockMax64(local_max, &smem.red, tid);
        var local_sum: f32 = 0.0;
        for (0..4) |vi| {
            const v = tid * 4 + @as(u32, @intCast(vi));
            const ex = expF32(smem.logits[v] - max_l);
            smem.logits[v] = ex;
            local_sum += ex;
        }
        const sum_e = blockSum64(local_sum, &smem.red, tid);
        const inv_s = rcpF32(sum_e);
        for (0..4) |vi| {
            const v = tid * 4 + @as(u32, @intCast(vi));
            const p = smem.logits[v] * inv_s;
            const ind: f32 = if (v == tgt) 1.0 else 0.0;
            S[SCR_DLOG + t * 256 + v] = coeff * (p - ind);
        }
        if (tid == 0) {
            loss_sum -= logF32(smem.logits[tgt] * inv_s + 1.0e-30);
        }
        barSync();
    }

    if (tid == 0) {
        out_bpb[e] = loss_sum * INV_LN2 * (1.0 / 128.0);
    }

    // ---- BACKWARD PASS (t = 127 .. 0) ----
    var t_rem: u32 = T;
    while (t_rem > 0) {
        t_rem -= 1;
        const t = t_rem;

        // Output head backward: d_xn2[tid] = sum_v d_logits[v] * E[v, tid] (gE accumulated in register epilogue!)
        var dxn2_d: f32 = 0.0;
        const dl_base = S + SCR_DLOG + t * 256;
        for (0..256) |v_us| {
            const v: u32 = @intCast(v_us);
            dxn2_d = fmaF32(dl_base[v], W[v * D + tid], dxn2_d);
        }
        // RMSNorm2 backward (save dx2 in-place over SCR_X2[t] for register-accumulated gW_out_1!)
        const x2_d = S[SCR_X2 + t * D + tid];
        const rstd2 = S[SCR_RSTD2 + t];
        const dot2 = blockSum64(x2_d * dxn2_d, &smem.red, tid);
        const dx2_v = rstd2 * dxn2_d - (rstd2 * rstd2 * rstd2 * (1.0 / 64.0) * dot2) * x2_d;
        smem.dx[tid] = dx2_v;
        S[SCR_X2 + t * D + tid] = dx2_v;
        barSync();

        // ---- L1 Backward ----
        // W_out_1 backward from SMEM (gW_out_1 accumulated in register epilogue!)
        var dy1_d: f32 = 0.0;
        for (0..D) |r_us| {
            const r: u32 = @intCast(r_us);
            dy1_d = fmaF32(smem.dx[r], smem.wo1[r * D + tid], dy1_d);
        }
        smem.dy[tid] = dy1_d;
        if (tid < M_SLOTS) {
            smem.a[tid] = S[SCR_A1 + t * M_SLOTS + tid];
            smem.q[tid] = S[SCR_Q1 + t * M_SLOTS + tid];
        }
        smem.ug[tid] = S[SCR_UG1 + t * ROWS1 + tid];
        if (tid < 20) smem.ug[D + tid] = S[SCR_UG1 + t * ROWS1 + D + tid];
        smem.kv[tid] = S[SCR_KV1 + t * D + tid];
        if (tid == 0) {
            smem.ars = S[SCR_ARS1 + t];
            smem.qrs = S[SCR_QRS1 + t];
        }
        barSync();

        // 1. y = q^T H_post -> d_q[mi], dH1[mi, tid] += q[mi] * dy[tid]
        for (0..M_SLOTS) |mi| {
            const hp_v = S[SCR_H1Q + t * 512 + mi * D + tid];
            smem.dH1[mi * D + tid] = fmaF32(smem.q[mi], dy1_d, smem.dH1[mi * D + tid]);
            const dq_m = blockSum64(hp_v * dy1_d, &smem.red, tid);
            smem.dq[mi] = dq_m;
        }
        barSync();

        // 2. H_post = H_prev + a * dlt^T -> d_a[mi], d_dlt[tid]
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

        // Compute dlt[0..63] into smem.y temporarily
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
            const dh_v = smem.dH1[mi * D + tid];
            ddlt_d = fmaF32(smem.a[mi], dh_v, ddlt_d);
            const da_m = blockSum64(dh_v * smem.y[tid], &smem.red, tid);
            smem.da[mi] = da_m;
        }
        smem.ddlt[tid] = ddlt_d;
        barSync();

        // 3. dlt = qMul(bt, u - kv) -> d_bt, d_ug[0..63], d_kv[0..63]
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
        const dbr = blockSum64(l_dbr, &smem.red, tid);
        const dbx = blockSum64(l_dbx, &smem.red, tid);
        const dby = blockSum64(l_dby, &smem.red, tid);
        const dbz = blockSum64(l_dbz, &smem.red, tid);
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

        // 4. kv = a^T H_prev -> d_a += H_prev @ d_kv, dH1 += a * d_kv^T (read H_prev from H1_post[t-1]!)
        const dkv_d = smem.dkv[tid];
        for (0..M_SLOTS) |mi| {
            const hp_v: f32 = if (t > 0) S[SCR_H1Q + (t - 1) * 512 + mi * D + tid] else 0.0;
            smem.dH1[mi * D + tid] = fmaF32(smem.a[mi], dkv_d, smem.dH1[mi * D + tid]);
            const da_kv = blockSum64(hp_v * dkv_d, &smem.red, tid);
            const new_da = smem.da[mi] + da_kv;
            barSync();
            smem.da[mi] = new_da;
        }
        barSync();

        // 5. L2 norm backward for a and q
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

        // Save dug1 in-place over SCR_UG1[t] for register-accumulated gW_in_1!
        S[SCR_UG1 + t * ROWS1 + tid] = smem.dug[tid];
        if (tid < 20) S[SCR_UG1 + t * ROWS1 + D + tid] = smem.dug[D + tid];

        // W_in_1 backward (84 x 64)
        var dxn1_d: f32 = 0.0;
        for (0..ROWS1) |r_us| {
            const r: u32 = @intCast(r_us);
            dxn1_d = fmaF32(smem.dug[r], W[OFF_WIN1 + r * D + tid], dxn1_d);
        }
        // RMSNorm1 backward + add to dx (save dx1 in-place over SCR_X1[t] for register-accumulated gW_out_0!)
        const x1_d = S[SCR_X1 + t * D + tid];
        const rstd1 = S[SCR_RSTD1 + t];
        const dot1 = blockSum64(x1_d * dxn1_d, &smem.red, tid);
        const dx1_v = smem.dx[tid] + rstd1 * dxn1_d - (rstd1 * rstd1 * rstd1 * (1.0 / 64.0) * dot1) * x1_d;
        smem.dx[tid] = dx1_v;
        S[SCR_X1 + t * D + tid] = dx1_v;
        barSync();

        // ---- L0 Backward ----
        var dy0_d: f32 = 0.0;
        for (0..D) |r_us| {
            const r: u32 = @intCast(r_us);
            dy0_d = fmaF32(smem.dx[r], smem.wo0[r * D + tid], dy0_d);
        }
        smem.dy[tid] = dy0_d;
        smem.ug[tid] = S[SCR_UG0 + t * 128 + tid];
        smem.ug[D + tid] = S[SCR_UG0 + t * 128 + D + tid];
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

            const dhr = smem.dy[4 * k] + smem.dh0[4 * k];
            const dhx = smem.dy[4 * k + 1] + smem.dh0[4 * k + 1];
            const dhy = smem.dy[4 * k + 2] + smem.dh0[4 * k + 2];
            const dhz = smem.dy[4 * k + 3] + smem.dh0[4 * k + 3];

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

        // Save dug0 in-place over SCR_UG0[t] for register-accumulated gW_in_0!
        S[SCR_UG0 + t * 128 + tid] = smem.dug[tid];
        S[SCR_UG0 + t * 128 + D + tid] = smem.dug[D + tid];

        // W_in_0 backward (128 x 64)
        var dxn0_d: f32 = 0.0;
        for (0..128) |r_us| {
            const r: u32 = @intCast(r_us);
            dxn0_d = fmaF32(smem.dug[r], W[OFF_WIN0 + r * D + tid], dxn0_d);
        }
        // RMSNorm0 backward -> embed grad
        const x0_d = S[SCR_X0 + t * D + tid];
        const rstd0 = S[SCR_RSTD0 + t];
        const dot0 = blockSum64(x0_d * dxn0_d, &smem.red, tid);
        const dx0_d = smem.dx[tid] + rstd0 * dxn0_d - (rstd0 * rstd0 * rstd0 * (1.0 / 64.0) * dot0) * x0_d;
        const tok: u32 = seq[t];
        G[tok * D + tid] += dx0_d;
        barSync();
    }

    // ---- REGISTER-ACCUMULATED dW EPILOGUE (128x fewer global VRAM writes to G!) ----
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
    for (0..128) |r_us| {
        const r: u32 = @intCast(r_us);
        var acc: f32 = 0.0;
        for (0..T) |t_us| {
            const t: u32 = @intCast(t_us);
            acc = fmaF32(S[SCR_UG0 + t * 128 + r], S[SCR_XN0 + t * D + tid], acc);
        }
        G[OFF_WIN0 + r * D + tid] += acc;
    }
}

/// 3. Exact Unified Resolvent Muon (W_in/W_out) + Resolvent Adam (E_in/b_g) Optimizer Kernel!
/// Uses only 32 KB static shared memory (A[64x64] + B[64x64]) + global scratch X[128x64] per embryo.
export fn arena_opt_muon_radam(
    W_all: [*]addrspace(.global) f32,
    G_all: [*]addrspace(.global) const f32,
    M_all: [*]addrspace(.global) f32,
    V_all: [*]addrspace(.global) f32,
    X_scr: [*]addrspace(.global) f32, // [N_EMBRYOS * 16384] (X[8192] + XB[8192])
    lr_arr: [*]addrspace(.global) const f32, // per-embryo lr (already includes warmup & phi^-age!)
    wd: f32,
) callconv(.nvptx_kernel) void {
    const e = ctaidX();
    const tid = tidX();
    const W = W_all + @as(usize, e) * N_TOTAL;
    const G = G_all + @as(usize, e) * N_TOTAL;
    const M = M_all + @as(usize, e) * N_TOTAL;
    const V = V_all + @as(usize, e) * N_TOTAL;
    const X = X_scr + @as(usize, e) * 16384;
    const XB = X + 8192;
    const lr = lr_arr[e];
    if (lr <= 0.0) return;

    const smem = struct {
        var red: [64]f32 addrspace(.shared) = undefined;
        var A: [4096]f32 addrspace(.shared) = undefined; // 64 x 64 = 16 KB
        var B: [4096]f32 addrspace(.shared) = undefined; // 64 x 64 = 16 KB
    };

    // 1. Global grad norm clip (1.0)
    var l_sq: f32 = 0.0;
    var idx: u32 = tid;
    while (idx < N_TOTAL) : (idx += D) {
        const g = G[idx];
        l_sq = fmaF32(g, g, l_sq);
    }
    const tot_sq = blockSum64(l_sq, &smem.red, tid);
    const clip: f32 = if (tot_sq > 1.0) rsqrtF32(tot_sq) else 1.0;

    // 2. Resolvent Adam on E_in (0..16384) and b_g (38912..39040)
    idx = tid;
    while (idx < OFF_WIN0) : (idx += D) {
        const g = G[idx] * clip;
        const mn = fmaF32(0.9, M[idx], 0.1 * g);
        const vn = fmaF32(0.999, V[idx], 0.001 * g * g);
        M[idx] = mn;
        V[idx] = vn;
        const step = mn * rsqrtF32(fmaF32(mn, mn, vn + 1.0e-8));
        W[idx] = fmaF32(-lr, step, W[idx] * (1.0 - lr * wd));
    }
    idx = OFF_BG0 + tid;
    while (idx < N_TOTAL) : (idx += D) {
        const g = G[idx] * clip;
        const mn = fmaF32(0.9, M[idx], 0.1 * g);
        const vn = fmaF32(0.999, V[idx], 0.001 * g * g);
        M[idx] = mn;
        V[idx] = vn;
        const step = mn * rsqrtF32(fmaF32(mn, mn, vn + 1.0e-8));
        W[idx] = fmaF32(-lr, step, W[idx] * (1.0 - lr * wd));
    }
    barSync();

    // 3. Resolvent Muon on all 4 weight matrices: W_in_0(128x64), W_in_1(84x64), W_out_0(64x64), W_out_1(64x64)
    const offs = [4]u32{ OFF_WIN0, OFF_WIN1, OFF_WOUT0, OFF_WOUT1 };
    const rows = [4]u32{ 128, 84, 64, 64 };
    const lr_scales = [4]f32{
        0.2 * 11.3137085, // 0.2 * sqrt(128)
        0.2 * 9.16515139, // 0.2 * sqrt(84)
        0.2 * 8.0,        // 0.2 * sqrt(64)
        0.2 * 8.0,        // 0.2 * sqrt(64)
    };

    inline for (0..4) |mi| {
        const off = offs[mi];
        const R = rows[mi];
        const n = R * D;
        const lr_m = lr * lr_scales[mi];
        const lr_wd = lr * wd;

        // Nesterov momentum + Frobenius norm
        var m_sq: f32 = 0.0;
        var i: u32 = tid;
        while (i < n) : (i += D) {
            const g = G[off + i] * clip;
            const mn = fmaF32(0.95, M[off + i], g);
            M[off + i] = mn;
            const nes = fmaF32(0.95, mn, g);
            X[i] = nes;
            m_sq = fmaF32(nes, nes, m_sq);
        }
        const fsq = blockSum64(m_sq, &smem.red, tid);
        const inv_f = rsqrtF32(fsq + 1.0e-12);
        i = tid;
        while (i < n) : (i += D) X[i] *= inv_f;
        barSync();

        // 5 Newton-Schulz iterations
        for (0..5) |_| {
            // A[i, tid] = sum_r X[r, i] * X[r, tid]  (64 x 64)
            for (0..D) |r_i| {
                var acc: f32 = 0.0;
                for (0..R) |r| acc = fmaF32(X[r * D + r_i], X[r * D + tid], acc);
                smem.A[r_i * D + tid] = acc;
            }
            barSync();
            // B[i, tid] = -4.7750 * A[i, tid] + 2.0315 * sum_k A[i, k] * A[k, tid]
            for (0..D) |r_i| {
                var acc: f32 = 0.0;
                for (0..D) |k| acc = fmaF32(smem.A[r_i * D + k], smem.A[k * D + tid], acc);
                smem.B[r_i * D + tid] = fmaF32(-4.7750, smem.A[r_i * D + tid], 2.0315 * acc);
            }
            barSync();
            // XB[r, tid] = sum_k X[r, k] * B[k, tid]
            for (0..R) |r| {
                var acc: f32 = 0.0;
                for (0..D) |k| acc = fmaF32(X[r * D + k], smem.B[k * D + tid], acc);
                XB[r * D + tid] = acc;
            }
            barSync();
            i = tid;
            while (i < n) : (i += D) X[i] = fmaF32(3.4445, X[i], XB[i]);
            barSync();
        }

        // Apply orthogonalized update
        i = tid;
        while (i < n) : (i += D) {
            W[off + i] = fmaF32(-lr_m, X[i], W[off + i] * (1.0 - lr_wd));
        }
        barSync();
    }
}
