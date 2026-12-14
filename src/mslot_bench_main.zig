//! Uniform `M`-Slot Householder Resolvent (`H in R^{M x D}`) — FP64 Proof + 6-Probe Suite (`src/mslot_bench_main.zig`).
//!
//! Single unified equation on every layer (reduces identically to 1D Householder at `M = 1`):
//!   `x_n = rmsNorm(x)`
//!   `u [D], a_raw [M], q_raw [M], g_raw [1] = W_in * x_n`
//!   `a = a_raw / ||a_raw||_2`, `q = q_raw / ||q_raw||_2`, `beta = 2g^2 / (1 + g^2)`
//!   `H = H + beta * a * (u - a^T H)^T`
//!   `y = q^T H`
//!   `x = x + W_out * y`

const std = @import("std");
const mg = @import("model_gpu.zig");
const mm = @import("mslot_model.zig");
const cu = mg.cu;

const mslot_cubin = @embedFile("mslot_sm120a_cubin");
const print = std.debug.print;
const C_CHUNK: u32 = 32;
const L2_EPS_F64: f64 = 1.0e-6;

const MslotKernels = struct {
    cmod: cu.CUmodule = null,
    prep_fwd: cu.CUfunction = null,
    build_T_inv_and_QA: cu.CUfunction = null,
    scale_sub_f32: cu.CUfunction = null,
    bwd_chunk_mats: cu.CUfunction = null,
    prep_bwd: cu.CUfunction = null,
    sum_add_scalar: cu.CUfunction = null,

    fn init() MslotKernels {
        var self = MslotKernels{};
        cu.checkCu(cu.cuModuleLoadData(&self.cmod, mslot_cubin.ptr), "load mslot cubin");
        cu.checkCu(cu.cuModuleGetFunction(&self.prep_fwd, self.cmod, "mslot_prep_fwd"), "get prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.build_T_inv_and_QA, self.cmod, "mslot_build_T_inv_and_QA"), "get build_T_inv_and_QA");
        cu.checkCu(cu.cuModuleGetFunction(&self.scale_sub_f32, self.cmod, "mslot_scale_sub_f32"), "get scale_sub_f32");
        cu.checkCu(cu.cuModuleGetFunction(&self.bwd_chunk_mats, self.cmod, "mslot_bwd_chunk_mats"), "get bwd_chunk_mats");
        cu.checkCu(cu.cuModuleGetFunction(&self.prep_bwd, self.cmod, "mslot_prep_bwd"), "get prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.sum_add_scalar, self.cmod, "mslot_sum_add_scalar"), "get sum_add_scalar");
        return self;
    }
};

const MslotLayout = struct {
    D: u32,
    L: u32,
    M: u32,
    alt_1d: bool,
    P: u32, // max(2*D, D + 2*M + 8) when alt_1d, else D + 2*M + 8
    len_E: usize,
    len_W_in: usize,
    len_W_out: usize,
    len_b_g: usize,
    base_W_in: usize,
    base_W_out: usize,
    n_decay: usize,
    n_total: usize,

    fn compute(D: u32, L: u32, M: u32, alt_1d: bool) MslotLayout {
        const d: usize = D;
        const l: usize = L;
        const P_m: u32 = D + 2 * M + 8;
        const P: u32 = if (alt_1d) @max(2 * D, P_m) else P_m;
        const len_E = 256 * d;
        const len_W_in = @as(usize, P) * d;
        const len_W_out = d * d;
        const len_b_g: usize = if (alt_1d) d else 1;
        const base_W_in = len_E;
        const base_W_out = base_W_in + l * len_W_in;
        const n_decay = base_W_out + l * len_W_out;
        const n_total = n_decay + l * len_b_g;
        return .{
            .D = D,
            .L = L,
            .M = M,
            .alt_1d = alt_1d,
            .P = P,
            .len_E = len_E,
            .len_W_in = len_W_in,
            .len_W_out = len_W_out,
            .len_b_g = len_b_g,
            .base_W_in = base_W_in,
            .base_W_out = base_W_out,
            .n_decay = n_decay,
            .n_total = n_total,
        };
    }

    inline fn is1d(self: MslotLayout, layer: usize) bool {
        return self.alt_1d and ((layer & 1) == 0);
    }
    inline fn offE(_: MslotLayout) usize {
        return 0;
    }
    inline fn offWIn(self: MslotLayout, layer: usize) usize {
        return self.base_W_in + layer * self.len_W_in;
    }
    inline fn offWOut(self: MslotLayout, layer: usize) usize {
        return self.base_W_out + layer * self.len_W_out;
    }
    inline fn offBG(self: MslotLayout, layer: usize) usize {
        return self.n_decay + layer * self.len_b_g;
    }
};

fn initMslotWeights(params: []f32, lay: MslotLayout, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const d_f: f64 = @floatFromInt(lay.D);
    const l_f: f64 = @floatFromInt(lay.L);
    const std_e = 1.0 / @sqrt(d_f);
    const std_u = 1.0 / @sqrt(d_f);
    const std_out = 1.0 / @sqrt(2.0 * l_f * d_f);

    for (params[lay.offE()..][0..lay.len_E]) |*p| p.* = @floatCast(rng.floatNorm(f64) * std_e);
    const d_usz: usize = lay.D;
    const denom_d: f64 = @floatFromInt(@max(@as(usize, 1), d_usz - 1));
    for (0..lay.L) |l| {
        const win = params[lay.offWIn(l)..][0..lay.len_W_in];
        @memset(win, 0.0);
        const bg = params[lay.offBG(l)..][0..lay.len_b_g];
        @memset(bg, 0.0);
        if (lay.is1d(l)) {
            for (0..d_usz) |d| {
                const frac = @as(f64, @floatFromInt(d)) / denom_d;
                bg[d] = @floatCast(0.02 * std.math.pow(f64, 100.0, frac));
            }
            for (0..d_usz) |row| {
                for (0..d_usz) |col| win[row * d_usz + col] = @floatCast(rng.floatNorm(f64) * std_u);
            }
            for (0..d_usz) |row| {
                const std_g = 0.25 * @as(f64, bg[row]) * std_u;
                for (0..d_usz) |col| win[(d_usz + row) * d_usz + col] = @floatCast(rng.floatNorm(f64) * std_g);
            }
        } else {
            const rows_active: usize = lay.D + 2 * lay.M + 1;
            for (0..rows_active * d_usz) |i| {
                win[i] = @floatCast(rng.floatNorm(f64) * std_u);
            }
            bg[0] = 1.0; // b_g = 1.0 -> beta = 1.0
        }
        const wout = params[lay.offWOut(l)..][0..lay.len_W_out];
        for (wout) |*p| p.* = @floatCast(rng.floatNorm(f64) * std_out);
    }
}

/// Exact IEEE-FP64 CPU forward (for finite-difference gradient verification).
fn cpuRefForwardFp64(
    gpa: std.mem.Allocator,
    lay: MslotLayout,
    params: []const f64,
    seq: []const i16,
    tgt: []const i32,
    B: u32,
    C: u32,
) !f64 {
    const D: usize = lay.D;
    const L: usize = lay.L;
    const M: usize = lay.M;
    const P: usize = lay.P;
    const T: usize = @as(usize, B) * @as(usize, C);
    const inv_d = 1.0 / @as(f64, @floatFromInt(D));

    const X = try gpa.alloc(f64, T * D);
    defer gpa.free(X);
    const Xn = try gpa.alloc(f64, T * D);
    defer gpa.free(Xn);
    const H = try gpa.alloc(f64, M * D);
    defer gpa.free(H);
    const u = try gpa.alloc(f64, D);
    defer gpa.free(u);
    const a = try gpa.alloc(f64, M);
    defer gpa.free(a);
    const q = try gpa.alloc(f64, M);
    defer gpa.free(q);
    const ah = try gpa.alloc(f64, D);
    defer gpa.free(ah);
    const y = try gpa.alloc(f64, D);
    defer gpa.free(y);

    const E = params[lay.offE()..][0..lay.len_E];
    for (0..T) |t| {
        const s: usize = @intCast(seq[t]);
        @memcpy(X[t * D ..][0..D], E[s * D ..][0..D]);
    }

    for (0..L) |l| {
        const W_in = params[lay.offWIn(l)..][0..lay.len_W_in];
        const W_out = params[lay.offWOut(l)..][0..lay.len_W_out];
        const bg_slice = params[lay.offBG(l)..][0..lay.len_b_g];

        for (0..T) |t| {
            var sq: f64 = 0.0;
            for (0..D) |d| sq += X[t * D + d] * X[t * D + d];
            const r = 1.0 / @sqrt(sq * inv_d + mg.RMS_EPS_F64);
            for (0..D) |d| Xn[t * D + d] = X[t * D + d] * r;
        }

        if (lay.is1d(l)) {
            for (0..B) |bi| {
                @memset(ah, 0.0); // reuse `ah` as 1D state `h [D]`
                for (0..C) |ti| {
                    const t = bi * C + ti;
                    const xn = Xn[t * D ..][0..D];
                    for (0..D) |d| {
                        var u_v: f64 = 0.0;
                        var g_v: f64 = bg_slice[d];
                        for (0..D) |c| {
                            u_v += W_in[d * D + c] * xn[c];
                            g_v += W_in[(D + d) * D + c] * xn[c];
                        }
                        const g2 = g_v * g_v;
                        ah[d] = ((1.0 - g2) * ah[d] + 2.0 * g2 * u_v) / (1.0 + g2);
                    }
                    for (0..D) |r| {
                        var acc: f64 = 0.0;
                        for (0..D) |c| acc += W_out[r * D + c] * ah[c];
                        X[t * D + r] += acc;
                    }
                }
            }
            continue;
        }
        const bg = bg_slice[0];

        for (0..B) |bi| {
            @memset(H, 0.0);
            for (0..C) |ti| {
                const t = bi * C + ti;
                const xn = Xn[t * D ..][0..D];
                for (0..D) |r| {
                    var acc: f64 = 0.0;
                    for (0..D) |c| acc += W_in[r * D + c] * xn[c];
                    u[r] = acc;
                }
                var a_sq: f64 = 0.0;
                for (0..M) |m| {
                    var acc: f64 = 0.0;
                    for (0..D) |c| acc += W_in[(D + m) * D + c] * xn[c];
                    a[m] = acc;
                    a_sq += acc * acc;
                }
                const a_rs = 1.0 / @sqrt(a_sq + L2_EPS_F64);
                for (0..M) |m| a[m] *= a_rs;

                var q_sq: f64 = 0.0;
                for (0..M) |m| {
                    var acc: f64 = 0.0;
                    for (0..D) |c| acc += W_in[(D + M + m) * D + c] * xn[c];
                    q[m] = acc;
                    q_sq += acc * acc;
                }
                const q_rs = 1.0 / @sqrt(q_sq + L2_EPS_F64);
                for (0..M) |m| q[m] *= q_rs;

                var g_raw: f64 = 0.0;
                for (0..D) |c| g_raw += W_in[(D + 2 * M) * D + c] * xn[c];
                const g = g_raw + bg;
                const beta = (2.0 * g * g) / (1.0 + g * g);

                // `ah = a^T H`, `H += beta * a * (u - ah)^T`, `y = q^T H`
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    for (0..M) |m| acc += a[m] * H[m * D + d];
                    ah[d] = acc;
                }
                for (0..M) |m| {
                    const ba = beta * a[m];
                    for (0..D) |d| H[m * D + d] += ba * (u[d] - ah[d]);
                }
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    for (0..M) |m| acc += q[m] * H[m * D + d];
                    y[d] = acc;
                }

                // `X[t] += W_out * y`
                for (0..D) |r| {
                    var acc: f64 = 0.0;
                    for (0..D) |c| acc += W_out[r * D + c] * y[c];
                    X[t * D + r] += acc;
                }
                _ = P;
            }
        }
    }

    var sum_loss: f64 = 0.0;
    var scores: [256]f64 = undefined;
    for (0..T) |t| {
        const y_t = tgt[t];
        if (y_t < 0 or y_t >= 256) continue;
        var sq: f64 = 0.0;
        for (0..D) |d| sq += X[t * D + d] * X[t * D + d];
        const r = 1.0 / @sqrt(sq * inv_d + mg.RMS_EPS_F64);
        var mx: f64 = -1.0e30;
        for (0..256) |v| {
            var acc: f64 = 0.0;
            for (0..D) |d| acc += E[v * D + d] * (X[t * D + d] * r);
            scores[v] = acc;
            if (acc > mx) mx = acc;
        }
        var es: f64 = 0.0;
        for (0..256) |v| es += @exp(scores[v] - mx);
        sum_loss += (mx - scores[@intCast(y_t)]) + @log(es);
    }
    return sum_loss;
}

const MslotGpuModel = struct {
    lay: MslotLayout,
    d_W_f32: cu.CUdeviceptr,
    d_W_bf16: cu.CUdeviceptr,
    d_grad_f32: cu.CUdeviceptr,
    d_m_f32: cu.CUdeviceptr,
    d_v_f32: cu.CUdeviceptr,
    d_partial_sq: cu.CUdeviceptr,
    d_scale_norm: cu.CUdeviceptr,
    opt_step: u64 = 0,

    fn init(eng: *mg.GpuEngineV6, gpa: std.mem.Allocator, D: u32, L: u32, M: u32, alt_1d: bool, seed: u64) !MslotGpuModel {
        const lay = MslotLayout.compute(D, L, M, alt_1d);
        const d_W_bf16 = eng.perm_arena.alloc(lay.n_decay * @sizeOf(u16));
        const d_W_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32));
        const d_grad_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32));
        const d_m_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32));
        const d_v_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32));
        const d_partial_sq = eng.perm_arena.alloc(256 * @sizeOf(f32));
        const d_scale_norm = eng.perm_arena.alloc(8 * @sizeOf(f32));

        const host_w = try gpa.alloc(f32, lay.n_total);
        defer gpa.free(host_w);
        initMslotWeights(host_w, lay, seed);

        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_W_f32, host_w.ptr, lay.n_total * @sizeOf(f32), eng.stream), "up W");
        cu.checkCu(cu.cuMemsetD32Async(d_grad_f32, 0, lay.n_total, eng.stream), "z grad");
        cu.checkCu(cu.cuMemsetD32Async(d_m_f32, 0, lay.n_total, eng.stream), "z m");
        cu.checkCu(cu.cuMemsetD32Async(d_v_f32, 0, lay.n_total, eng.stream), "z v");
        cu.checkCu(cu.cuMemsetD32Async(d_scale_norm, 0, 8, eng.stream), "z sn");

        const self = MslotGpuModel{
            .lay = lay,
            .d_W_f32 = d_W_f32,
            .d_W_bf16 = d_W_bf16,
            .d_grad_f32 = d_grad_f32,
            .d_m_f32 = d_m_f32,
            .d_v_f32 = d_v_f32,
            .d_partial_sq = d_partial_sq,
            .d_scale_norm = d_scale_norm,
        };
        var src = d_W_f32;
        var dst = d_W_bf16;
        var n_u32: u32 = @intCast(lay.n_decay);
        var args = [_]*anyopaque{ @ptrCast(&src), @ptrCast(&dst), @ptrCast(&n_u32) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (n_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "f32_to_bf16");
        eng.sync();
        return self;
    }

    inline fn ptrWF32(self: *const MslotGpuModel, off: usize) cu.CUdeviceptr {
        return self.d_W_f32 + off * @sizeOf(f32);
    }
    inline fn ptrWBf16(self: *const MslotGpuModel, off: usize) cu.CUdeviceptr {
        return self.d_W_bf16 + off * @sizeOf(u16);
    }
    inline fn ptrGradF32(self: *const MslotGpuModel, off: usize) cu.CUdeviceptr {
        return self.d_grad_f32 + off * @sizeOf(f32);
    }

    fn zeroGrads(self: *const MslotGpuModel, eng: *const mg.GpuEngineV6) void {
        cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, self.lay.n_total, eng.stream), "zeroGrads");
    }

    fn forwardBackward(
        self: *const MslotGpuModel,
        eng: *mg.GpuEngineV6,
        mk: *const MslotKernels,
        seq: []const i16,
        tgt: []const i32,
        B: u32,
        C: u32,
        do_backward: bool,
        d_loss_out: cu.CUdeviceptr,
        d_scores_copy_opt: ?cu.CUdeviceptr,
    ) void {
        std.debug.assert((C % C_CHUNK) == 0);
        const D = self.lay.D;
        const L = self.lay.L;
        const M = self.lay.M;
        const P = self.lay.P;
        const T: u32 = B * C;
        const n_ch: u32 = C / C_CHUNK;
        const NC: u32 = B * n_ch;
        const t_usz: usize = T;
        const d_usz: usize = D;
        const m_usz: usize = M;
        const p_usz: usize = P;
        const l_usz: usize = L;
        const nc_usz: usize = NC;

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_seq = eng.work_arena.alloc(t_usz * @sizeOf(i16));
        const d_tgt = eng.work_arena.alloc(t_usz * @sizeOf(i32));
        if (t_usz <= mg.DMA_MAX_TOKS) {
            const dma = eng.acquireDmaSlot(t_usz);
            @memcpy(dma.seq, seq);
            @memcpy(dma.tgt, tgt);
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, dma.seq.ptr, t_usz * @sizeOf(i16), eng.stream), "dma seq");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, dma.tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "dma tgt");
            eng.recordDmaSlot(dma.slot);
        } else {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, seq.ptr, t_usz * @sizeOf(i16), eng.stream), "up seq");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "up tgt");
        }

        const td_f32 = t_usz * d_usz * @sizeOf(f32);
        const td_bf16 = t_usz * d_usz * @sizeOf(u16);
        const tm_f32 = t_usz * m_usz * @sizeOf(f32);
        const tp_f32 = t_usz * p_usz * @sizeOf(f32);
        const t_f32 = t_usz * @sizeOf(f32);
        const nc_mat = nc_usz * 1024 * @sizeOf(f32);
        const nc_md = nc_usz * m_usz * d_usz * @sizeOf(f32);

        const d_X = eng.work_arena.alloc((l_usz + 1) * td_f32);
        const d_Xn = eng.work_arena.alloc((l_usz + 1) * td_bf16);
        const d_rstd = eng.work_arena.alloc((l_usz + 1) * t_f32);
        const d_P_tmp = eng.work_arena.alloc(tp_f32);
        const d_U = eng.work_arena.alloc(l_usz * td_f32);
        const d_A = eng.work_arena.alloc(l_usz * tm_f32);
        const d_Q = eng.work_arena.alloc(l_usz * tm_f32);
        const d_beta = eng.work_arena.alloc(l_usz * t_f32);
        const d_g = eng.work_arena.alloc(l_usz * t_f32);
        const d_a_rs = eng.work_arena.alloc(l_usz * t_f32);
        const d_q_rs = eng.work_arena.alloc(l_usz * t_f32);
        const d_T_inv = eng.work_arena.alloc(l_usz * nc_mat);
        const d_QA_tril = eng.work_arena.alloc(l_usz * nc_mat);
        const d_AA_strict = eng.work_arena.alloc(l_usz * nc_mat);
        const d_H_hist = eng.work_arena.alloc(l_usz * nc_md); // H_0 at start of each chunk
        const d_AH0 = eng.work_arena.alloc(l_usz * td_f32);
        const d_W_eff = eng.work_arena.alloc(l_usz * td_f32);
        const d_Y_bf16 = eng.work_arena.alloc(l_usz * td_bf16);
        const d_UG_1d = eng.work_arena.alloc(l_usz * t_usz * 2 * d_usz * @sizeOf(f32));
        const d_H1d_f32 = eng.work_arena.alloc(l_usz * td_f32);
        const d_h1d_st = eng.work_arena.alloc(@as(usize, B) * d_usz * @sizeOf(f32));
        const d_h1d_z = eng.work_arena.alloc(@as(usize, B) * d_usz * @sizeOf(f32));
        const chunk_subtiles: u32 = if (C <= 256) 8 else 4;
        const n_tc: u32 = (C + chunk_subtiles * 32 - 1) / (chunk_subtiles * 32);
        const chunk_buf_bytes = @as(usize, B) * @as(usize, n_tc) * d_usz * @sizeOf(f32);
        const d_cA = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
        const d_cB = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
        const d_cIn = if (n_tc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
        const d_B_rhs = eng.work_arena.alloc(td_f32);
        const d_Y_f32 = eng.work_arena.alloc(td_f32);
        const d_proj = eng.work_arena.alloc(td_f32);
        const d_scores = eng.work_arena.alloc(t_usz * 256 * @sizeOf(f32));
        const d_dScores = if (do_backward) eng.work_arena.alloc(t_usz * 256 * @sizeOf(u16)) else 0;

        // 1. Embed + RMSNorm(0)
        {
            var p_e = self.ptrWF32(self.lay.offE());
            var p_s = d_seq;
            var p_x = d_X;
            var p_xn = d_Xn;
            var p_rs = d_rstd;
            var p_t = T;
            var p_d = D;
            var args = [_]*anyopaque{ @ptrCast(&p_e), @ptrCast(&p_s), @ptrCast(&p_x), @ptrCast(&p_xn), @ptrCast(&p_rs), @ptrCast(&p_t), @ptrCast(&p_d) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.embed_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "emb_rms");
        }

        // 2. Layers 0 .. L-1
        const md_bytes = m_usz * d_usz * @sizeOf(f32);
        const c32_d_bytes = 32 * d_usz * @sizeOf(f32);
        const c32_m_bytes = 32 * m_usz * @sizeOf(f32);
        const c32_c32_bytes = 1024 * @sizeOf(f32);

        for (0..l_usz) |l| {
            const d_X_l = d_X + l * td_f32;
            const d_X_next = d_X + (l + 1) * td_f32;
            const d_Xn_l = d_Xn + l * td_bf16;
            const d_Xn_next = d_Xn + (l + 1) * td_bf16;
            const d_rstd_next = d_rstd + (l + 1) * t_f32;
            const d_U_l = d_U + l * td_f32;
            const d_A_l = d_A + l * tm_f32;
            const d_Q_l = d_Q + l * tm_f32;
            const d_beta_l = d_beta + l * t_f32;
            const d_g_l = d_g + l * t_f32;
            const d_ars_l = d_a_rs + l * t_f32;
            const d_qrs_l = d_q_rs + l * t_f32;
            const d_Ti_l = d_T_inv + l * nc_mat;
            const d_QA_l = d_QA_tril + l * nc_mat;
            const d_AA_l = d_AA_strict + l * nc_mat;
            const d_H_l = d_H_hist + l * nc_md;
            const d_AH0_l = d_AH0 + l * td_f32;
            const d_W_l = d_W_eff + l * td_f32;
            const d_Yb_l = d_Y_bf16 + l * td_bf16;

            if (self.lay.is1d(l)) {
                const d_UG_l = d_UG_1d + l * t_usz * 2 * d_usz * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + l * td_f32;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l));
                cu.checkCu(cu.cuMemsetD32Async(d_h1d_st, 0, @as(usize, B) * d_usz, eng.stream), "z h1d");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 2 * D, D, 1.0, d_Xn_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_UG_l, cu.CUDA_R_32F);
                const n_dtiles: u32 = D / 32;
                if (n_tc > 1) {
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var ps = d_seq;
                        var pca = d_cA;
                        var pcb = d_cB;
                        var pb = B;
                        var pc = C;
                        var pd = D;
                        var pcs = chunk_subtiles;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&ps), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_fp1");
                    }
                    {
                        var pca = d_cA;
                        var pcb = d_cB;
                        var phs = d_h1d_st;
                        var pcin = d_cIn;
                        var pb = B;
                        var pd = D;
                        var pntc = n_tc;
                        var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&pb), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_fic");
                    }
                }
                {
                    var pug = d_UG_l;
                    var pbg = d_bg_l;
                    var ps = d_seq;
                    var phs = d_h1d_st;
                    var pcin = d_cIn;
                    var phf = d_H1_l;
                    var phb = d_Yb_l;
                    var pb = B;
                    var pc = C;
                    var pd = D;
                    var pcs = chunk_subtiles;
                    var puse: u32 = if (n_tc > 1) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&ps), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs), @ptrCast(&puse) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_fem");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_Yb_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
                {
                    var pxp = d_X_l;
                    var ppr = d_proj;
                    var pxn = d_X_next;
                    var pxnb = d_Xn_next;
                    var prsn = d_rstd_next;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_res");
                }
                continue;
            }

            // `P_tmp = Xn_l * W_in^T` (BF16 Tensor Cores)
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P, D, 1.0, d_Xn_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l)), cu.CUDA_R_16BF, 0.0, d_P_tmp, cu.CUDA_R_32F);

            // Split + L2 norm A, Q + compute beta
            {
                var p_p = d_P_tmp;
                var p_bg = self.ptrWF32(self.lay.offBG(l));
                var p_u = d_U_l;
                var p_a = d_A_l;
                var p_q = d_Q_l;
                var p_b = d_beta_l;
                var p_g = d_g_l;
                var p_ar = d_ars_l;
                var p_qr = d_qrs_l;
                var p_asc: cu.CUdeviceptr = 0;
                var p_usc: cu.CUdeviceptr = 0;
                var p_t = T;
                var p_d = D;
                var p_m = M;
                var p_P = P;
                var p_es: u32 = 0;
                var args = [_]*anyopaque{ @ptrCast(&p_p), @ptrCast(&p_bg), @ptrCast(&p_u), @ptrCast(&p_a), @ptrCast(&p_q), @ptrCast(&p_b), @ptrCast(&p_g), @ptrCast(&p_ar), @ptrCast(&p_qr), @ptrCast(&p_asc), @ptrCast(&p_usc), @ptrCast(&p_t), @ptrCast(&p_d), @ptrCast(&p_m), @ptrCast(&p_P), @ptrCast(&p_es) };
                cu.checkCu(cu.cuLaunchKernel(mk.prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "prep_fwd");
            }

            // Build `T_inv`, `QA_tril`, `AA_strict` for all NC chunks in parallel
            {
                var p_a = d_A_l;
                var p_q = d_Q_l;
                var p_b = d_beta_l;
                var p_ti = d_Ti_l;
                var p_qa = d_QA_l;
                var p_aa = d_AA_l;
                var p_nc = NC;
                var p_m = M;
                var args = [_]*anyopaque{ @ptrCast(&p_a), @ptrCast(&p_q), @ptrCast(&p_b), @ptrCast(&p_ti), @ptrCast(&p_qa), @ptrCast(&p_aa), @ptrCast(&p_nc), @ptrCast(&p_m) };
                cu.checkCu(cu.cuLaunchKernel(mk.build_T_inv_and_QA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "build_T_inv");
            }

            // Chunk recurrence over `ci = 0 .. n_ch - 1` (across all B sequences)
            for (0..B) |bi| {
                for (0..n_ch) |ci| {
                    const ch_idx = bi * n_ch + ci;
                    const d_H_cur = d_H_l + ch_idx * md_bytes;
                    if (ci == 0) {
                        cu.checkCu(cu.cuMemsetD32Async(d_H_cur, 0, m_usz * d_usz, eng.stream), "z H0");
                    }
                    const d_A_ch = d_A_l + ch_idx * c32_m_bytes;
                    const d_Q_ch = d_Q_l + ch_idx * c32_m_bytes;
                    const d_U_ch = d_U_l + ch_idx * c32_d_bytes;
                    const d_AH0_ch = d_AH0_l + ch_idx * c32_d_bytes;
                    const d_B_ch = d_B_rhs + ch_idx * c32_d_bytes;
                    const d_W_ch = d_W_l + ch_idx * c32_d_bytes;
                    const d_Y_ch = d_Y_f32 + ch_idx * c32_d_bytes;
                    const d_Ti_ch = d_Ti_l + ch_idx * c32_c32_bytes;
                    const d_QA_ch = d_QA_l + ch_idx * c32_c32_bytes;
                    const d_beta_ch = d_beta_l + ch_idx * 32 * @sizeOf(f32);

                    // `AH0 = A_ch * H_cur` ([32, M] x [M, D])
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_ch, cu.CUDA_R_32F, d_H_cur, cu.CUDA_R_32F, 0.0, d_AH0_ch, cu.CUDA_R_32F);
                    // `B_rhs = diag(beta) * (U_ch - AH0)`
                    {
                        var pa = d_U_ch;
                        var pb = d_AH0_ch;
                        var pbt = d_beta_ch;
                        var po = d_B_ch;
                        var pt: u32 = 32;
                        var pd = D;
                        var psub: u32 = 1;
                        var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&psub) };
                        cu.checkCu(cu.cuLaunchKernel(mk.scale_sub_f32, (32 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "rhs");
                    }
                    // `W_ch = T_inv * B_rhs` ([32, 32] x [32, D])
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_Ti_ch, cu.CUDA_R_32F, d_B_ch, cu.CUDA_R_32F, 0.0, d_W_ch, cu.CUDA_R_32F);
                    // `Y_ch = Q_ch * H_cur + QA_tril * W_ch`
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_Q_ch, cu.CUDA_R_32F, d_H_cur, cu.CUDA_R_32F, 0.0, d_Y_ch, cu.CUDA_R_32F);
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_ch, cu.CUDA_R_32F, d_W_ch, cu.CUDA_R_32F, 1.0, d_Y_ch, cu.CUDA_R_32F);
                    // Next chunk `H_next = H_cur + A_ch^T * W_ch`
                    if (ci + 1 < n_ch) {
                        const d_H_next = d_H_l + (ch_idx + 1) * md_bytes;
                        cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_next, d_H_cur, md_bytes, eng.stream), "cp H");
                        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_A_ch, cu.CUDA_R_32F, d_W_ch, cu.CUDA_R_32F, 1.0, d_H_next, cu.CUDA_R_32F);
                    }
                }
            }

            // Convert `Y_f32 -> Y_bf16`, `proj = Y_bf16 * W_out^T`, `X_next = X_l + proj`, `Xn_next = rmsNorm(X_next)`
            {
                var ps = d_Y_f32;
                var pd = d_Yb_l;
                var pn: u32 = T * D;
                var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pn) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (pn + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "Y bf16");
            }
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, 1.0, d_Yb_l, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l)), cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
            {
                var pxp = d_X_l;
                var ppr = d_proj;
                var pxn = d_X_next;
                var pxnb = d_Xn_next;
                var prsn = d_rstd_next;
                var pt = T;
                var pd = D;
                var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "res_rms");
            }
        }

        // 3. Logits `scores = Xn_L * E^T` + Softmax CE
        const d_X_L = d_X + l_usz * td_f32;
        const d_Xn_L = d_Xn + l_usz * td_bf16;
        const d_rstd_L = d_rstd + l_usz * t_f32;
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 256, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offE()), cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        if (d_scores_copy_opt) |d_dst| {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_dst, d_scores, t_usz * 256 * @sizeOf(f32), eng.stream), "cp scores");
        }
        {
            var psc = d_scores;
            var ptg = d_tgt;
            var pls = d_loss_out;
            var pds = d_dScores;
            var pt = T;
            var pcg: u32 = if (do_backward) 1 else 0;
            var args = [_]*anyopaque{ @ptrCast(&psc), @ptrCast(&ptg), @ptrCast(&pls), @ptrCast(&pds), @ptrCast(&pt), @ptrCast(&pcg) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.softmax_ce_fwd_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "ce");
        }

        if (!do_backward) return;

        // 4. Backward Pass
        const d_dX = eng.work_arena.alloc(td_f32);
        const d_dX_bf16 = eng.work_arena.alloc(td_bf16);
        const d_dXn = eng.work_arena.alloc(td_f32);
        const d_dY = eng.work_arena.alloc(td_f32);
        const d_dW = eng.work_arena.alloc(td_f32);
        const d_dB = eng.work_arena.alloc(td_f32);
        const d_dU = eng.work_arena.alloc(td_f32);
        const d_dA = eng.work_arena.alloc(tm_f32);
        const d_dQ = eng.work_arena.alloc(tm_f32);
        const d_dH_cur = eng.work_arena.alloc(md_bytes);
        const d_dT_sc = eng.work_arena.alloc(nc_mat);
        const d_dQA = eng.work_arena.alloc(nc_mat);
        const d_dbeta = eng.work_arena.alloc(t_f32);
        const d_dg = eng.work_arena.alloc(t_f32);
        const d_dP_bf16 = eng.work_arena.alloc(t_usz * p_usz * @sizeOf(u16));
        const d_db_part_1d = eng.work_arena.alloc(chunk_buf_bytes);
        cu.checkCu(cu.cuMemsetD32Async(d_h1d_z, 0, @as(usize, B) * d_usz, eng.stream), "z h1d_z");
        const e_chunk: u32 = 128;
        const n_ech: u32 = (T + e_chunk - 1) / e_chunk;
        const d_de_part = eng.work_arena.alloc(@as(usize, n_ech) * 256 * d_usz * @sizeOf(f32));

        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 256, D, T, 1.0, d_dScores, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offE()), cu.CUDA_R_32F);
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 256, 1.0, d_dScores, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offE()), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
        {
            var pdxn = d_dXn;
            var px = d_X_L;
            var prs = d_rstd_L;
            var pdx = d_dX;
            var pdxb = d_dX_bf16;
            var pt = T;
            var pd = D;
            var padd: u32 = 0;
            var pebf: u32 = 1;
            var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd_top");
        }

        var l_rev: usize = l_usz;
        while (l_rev > 0) {
            l_rev -= 1;
            const d_X_l = d_X + l_rev * td_f32;
            const d_Xn_l = d_Xn + l_rev * td_bf16;
            const d_rstd_l = d_rstd + l_rev * t_f32;
            const d_U_l = d_U + l_rev * td_f32;
            const d_A_l = d_A + l_rev * tm_f32;
            const d_Q_l = d_Q + l_rev * tm_f32;
            const d_beta_l = d_beta + l_rev * t_f32;
            const d_g_l = d_g + l_rev * t_f32;
            const d_ars_l = d_a_rs + l_rev * t_f32;
            const d_qrs_l = d_q_rs + l_rev * t_f32;
            const d_Ti_l = d_T_inv + l_rev * nc_mat;
            const d_QA_l = d_QA_tril + l_rev * nc_mat;
            const d_AA_l = d_AA_strict + l_rev * nc_mat;
            const d_H_l = d_H_hist + l_rev * nc_md;
            const d_AH0_l = d_AH0 + l_rev * td_f32;
            const d_W_l = d_W_eff + l_rev * td_f32;
            const d_Yb_l = d_Y_bf16 + l_rev * td_bf16;

            // `dW_out += dX^T * Y`, `dY = dX * W_out`
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, 1.0, d_dX_bf16, cu.CUDA_R_16BF, d_Yb_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offWOut(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWOut(l_rev)), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);

            if (self.lay.is1d(l_rev)) {
                const d_UG_l = d_UG_1d + l_rev * t_usz * 2 * d_usz * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + l_rev * td_f32;
                const d_bg_l = self.ptrWF32(self.lay.offBG(l_rev));
                const n_dtiles: u32 = D / 32;
                if (n_tc > 1) {
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var pdh = d_dY;
                        var ps = d_seq;
                        var pca = d_cA;
                        var pcb = d_cB;
                        var pb = B;
                        var pc = C;
                        var pd = D;
                        var pcs = chunk_subtiles;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pdh), @ptrCast(&ps), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_bp1");
                    }
                    {
                        var pca = d_cA;
                        var pcb = d_cB;
                        var pcin = d_cIn;
                        var pdh0: cu.CUdeviceptr = 0;
                        var pb = B;
                        var pd = D;
                        var pntc = n_tc;
                        var pwdh: u32 = 0;
                        var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pcin), @ptrCast(&pdh0), @ptrCast(&pb), @ptrCast(&pd), @ptrCast(&pntc), @ptrCast(&pwdh) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_bic");
                    }
                }
                {
                    var pug = d_UG_l;
                    var pbg = d_bg_l;
                    var phf = d_H1_l;
                    var phi = d_h1d_z;
                    var pdh = d_dY;
                    var ps = d_seq;
                    var pcin = d_cIn;
                    var pdug = d_dP_bf16;
                    var pdbp = d_db_part_1d;
                    var pdh0: cu.CUdeviceptr = 0;
                    var pb = B;
                    var pc = C;
                    var pd = D;
                    var pcs = chunk_subtiles;
                    var puse: u32 = if (n_tc > 1) 1 else 0;
                    var pwdh: u32 = 0;
                    var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&phf), @ptrCast(&phi), @ptrCast(&pdh), @ptrCast(&ps), @ptrCast(&pcin), @ptrCast(&pdug), @ptrCast(&pdbp), @ptrCast(&pdh0), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs), @ptrCast(&puse), @ptrCast(&pwdh) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_bem");
                }
                {
                    var pp = d_db_part_1d;
                    var pdst = self.ptrGradF32(self.lay.offBG(l_rev));
                    var pr: u32 = B * n_tc;
                    var pc = D;
                    var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pr), @ptrCast(&pc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (D + 127) / 128, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_rdb");
                }
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 2 * D, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 2 * D, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
                {
                    var pdxn = d_dXn;
                    var px = d_X_l;
                    var prs = d_rstd_l;
                    var pdx = d_dX;
                    var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                    var pt = T;
                    var pd = D;
                    var padd: u32 = 1;
                    var pebf: u32 = if (l_rev > 0) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_rmsb");
                }
                continue;
            }

            // Reverse chunk recurrence per batch sequence
            for (0..B) |bi| {
                cu.checkCu(cu.cuMemsetD32Async(d_dH_cur, 0, m_usz * d_usz, eng.stream), "z dH");
                var ci_rev: usize = n_ch;
                while (ci_rev > 0) {
                    ci_rev -= 1;
                    const ch_idx = bi * n_ch + ci_rev;
                    const d_H0 = d_H_l + ch_idx * md_bytes;
                    const d_A_ch = d_A_l + ch_idx * c32_m_bytes;
                    const d_Q_ch = d_Q_l + ch_idx * c32_m_bytes;
                    const d_W_ch = d_W_l + ch_idx * c32_d_bytes;
                    const d_dY_ch = d_dY + ch_idx * c32_d_bytes;
                    const d_dW_ch = d_dW + ch_idx * c32_d_bytes;
                    const d_dB_ch = d_dB + ch_idx * c32_d_bytes;
                    const d_dU_ch = d_dU + ch_idx * c32_d_bytes;
                    const d_dA_ch = d_dA + ch_idx * c32_m_bytes;
                    const d_dQ_ch = d_dQ + ch_idx * c32_m_bytes;
                    const d_Ti_ch = d_Ti_l + ch_idx * c32_c32_bytes;
                    const d_QA_ch = d_QA_l + ch_idx * c32_c32_bytes;
                    const d_beta_ch = d_beta_l + ch_idx * 32 * @sizeOf(f32);

                    // 1. `dW = QA_tril^T * dY + A * dH_end`
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_ch, cu.CUDA_R_32F, d_dY_ch, cu.CUDA_R_32F, 0.0, d_dW_ch, cu.CUDA_R_32F);
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_ch, cu.CUDA_R_32F, d_dH_cur, cu.CUDA_R_32F, 1.0, d_dW_ch, cu.CUDA_R_32F);

                    // 2. `dB = T_inv^T * dW`
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_Ti_ch, cu.CUDA_R_32F, d_dW_ch, cu.CUDA_R_32F, 0.0, d_dB_ch, cu.CUDA_R_32F);

                    // 3. `dU = diag(beta) * dB` (also = `dB_scaled`)
                    {
                        var pa = d_dB_ch;
                        var pb = d_dB_ch;
                        var pbt = d_beta_ch;
                        var po = d_dU_ch;
                        var pt: u32 = 32;
                        var pd = D;
                        var psub: u32 = 0;
                        var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&psub) };
                        cu.checkCu(cu.cuLaunchKernel(mk.scale_sub_f32, (32 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dU");
                    }

                    // 4. `dA = W * dH_end^T - dU * H0^T`, `dQ = dY * H0^T`
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_W_ch, cu.CUDA_R_32F, d_dH_cur, cu.CUDA_R_32F, 0.0, d_dA_ch, cu.CUDA_R_32F);
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, -1.0, d_dU_ch, cu.CUDA_R_32F, d_H0, cu.CUDA_R_32F, 1.0, d_dA_ch, cu.CUDA_R_32F);
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_dY_ch, cu.CUDA_R_32F, d_H0, cu.CUDA_R_32F, 0.0, d_dQ_ch, cu.CUDA_R_32F);

                    // 5. Carry `dH_0 = dH_end + Q^T * dY - A^T * dU`
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_Q_ch, cu.CUDA_R_32F, d_dY_ch, cu.CUDA_R_32F, 1.0, d_dH_cur, cu.CUDA_R_32F);
                    cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, -1.0, d_A_ch, cu.CUDA_R_32F, d_dU_ch, cu.CUDA_R_32F, 1.0, d_dH_cur, cu.CUDA_R_32F);
                }
            }

            // 6. Compute `dT_scaled`, `dQA_tril`, and `dbeta` across all NC chunks in parallel
            {
                const st_32d: usize = 32 * d_usz;
                const st_3232: usize = 1024;
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, -1.0, d_dB, cu.CUDA_R_32F, st_32d, d_W_l, cu.CUDA_R_32F, st_32d, 0.0, d_dT_sc, cu.CUDA_R_32F, st_3232, NC);
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, 1.0, d_dY, cu.CUDA_R_32F, st_32d, d_W_l, cu.CUDA_R_32F, st_32d, 0.0, d_dQA, cu.CUDA_R_32F, st_3232, NC);
                var pdb = d_dB;
                var pu = d_U_l;
                var pah = d_AH0_l;
                var paa = d_AA_l;
                var pbt = d_beta_l;
                var pdt = d_dT_sc;
                var pdqa = d_dQA;
                var pdbt = d_dbeta;
                var pnc = NC;
                var pd = D;
                var args = [_]*anyopaque{ @ptrCast(&pdb), @ptrCast(&pu), @ptrCast(&pah), @ptrCast(&paa), @ptrCast(&pbt), @ptrCast(&pdt), @ptrCast(&pdqa), @ptrCast(&pdbt), @ptrCast(&pnc), @ptrCast(&pd) };
                cu.checkCu(cu.cuLaunchKernel(mk.bwd_chunk_mats, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "bwd_chunk_mats");
            }

            // 7. Add intra-chunk `dT` and `dQA` contributions into `dA` and `dQ`
            for (0..NC) |ch_idx| {
                const d_A_ch = d_A_l + ch_idx * c32_m_bytes;
                const d_Q_ch = d_Q_l + ch_idx * c32_m_bytes;
                const d_dA_ch = d_dA + ch_idx * c32_m_bytes;
                const d_dQ_ch = d_dQ + ch_idx * c32_m_bytes;
                const d_dT_ch = d_dT_sc + ch_idx * c32_c32_bytes;
                const d_dQA_ch = d_dQA + ch_idx * c32_c32_bytes;
                // `dQ += dQA * A`
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA_ch, cu.CUDA_R_32F, d_A_ch, cu.CUDA_R_32F, 1.0, d_dQ_ch, cu.CUDA_R_32F);
                // `dA += dQA^T * Q + dT_sc * A + dT_sc^T * A`
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA_ch, cu.CUDA_R_32F, d_Q_ch, cu.CUDA_R_32F, 1.0, d_dA_ch, cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dT_ch, cu.CUDA_R_32F, d_A_ch, cu.CUDA_R_32F, 1.0, d_dA_ch, cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dT_ch, cu.CUDA_R_32F, d_A_ch, cu.CUDA_R_32F, 1.0, d_dA_ch, cu.CUDA_R_32F);
            }

            // 8. Pack `dP_bf16` + `dg` and accumulate `db_g`
            {
                var pdu = d_dU;
                var pda = d_dA;
                var pdq = d_dQ;
                var pdbt = d_dbeta;
                var pa = d_A_l;
                var pq = d_Q_l;
                var pg = d_g_l;
                var par = d_ars_l;
                var pqr = d_qrs_l;
                var pdp = d_dP_bf16;
                var pdg = d_dg;
                var pt = T;
                var pd = D;
                var pm = M;
                var pP = P;
                var args = [_]*anyopaque{ @ptrCast(&pdu), @ptrCast(&pda), @ptrCast(&pdq), @ptrCast(&pdbt), @ptrCast(&pa), @ptrCast(&pq), @ptrCast(&pg), @ptrCast(&par), @ptrCast(&pqr), @ptrCast(&pdp), @ptrCast(&pdg), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&pm), @ptrCast(&pP) };
                cu.checkCu(cu.cuLaunchKernel(mk.prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "prep_bwd");
            }
            {
                var ps = d_dg;
                var pd = self.ptrGradF32(self.lay.offBG(l_rev));
                var pt = T;
                var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pt) };
                cu.checkCu(cu.cuLaunchKernel(mk.sum_add_scalar, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "sum_db_g");
            }

            // 9. `dW_in += dP^T * Xn_l`, `dXn = dP * W_in`, `RMSNorm` backward added to `dX`
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_l, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.lay.offWIn(l_rev)), cu.CUDA_R_32F);
            cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P, 1.0, d_dP_bf16, cu.CUDA_R_16BF, self.ptrWBf16(self.lay.offWIn(l_rev)), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
            {
                var pdxn = d_dXn;
                var px = d_X_l;
                var prs = d_rstd_l;
                var pdx = d_dX;
                var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                var pt = T;
                var pd = D;
                var padd: u32 = 1;
                var pebf: u32 = if (l_rev > 0) 1 else 0;
                var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd");
            }
        }

        // 5. Embedding backward
        {
            var pdx0 = d_dX;
            var ps = d_seq;
            var pp = d_de_part;
            var pt = T;
            var pd = D;
            var pct = e_chunk;
            var args = [_]*anyopaque{ @ptrCast(&pdx0), @ptrCast(&ps), @ptrCast(&pp), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&pct) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.embed_grad_tile_f32, (D + 255) / 256, n_ech, 8, 256, 1, 1, 0, eng.stream, &args, null), "emb_bwd");
        }
        {
            var pp = d_de_part;
            var pde = self.ptrGradF32(self.lay.offE());
            var pr = n_ech;
            var pc: u32 = 256 * D;
            var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pde), @ptrCast(&pr), @ptrCast(&pc) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (256 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "red_dE");
        }
    }

    fn stepAdamW(self: *MslotGpuModel, eng: *const mg.GpuEngineV6, valid_tokens: usize, lr: f32, wd: f32, clip: f32) void {
        if (valid_tokens == 0) return;
        self.opt_step += 1;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(valid_tokens));
        const n_tot: u32 = @intCast(self.lay.n_total);
        const n_dec: u32 = @intCast(self.lay.n_decay);
        const n_blk: u32 = @min(@as(u32, 256), (n_tot + 255) / 256);
        {
            var pg = self.d_grad_f32;
            var psq = self.d_partial_sq;
            var pnt = n_tot;
            var pinv = inv_toks;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&psq), @ptrCast(&pnt), @ptrCast(&pinv) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.grad_norm_partial_sq, n_blk, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gnorm");
        }
        {
            var psq = self.d_partial_sq;
            var pls: cu.CUdeviceptr = 0;
            var psn = self.d_scale_norm;
            var pnb = n_blk;
            var plt: u32 = 0;
            var pinv = inv_toks;
            var pmgn = clip;
            var args = [_]*anyopaque{ @ptrCast(&psq), @ptrCast(&pls), @ptrCast(&psn), @ptrCast(&pnb), @ptrCast(&plt), @ptrCast(&pinv), @ptrCast(&pmgn) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.finalize_grad_clip, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gclip");
        }
        const sf: f64 = @floatFromInt(self.opt_step);
        const ibc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.9, sf)));
        const ibc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.95, sf)));
        {
            var pwf = self.d_W_f32;
            var pwb = self.d_W_bf16;
            var pg = self.d_grad_f32;
            var pm = self.d_m_f32;
            var pv = self.d_v_f32;
            var psn = self.d_scale_norm;
            var pnd = n_dec;
            var pnt = n_tot;
            var plr = lr;
            var pb1: f32 = 0.9;
            var pb2: f32 = 0.95;
            var pib1 = ibc1;
            var pib2 = ibc2;
            var peps: f32 = 1.0e-8;
            var pwd = wd;
            var args = [_]*anyopaque{ @ptrCast(&pwf), @ptrCast(&pwb), @ptrCast(&pg), @ptrCast(&pm), @ptrCast(&pv), @ptrCast(&psn), @ptrCast(&pnd), @ptrCast(&pnt), @ptrCast(&plr), @ptrCast(&pb1), @ptrCast(&pb2), @ptrCast(&pib1), @ptrCast(&pib2), @ptrCast(&peps), @ptrCast(&pwd) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.adamw_step_unified, (n_tot + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "adamw");
        }
    }
};

// =============================================================================
// FP64 Finite-Difference Parity Proof
// =============================================================================
fn runFp64Proof(eng: *mg.GpuEngineV6, mk: *const MslotKernels, gpa: std.mem.Allocator, alt_1d: bool) !void {
    const D: u32 = 64;
    const L: u32 = 2;
    const M: u32 = 16;
    const B: u32 = 2;
    const C: u32 = 64; // 2 chunks of 32
    const T: usize = B * C;

    const pmark = eng.perm_arena.mark();
    defer eng.perm_arena.resetTo(pmark);

    const model = try MslotGpuModel.init(eng, gpa, D, L, M, alt_1d, 777);
    var prng = std.Random.DefaultPrng.init(888);
    const rng = prng.random();

    const seq = try gpa.alloc(i16, T);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, T);
    defer gpa.free(tgt);
    for (0..T) |i| {
        seq[i] = @intCast(rng.uintLessThan(u8, 64));
        tgt[i] = @intCast(rng.uintLessThan(u8, 64));
    }

    const w_f32 = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(w_f32);
    const g_gpu = try gpa.alloc(f32, model.lay.n_total);
    defer gpa.free(g_gpu);
    const w_f64 = try gpa.alloc(f64, model.lay.n_total);
    defer gpa.free(w_f64);
    const loss_gpu = try gpa.alloc(f32, T);
    defer gpa.free(loss_gpu);

    cu.checkCu(cu.cuMemcpyDtoH_v2(w_f32.ptr, model.d_W_f32, model.lay.n_total * @sizeOf(f32)), "dl W");
    for (0..model.lay.n_total) |i| w_f64[i] = w_f32[i];

    const wmark = eng.work_arena.mark();
    const d_loss = eng.work_arena.alloc(T * @sizeOf(f32));
    model.zeroGrads(eng);
    model.forwardBackward(eng, mk, seq, tgt, B, C, true, d_loss, null);
    cu.checkCu(cu.cuMemcpyDtoHAsync_v2(loss_gpu.ptr, d_loss, T * @sizeOf(f32), eng.stream), "dl loss");
    cu.checkCu(cu.cuMemcpyDtoHAsync_v2(g_gpu.ptr, model.d_grad_f32, model.lay.n_total * @sizeOf(f32), eng.stream), "dl grad");
    eng.sync();
    eng.work_arena.resetTo(wmark);

    var sum_gpu: f64 = 0.0;
    for (loss_gpu) |v| sum_gpu += v;
    const sum_fp64 = try cpuRefForwardFp64(gpa, model.lay, w_f64, seq, tgt, B, C);

    // Check 48 sampled coordinates across E, W_in (u, a, q, g), W_out, and b_g against central FD
    const eps: f64 = 1.0e-5;
    var idxs: [48]usize = undefined;
    var n_idx: usize = 0;
    // b_g (all L)
    for (0..L) |l| {
        idxs[n_idx] = model.lay.offBG(l);
        n_idx += 1;
    }
    // W_in: u, a, q, g rows for each layer
    for (0..L) |l| {
        const base = model.lay.offWIn(l);
        const rows = [_]usize{ 0, 7, D + 0, D + 5, D + M + 0, D + M + 5, D + 2 * M };
        for (rows) |r| {
            idxs[n_idx] = base + r * D + (l * 13 + r) % D;
            n_idx += 1;
        }
    }
    // W_out and E
    while (n_idx < 48) : (n_idx += 1) {
        idxs[n_idx] = rng.uintLessThan(usize, model.lay.n_decay);
    }

    var dot: f64 = 0.0;
    var n_g: f64 = 0.0;
    var n_f: f64 = 0.0;
    var max_rel: f64 = 0.0;
    for (idxs[0..n_idx]) |idx| {
        const orig = w_f64[idx];
        w_f64[idx] = orig + eps;
        const lp = try cpuRefForwardFp64(gpa, model.lay, w_f64, seq, tgt, B, C);
        w_f64[idx] = orig - eps;
        const lm = try cpuRefForwardFp64(gpa, model.lay, w_f64, seq, tgt, B, C);
        w_f64[idx] = orig;
        const fd = (lp - lm) / (2.0 * eps);
        const gg: f64 = g_gpu[idx];
        dot += gg * fd;
        n_g += gg * gg;
        n_f += fd * fd;
        const rel = @abs(gg - fd) / @max(1.0e-2, @abs(fd));
        if (rel > max_rel) max_rel = rel;
    }
    const cos_sim = dot / (@sqrt(n_g) * @sqrt(n_f) + 1.0e-30);
    print(
        "[MSLOT PROOF] D=64 L=2 M=16 B=2 C=64 | Loss(FP64={d:.5}, GPU={d:.5}, rel={e:.2}) | cos(GPU_grad, FP64_FD)={d:.6} | maxRel={e:.2}\n",
        .{ sum_fp64, sum_gpu, @abs(sum_gpu - sum_fp64) / sum_fp64, cos_sim, max_rel },
    );
    if (cos_sim < 0.999) return error.MslotGradProofFailed;
}

// =============================================================================
// 6 Mechanistic Probes (Exact Same Generators as `probes_main.zig`)
// =============================================================================
fn cosineLr(base_lr: f32, step: usize, total_steps: usize) f32 {
    const warmup: usize = @min(@as(usize, 40), total_steps / 10);
    if (step < warmup) return base_lr * (@as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(@max(@as(usize, 1), warmup))));
    const denom = @max(@as(usize, 1), total_steps - warmup);
    const prog = @as(f64, @floatFromInt(step - warmup)) / @as(f64, @floatFromInt(denom));
    return base_lr * @as(f32, @floatCast(0.1 + 0.9 * 0.5 * (1.0 + @cos(std.math.pi * prog))));
}

const InductionGen = struct {
    pub fn fillBatch(_: InductionGen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            @memset(y, -1);
            const key: i16 = 1 + @as(i16, @intCast(rng.uintLessThan(u8, 64)));
            var val: i16 = 1 + @as(i16, @intCast(rng.uintLessThan(u8, 63)));
            if (val >= key) val += 1;
            for (0..C) |ti| {
                var sym: i16 = 1 + @as(i16, @intCast(rng.uintLessThan(u8, 63)));
                if (sym >= key) sym += 1;
                s[ti] = sym;
            }
            const p1 = rng.uintLessThan(usize, C / 2 - 2);
            const p2 = (C / 2) + rng.uintLessThan(usize, C / 2 - 1);
            s[p1] = key;
            s[p1 + 1] = val;
            s[p2] = key;
            y[p2] = @intCast(val);
        }
    }
};

const MqarGen = struct {
    n_pairs: usize,
    pub fn fillBatch(self: MqarGen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        var keys_pool: [64]u8 = undefined;
        var pos_pool: [512]usize = undefined;
        var q_order: [64]usize = undefined;
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            @memset(s, 0);
            @memset(y, -1);
            for (0..64) |i| keys_pool[i] = @intCast(i + 1);
            rng.shuffle(u8, &keys_pool);
            var vals: [64]u8 = undefined;
            for (0..self.n_pairs) |pi| {
                vals[pi] = 65 + rng.uintLessThan(u8, 64);
                s[2 * pi] = keys_pool[pi];
                s[2 * pi + 1] = vals[pi];
                q_order[pi] = pi;
            }
            const q_lo = 2 * self.n_pairs + 8;
            const n_avail = (C - 1) - q_lo;
            for (0..n_avail) |i| pos_pool[i] = q_lo + i;
            rng.shuffle(usize, pos_pool[0..n_avail]);
            const chosen = pos_pool[0..self.n_pairs];
            std.mem.sort(usize, chosen, {}, std.sort.asc(usize));
            rng.shuffle(usize, q_order[0..self.n_pairs]);
            for (0..self.n_pairs) |qi| {
                const p_idx = q_order[qi];
                s[chosen[qi]] = keys_pool[p_idx];
                y[chosen[qi]] = vals[p_idx];
            }
        }
    }
};

const SelectiveCopyGen = struct {
    pub fn fillBatch(_: SelectiveCopyGen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        const plen: usize = 16;
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            @memset(s, 0);
            @memset(y, -1);
            const cue_pos = C - plen - 1;
            const start = 4 + rng.uintLessThan(usize, cue_pos - plen - 20);
            s[start] = 1;
            var payload: [16]u8 = undefined;
            for (0..plen) |i| {
                payload[i] = 65 + rng.uintLessThan(u8, 16);
                s[start + 1 + i] = payload[i];
            }
            s[cue_pos] = 2;
            for (0..plen) |i| {
                y[cue_pos + i] = payload[i];
                if (i + 1 < plen) s[cue_pos + 1 + i] = 0;
            }
        }
    }
};

const ParityGen = struct {
    pub fn fillBatch(_: ParityGen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            var par: u8 = 0;
            for (0..C) |ti| {
                const bit: u8 = rng.uintLessThan(u8, 2);
                par ^= bit;
                s[ti] = @as(i16, '0') + @as(i16, bit);
                y[ti] = @as(i32, '0') + @as(i32, par);
            }
        }
    }
};

const S5_SWAPS = [10][2]u8{ .{ 0, 1 }, .{ 0, 2 }, .{ 0, 3 }, .{ 0, 4 }, .{ 1, 2 }, .{ 1, 3 }, .{ 1, 4 }, .{ 2, 3 }, .{ 2, 4 }, .{ 3, 4 } };
fn permToLehmer5(p: [5]u8) i32 {
    const facts = [5]i32{ 24, 6, 2, 1, 1 };
    var code: i32 = 0;
    for (0..5) |i| {
        var sm: i32 = 0;
        for (i + 1..5) |j| if (p[j] < p[i]) { sm += 1; };
        code += sm * facts[i];
    }
    return code;
}
const S5Gen = struct {
    pub fn fillBatch(_: S5Gen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            var perm = [5]u8{ 0, 1, 2, 3, 4 };
            for (0..C) |ti| {
                const op: u8 = rng.uintLessThan(u8, 11);
                if (op > 0) {
                    const pair = S5_SWAPS[op - 1];
                    const tmp = perm[pair[0]];
                    perm[pair[0]] = perm[pair[1]];
                    perm[pair[1]] = tmp;
                }
                s[ti] = op;
                y[ti] = permToLehmer5(perm);
            }
        }
    }
};

const Dyck3Gen = struct {
    max_d: usize,
    min_d: usize,
    pub fn fillBatch(self: Dyck3Gen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        const opens = [3]u8{ 40, 91, 123 };
        const closes = [3]u8{ 41, 93, 125 };
        var stack: [64]u8 = undefined;
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            while (true) {
                @memset(s, 32);
                @memset(y, -1);
                var sp: usize = 0;
                var pos: usize = 0;
                var pk: usize = 0;
                var n_sup: usize = 0;
                while (pos < C - 2) {
                    const r = rng.float(f64);
                    if (sp == 0 or (sp < self.max_d and r < 0.52)) {
                        const k = rng.uintLessThan(usize, 3);
                        stack[sp] = closes[k];
                        sp += 1;
                        if (sp > pk) pk = sp;
                        s[pos] = opens[k];
                        pos += 1;
                    } else if (r < 0.72) {
                        s[pos] = @as(i16, 97) + @as(i16, rng.uintLessThan(u8, 26));
                        pos += 1;
                    } else {
                        sp -= 1;
                        const cl = stack[sp];
                        s[pos] = 35;
                        if (pos < C - 1) {
                            y[pos] = cl;
                            n_sup += 1;
                        }
                        s[pos + 1] = cl;
                        pos += 2;
                    }
                }
                if (pk >= self.min_d and n_sup >= 4) break;
            }
        }
    }
};

fn evalMslotProbe(
    model: *const MslotGpuModel,
    eng: *mg.GpuEngineV6,
    mk: *const MslotKernels,
    gpa: std.mem.Allocator,
    comptime GenFn: type,
    gen_fn: GenFn,
    n_eps: usize,
    C: u32,
    eval_seed: u64,
    tail_only: ?usize,
) !f64 {
    const c_usz: usize = C;
    const max_bs: usize = @max(@as(usize, 1), @min(n_eps, mg.DMA_MAX_TOKS / c_usz));
    const seq = try gpa.alloc(i16, max_bs * c_usz);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, max_bs * c_usz);
    defer gpa.free(tgt);
    const scores = try gpa.alloc(f32, max_bs * c_usz * 256);
    defer gpa.free(scores);

    const mark = eng.work_arena.mark();
    defer eng.work_arena.resetTo(mark);
    const d_loss = eng.work_arena.alloc(max_bs * c_usz * @sizeOf(f32));
    const d_sc = eng.work_arena.alloc(max_bs * c_usz * 256 * @sizeOf(f32));

    var prng = std.Random.DefaultPrng.init(eval_seed);
    const rng = prng.random();
    var ok: usize = 0;
    var tot: usize = 0;
    var done: usize = 0;
    while (done < n_eps) {
        const bs = @min(max_bs, n_eps - done);
        const t_usz = bs * c_usz;
        gen_fn.fillBatch(rng, seq[0..t_usz], tgt[0..t_usz], bs, c_usz);
        model.forwardBackward(eng, mk, seq[0..t_usz], tgt[0..t_usz], @intCast(bs), C, false, d_loss, d_sc);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(scores.ptr, d_sc, t_usz * 256 * @sizeOf(f32), eng.stream), "dl sc");
        eng.sync();

        const t_start: usize = if (tail_only) |tail| (if (c_usz > tail) c_usz - tail else 0) else 0;
        for (0..bs) |bi| {
            for (t_start..c_usz) |ti| {
                const idx = bi * c_usz + ti;
                const y = tgt[idx];
                if (y >= 0 and y < 256) {
                    const row = scores[idx * 256 ..][0..256];
                    var bk: i32 = 0;
                    var bv: f32 = row[0];
                    for (1..256) |k| {
                        if (row[k] > bv) {
                            bv = row[k];
                            bk = @intCast(k);
                        }
                    }
                    if (bk == y) ok += 1;
                    tot += 1;
                }
            }
        }
        done += bs;
    }
    return if (tot > 0) 100.0 * @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(tot)) else 0.0;
}

fn trainMslotProbe(
    eng: *mg.GpuEngineV6,
    mk: *const MslotKernels,
    gpa: std.mem.Allocator,
    D: u32,
    L: u32,
    M: u32,
    alt_1d: bool,
    lr: f32,
    comptime GenFn: type,
    gen_fn: GenFn,
    B: u32,
    C: u32,
    steps: usize,
    seed: u64,
) !struct { model: MslotGpuModel, sec: f64, loss: f64 } {
    var model = try MslotGpuModel.init(eng, gpa, D, L, M, alt_1d, 2026);
    const t_usz: usize = @as(usize, B) * @as(usize, C);
    const seq = try gpa.alloc(i16, t_usz);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, t_usz);
    defer gpa.free(tgt);
    const loss_h = try gpa.alloc(f32, t_usz);
    defer gpa.free(loss_h);

    const mark = eng.work_arena.mark();
    defer eng.work_arena.resetTo(mark);
    const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const t0 = mg.monotonicNowNs();
    var last_loss: f64 = 0.0;

    for (0..steps) |st| {
        gen_fn.fillBatch(rng, seq, tgt, B, C);
        var nv: usize = 0;
        for (tgt) |y| if (y >= 0 and y < 256) { nv += 1; };
        if (nv == 0) continue;
        model.zeroGrads(eng);
        model.forwardBackward(eng, mk, seq, tgt, B, C, true, d_loss, null);
        model.stepAdamW(eng, nv, cosineLr(lr, st, steps), 0.01, 1.0);
        if (st + 1 == steps) {
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(loss_h.ptr, d_loss, t_usz * @sizeOf(f32), eng.stream), "dl l");
            eng.sync();
            var sl: f64 = 0.0;
            for (0..t_usz) |i| if (tgt[i] >= 0 and tgt[i] < 256) { sl += loss_h[i]; };
            last_loss = sl / @as(f64, @floatFromInt(nv));
        }
    }
    eng.sync();
    return .{ .model = model, .sec = @as(f64, @floatFromInt(mg.monotonicNowNs() - t0)) / 1.0e9, .loss = last_loss };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var D: u32 = 256;
    var L: u32 = 4;
    var M: u32 = 64;
    var lr: f32 = 2.0e-3;
    var steps_mult: usize = 1;
    var proof_only = false;
    var alt_1d = false;
    var use_v6 = false;
    var quat_1d = false;
    var quat_2d = false;

    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--d")) {
            D = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--l")) {
            L = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--m")) {
            M = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--steps-mult")) {
            steps_mult = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--proof-only")) {
            proof_only = true;
        } else if (std.mem.eql(u8, arg, "--alt")) {
            alt_1d = true;
        } else if (std.mem.eql(u8, arg, "--use-v6")) {
            use_v6 = true;
        } else if (std.mem.eql(u8, arg, "--quat-1d")) {
            use_v6 = true;
            quat_1d = true;
        } else if (std.mem.eql(u8, arg, "--quat-2d")) {
            use_v6 = true;
            quat_2d = true;
        }
    }

    var eng = mg.GpuEngineV6.init(256 * 1024 * 1024, 2048 * 1024 * 1024);
    defer eng.deinit();

    if (use_v6) {
        try runV6Probes(&eng, gpa, D, L, M, lr, steps_mult, quat_1d, quat_2d);
        return;
    }

    const mk = MslotKernels.init();

    try runFp64Proof(&eng, &mk, gpa, alt_1d);
    if (proof_only) return;

    const lay = MslotLayout.compute(D, L, M, alt_1d);
    const n_m_layers: usize = if (alt_1d) L / 2 else L;
    const n_1_layers: usize = L - n_m_layers;
    print(
        \\================================================================================
        \\  {s} HOUSEHOLDER RESOLVENT — 6-PROBE MECHANISTIC BENCHMARK
        \\  GPU: {s}
        \\  Model: D={d}, L={d}, M={d} ({d:.2}M params, State={d} KiB) | LR={d:.4} | steps_mult={d}
        \\================================================================================
        \\
    , .{
        if (alt_1d) "ALTERNATING (M=1 -> M=64)" else "UNIFORM M-SLOT",
        eng.gpuNameSlice(),
        D,
        L,
        M,
        @as(f64, @floatFromInt(lay.n_total)) / 1.0e6,
        ((n_m_layers * @as(usize, M) + n_1_layers) * @as(usize, D) * 4) / 1024,
        lr,
        steps_mult,
    });

    const pmark = eng.perm_arena.mark();

    // 1. Induction Heads
    {
        eng.perm_arena.resetTo(pmark);
        const tr = try trainMslotProbe(&eng, &mk, gpa, D, L, M, alt_1d, lr, InductionGen, .{}, 32, 128, 600 * steps_mult, 1001);
        const id = try evalMslotProbe(&tr.model, &eng, &mk, gpa, InductionGen, .{}, 256, 128, 9101, null);
        const ood = try evalMslotProbe(&tr.model, &eng, &mk, gpa, InductionGen, .{}, 256, 512, 9102, null);
        print("[1. Induction Heads   ] ({d:5.2}s, tr_loss={d:.3}) | L=128 ID: {d:6.2}% | L=512 (4x OOD): {d:6.2}%  (chance 1.56%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    // 2. MQAR Ladder (4, 8, 16, 24)
    for ([_]struct { p: usize, C: u32, B: u32, st: usize }{
        .{ .p = 4, .C = 64, .B = 32, .st = 400 },
        .{ .p = 8, .C = 96, .B = 32, .st = 500 },
        .{ .p = 16, .C = 128, .B = 32, .st = 600 },
        .{ .p = 24, .C = 160, .B = 32, .st = 800 },
    }) |sp| {
        eng.perm_arena.resetTo(pmark);
        const g = MqarGen{ .n_pairs = sp.p };
        const tr = try trainMslotProbe(&eng, &mk, gpa, D, L, M, alt_1d, lr, MqarGen, g, sp.B, sp.C, sp.st * steps_mult, 2000 + sp.p);
        const acc = try evalMslotProbe(&tr.model, &eng, &mk, gpa, MqarGen, g, 256, sp.C, 9200 + sp.p, null);
        print("[2. MQAR-{d:2} pairs     ] ({d:5.2}s, tr_loss={d:.3}) | L={d:3} Acc: {d:6.2}%  (chance 1.56%)\n", .{ sp.p, tr.sec, tr.loss, sp.C, acc });
    }
    // 3. Selective Copy 16B
    {
        eng.perm_arena.resetTo(pmark);
        const tr = try trainMslotProbe(&eng, &mk, gpa, D, L, M, alt_1d, lr, SelectiveCopyGen, .{}, 32, 256, 600 * steps_mult, 3001);
        const id = try evalMslotProbe(&tr.model, &eng, &mk, gpa, SelectiveCopyGen, .{}, 256, 256, 9301, null);
        const ood = try evalMslotProbe(&tr.model, &eng, &mk, gpa, SelectiveCopyGen, .{}, 256, 1024, 9302, null);
        print("[3. Selective Copy 16B] ({d:5.2}s, tr_loss={d:.3}) | L=256 ID: {d:6.2}% | L=1024 (4x OOD): {d:6.2}%  (chance 6.25%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    // 4. Running Parity Z2
    {
        eng.perm_arena.resetTo(pmark);
        const tr = try trainMslotProbe(&eng, &mk, gpa, D, L, M, alt_1d, lr, ParityGen, .{}, 32, 64, 600 * steps_mult, 4001);
        const id = try evalMslotProbe(&tr.model, &eng, &mk, gpa, ParityGen, .{}, 256, 64, 9401, 8);
        const ood = try evalMslotProbe(&tr.model, &eng, &mk, gpa, ParityGen, .{}, 256, 256, 9402, 8);
        print("[4. Running Parity Z2 ] ({d:5.2}s, tr_loss={d:.3}) | L=64 ID:  {d:6.2}% | L=256 (4x OOD):  {d:6.2}%  (chance 50.0%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    // 5. S_5 Permutations
    {
        eng.perm_arena.resetTo(pmark);
        const tr = try trainMslotProbe(&eng, &mk, gpa, D, L, M, alt_1d, lr, S5Gen, .{}, 64, 32, 800 * steps_mult, 5001);
        const id = try evalMslotProbe(&tr.model, &eng, &mk, gpa, S5Gen, .{}, 512, 32, 9501, 8);
        const ood = try evalMslotProbe(&tr.model, &eng, &mk, gpa, S5Gen, .{}, 512, 96, 9502, 8);
        print("[5. S_5 Permutations  ] ({d:5.2}s, tr_loss={d:.3}) | 32-sw ID: {d:6.2}% | 96-sw (3x OOD):  {d:6.2}%  (chance 0.83%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    // 6. Dyck-3 Brackets
    {
        eng.perm_arena.resetTo(pmark);
        const g_tr = Dyck3Gen{ .max_d = 10, .min_d = 3 };
        const g_ood = Dyck3Gen{ .max_d = 22, .min_d = 14 };
        const tr = try trainMslotProbe(&eng, &mk, gpa, D, L, M, alt_1d, lr, Dyck3Gen, g_tr, 32, 128, 600 * steps_mult, 6001);
        const id = try evalMslotProbe(&tr.model, &eng, &mk, gpa, Dyck3Gen, g_tr, 160, 128, 9601, null);
        const ood = try evalMslotProbe(&tr.model, &eng, &mk, gpa, Dyck3Gen, g_ood, 160, 512, 9602, null);
        print("[6. Dyck-3 Brackets   ] ({d:5.2}s, tr_loss={d:.3}) | L=128 ID: {d:6.2}% | L=512 d<=22 OOD: {d:6.2}%  (chance 33.3%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    print("================================================================================\n", .{});
}

fn evalV6Probe(
    model: *mm.MslotModel,
    eng: *mg.GpuEngineV6,
    gpa: std.mem.Allocator,
    comptime GenFn: type,
    gen_fn: GenFn,
    n_eps: usize,
    C: u32,
    eval_seed: u64,
    tail_only: ?usize,
) !f64 {
    const c_usz: usize = C;
    const max_bs: usize = @max(@as(usize, 1), @min(n_eps, mg.DMA_MAX_TOKS / c_usz));
    const seq = try gpa.alloc(i16, max_bs * c_usz);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, max_bs * c_usz);
    defer gpa.free(tgt);
    const scores = try gpa.alloc(f32, max_bs * c_usz * 256);
    defer gpa.free(scores);

    const mark = eng.work_arena.mark();
    defer eng.work_arena.resetTo(mark);
    const d_loss = eng.work_arena.alloc(max_bs * c_usz * @sizeOf(f32));
    const d_sc = eng.work_arena.alloc(max_bs * c_usz * 256 * @sizeOf(f32));
    const st_bytes = @as(usize, model.layout.L) * max_bs * @as(usize, model.layout.M) * @as(usize, model.layout.D) * @sizeOf(f32);
    const d_st = eng.work_arena.alloc(st_bytes);
    model.out_scores_capture = d_sc;
    defer model.out_scores_capture = 0;

    var prng = std.Random.DefaultPrng.init(eval_seed);
    const rng = prng.random();
    var ok: usize = 0;
    var tot: usize = 0;
    var done: usize = 0;
    while (done < n_eps) {
        const bs = @min(max_bs, n_eps - done);
        const t_usz = bs * c_usz;
        gen_fn.fillBatch(rng, seq[0..t_usz], tgt[0..t_usz], bs, c_usz);
        cu.checkCu(cu.cuMemsetD8Async(d_st, 0, @as(usize, model.layout.L) * bs * @as(usize, model.layout.M) * @as(usize, model.layout.D) * @sizeOf(f32), eng.stream), "z ev st");
        model.enqueueForwardBackward(eng, seq[0..t_usz], tgt[0..t_usz], d_st, @intCast(bs), C, false, d_loss);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(scores.ptr, d_sc, t_usz * 256 * @sizeOf(f32), eng.stream), "dl sc");
        eng.sync();
        const t_start: usize = if (tail_only) |tail| (if (c_usz > tail) c_usz - tail else 0) else 0;
        for (0..bs) |bi| {
            for (t_start..c_usz) |ti| {
                const idx = bi * c_usz + ti;
                const y = tgt[idx];
                if (y >= 0 and y < 256) {
                    const row = scores[idx * 256 ..][0..256];
                    var bk: i32 = 0;
                    var bv: f32 = row[0];
                    for (1..256) |k| {
                        if (row[k] > bv) {
                            bv = row[k];
                            bk = @intCast(k);
                        }
                    }
                    if (bk == y) ok += 1;
                    tot += 1;
                }
            }
        }
        done += bs;
    }
    return if (tot > 0) 100.0 * @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(tot)) else 0.0;
}

fn trainV6Probe(
    eng: *mg.GpuEngineV6,
    gpa: std.mem.Allocator,
    D: u32,
    L: u32,
    M: u32,
    lr: f32,
    quat_1d: bool,
    quat_2d: bool,
    comptime GenFn: type,
    gen_fn: GenFn,
    B: u32,
    C: u32,
    steps: usize,
    seed: u64,
) !struct { model: mm.MslotModel, sec: f64, loss: f64 } {
    var model = try mm.MslotModel.init(eng, gpa, D, L, M, 2026);
    model.quat_1d = quat_1d;
    model.quat_2d = quat_2d;
    const t_usz: usize = @as(usize, B) * @as(usize, C);
    const seq = try gpa.alloc(i16, t_usz);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, t_usz);
    defer gpa.free(tgt);
    const loss_h = try gpa.alloc(f32, t_usz);
    defer gpa.free(loss_h);

    const mark = eng.work_arena.mark();
    defer eng.work_arena.resetTo(mark);
    const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));
    const st_bytes = @as(usize, L) * @as(usize, B) * @as(usize, M) * @as(usize, D) * @sizeOf(f32);
    const d_st = eng.work_arena.alloc(st_bytes);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const t0 = mg.monotonicNowNs();
    var last_loss: f64 = 0.0;

    for (0..steps) |st| {
        gen_fn.fillBatch(rng, seq, tgt, B, C);
        var nv: usize = 0;
        for (tgt) |y| if (y >= 0 and y < 256) { nv += 1; };
        if (nv == 0) continue;
        cu.checkCu(cu.cuMemsetD32Async(model.d_grad_f32, 0, model.layout.n_total, eng.stream), "z g");
        cu.checkCu(cu.cuMemsetD8Async(d_st, 0, st_bytes, eng.stream), "z st");
        model.enqueueForwardBackward(eng, seq, tgt, d_st, B, C, true, d_loss);
        model.stepBatchAdamW(eng, nv, cosineLr(lr, st, steps), 0.01, 1.0);
        if (st + 1 == steps) {
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(loss_h.ptr, d_loss, t_usz * @sizeOf(f32), eng.stream), "dl l");
            eng.sync();
            var sl: f64 = 0.0;
            for (0..t_usz) |i| if (tgt[i] >= 0 and tgt[i] < 256) { sl += loss_h[i]; };
            last_loss = sl / @as(f64, @floatFromInt(nv));
        }
    }
    eng.sync();
    return .{ .model = model, .sec = @as(f64, @floatFromInt(mg.monotonicNowNs() - t0)) / 1.0e9, .loss = last_loss };
}

fn runV6Probes(eng: *mg.GpuEngineV6, gpa: std.mem.Allocator, D: u32, L: u32, M: u32, lr: f32, steps_mult: usize, quat_1d: bool, quat_2d: bool) !void {
    const tag = if (quat_1d and quat_2d) "H x H (QUAT-1D + QUAT-2D)" else if (quat_1d) "H x R (QUAT-1D)" else if (quat_2d) "R x H (QUAT-2D)" else "R x R (BASELINE)";
    print("================================================================================\n", .{});
    print("  RESOLVENT TRANSFORMER {s} — 6-PROBE MECHANISTIC SUITE (D={d}, L={d}, M={d}, LR={d:.4})\n", .{ tag, D, L, M, lr });
    print("================================================================================\n", .{});
    const pmark = eng.perm_arena.mark();
    {
        eng.perm_arena.resetTo(pmark);
        var tr = try trainV6Probe(eng, gpa, D, L, M, lr, quat_1d, quat_2d, InductionGen, .{}, 32, 128, 600 * steps_mult, 1001);
        const id = try evalV6Probe(&tr.model, eng, gpa, InductionGen, .{}, 256, 128, 9101, null);
        const ood = try evalV6Probe(&tr.model, eng, gpa, InductionGen, .{}, 256, 512, 9102, null);
        print("[1. Induction Heads   ] ({d:5.2}s, tr_loss={d:.3}) | L=128 ID: {d:6.2}% | L=512 (4x OOD): {d:6.2}%  (chance 1.56%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    for ([_]struct { p: usize, C: u32, B: u32, st: usize }{
        .{ .p = 4, .C = 64, .B = 32, .st = 400 },
        .{ .p = 8, .C = 96, .B = 32, .st = 500 },
        .{ .p = 16, .C = 128, .B = 32, .st = 600 },
        .{ .p = 24, .C = 160, .B = 32, .st = 800 },
    }) |sp| {
        eng.perm_arena.resetTo(pmark);
        const g = MqarGen{ .n_pairs = sp.p };
        var tr = try trainV6Probe(eng, gpa, D, L, M, lr, quat_1d, quat_2d, MqarGen, g, sp.B, sp.C, sp.st * steps_mult, 2000 + sp.p);
        const acc = try evalV6Probe(&tr.model, eng, gpa, MqarGen, g, 256, sp.C, 9200 + sp.p, null);
        print("[2. MQAR-{d:2} pairs     ] ({d:5.2}s, tr_loss={d:.3}) | L={d:3} Acc: {d:6.2}%  (chance 1.56%)\n", .{ sp.p, tr.sec, tr.loss, sp.C, acc });
    }
    {
        eng.perm_arena.resetTo(pmark);
        var tr = try trainV6Probe(eng, gpa, D, L, M, lr, quat_1d, quat_2d, SelectiveCopyGen, .{}, 32, 256, 600 * steps_mult, 3001);
        const id = try evalV6Probe(&tr.model, eng, gpa, SelectiveCopyGen, .{}, 256, 256, 9301, null);
        const ood = try evalV6Probe(&tr.model, eng, gpa, SelectiveCopyGen, .{}, 256, 1024, 9302, null);
        print("[3. Selective Copy 16B] ({d:5.2}s, tr_loss={d:.3}) | L=256 ID: {d:6.2}% | L=1024 (4x OOD): {d:6.2}%  (chance 6.25%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    {
        eng.perm_arena.resetTo(pmark);
        var tr = try trainV6Probe(eng, gpa, D, L, M, lr, quat_1d, quat_2d, ParityGen, .{}, 32, 64, 600 * steps_mult, 4001);
        const id = try evalV6Probe(&tr.model, eng, gpa, ParityGen, .{}, 256, 64, 9401, 8);
        const ood = try evalV6Probe(&tr.model, eng, gpa, ParityGen, .{}, 256, 256, 9402, 8);
        print("[4. Running Parity Z2 ] ({d:5.2}s, tr_loss={d:.3}) | L=64 ID:  {d:6.2}% | L=256 (4x OOD):  {d:6.2}%  (chance 50.0%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    {
        eng.perm_arena.resetTo(pmark);
        var tr = try trainV6Probe(eng, gpa, D, L, M, lr, quat_1d, quat_2d, S5Gen, .{}, 64, 32, 800 * steps_mult, 5001);
        const id = try evalV6Probe(&tr.model, eng, gpa, S5Gen, .{}, 512, 32, 9501, 8);
        const ood = try evalV6Probe(&tr.model, eng, gpa, S5Gen, .{}, 512, 96, 9502, 8);
        print("[5. S_5 Permutations  ] ({d:5.2}s, tr_loss={d:.3}) | 32-sw ID: {d:6.2}% | 96-sw (3x OOD):  {d:6.2}%  (chance 0.83%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    {
        eng.perm_arena.resetTo(pmark);
        const g_tr = Dyck3Gen{ .max_d = 10, .min_d = 3 };
        const g_ood = Dyck3Gen{ .max_d = 22, .min_d = 14 };
        var tr = try trainV6Probe(eng, gpa, D, L, M, lr, quat_1d, quat_2d, Dyck3Gen, g_tr, 32, 128, 600 * steps_mult, 6001);
        const id = try evalV6Probe(&tr.model, eng, gpa, Dyck3Gen, g_tr, 160, 128, 9601, null);
        const ood = try evalV6Probe(&tr.model, eng, gpa, Dyck3Gen, g_ood, 160, 512, 9602, null);
        print("[6. Dyck-3 Brackets   ] ({d:5.2}s, tr_loss={d:.3}) | L=128 ID: {d:6.2}% | L=512 d<=22 OOD: {d:6.2}%  (chance 33.3%)\n", .{ tr.sec, tr.loss, id, ood });
    }
    print("================================================================================\n", .{});
}
