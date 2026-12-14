//! Exact `FP64` Finite-Difference Proof Harness for:
//! 1. `M = D^2` Product-Key Sparse Householder Resolvent (`src/kernels_pk_sm120a.zig`)
//! 2. Rational Depth-Wise Residual Routing (`depth_res_fwd` / `depth_res_bwd`)
//!
//! Run after GPU is idle: `./zig-out/bin/resolvent-pk-prove`

const std = @import("std");
const mg = @import("model_gpu.zig");
const mslot = @import("mslot_model.zig");
const cu = mg.cu;

const pk_cubin = @embedFile("pk_sm120a_cubin");
const L2_EPS: f64 = 1.0e-6;

const PkKernels = struct {
    cmod: cu.CUmodule = null,
    prep_fwd: cu.CUfunction = null,
    sparse_fwd: cu.CUfunction = null,
    sparse_bwd: cu.CUfunction = null,
    sparse_reapply: cu.CUfunction = null,
    prep_bwd: cu.CUfunction = null,
    depth_fwd: cu.CUfunction = null,
    depth_bwd: cu.CUfunction = null,
    c1d_fwd_p1: cu.CUfunction = null,
    c1d_fwd_ic: cu.CUfunction = null,
    c1d_fwd_em: cu.CUfunction = null,
    c1d_bwd_p1: cu.CUfunction = null,
    c1d_bwd_ic: cu.CUfunction = null,
    c1d_bwd_em: cu.CUfunction = null,
    c1d_red_dbg: cu.CUfunction = null,
    c2d_prep_fwd: cu.CUfunction = null,
    c2d_fwd: cu.CUfunction = null,
    c2d_bwd: cu.CUfunction = null,
    c2d_reapply: cu.CUfunction = null,
    c2d_prep_bwd: cu.CUfunction = null,
    q1d_fwd_p1: cu.CUfunction = null,
    q1d_fwd_ic: cu.CUfunction = null,
    q1d_fwd_em: cu.CUfunction = null,
    q1d_bwd_p1: cu.CUfunction = null,
    q1d_bwd_ic: cu.CUfunction = null,
    q1d_bwd_em: cu.CUfunction = null,
    q2d_prep_fwd: cu.CUfunction = null,
    q2d_fwd: cu.CUfunction = null,
    q2d_bwd: cu.CUfunction = null,
    q2d_reapply: cu.CUfunction = null,
    q2d_prep_bwd: cu.CUfunction = null,
    q2d_prep_fwd_wy: cu.CUfunction = null,
    q2d_build_T_inv_L_and_QA: cu.CUfunction = null,
    q2d_expand_M_to_A256: cu.CUfunction = null,
    q2d_elem_op: cu.CUfunction = null,
    q2d_planar_interleave: cu.CUfunction = null,
    q2d_mask_dQA_dAA: cu.CUfunction = null,
    q2d_chunk_prep_bwd: cu.CUfunction = null,
    dendritic_1d_fwd: cu.CUfunction = null,
    dendritic_1d_bwd_dy: cu.CUfunction = null,
    dendritic_1d_add_du_bf16: cu.CUfunction = null,

    fn init() PkKernels {
        var self = PkKernels{};
        cu.checkCu(cu.cuModuleLoadData(&self.cmod, pk_cubin.ptr), "load pk cubin");
        cu.checkCu(cu.cuModuleGetFunction(&self.prep_fwd, self.cmod, "pk_prep_fwd"), "get pk_prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.sparse_fwd, self.cmod, "pk_sparse_householder_fwd"), "get pk_sparse_householder_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.sparse_bwd, self.cmod, "pk_sparse_householder_bwd"), "get pk_sparse_householder_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.sparse_reapply, self.cmod, "pk_sparse_reapply_fwd"), "get pk_sparse_reapply_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.prep_bwd, self.cmod, "pk_prep_bwd"), "get pk_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.depth_fwd, self.cmod, "depth_res_fwd"), "get depth_res_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.depth_bwd, self.cmod, "depth_res_bwd"), "get depth_res_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_fwd_p1, self.cmod, "complex_1d_fwd_pass1"), "get c1d_fwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_fwd_ic, self.cmod, "complex_1d_fwd_interchunk"), "get c1d_fwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_fwd_em, self.cmod, "complex_1d_fwd_emit"), "get c1d_fwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_bwd_p1, self.cmod, "complex_1d_bwd_pass1"), "get c1d_bwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_bwd_ic, self.cmod, "complex_1d_bwd_interchunk"), "get c1d_bwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_bwd_em, self.cmod, "complex_1d_bwd_emit"), "get c1d_bwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_red_dbg, self.cmod, "complex_1d_reduce_dbg"), "get c1d_red_dbg");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_prep_fwd, self.cmod, "c2d_prep_fwd"), "get c2d_prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_fwd, self.cmod, "c2d_fwd"), "get c2d_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_bwd, self.cmod, "c2d_bwd"), "get c2d_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_reapply, self.cmod, "c2d_reapply"), "get c2d_reapply");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_prep_bwd, self.cmod, "c2d_prep_bwd"), "get c2d_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_fwd_p1, self.cmod, "quat_1d_fwd_pass1"), "get q1d_fwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_fwd_ic, self.cmod, "quat_1d_fwd_interchunk"), "get q1d_fwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_fwd_em, self.cmod, "quat_1d_fwd_emit"), "get q1d_fwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_bwd_p1, self.cmod, "quat_1d_bwd_pass1"), "get q1d_bwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_bwd_ic, self.cmod, "quat_1d_bwd_interchunk"), "get q1d_bwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_bwd_em, self.cmod, "quat_1d_bwd_emit"), "get q1d_bwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_prep_fwd, self.cmod, "q2d_prep_fwd"), "get q2d_prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_fwd, self.cmod, "q2d_fwd"), "get q2d_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_bwd, self.cmod, "q2d_bwd"), "get q2d_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_reapply, self.cmod, "q2d_reapply"), "get q2d_reapply");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_prep_bwd, self.cmod, "q2d_prep_bwd"), "get q2d_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_prep_fwd_wy, self.cmod, "q2d_prep_fwd_wy"), "get q2d_prep_fwd_wy");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_build_T_inv_L_and_QA, self.cmod, "q2d_build_T_inv_L_and_QA"), "get q2d_build_T_inv_L_and_QA");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_expand_M_to_A256, self.cmod, "q2d_expand_M_to_A256"), "get q2d_expand_M_to_A256");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_elem_op, self.cmod, "q2d_elem_op"), "get q2d_elem_op");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_planar_interleave, self.cmod, "q2d_planar_interleave"), "get q2d_planar_interleave");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_mask_dQA_dAA, self.cmod, "q2d_mask_dQA_dAA"), "get q2d_mask_dQA_dAA");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_chunk_prep_bwd, self.cmod, "q2d_chunk_prep_bwd"), "get q2d_chunk_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.dendritic_1d_fwd, self.cmod, "dendritic_1d_fwd"), "get dendritic_1d_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.dendritic_1d_bwd_dy, self.cmod, "dendritic_1d_bwd_dy"), "get dendritic_1d_bwd_dy");
        cu.checkCu(cu.cuModuleGetFunction(&self.dendritic_1d_add_du_bf16, self.cmod, "dendritic_1d_add_du_bf16"), "get dendritic_1d_add_du_bf16");
        return self;
    }
};

fn top8AbsCpu(src: []const f64, out_idx: *[8]usize, out_val: *[8]f64) void {
    for (0..8) |k| {
        var best_abs: f64 = -1.0;
        var best_val: f64 = 0.0;
        var best_i: usize = 0;
        for (src, 0..) |v, j| {
            var used = false;
            for (0..k) |p| {
                if (out_idx[p] == j) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const av = @abs(v);
                if (av > best_abs) {
                    best_abs = av;
                    best_val = v;
                    best_i = j;
                }
            }
        }
        out_idx[k] = best_i;
        out_val[k] = best_val;
    }
}

fn pkForwardLossFp64(
    gpa: std.mem.Allocator,
    P: []const f64,
    bg0: f64,
    dY: []const f64,
    C: usize,
    D: usize,
) !f64 {
    const M = D * D;
    const H = try gpa.alloc(f64, M * D);
    defer gpa.free(H);
    @memset(H, 0.0);

    var loss: f64 = 0.0;
    for (0..C) |t| {
        const pb = t * 6 * D;
        var a_ir: [8]usize = undefined;
        var a_ic: [8]usize = undefined;
        var a_vr: [8]f64 = undefined;
        var a_vc: [8]f64 = undefined;
        top8AbsCpu(P[pb + D ..][0..D], &a_ir, &a_vr);
        top8AbsCpu(P[pb + 2 * D ..][0..D], &a_ic, &a_vc);

        var q_ir: [8]usize = undefined;
        var q_ic: [8]usize = undefined;
        var q_vr: [8]f64 = undefined;
        var q_vc: [8]f64 = undefined;
        top8AbsCpu(P[pb + 3 * D ..][0..D], &q_ir, &q_vr);
        top8AbsCpu(P[pb + 4 * D ..][0..D], &q_ic, &q_vc);

        var idx_a: [64]usize = undefined;
        var wa: [64]f64 = undefined;
        var asq: f64 = L2_EPS;
        var idx_q: [64]usize = undefined;
        var wq: [64]f64 = undefined;
        var qsq: f64 = L2_EPS;
        for (0..8) |i| {
            for (0..8) |j| {
                const s = i * 8 + j;
                idx_a[s] = a_ir[i] * D + a_ic[j];
                wa[s] = a_vr[i] * a_vc[j];
                asq += wa[s] * wa[s];
                idx_q[s] = q_ir[i] * D + q_ic[j];
                wq[s] = q_vr[i] * q_vc[j];
                qsq += wq[s] * wq[s];
            }
        }
        const ars = 1.0 / @sqrt(asq);
        const qrs = 1.0 / @sqrt(qsq);
        for (0..64) |s| {
            wa[s] *= ars;
            wq[s] *= qrs;
        }
        const g = P[pb + 5 * D] + bg0;
        const g2 = g * g;
        const beta = (2.0 * g2) / (1.0 + g2);

        for (0..D) |d| {
            var k_td: f64 = 0.0;
            for (0..64) |s| k_td += wa[s] * H[idx_a[s] * D + d];
            const delta = beta * (P[pb + d] - k_td);
            for (0..64) |s| H[idx_a[s] * D + d] += wa[s] * delta;
            var y_td: f64 = 0.0;
            for (0..64) |s| y_td += wq[s] * H[idx_q[s] * D + d];
            loss += y_td * dY[t * D + d];
        }
    }
    return loss;
}

fn depthResLossFp64(B_in: []const f64, w_d: []const f64, dX: []const f64, K: usize, T: usize, D: usize) f64 {
    const inv_sd = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
    var loss: f64 = 0.0;
    for (0..T) |t| {
        var s: [16]f64 = undefined;
        var sum_sq: f64 = L2_EPS;
        for (0..K) |k| {
            var acc: f64 = 0.0;
            const off = (k * T + t) * D;
            for (0..D) |d| acc += w_d[d] * B_in[off + d];
            s[k] = acc * inv_sd;
            sum_sq += s[k] * s[k];
        }
        for (0..D) |d| {
            var mix: f64 = 0.0;
            for (0..K) |k| {
                const alpha = (s[k] * s[k]) / sum_sq;
                mix += alpha * B_in[(k * T + t) * D + d];
            }
            loss += mix * dX[t * D + d];
        }
    }
    return loss;
}

inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn fillMqarBatch(n_pairs: usize, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
    const n_keys: usize = if (n_pairs <= 64) 64 else 120;
    const val_base: u8 = @intCast(n_keys + 1);
    var keys_pool: [128]u8 = undefined;
    var pos_pool: [2048]usize = undefined;
    var q_order: [128]usize = undefined;
    for (0..B) |bi| {
        const s = seq[bi * C ..][0..C];
        const y = tgt[bi * C ..][0..C];
        @memset(s, 0);
        @memset(y, -1);
        for (0..n_keys) |i| keys_pool[i] = @intCast(i + 1);
        rng.shuffle(u8, keys_pool[0..n_keys]);
        var vals: [128]u8 = undefined;
        for (0..n_pairs) |pi| {
            vals[pi] = val_base + rng.uintLessThan(u8, @intCast(n_keys));
            s[2 * pi] = keys_pool[pi];
            s[2 * pi + 1] = vals[pi];
            q_order[pi] = pi;
        }
        const q_lo = if (C >= 1024) C - n_pairs - 64 else 2 * n_pairs + 8;
        const n_avail = (C - 1) - q_lo;
        for (0..n_avail) |i| pos_pool[i] = q_lo + i;
        rng.shuffle(usize, pos_pool[0..n_avail]);
        const chosen = pos_pool[0..n_pairs];
        std.mem.sort(usize, chosen, {}, std.sort.asc(usize));
        rng.shuffle(usize, q_order[0..n_pairs]);
        for (0..n_pairs) |qi| {
            const p_idx = q_order[qi];
            s[chosen[qi]] = keys_pool[p_idx];
            y[chosen[qi]] = vals[p_idx];
        }
    }
}

fn runMqarModel(
    gpa: std.mem.Allocator,
    D: u32,
    L: u32,
    M: u32,
    pk_layer: ?u32,
    n_pairs: usize,
    C: u32,
    B: u32,
    steps: usize,
    lr: f32,
) !f64 {
    const lay = mslot.MslotLayout.computeWithPk(D, L, M, pk_layer);
    const pk_st_b: usize = if (pk_layer != null) @as(usize, D) * @as(usize, D) * @as(usize, D) * 4 else 0;
    const perm_b = lay.n_total * 20 + @as(usize, L) * @as(usize, M) * @as(usize, D) * 8 + pk_st_b + 64 * 1024 * 1024;
    const work_b = 1024 * 1024 * 1024 + pk_st_b * @as(usize, B) * 3;
    var eng = mg.GpuEngineV6.init(perm_b, work_b);
    defer eng.deinit();
    var mod = try mslot.MslotModel.initWithOptAndPk(&eng, gpa, D, L, M, 0x2026_5555, .adamw, pk_layer);

    const T: usize = @as(usize, B) * @as(usize, C);
    const seq = try gpa.alloc(i16, T);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, T);
    defer gpa.free(tgt);
    const loss_h = try gpa.alloc(f32, T);
    defer gpa.free(loss_h);

    const st_bytes = mod.stateFloatsPerBatch() * @as(usize, B) * @sizeOf(f32);
    const d_st = eng.work_arena.alloc(st_bytes);
    const d_loss = eng.work_arena.alloc(T * @sizeOf(f32));

    var prng = std.Random.DefaultPrng.init(2000 + n_pairs);
    const rng = prng.random();
    const n_tot: u32 = @intCast(mod.layout.n_total);
    const n_dec: u32 = @intCast(mod.layout.n_decay);
    const n_blk: u32 = @min(@as(u32, 256), (n_tot + 255) / 256);

    for (0..steps) |st| {
        fillMqarBatch(n_pairs, rng, seq, tgt, B, C);
        var n_val: usize = 0;
        for (tgt) |y| {
            if (y >= 0) n_val += 1;
        }
        cu.checkCu(cu.cuMemsetD32Async(d_st, 0, st_bytes / 4, eng.stream), "z st");
        cu.checkCu(cu.cuMemsetD32Async(mod.d_grad_f32, 0, mod.layout.n_total, eng.stream), "z g");
        mod.enqueueForwardBackward(&eng, seq, tgt, d_st, B, C, true, d_loss);
        mod.opt_step += 1;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(@max(@as(usize, 1), n_val)));
        {
            var pg = mod.d_grad_f32;
            var psq = mod.d_partial_sq;
            var pnt = n_tot;
            var pinv = inv_toks;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&psq), @ptrCast(&pnt), @ptrCast(&pinv) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.grad_norm_partial_sq, n_blk, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gn");
        }
        {
            var psq = mod.d_partial_sq;
            var pls = d_loss;
            var psn = mod.d_scale_norm;
            var pnb = n_blk;
            var plt: u32 = @intCast(T);
            var pinv = inv_toks;
            var pmgn: f32 = 1.0;
            var args = [_]*anyopaque{ @ptrCast(&psq), @ptrCast(&pls), @ptrCast(&psn), @ptrCast(&pnb), @ptrCast(&plt), @ptrCast(&pinv), @ptrCast(&pmgn) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.finalize_grad_clip, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gc");
        }
        const sf: f64 = @floatFromInt(mod.opt_step);
        const ibc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.9, sf)));
        const ibc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.999, sf)));
        const wf: f32 = @min(@as(f32, 1.0), @as(f32, @floatFromInt(st + 1)) / 50.0);
        {
            var pwf = mod.d_W_f32;
            var pwb = mod.d_W_bf16;
            var pg = mod.d_grad_f32;
            var pm = mod.d_m_f32;
            var pv = mod.d_v_f32;
            var psn = mod.d_scale_norm;
            var pnd = n_dec;
            var pnt = n_tot;
            var plr = lr * wf;
            var pb1: f32 = 0.9;
            var pb2: f32 = 0.999;
            var pib1 = ibc1;
            var pib2 = ibc2;
            var peps: f32 = 1.0e-8;
            var pwd: f32 = 0.01;
            var args = [_]*anyopaque{ @ptrCast(&pwf), @ptrCast(&pwb), @ptrCast(&pg), @ptrCast(&pm), @ptrCast(&pv), @ptrCast(&psn), @ptrCast(&pnd), @ptrCast(&pnt), @ptrCast(&plr), @ptrCast(&pb1), @ptrCast(&pb2), @ptrCast(&pib1), @ptrCast(&pib2), @ptrCast(&peps), @ptrCast(&pwd) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.adamw_step_unified, (n_tot + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "aw");
        }
    }

    // Eval over 8 batches (loss < ln(2) => top-1 exact match proxy, plus exact mean CE)
    var erng_impl = std.Random.DefaultPrng.init(9999 + n_pairs);
    const erng = erng_impl.random();
    var tot_loss: f64 = 0.0;
    var tot_hit: usize = 0;
    var tot_n: usize = 0;
    for (0..8) |_| {
        fillMqarBatch(n_pairs, erng, seq, tgt, B, C);
        cu.checkCu(cu.cuMemsetD32Async(d_st, 0, st_bytes / 4, eng.stream), "z est");
        mod.forwardBackwardBatchGpu(&eng, seq, tgt, d_st, B, C, false, loss_h, null);
        for (tgt, loss_h) |y, lv| {
            if (y >= 0) {
                tot_loss += @floatCast(lv);
                if (lv < 0.693147) tot_hit += 1; // p(target) > 0.5 => guaranteed argmax hit!
                tot_n += 1;
            }
        }
    }
    const acc = 100.0 * @as(f64, @floatFromInt(tot_hit)) / @as(f64, @floatFromInt(@max(@as(usize, 1), tot_n)));
    std.debug.print("  [MQAR-{d:3} | {s:14}] mean_CE={d:.4} | guaranteed_top1>={d:6.2}%\n", .{
        n_pairs,
        if (pk_layer != null) "PK M=D^2(16k)" else "Dense M=64",
        tot_loss / @as(f64, @floatFromInt(@max(@as(usize, 1), tot_n))),
        acc,
    });
    return acc;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var mqar_ab = false;
    var far_mqar = false;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--mqar-ab")) mqar_ab = true;
        if (std.mem.eql(u8, arg, "--far-mqar")) far_mqar = true;
    }
    if (far_mqar) {
        std.debug.print("=== FAR-HORIZON MQAR-96 @ L=1024 (~760 distractor gap, D=128, L=4, B=8, 1600 steps) ===\n", .{});
        _ = try runMqarModel(gpa, 128, 4, 64, null, 96, 1024, 8, 1600, 2e-3);
        _ = try runMqarModel(gpa, 128, 4, 64, 3, 96, 1024, 8, 1600, 2e-3);
        return;
    }
    if (mqar_ab) {
        std.debug.print("=== MQAR CAPACITY A/B (D=128, L=4, B=8, lr=2e-3, 1200 steps) ===\n", .{});
        _ = try runMqarModel(gpa, 128, 4, 64, null, 24, 160, 8, 1200, 2e-3);
        _ = try runMqarModel(gpa, 128, 4, 64, 3, 24, 160, 8, 1200, 2e-3);
        _ = try runMqarModel(gpa, 128, 4, 64, null, 96, 384, 8, 1600, 2e-3);
        _ = try runMqarModel(gpa, 128, 4, 64, 3, 96, 384, 8, 1600, 2e-3);
        return;
    }
    var eng = mg.GpuEngineV6.init(64 * 1024 * 1024, 512 * 1024 * 1024);
    defer eng.deinit();
    const pk = PkKernels.init();

    // 1. Prove `M = D^2` Product-Key Sparse Householder (`D = 32, M = 1024, C = 16`)
    {
        const D: u32 = 32;
        const M: u32 = D * D;
        const C: u32 = 16;
        const T: u32 = C;
        const n_ctas: u32 = D / 4;

        var prng = std.Random.DefaultPrng.init(0x2026_1213);
        const rng = prng.random();

        const P_f64 = try gpa.alloc(f64, T * 6 * D);
        defer gpa.free(P_f64);
        const P_f32 = try gpa.alloc(f32, T * 6 * D);
        defer gpa.free(P_f32);
        const dY_f64 = try gpa.alloc(f64, T * D);
        defer gpa.free(dY_f64);
        const dY_f32 = try gpa.alloc(f32, T * D);
        defer gpa.free(dY_f32);
        for (0..P_f64.len) |i| {
            const v = rng.floatNorm(f64) * 0.5;
            P_f32[i] = @floatCast(v);
            P_f64[i] = @floatCast(P_f32[i]);
        }
        for (0..dY_f64.len) |i| {
            const v = rng.floatNorm(f64) * 0.5;
            dY_f32[i] = @floatCast(v);
            dY_f64[i] = @floatCast(dY_f32[i]);
        }
        var bg_f32: [D]f32 = @splat(0.0);
        bg_f32[0] = 0.85;
        const bg0_f64: f64 = @floatCast(bg_f32[0]);

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_P = eng.work_arena.alloc(P_f32.len * 4);
        const d_bg = eng.work_arena.alloc(D * 4);
        const d_U = eng.work_arena.alloc(T * D * 4);
        const d_a_ir = eng.work_arena.alloc(T * 8 * 4);
        const d_a_ic = eng.work_arena.alloc(T * 8 * 4);
        const d_a_vr = eng.work_arena.alloc(T * 8 * 4);
        const d_a_vc = eng.work_arena.alloc(T * 8 * 4);
        const d_idx_a = eng.work_arena.alloc(T * 64 * 4);
        const d_wa = eng.work_arena.alloc(T * 64 * 4);
        const d_ars = eng.work_arena.alloc(T * 4);
        const d_q_ir = eng.work_arena.alloc(T * 8 * 4);
        const d_q_ic = eng.work_arena.alloc(T * 8 * 4);
        const d_q_vr = eng.work_arena.alloc(T * 8 * 4);
        const d_q_vc = eng.work_arena.alloc(T * 8 * 4);
        const d_idx_q = eng.work_arena.alloc(T * 64 * 4);
        const d_wq = eng.work_arena.alloc(T * 64 * 4);
        const d_qrs = eng.work_arena.alloc(T * 4);
        const d_beta = eng.work_arena.alloc(T * 4);
        const d_g = eng.work_arena.alloc(T * 4);
        const d_H = eng.work_arena.alloc(@as(usize, M) * D * 4);
        const d_dH = eng.work_arena.alloc(@as(usize, M) * D * 4);
        const d_k = eng.work_arena.alloc(T * D * 4);
        const d_Y = eng.work_arena.alloc(T * D * 4);
        const d_Yb = eng.work_arena.alloc(T * D * 2);
        const d_dY = eng.work_arena.alloc(T * D * 4);
        const d_dU = eng.work_arena.alloc(T * D * 4);
        const d_pdwq = eng.work_arena.alloc(T * n_ctas * 64 * 4);
        const d_pdwa = eng.work_arena.alloc(T * n_ctas * 64 * 4);
        const d_pdb = eng.work_arena.alloc(T * n_ctas * 4);
        const d_dPb = eng.work_arena.alloc(T * 6 * D * 2);
        const d_dg = eng.work_arena.alloc(T * 4);

        cu.checkCu(cu.cuMemcpyHtoD_v2(d_P, P_f32.ptr, P_f32.len * 4), "up P");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_bg, &bg_f32[0], D * 4), "up bg");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_dY, dY_f32.ptr, dY_f32.len * 4), "up dY");
        cu.checkCu(cu.cuMemsetD32Async(d_H, 0, M * D, eng.stream), "z H");
        cu.checkCu(cu.cuMemsetD32Async(d_dH, 0, M * D, eng.stream), "z dH");

        {
            var pP = d_P;
            var pbg = d_bg;
            var pU = d_U;
            var pair = d_a_ir;
            var paic = d_a_ic;
            var pavr = d_a_vr;
            var pavc = d_a_vc;
            var pia = d_idx_a;
            var pwa = d_wa;
            var pars = d_ars;
            var pqir = d_q_ir;
            var pqic = d_q_ic;
            var pqvr = d_q_vr;
            var pqvc = d_q_vc;
            var piq = d_idx_q;
            var pwq = d_wq;
            var pqrs = d_qrs;
            var pbt = d_beta;
            var pg = d_g;
            var pT = T;
            var pD = D;
            var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pair), @ptrCast(&paic), @ptrCast(&pavr), @ptrCast(&pavc), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&pars), @ptrCast(&pqir), @ptrCast(&pqic), @ptrCast(&pqvr), @ptrCast(&pqvc), @ptrCast(&piq), @ptrCast(&pwq), @ptrCast(&pqrs), @ptrCast(&pbt), @ptrCast(&pg), @ptrCast(&pT), @ptrCast(&pD) };
            cu.checkCu(cu.cuLaunchKernel(pk.prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_prep_fwd");
        }
        {
            var pU = d_U;
            var pia = d_idx_a;
            var pwa = d_wa;
            var piq = d_idx_q;
            var pwq = d_wq;
            var pbt = d_beta;
            var pH = d_H;
            var pk_o = d_k;
            var pY = d_Y;
            var pYb = d_Yb;
            var pC = C;
            var pD = D;
            var pM = M;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&piq), @ptrCast(&pwq), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pk_o), @ptrCast(&pY), @ptrCast(&pYb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
            cu.checkCu(cu.cuLaunchKernel(pk.sparse_fwd, n_ctas, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_fwd");
        }

        eng.sync();
        const H_fwd = try gpa.alloc(f32, M * D);
        defer gpa.free(H_fwd);
        const Y_gpu = try gpa.alloc(f32, T * D);
        defer gpa.free(Y_gpu);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_fwd.ptr, d_H, H_fwd.len * 4), "dl H_fwd");
        cu.checkCu(cu.cuMemcpyDtoH_v2(Y_gpu.ptr, d_Y, Y_gpu.len * 4), "dl Y");

        {
            var pU = d_U;
            var pks = d_k;
            var pia = d_idx_a;
            var pwa = d_wa;
            var piq = d_idx_q;
            var pwq = d_wq;
            var pbt = d_beta;
            var pdY = d_dY;
            var pH = d_H;
            var pdH = d_dH;
            var pdU = d_dU;
            var ppq = d_pdwq;
            var ppa = d_pdwa;
            var ppb = d_pdb;
            var pC = C;
            var pD = D;
            var pM = M;
            var pTtot = T;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&piq), @ptrCast(&pwq), @ptrCast(&pbt), @ptrCast(&pdY), @ptrCast(&pH), @ptrCast(&pdH), @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pTtot) };
            cu.checkCu(cu.cuLaunchKernel(pk.sparse_bwd, n_ctas, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_bwd");
        }
        {
            var pU = d_U;
            var pks = d_k;
            var pia = d_idx_a;
            var pwa = d_wa;
            var pbt = d_beta;
            var pH = d_H;
            var pC = C;
            var pD = D;
            var pM = M;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
            cu.checkCu(cu.cuLaunchKernel(pk.sparse_reapply, n_ctas, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_reapply");
        }
        {
            var pdU = d_dU;
            var ppq = d_pdwq;
            var ppa = d_pdwa;
            var ppb = d_pdb;
            var pair = d_a_ir;
            var paic = d_a_ic;
            var pavr = d_a_vr;
            var pavc = d_a_vc;
            var pwa = d_wa;
            var pars = d_ars;
            var pqir = d_q_ir;
            var pqic = d_q_ic;
            var pqvr = d_q_vr;
            var pqvc = d_q_vc;
            var pwq = d_wq;
            var pqrs = d_qrs;
            var pg = d_g;
            var pdPb = d_dPb;
            var pdg = d_dg;
            var pT = T;
            var pD = D;
            var pnc = n_ctas;
            var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppb), @ptrCast(&pair), @ptrCast(&paic), @ptrCast(&pavr), @ptrCast(&pavc), @ptrCast(&pwa), @ptrCast(&pars), @ptrCast(&pqir), @ptrCast(&pqic), @ptrCast(&pqvr), @ptrCast(&pqvc), @ptrCast(&pwq), @ptrCast(&pqrs), @ptrCast(&pg), @ptrCast(&pdPb), @ptrCast(&pdg), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pnc) };
            cu.checkCu(cu.cuLaunchKernel(pk.prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_prep_bwd");
        }
        eng.sync();

        const H_re = try gpa.alloc(f32, M * D);
        defer gpa.free(H_re);
        const dP_bf16 = try gpa.alloc(u16, T * 6 * D);
        defer gpa.free(dP_bf16);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_re.ptr, d_H, H_re.len * 4), "dl H_re");
        cu.checkCu(cu.cuMemcpyDtoH_v2(dP_bf16.ptr, d_dPb, dP_bf16.len * 2), "dl dP");

        var max_h_diff: f32 = 0.0;
        for (H_fwd, H_re) |a, b| max_h_diff = @max(max_h_diff, @abs(a - b));

        var loss_gpu: f64 = 0.0;
        for (Y_gpu, dY_f64) |yv, dyv| loss_gpu += @as(f64, yv) * dyv;
        const loss_ref = try pkForwardLossFp64(gpa, P_f64, bg0_f64, dY_f64, C, D);

        // Central finite differences on P_f64 (sample 128 non-zero gradient entries)
        const eps: f64 = 1.0e-5;
        var dot_g: f64 = 0.0;
        var n_gpu: f64 = 0.0;
        var n_fd: f64 = 0.0;
        var checked: usize = 0;
        for (0..P_f64.len) |idx| {
            const g_gpu: f64 = @floatCast(bf16BitsToF32(dP_bf16[idx]));
            if (@abs(g_gpu) < 1.0e-5 and (idx % 17) != 0) continue;
            const orig = P_f64[idx];
            P_f64[idx] = orig + eps;
            const lp = try pkForwardLossFp64(gpa, P_f64, bg0_f64, dY_f64, C, D);
            P_f64[idx] = orig - eps;
            const lm = try pkForwardLossFp64(gpa, P_f64, bg0_f64, dY_f64, C, D);
            P_f64[idx] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            dot_g += g_gpu * g_fd;
            n_gpu += g_gpu * g_gpu;
            n_fd += g_fd * g_fd;
            checked += 1;
            if (checked >= 160) break;
        }
        const cos_pk = dot_g / (@sqrt(n_gpu * n_fd) + 1.0e-30);
        std.debug.print(
            "[PK M=D^2 PROOF] D={d} M={d} C={d} | Loss(FP64={d:.6}, GPU={d:.6}, diff={e:.2}) | H_reapply_err={e:.2} | cos(GPU_grad, FP64_FD)={d:.6} ({d} checked)\n",
            .{ D, M, C, loss_ref, loss_gpu, @abs(loss_ref - loss_gpu), max_h_diff, cos_pk, checked },
        );
    }

    // 2. Prove Rational Depth-Wise Residual Routing (`K = 4, T = 16, D = 32`)
    {
        const K: u32 = 4;
        const T: u32 = 16;
        const D: u32 = 32;
        const inv_sd: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        var prng = std.Random.DefaultPrng.init(0x2026_9999);
        const rng = prng.random();
        const B_f64 = try gpa.alloc(f64, K * T * D);
        defer gpa.free(B_f64);
        const B_f32 = try gpa.alloc(f32, K * T * D);
        defer gpa.free(B_f32);
        const w_f64 = try gpa.alloc(f64, D);
        defer gpa.free(w_f64);
        const w_f32 = try gpa.alloc(f32, D);
        defer gpa.free(w_f32);
        const dX_f64 = try gpa.alloc(f64, T * D);
        defer gpa.free(dX_f64);
        const dX_f32 = try gpa.alloc(f32, T * D);
        defer gpa.free(dX_f32);

        for (0..B_f64.len) |i| {
            B_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            B_f64[i] = @floatCast(B_f32[i]);
        }
        for (0..D) |i| {
            w_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            w_f64[i] = @floatCast(w_f32[i]);
        }
        for (0..dX_f64.len) |i| {
            dX_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            dX_f64[i] = @floatCast(dX_f32[i]);
        }

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_B = eng.work_arena.alloc(B_f32.len * 4);
        const d_w = eng.work_arena.alloc(D * 4);
        const d_Xm = eng.work_arena.alloc(T * D * 4);
        const d_s = eng.work_arena.alloc(T * K * 4);
        const d_al = eng.work_arena.alloc(T * K * 4);
        const d_dXm = eng.work_arena.alloc(T * D * 4);
        const d_dB = eng.work_arena.alloc(B_f32.len * 4);
        const d_dwt = eng.work_arena.alloc(T * D * 4);

        cu.checkCu(cu.cuMemcpyHtoD_v2(d_B, B_f32.ptr, B_f32.len * 4), "up B");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_w, w_f32.ptr, D * 4), "up w");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_dXm, dX_f32.ptr, dX_f32.len * 4), "up dXm");
        cu.checkCu(cu.cuMemsetD32Async(d_dB, 0, K * T * D, eng.stream), "z dB");

        {
            var pB = d_B;
            var pw = d_w;
            var pXm = d_Xm;
            var ps = d_s;
            var pal = d_al;
            var pK = K;
            var pT = T;
            var pD = D;
            var pisd = inv_sd;
            var args = [_]*anyopaque{ @ptrCast(&pB), @ptrCast(&pw), @ptrCast(&pXm), @ptrCast(&ps), @ptrCast(&pal), @ptrCast(&pK), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pisd) };
            cu.checkCu(cu.cuLaunchKernel(pk.depth_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "depth_fwd");
        }
        {
            var pB = d_B;
            var pw = d_w;
            var ps = d_s;
            var pal = d_al;
            var pdXm = d_dXm;
            var pdB = d_dB;
            var pdwt = d_dwt;
            var pK = K;
            var pT = T;
            var pD = D;
            var pisd = inv_sd;
            var args = [_]*anyopaque{ @ptrCast(&pB), @ptrCast(&pw), @ptrCast(&ps), @ptrCast(&pal), @ptrCast(&pdXm), @ptrCast(&pdB), @ptrCast(&pdwt), @ptrCast(&pK), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pisd) };
            cu.checkCu(cu.cuLaunchKernel(pk.depth_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "depth_bwd");
        }
        eng.sync();

        const Xm_gpu = try gpa.alloc(f32, T * D);
        defer gpa.free(Xm_gpu);
        const dB_gpu = try gpa.alloc(f32, K * T * D);
        defer gpa.free(dB_gpu);
        const dwt_gpu = try gpa.alloc(f32, T * D);
        defer gpa.free(dwt_gpu);
        cu.checkCu(cu.cuMemcpyDtoH_v2(Xm_gpu.ptr, d_Xm, Xm_gpu.len * 4), "dl Xm");
        cu.checkCu(cu.cuMemcpyDtoH_v2(dB_gpu.ptr, d_dB, dB_gpu.len * 4), "dl dB");
        cu.checkCu(cu.cuMemcpyDtoH_v2(dwt_gpu.ptr, d_dwt, dwt_gpu.len * 4), "dl dwt");

        var loss_gpu: f64 = 0.0;
        for (Xm_gpu, dX_f64) |xv, dxv| loss_gpu += @as(f64, xv) * dxv;
        const loss_ref = depthResLossFp64(B_f64, w_f64, dX_f64, K, T, D);

        const eps: f64 = 1.0e-5;
        var dot_g: f64 = 0.0;
        var n_gpu: f64 = 0.0;
        var n_fd: f64 = 0.0;
        for (0..D) |d| {
            var gw_gpu: f64 = 0.0;
            for (0..T) |t| gw_gpu += @floatCast(dwt_gpu[t * D + d]);
            const orig = w_f64[d];
            w_f64[d] = orig + eps;
            const lp = depthResLossFp64(B_f64, w_f64, dX_f64, K, T, D);
            w_f64[d] = orig - eps;
            const lm = depthResLossFp64(B_f64, w_f64, dX_f64, K, T, D);
            w_f64[d] = orig;
            const gw_fd = (lp - lm) / (2.0 * eps);
            dot_g += gw_gpu * gw_fd;
            n_gpu += gw_gpu * gw_gpu;
            n_fd += gw_fd * gw_fd;
        }
        const cos_w = dot_g / (@sqrt(n_gpu * n_fd) + 1.0e-30);
        std.debug.print(
            "[DEPTH-RES PROOF] K={d} T={d} D={d} | Loss(FP64={d:.6}, GPU={d:.6}, diff={e:.2}) | cos(GPU_dw, FP64_FD)={d:.6}\n",
            .{ K, T, D, loss_ref, loss_gpu, @abs(loss_ref - loss_gpu), cos_w },
        );
    }

    // 3. Prove Complex Cayley 1D Resolvent (`C = 160` = 2 chunks, `D = 32` = 16 complex channels)
    {
        const C: u32 = 160;
        const D: u32 = 32;
        const n_tc: u32 = (C + 127) / 128;
        const blks: u32 = ((D >> 1) + 63) / 64;

        var prng = std.Random.DefaultPrng.init(0x2026_C1D0);
        const rng = prng.random();
        const UG_f64 = try gpa.alloc(f64, C * 2 * D);
        defer gpa.free(UG_f64);
        const UG_f32 = try gpa.alloc(f32, C * 2 * D);
        defer gpa.free(UG_f32);
        const bg_f64 = try gpa.alloc(f64, D);
        defer gpa.free(bg_f64);
        const bg_f32 = try gpa.alloc(f32, D);
        defer gpa.free(bg_f32);
        const dY_f64 = try gpa.alloc(f64, C * D);
        defer gpa.free(dY_f64);
        const dY_f32 = try gpa.alloc(f32, C * D);
        defer gpa.free(dY_f32);
        for (0..UG_f64.len) |i| {
            UG_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            UG_f64[i] = @floatCast(UG_f32[i]);
        }
        for (0..D) |i| {
            bg_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            bg_f64[i] = @floatCast(bg_f32[i]);
        }
        for (0..dY_f64.len) |i| {
            dY_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            dY_f64[i] = @floatCast(dY_f32[i]);
        }

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_UG = eng.work_arena.alloc(UG_f32.len * 4);
        const d_bg = eng.work_arena.alloc(D * 4);
        const d_dY = eng.work_arena.alloc(dY_f32.len * 4);
        const d_cA = eng.work_arena.alloc(n_tc * D * 4);
        const d_cB = eng.work_arena.alloc(n_tc * D * 4);
        const d_cIn = eng.work_arena.alloc(n_tc * D * 4);
        const d_hs = eng.work_arena.alloc(D * 4);
        const d_hi = eng.work_arena.alloc(D * 4);
        const d_H = eng.work_arena.alloc(C * D * 4);
        const d_Yb = eng.work_arena.alloc(C * D * 2);
        const d_dUGb = eng.work_arena.alloc(C * 2 * D * 2);
        const d_dbp = eng.work_arena.alloc(n_tc * D * 4);
        const d_gbg = eng.work_arena.alloc(D * 4);

        cu.checkCu(cu.cuMemcpyHtoD_v2(d_UG, UG_f32.ptr, UG_f32.len * 4), "up UG");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_bg, bg_f32.ptr, D * 4), "up bg");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_dY, dY_f32.ptr, dY_f32.len * 4), "up dY");
        cu.checkCu(cu.cuMemsetD32Async(d_hs, 0, D, eng.stream), "z hs");
        cu.checkCu(cu.cuMemsetD32Async(d_hi, 0, D, eng.stream), "z hi");
        cu.checkCu(cu.cuMemsetD32Async(d_gbg, 0, D, eng.stream), "z gbg");

        {
            var pug = d_UG;
            var pbg = d_bg;
            var pca = d_cA;
            var pcb = d_cB;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_fwd_p1, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_fp1");
        }
        {
            var pca = d_cA;
            var pcb = d_cB;
            var phs = d_hs;
            var pcin = d_cIn;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_fwd_ic, blks, 1, 1, 64, 1, 1, 0, eng.stream, &args, null), "c1d_fic");
        }
        {
            var pug = d_UG;
            var pbg = d_bg;
            var pcin = d_cIn;
            var phs = d_hs;
            var phf = d_H;
            var phb = d_Yb;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pcin), @ptrCast(&phs), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_fwd_em, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_fem");
        }
        {
            var pug = d_UG;
            var pbg = d_bg;
            var pdy = d_dY;
            var pca = d_cA;
            var pcb = d_cB;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pdy), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_bwd_p1, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_bp1");
        }
        {
            var pca = d_cA;
            var pcb = d_cB;
            var pcin = d_cIn;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_bwd_ic, blks, 1, 1, 64, 1, 1, 0, eng.stream, &args, null), "c1d_bic");
        }
        {
            var pug = d_UG;
            var pbg = d_bg;
            var phf = d_H;
            var phi = d_hi;
            var pdy = d_dY;
            var pcin = d_cIn;
            var pdug = d_dUGb;
            var pdbp = d_dbp;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&phf), @ptrCast(&phi), @ptrCast(&pdy), @ptrCast(&pcin), @ptrCast(&pdug), @ptrCast(&pdbp), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_bwd_em, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_bem");
        }
        {
            var pp = d_dbp;
            var pdst = d_gbg;
            var pd = D;
            var ptot = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pd), @ptrCast(&ptot) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_red_dbg, (D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "c1d_rdb");
        }
        eng.sync();

        const H_gpu = try gpa.alloc(f32, C * D);
        defer gpa.free(H_gpu);
        const gbg_gpu = try gpa.alloc(f32, D);
        defer gpa.free(gbg_gpu);
        const dUG_bf16 = try gpa.alloc(u16, C * 2 * D);
        defer gpa.free(dUG_bf16);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_gpu.ptr, d_H, H_gpu.len * 4), "dl H");
        cu.checkCu(cu.cuMemcpyDtoH_v2(gbg_gpu.ptr, d_gbg, D * 4), "dl gbg");
        cu.checkCu(cu.cuMemcpyDtoH_v2(dUG_bf16.ptr, d_dUGb, dUG_bf16.len * 2), "dl dUG");

        const complex1dLoss = struct {
            fn eval(ug: []const f64, bg: []const f64, dy: []const f64, c_len: usize, d_len: usize) f64 {
                const hd = d_len / 2;
                var loss: f64 = 0.0;
                for (0..hd) |k| {
                    var hr: f64 = 0.0;
                    var hi: f64 = 0.0;
                    for (0..c_len) |t| {
                        const off = t * 2 * d_len;
                        const ur = ug[off + 2 * k];
                        const ui = ug[off + 2 * k + 1];
                        const g = ug[off + d_len + k] + bg[k];
                        const w = ug[off + d_len + hd + k] + bg[hd + k];
                        const g2 = g * g;
                        const p = 1.0 + g2;
                        const inv = 1.0 / (p * p + w * w);
                        const mr = (1.0 - g2 * g2 - w * w) * inv;
                        const mi = (-2.0 * w) * inv;
                        const dr = hr - ur;
                        const di = hi - ui;
                        hr = ur + mr * dr - mi * di;
                        hi = ui + mr * di + mi * dr;
                        loss += hr * dy[t * d_len + 2 * k] + hi * dy[t * d_len + 2 * k + 1];
                    }
                }
                return loss;
            }
        }.eval;

        var loss_gpu: f64 = 0.0;
        for (H_gpu, dY_f64) |hv, dyv| loss_gpu += @as(f64, hv) * dyv;
        const loss_ref = complex1dLoss(UG_f64, bg_f64, dY_f64, C, D);

        const eps: f64 = 1.0e-5;
        var dot_b: f64 = 0.0;
        var nb_g: f64 = 0.0;
        var nb_f: f64 = 0.0;
        for (0..D) |d| {
            const orig = bg_f64[d];
            bg_f64[d] = orig + eps;
            const lp = complex1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            bg_f64[d] = orig - eps;
            const lm = complex1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            bg_f64[d] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            const g_gpu: f64 = @floatCast(gbg_gpu[d]);
            dot_b += g_gpu * g_fd;
            nb_g += g_gpu * g_gpu;
            nb_f += g_fd * g_fd;
        }
        var dot_u: f64 = 0.0;
        var nu_g: f64 = 0.0;
        var nu_f: f64 = 0.0;
        var i_chk: usize = 0;
        while (i_chk < UG_f64.len) : (i_chk += 73) {
            const orig = UG_f64[i_chk];
            UG_f64[i_chk] = orig + eps;
            const lp = complex1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            UG_f64[i_chk] = orig - eps;
            const lm = complex1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            UG_f64[i_chk] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            const g_gpu: f64 = @floatCast(bf16BitsToF32(dUG_bf16[i_chk]));
            dot_u += g_gpu * g_fd;
            nu_g += g_gpu * g_gpu;
            nu_f += g_fd * g_fd;
        }
        std.debug.print(
            "[COMPLEX-1D PROOF] C={d} D={d} (2 chunks) | Loss(FP64={d:.6}, GPU={d:.6}, diff={e:.2}) | cos(d_bg)={d:.6} | cos(d_UG)={d:.6}\n",
            .{ C, D, loss_ref, loss_gpu, @abs(loss_ref - loss_gpu), dot_b / (@sqrt(nb_g * nb_f) + 1e-30), dot_u / (@sqrt(nu_g * nu_f) + 1e-30) },
        );
    }

    // 4. Prove Complex Unitary 2D Householder (`D = 32, M = 64, C = 16`)
    {
        const D: u32 = 32;
        const M: u32 = 64;
        const C: u32 = 16;
        const T: u32 = C;
        const P_s: u32 = D + 2 * M + 8;
        const n_ctas: u32 = D / 8;

        var prng = std.Random.DefaultPrng.init(0x2026_C2D0);
        const rng = prng.random();
        const P_f64 = try gpa.alloc(f64, T * P_s);
        defer gpa.free(P_f64);
        const P_f32 = try gpa.alloc(f32, T * P_s);
        defer gpa.free(P_f32);
        const dY_f64 = try gpa.alloc(f64, T * D);
        defer gpa.free(dY_f64);
        const dY_f32 = try gpa.alloc(f32, T * D);
        defer gpa.free(dY_f32);
        for (0..P_f64.len) |i| {
            P_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            P_f64[i] = @floatCast(P_f32[i]);
        }
        for (0..dY_f64.len) |i| {
            dY_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            dY_f64[i] = @floatCast(dY_f32[i]);
        }
        var bg_f32: [D]f32 = @splat(0.0);
        bg_f32[0] = 0.8;
        bg_f32[1] = -0.4;
        const bg0: f64 = @floatCast(bg_f32[0]);
        const bg1: f64 = @floatCast(bg_f32[1]);

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_P = eng.work_arena.alloc(P_f32.len * 4);
        const d_bg = eng.work_arena.alloc(D * 4);
        const d_U = eng.work_arena.alloc(T * D * 4);
        const d_A = eng.work_arena.alloc(T * M * 4);
        const d_Q = eng.work_arena.alloc(T * M * 4);
        const d_ars = eng.work_arena.alloc(T * 4);
        const d_qrs = eng.work_arena.alloc(T * 4);
        const d_g = eng.work_arena.alloc(T * 4);
        const d_w = eng.work_arena.alloc(T * 4);
        const d_br = eng.work_arena.alloc(T * 4);
        const d_bi = eng.work_arena.alloc(T * 4);
        const d_H = eng.work_arena.alloc(M * D * 4);
        const d_ks = eng.work_arena.alloc(T * D * 4);
        const d_Y = eng.work_arena.alloc(T * D * 4);
        const d_Yb = eng.work_arena.alloc(T * D * 2);
        const d_dY = eng.work_arena.alloc(T * D * 4);
        const d_dU = eng.work_arena.alloc(T * D * 4);
        const d_pdQ = eng.work_arena.alloc(T * n_ctas * M * 4);
        const d_pdA = eng.work_arena.alloc(T * n_ctas * M * 4);
        const d_pdbr = eng.work_arena.alloc(T * n_ctas * 4);
        const d_pdbi = eng.work_arena.alloc(T * n_ctas * 4);
        const d_dPb = eng.work_arena.alloc(T * P_s * 2);
        const d_dg = eng.work_arena.alloc(T * 4);
        const d_dw = eng.work_arena.alloc(T * 4);

        cu.checkCu(cu.cuMemcpyHtoD_v2(d_P, P_f32.ptr, P_f32.len * 4), "up P");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_bg, &bg_f32[0], D * 4), "up bg");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_dY, dY_f32.ptr, dY_f32.len * 4), "up dY");
        cu.checkCu(cu.cuMemsetD32Async(d_H, 0, M * D, eng.stream), "z H");

        {
            var pP = d_P;
            var pbg = d_bg;
            var pU = d_U;
            var pA = d_A;
            var pQ = d_Q;
            var pars = d_ars;
            var pqrs = d_qrs;
            var pg = d_g;
            var pw = d_w;
            var pbr = d_br;
            var pbi = d_bi;
            var pT = T;
            var pD = D;
            var pM = M;
            var pPs = P_s;
            var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pg), @ptrCast(&pw), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
            cu.checkCu(cu.cuLaunchKernel(pk.c2d_prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "c2d_pf");
        }
        {
            var pU = d_U;
            var pA = d_A;
            var pQ = d_Q;
            var pbr = d_br;
            var pbi = d_bi;
            var pH = d_H;
            var pks = d_ks;
            var pY = d_Y;
            var pYb = d_Yb;
            var pC = C;
            var pD = D;
            var pM = M;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pH), @ptrCast(&pks), @ptrCast(&pY), @ptrCast(&pYb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
            cu.checkCu(cu.cuLaunchKernel(pk.c2d_fwd, n_ctas, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_f");
        }
        eng.sync();
        const H_fwd = try gpa.alloc(f32, M * D);
        defer gpa.free(H_fwd);
        const Y_gpu = try gpa.alloc(f32, T * D);
        defer gpa.free(Y_gpu);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_fwd.ptr, d_H, H_fwd.len * 4), "dl Hf");
        cu.checkCu(cu.cuMemcpyDtoH_v2(Y_gpu.ptr, d_Y, Y_gpu.len * 4), "dl Y");

        {
            var pU = d_U;
            var pks = d_ks;
            var pA = d_A;
            var pQ = d_Q;
            var pbr = d_br;
            var pbi = d_bi;
            var pdY = d_dY;
            var pH = d_H;
            var pdU = d_dU;
            var ppq = d_pdQ;
            var ppa = d_pdA;
            var ppbr = d_pdbr;
            var ppbi = d_pdbi;
            var pC = C;
            var pD = D;
            var pM = M;
            var pTtot = T;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pdY), @ptrCast(&pH), @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbr), @ptrCast(&ppbi), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pTtot) };
            cu.checkCu(cu.cuLaunchKernel(pk.c2d_bwd, n_ctas, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_b");
        }
        {
            var pU = d_U;
            var pks = d_ks;
            var pA = d_A;
            var pbr = d_br;
            var pbi = d_bi;
            var pH = d_H;
            var pC = C;
            var pD = D;
            var pM = M;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pH), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
            cu.checkCu(cu.cuLaunchKernel(pk.c2d_reapply, n_ctas, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_r");
        }
        {
            var pdU = d_dU;
            var ppq = d_pdQ;
            var ppa = d_pdA;
            var ppbr = d_pdbr;
            var ppbi = d_pdbi;
            var pA = d_A;
            var pQ = d_Q;
            var pars = d_ars;
            var pqrs = d_qrs;
            var pg = d_g;
            var pw = d_w;
            var pdP = d_dPb;
            var pdg = d_dg;
            var pdw = d_dw;
            var pT = T;
            var pD = D;
            var pM = M;
            var pPs = P_s;
            var pnc = n_ctas;
            var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbr), @ptrCast(&ppbi), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pg), @ptrCast(&pw), @ptrCast(&pdP), @ptrCast(&pdg), @ptrCast(&pdw), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs), @ptrCast(&pnc) };
            cu.checkCu(cu.cuLaunchKernel(pk.c2d_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "c2d_pb");
        }
        eng.sync();
        const H_re = try gpa.alloc(f32, M * D);
        defer gpa.free(H_re);
        const dP_bf16 = try gpa.alloc(u16, T * P_s);
        defer gpa.free(dP_bf16);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_re.ptr, d_H, H_re.len * 4), "dl Hr");
        cu.checkCu(cu.cuMemcpyDtoH_v2(dP_bf16.ptr, d_dPb, dP_bf16.len * 2), "dl dP");

        var max_hd: f32 = 0.0;
        for (H_fwd, H_re) |a, b| max_hd = @max(max_hd, @abs(a - b));

        const c2dLoss = struct {
            fn eval(gpa_l: std.mem.Allocator, P: []const f64, b0: f64, b1: f64, dY: []const f64, c_l: usize, d_l: usize, m_l: usize, ps_l: usize) !f64 {
                const H = try gpa_l.alloc(f64, m_l * d_l);
                defer gpa_l.free(H);
                @memset(H, 0.0);
                var loss: f64 = 0.0;
                for (0..c_l) |t| {
                    const pb = t * ps_l;
                    var a_sq: f64 = L2_EPS;
                    var q_sq: f64 = L2_EPS;
                    for (0..m_l) |m| {
                        a_sq += P[pb + d_l + m] * P[pb + d_l + m];
                        q_sq += P[pb + d_l + m_l + m] * P[pb + d_l + m_l + m];
                    }
                    const ars = 1.0 / @sqrt(a_sq);
                    const qrs = 1.0 / @sqrt(q_sq);
                    const g = P[pb + d_l + 2 * m_l] + b0;
                    const w = P[pb + d_l + 2 * m_l + 1] + b1;
                    const g2 = g * g;
                    const p = 1.0 + g2;
                    const inv = 1.0 / (p * p + w * w);
                    const br = 1.0 - (1.0 - g2 * g2 - w * w) * inv;
                    const bi = (2.0 * w) * inv;
                    for (0..d_l / 2) |k| {
                        var kr: f64 = 0.0;
                        var ki: f64 = 0.0;
                        for (0..m_l) |m| {
                            const am = P[pb + d_l + m] * ars;
                            kr += am * H[m * d_l + 2 * k];
                            ki += am * H[m * d_l + 2 * k + 1];
                        }
                        const dr = P[pb + 2 * k] - kr;
                        const di = P[pb + 2 * k + 1] - ki;
                        const dltr = br * dr - bi * di;
                        const dlti = br * di + bi * dr;
                        var yr: f64 = 0.0;
                        var yi: f64 = 0.0;
                        for (0..m_l) |m| {
                            const am = P[pb + d_l + m] * ars;
                            const qm = P[pb + d_l + m_l + m] * qrs;
                            H[m * d_l + 2 * k] += am * dltr;
                            H[m * d_l + 2 * k + 1] += am * dlti;
                            yr += qm * H[m * d_l + 2 * k];
                            yi += qm * H[m * d_l + 2 * k + 1];
                        }
                        loss += yr * dY[t * d_l + 2 * k] + yi * dY[t * d_l + 2 * k + 1];
                    }
                }
                return loss;
            }
        }.eval;

        var loss_gpu: f64 = 0.0;
        for (Y_gpu, dY_f64) |yv, dyv| loss_gpu += @as(f64, yv) * dyv;
        const loss_ref = try c2dLoss(gpa, P_f64, bg0, bg1, dY_f64, C, D, M, P_s);

        const eps: f64 = 1.0e-5;
        var dot_g: f64 = 0.0;
        var n_gpu: f64 = 0.0;
        var n_fd: f64 = 0.0;
        var chk: usize = 0;
        for (0..P_f64.len) |idx| {
            const g_gpu: f64 = @floatCast(bf16BitsToF32(dP_bf16[idx]));
            if (@abs(g_gpu) < 1.0e-5 and (idx % 19) != 0) continue;
            const orig = P_f64[idx];
            P_f64[idx] = orig + eps;
            const lp = try c2dLoss(gpa, P_f64, bg0, bg1, dY_f64, C, D, M, P_s);
            P_f64[idx] = orig - eps;
            const lm = try c2dLoss(gpa, P_f64, bg0, bg1, dY_f64, C, D, M, P_s);
            P_f64[idx] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            dot_g += g_gpu * g_fd;
            n_gpu += g_gpu * g_gpu;
            n_fd += g_fd * g_fd;
            chk += 1;
            if (chk >= 160) break;
        }
        std.debug.print(
            "[COMPLEX-2D PROOF] D={d} M={d} C={d} | Loss(FP64={d:.6}, GPU={d:.6}, diff={e:.2}) | H_reapply_err={e:.2} | cos(GPU_grad, FP64_FD)={d:.6} ({d} checked)\n",
            .{ D, M, C, loss_ref, loss_gpu, @abs(loss_ref - loss_gpu), max_hd, dot_g / (@sqrt(n_gpu * n_fd) + 1e-30), chk },
        );
    }

    // 5. Prove Quaternion Cayley 1D Resolvent (`C = 160` = 2 chunks, `D = 32` = 8 quaternions)
    {
        const C: u32 = 160;
        const D: u32 = 32;
        const n_tc: u32 = (C + 127) / 128;
        const blks: u32 = ((D >> 2) + 63) / 64;

        var prng = std.Random.DefaultPrng.init(0x2026_4D00);
        const rng = prng.random();
        const UG_f64 = try gpa.alloc(f64, C * 2 * D);
        defer gpa.free(UG_f64);
        const UG_f32 = try gpa.alloc(f32, C * 2 * D);
        defer gpa.free(UG_f32);
        const bg_f64 = try gpa.alloc(f64, D);
        defer gpa.free(bg_f64);
        const bg_f32 = try gpa.alloc(f32, D);
        defer gpa.free(bg_f32);
        const dY_f64 = try gpa.alloc(f64, C * D);
        defer gpa.free(dY_f64);
        const dY_f32 = try gpa.alloc(f32, C * D);
        defer gpa.free(dY_f32);
        for (0..UG_f64.len) |i| {
            UG_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            UG_f64[i] = @floatCast(UG_f32[i]);
        }
        for (0..D) |i| {
            bg_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            bg_f64[i] = @floatCast(bg_f32[i]);
        }
        for (0..dY_f64.len) |i| {
            dY_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            dY_f64[i] = @floatCast(dY_f32[i]);
        }

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_UG = eng.work_arena.alloc(UG_f32.len * 4);
        const d_bg = eng.work_arena.alloc(D * 4);
        const d_dY = eng.work_arena.alloc(dY_f32.len * 4);
        const d_cA = eng.work_arena.alloc(n_tc * D * 4);
        const d_cB = eng.work_arena.alloc(n_tc * D * 4);
        const d_cIn = eng.work_arena.alloc(n_tc * D * 4);
        const d_hs = eng.work_arena.alloc(D * 4);
        const d_hi = eng.work_arena.alloc(D * 4);
        const d_H = eng.work_arena.alloc(C * D * 4);
        const d_Yb = eng.work_arena.alloc(C * D * 2);
        const d_dUGb = eng.work_arena.alloc(C * 2 * D * 2);
        const d_dbp = eng.work_arena.alloc(n_tc * D * 4);
        const d_gbg = eng.work_arena.alloc(D * 4);

        cu.checkCu(cu.cuMemcpyHtoD_v2(d_UG, UG_f32.ptr, UG_f32.len * 4), "up UG");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_bg, bg_f32.ptr, D * 4), "up bg");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_dY, dY_f32.ptr, dY_f32.len * 4), "up dY");
        cu.checkCu(cu.cuMemsetD32Async(d_hs, 0, D, eng.stream), "z hs");
        cu.checkCu(cu.cuMemsetD32Async(d_hi, 0, D, eng.stream), "z hi");
        cu.checkCu(cu.cuMemsetD32Async(d_gbg, 0, D, eng.stream), "z gbg");

        {
            var pug = d_UG;
            var pbg = d_bg;
            var pca = d_cA;
            var pcb = d_cB;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.q1d_fwd_p1, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fp1");
        }
        {
            var pca = d_cA;
            var pcb = d_cB;
            var phs = d_hs;
            var pcin = d_cIn;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.q1d_fwd_ic, blks, 1, 1, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fic");
        }
        {
            var pug = d_UG;
            var pbg = d_bg;
            var pcin = d_cIn;
            var phs = d_hs;
            var phf = d_H;
            var phb = d_Yb;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pcin), @ptrCast(&phs), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.q1d_fwd_em, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fem");
        }
        {
            var pug = d_UG;
            var pbg = d_bg;
            var pdy = d_dY;
            var pca = d_cA;
            var pcb = d_cB;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pdy), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.q1d_bwd_p1, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bp1");
        }
        {
            var pca = d_cA;
            var pcb = d_cB;
            var pcin = d_cIn;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.q1d_bwd_ic, blks, 1, 1, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bic");
        }
        {
            var pug = d_UG;
            var pbg = d_bg;
            var phf = d_H;
            var phi = d_hi;
            var pdy = d_dY;
            var pcin = d_cIn;
            var pdug = d_dUGb;
            var pdbp = d_dbp;
            var pc = C;
            var pd = D;
            var pntc = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&phf), @ptrCast(&phi), @ptrCast(&pdy), @ptrCast(&pcin), @ptrCast(&pdug), @ptrCast(&pdbp), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
            cu.checkCu(cu.cuLaunchKernel(pk.q1d_bwd_em, blks, 1, n_tc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bem");
        }
        {
            var pp = d_dbp;
            var pdst = d_gbg;
            var pd = D;
            var ptot = n_tc;
            var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pd), @ptrCast(&ptot) };
            cu.checkCu(cu.cuLaunchKernel(pk.c1d_red_dbg, (D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q1d_rdb");
        }
        eng.sync();

        const H_gpu = try gpa.alloc(f32, C * D);
        defer gpa.free(H_gpu);
        const gbg_gpu = try gpa.alloc(f32, D);
        defer gpa.free(gbg_gpu);
        const dUG_bf16 = try gpa.alloc(u16, C * 2 * D);
        defer gpa.free(dUG_bf16);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_gpu.ptr, d_H, H_gpu.len * 4), "dl H");
        cu.checkCu(cu.cuMemcpyDtoH_v2(gbg_gpu.ptr, d_gbg, D * 4), "dl gbg");
        cu.checkCu(cu.cuMemcpyDtoH_v2(dUG_bf16.ptr, d_dUGb, dUG_bf16.len * 2), "dl dUG");

        const quat1dLoss = struct {
            fn eval(ug: []const f64, bg: []const f64, dy: []const f64, c_len: usize, d_len: usize) f64 {
                const qd = d_len / 4;
                var loss: f64 = 0.0;
                for (0..qd) |k| {
                    var hr: f64 = 0.0;
                    var hx: f64 = 0.0;
                    var hy: f64 = 0.0;
                    var hz: f64 = 0.0;
                    for (0..c_len) |t| {
                        const off = t * 2 * d_len;
                        const ur = ug[off + 4 * k];
                        const ux = ug[off + 4 * k + 1];
                        const uy = ug[off + 4 * k + 2];
                        const uz = ug[off + 4 * k + 3];
                        const g = ug[off + d_len + k] + bg[k];
                        const wx = ug[off + d_len + qd + k] + bg[qd + k];
                        const wy = ug[off + d_len + 2 * qd + k] + bg[2 * qd + k];
                        const wz = ug[off + d_len + 3 * qd + k] + bg[3 * qd + k];
                        const p = 1.0 + g * g;
                        const inv = 1.0 / (p * p + wx * wx + wy * wy + wz * wz);
                        const mr = 2.0 * p * inv - 1.0;
                        const mx = -2.0 * wx * inv;
                        const my = -2.0 * wy * inv;
                        const mz = -2.0 * wz * inv;
                        const dr = hr - ur;
                        const dx = hx - ux;
                        const dy0 = hy - uy;
                        const dz = hz - uz;
                        hr = ur + (mr * dr - mx * dx - my * dy0 - mz * dz);
                        hx = ux + (mr * dx + mx * dr + my * dz - mz * dy0);
                        hy = uy + (mr * dy0 - mx * dz + my * dr + mz * dx);
                        hz = uz + (mr * dz + mx * dy0 - my * dx + mz * dr);
                        loss += hr * dy[t * d_len + 4 * k] + hx * dy[t * d_len + 4 * k + 1] + hy * dy[t * d_len + 4 * k + 2] + hz * dy[t * d_len + 4 * k + 3];
                    }
                }
                return loss;
            }
        }.eval;

        var loss_gpu: f64 = 0.0;
        for (H_gpu, dY_f64) |hv, dyv| loss_gpu += @as(f64, hv) * dyv;
        const loss_ref = quat1dLoss(UG_f64, bg_f64, dY_f64, C, D);

        const eps: f64 = 1.0e-5;
        var dot_b: f64 = 0.0;
        var nb_g: f64 = 0.0;
        var nb_f: f64 = 0.0;
        for (0..D) |d| {
            const orig = bg_f64[d];
            bg_f64[d] = orig + eps;
            const lp = quat1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            bg_f64[d] = orig - eps;
            const lm = quat1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            bg_f64[d] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            const g_gpu: f64 = @floatCast(gbg_gpu[d]);
            dot_b += g_gpu * g_fd;
            nb_g += g_gpu * g_gpu;
            nb_f += g_fd * g_fd;
        }
        var dot_u: f64 = 0.0;
        var nu_g: f64 = 0.0;
        var nu_f: f64 = 0.0;
        var i_chk: usize = 0;
        while (i_chk < UG_f64.len) : (i_chk += 73) {
            const orig = UG_f64[i_chk];
            UG_f64[i_chk] = orig + eps;
            const lp = quat1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            UG_f64[i_chk] = orig - eps;
            const lm = quat1dLoss(UG_f64, bg_f64, dY_f64, C, D);
            UG_f64[i_chk] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            const g_gpu: f64 = @floatCast(bf16BitsToF32(dUG_bf16[i_chk]));
            dot_u += g_gpu * g_fd;
            nu_g += g_gpu * g_gpu;
            nu_f += g_fd * g_fd;
        }
        std.debug.print(
            "[QUAT-1D PROOF] C={d} D={d} (2 chunks) | Loss(FP64={d:.6}, GPU={d:.6}, diff={e:.2}) | cos(d_bg)={d:.6} | cos(d_UG)={d:.6}\n",
            .{ C, D, loss_ref, loss_gpu, @abs(loss_ref - loss_gpu), dot_b / (@sqrt(nb_g * nb_f) + 1e-30), dot_u / (@sqrt(nu_g * nu_f) + 1e-30) },
        );
    }

    // 6. Prove Quaternion Unitary 2D Householder (`D = 32, M = 64, C = 16`)
    {
        const D: u32 = 32;
        const M: u32 = 64;
        const C: u32 = 16;
        const T: u32 = C;
        const P_s: u32 = D + 2 * M + 8;
        const n_ctas: u32 = D / 8;

        var prng = std.Random.DefaultPrng.init(0x2026_4D2D);
        const rng = prng.random();
        const P_f64 = try gpa.alloc(f64, T * P_s);
        defer gpa.free(P_f64);
        const P_f32 = try gpa.alloc(f32, T * P_s);
        defer gpa.free(P_f32);
        const dY_f64 = try gpa.alloc(f64, T * D);
        defer gpa.free(dY_f64);
        const dY_f32 = try gpa.alloc(f32, T * D);
        defer gpa.free(dY_f32);
        for (0..P_f64.len) |i| {
            P_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            P_f64[i] = @floatCast(P_f32[i]);
        }
        for (0..dY_f64.len) |i| {
            dY_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            dY_f64[i] = @floatCast(dY_f32[i]);
        }
        var bg_f32: [D]f32 = @splat(0.0);
        bg_f32[0] = 0.7;
        bg_f32[1] = -0.3;
        bg_f32[2] = 0.5;
        bg_f32[3] = -0.2;
        const bg4 = [4]f64{ @floatCast(bg_f32[0]), @floatCast(bg_f32[1]), @floatCast(bg_f32[2]), @floatCast(bg_f32[3]) };

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_P = eng.work_arena.alloc(P_f32.len * 4);
        const d_bg = eng.work_arena.alloc(D * 4);
        const d_U = eng.work_arena.alloc(T * D * 4);
        const d_A = eng.work_arena.alloc(T * M * 4);
        const d_Q = eng.work_arena.alloc(T * M * 4);
        const d_ars = eng.work_arena.alloc(T * 4);
        const d_qrs = eng.work_arena.alloc(T * 4);
        const d_gw = eng.work_arena.alloc(T * 4 * 4);
        const d_bt = eng.work_arena.alloc(T * 4 * 4);
        const d_H = eng.work_arena.alloc(M * D * 4);
        const d_ks = eng.work_arena.alloc(T * D * 4);
        const d_Y = eng.work_arena.alloc(T * D * 4);
        const d_Yb = eng.work_arena.alloc(T * D * 2);
        const d_dY = eng.work_arena.alloc(T * D * 4);
        const d_dU = eng.work_arena.alloc(T * D * 4);
        const d_pdQ = eng.work_arena.alloc(T * n_ctas * M * 4);
        const d_pdA = eng.work_arena.alloc(T * n_ctas * M * 4);
        const d_pdbt = eng.work_arena.alloc(T * n_ctas * 4 * 4);
        const d_dPb = eng.work_arena.alloc(T * P_s * 2);
        const d_dgw = eng.work_arena.alloc(T * 4 * 4);

        cu.checkCu(cu.cuMemcpyHtoD_v2(d_P, P_f32.ptr, P_f32.len * 4), "up P");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_bg, &bg_f32[0], D * 4), "up bg");
        cu.checkCu(cu.cuMemcpyHtoD_v2(d_dY, dY_f32.ptr, dY_f32.len * 4), "up dY");
        cu.checkCu(cu.cuMemsetD32Async(d_H, 0, M * D, eng.stream), "z H");

        {
            var pP = d_P;
            var pbg = d_bg;
            var pU = d_U;
            var pA = d_A;
            var pQ = d_Q;
            var pars = d_ars;
            var pqrs = d_qrs;
            var pgw = d_gw;
            var pbt = d_bt;
            var pT = T;
            var pD = D;
            var pM = M;
            var pPs = P_s;
            var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pbt), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_pf");
        }
        {
            var pU = d_U;
            var pA = d_A;
            var pQ = d_Q;
            var pbt = d_bt;
            var pH = d_H;
            var pks = d_ks;
            var pY = d_Y;
            var pYb = d_Yb;
            var pC = C;
            var pD = D;
            var pM = M;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pks), @ptrCast(&pY), @ptrCast(&pYb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_fwd, n_ctas, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_f");
        }
        eng.sync();
        const H_fwd = try gpa.alloc(f32, M * D);
        defer gpa.free(H_fwd);
        const Y_gpu = try gpa.alloc(f32, T * D);
        defer gpa.free(Y_gpu);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_fwd.ptr, d_H, H_fwd.len * 4), "dl Hf");
        cu.checkCu(cu.cuMemcpyDtoH_v2(Y_gpu.ptr, d_Y, Y_gpu.len * 4), "dl Y");

        {
            var pU = d_U;
            var pks = d_ks;
            var pA = d_A;
            var pQ = d_Q;
            var pbt = d_bt;
            var pdY = d_dY;
            var pH = d_H;
            var pdU = d_dU;
            var ppq = d_pdQ;
            var ppa = d_pdA;
            var ppbt = d_pdbt;
            var pC = C;
            var pD = D;
            var pM = M;
            var pTtot = T;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pdY), @ptrCast(&pH), @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbt), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pTtot) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_bwd, n_ctas, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_b");
        }
        {
            var pU = d_U;
            var pks = d_ks;
            var pA = d_A;
            var pbt = d_bt;
            var pH = d_H;
            var pC = C;
            var pD = D;
            var pM = M;
            var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_reapply, n_ctas, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_r");
        }
        {
            var pdU = d_dU;
            var ppq = d_pdQ;
            var ppa = d_pdA;
            var ppbt = d_pdbt;
            var pA = d_A;
            var pQ = d_Q;
            var pars = d_ars;
            var pqrs = d_qrs;
            var pgw = d_gw;
            var pdP = d_dPb;
            var pdgw = d_dgw;
            var pT = T;
            var pD = D;
            var pM = M;
            var pPs = P_s;
            var pnc = n_ctas;
            var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbt), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pdP), @ptrCast(&pdgw), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs), @ptrCast(&pnc) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_pb");
        }
        eng.sync();
        const H_re = try gpa.alloc(f32, M * D);
        defer gpa.free(H_re);
        const dP_bf16 = try gpa.alloc(u16, T * P_s);
        defer gpa.free(dP_bf16);
        cu.checkCu(cu.cuMemcpyDtoH_v2(H_re.ptr, d_H, H_re.len * 4), "dl Hr");
        cu.checkCu(cu.cuMemcpyDtoH_v2(dP_bf16.ptr, d_dPb, dP_bf16.len * 2), "dl dP");

        var max_hd: f32 = 0.0;
        for (H_fwd, H_re) |a, b| max_hd = @max(max_hd, @abs(a - b));

        const q2dLoss = struct {
            fn eval(gpa_l: std.mem.Allocator, P: []const f64, b4: [4]f64, dY: []const f64, c_l: usize, d_l: usize, m_l: usize, ps_l: usize) !f64 {
                const H = try gpa_l.alloc(f64, m_l * d_l);
                defer gpa_l.free(H);
                @memset(H, 0.0);
                var loss: f64 = 0.0;
                for (0..c_l) |t| {
                    const pb = t * ps_l;
                    var a_sq: f64 = L2_EPS;
                    var q_sq: f64 = L2_EPS;
                    for (0..m_l) |m| {
                        a_sq += P[pb + d_l + m] * P[pb + d_l + m];
                        q_sq += P[pb + d_l + m_l + m] * P[pb + d_l + m_l + m];
                    }
                    const ars = 1.0 / @sqrt(a_sq);
                    const qrs = 1.0 / @sqrt(q_sq);
                    const g = P[pb + d_l + 2 * m_l] + b4[0];
                    const wx = P[pb + d_l + 2 * m_l + 1] + b4[1];
                    const wy = P[pb + d_l + 2 * m_l + 2] + b4[2];
                    const wz = P[pb + d_l + 2 * m_l + 3] + b4[3];
                    const p = 1.0 + g * g;
                    const inv = 1.0 / (p * p + wx * wx + wy * wy + wz * wz);
                    const br = 2.0 - 2.0 * p * inv;
                    const bx = 2.0 * wx * inv;
                    const by = 2.0 * wy * inv;
                    const bz = 2.0 * wz * inv;
                    for (0..d_l / 4) |k| {
                        var kr: f64 = 0.0;
                        var kx: f64 = 0.0;
                        var ky: f64 = 0.0;
                        var kz: f64 = 0.0;
                        for (0..m_l) |m| {
                            const am = P[pb + d_l + m] * ars;
                            kr += am * H[m * d_l + 4 * k];
                            kx += am * H[m * d_l + 4 * k + 1];
                            ky += am * H[m * d_l + 4 * k + 2];
                            kz += am * H[m * d_l + 4 * k + 3];
                        }
                        const dr = P[pb + 4 * k] - kr;
                        const dx = P[pb + 4 * k + 1] - kx;
                        const dy0 = P[pb + 4 * k + 2] - ky;
                        const dz = P[pb + 4 * k + 3] - kz;
                        const dltr = br * dr - bx * dx - by * dy0 - bz * dz;
                        const dltx = br * dx + bx * dr + by * dz - bz * dy0;
                        const dlty = br * dy0 - bx * dz + by * dr + bz * dx;
                        const dltz = br * dz + bx * dy0 - by * dx + bz * dr;
                        var yr: f64 = 0.0;
                        var yx: f64 = 0.0;
                        var yy: f64 = 0.0;
                        var yz: f64 = 0.0;
                        for (0..m_l) |m| {
                            const am = P[pb + d_l + m] * ars;
                            const qm = P[pb + d_l + m_l + m] * qrs;
                            H[m * d_l + 4 * k] += am * dltr;
                            H[m * d_l + 4 * k + 1] += am * dltx;
                            H[m * d_l + 4 * k + 2] += am * dlty;
                            H[m * d_l + 4 * k + 3] += am * dltz;
                            yr += qm * H[m * d_l + 4 * k];
                            yx += qm * H[m * d_l + 4 * k + 1];
                            yy += qm * H[m * d_l + 4 * k + 2];
                            yz += qm * H[m * d_l + 4 * k + 3];
                        }
                        loss += yr * dY[t * d_l + 4 * k] + yx * dY[t * d_l + 4 * k + 1] + yy * dY[t * d_l + 4 * k + 2] + yz * dY[t * d_l + 4 * k + 3];
                    }
                }
                return loss;
            }
        }.eval;

        var loss_gpu: f64 = 0.0;
        for (Y_gpu, dY_f64) |yv, dyv| loss_gpu += @as(f64, yv) * dyv;
        const loss_ref = try q2dLoss(gpa, P_f64, bg4, dY_f64, C, D, M, P_s);

        const eps: f64 = 1.0e-5;
        var dot_g: f64 = 0.0;
        var n_gpu: f64 = 0.0;
        var n_fd: f64 = 0.0;
        var chk: usize = 0;
        for (0..P_f64.len) |idx| {
            const g_gpu: f64 = @floatCast(bf16BitsToF32(dP_bf16[idx]));
            if (@abs(g_gpu) < 1.0e-5 and (idx % 19) != 0) continue;
            const orig = P_f64[idx];
            P_f64[idx] = orig + eps;
            const lp = try q2dLoss(gpa, P_f64, bg4, dY_f64, C, D, M, P_s);
            P_f64[idx] = orig - eps;
            const lm = try q2dLoss(gpa, P_f64, bg4, dY_f64, C, D, M, P_s);
            P_f64[idx] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            dot_g += g_gpu * g_fd;
            n_gpu += g_gpu * g_gpu;
            n_fd += g_fd * g_fd;
            chk += 1;
            if (chk >= 160) break;
        }
        std.debug.print(
            "[QUAT-2D PROOF] D={d} M={d} C={d} | Loss(FP64={d:.6}, GPU={d:.6}, diff={e:.2}) | H_reapply_err={e:.2} | cos(GPU_grad, FP64_FD)={d:.6} ({d} checked)\n",
            .{ D, M, C, loss_ref, loss_gpu, @abs(loss_ref - loss_gpu), max_hd, dot_g / (@sqrt(n_gpu * n_fd) + 1e-30), chk },
        );
    }

    // 7. Prove Chunked WY Quaternion Unitary 2D Householder (`D = 32, M = 64, C = 64`, 2 full 32-token chunks)
    {
        const D: u32 = 32;
        const M: u32 = 64;
        const C: u32 = 64;
        const T: u32 = C;
        const NC: u32 = C / 32;
        const P_s: u32 = D + 2 * M + 8;

        var prng = std.Random.DefaultPrng.init(0x2026_4D32);
        const rng = prng.random();
        const P_f64 = try gpa.alloc(f64, T * P_s);
        defer gpa.free(P_f64);
        const P_f32 = try gpa.alloc(f32, T * P_s);
        defer gpa.free(P_f32);
        const dY_f64 = try gpa.alloc(f64, T * D);
        defer gpa.free(dY_f64);
        const dY_f32 = try gpa.alloc(f32, T * D);
        defer gpa.free(dY_f32);
        for (0..P_f64.len) |i| {
            P_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            P_f64[i] = @floatCast(P_f32[i]);
        }
        for (0..dY_f64.len) |i| {
            dY_f32[i] = @floatCast(rng.floatNorm(f64) * 0.5);
            dY_f64[i] = @floatCast(dY_f32[i]);
        }
        var bg_f32: [D]f32 = @splat(0.0);
        bg_f32[0] = 0.7;
        bg_f32[1] = -0.3;
        bg_f32[2] = 0.5;
        bg_f32[3] = -0.2;
        const bg4 = [4]f64{ @floatCast(bg_f32[0]), @floatCast(bg_f32[1]), @floatCast(bg_f32[2]), @floatCast(bg_f32[3]) };

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_P = eng.work_arena.alloc(P_f32.len * 4);
        const d_bg = eng.work_arena.alloc(D * 4);
        const d_U = eng.work_arena.alloc(T * D * 4);
        const d_A = eng.work_arena.alloc(T * M * 4);
        const d_Q = eng.work_arena.alloc(T * M * 4);
        const d_ars = eng.work_arena.alloc(T * 4);
        const d_qrs = eng.work_arena.alloc(T * 4);
        const d_gw = eng.work_arena.alloc(T * 4 * 4);
        const d_bt = eng.work_arena.alloc(T * 4 * 4);
        const qd: u32 = D >> 2;
        const d_TiL = eng.work_arena.alloc(NC * 16384 * 4);
        const d_Mm = eng.work_arena.alloc(NC * M * 4 * M * 4);
        const d_A0 = eng.work_arena.alloc(2 * NC * 65536 * 4);
        const d_A1: cu.CUdeviceptr = 0;
        const d_Q1: cu.CUdeviceptr = 0;
        const d_Asc = eng.work_arena.alloc(T * 4 * M * 4);
        const d_K0 = eng.work_arena.alloc(T * 4 * M * 4);
        const d_Usc = eng.work_arena.alloc(T * D * 4);
        const d_Qc = eng.work_arena.alloc(NC * M * D * 4);
        const d_QA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_AA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_H = eng.work_arena.alloc(M * D * 4);
        const d_Hh = eng.work_arena.alloc(NC * M * D * 4);
        const d_W = eng.work_arena.alloc(T * D * 4);
        const d_AH0 = eng.work_arena.alloc(T * D * 4);
        const d_df = eng.work_arena.alloc(T * D * 4);
        const d_Y = eng.work_arena.alloc(T * D * 4);
        const d_Yb = eng.work_arena.alloc(T * D * 2);
        const d_dY = eng.work_arena.alloc(T * D * 4);
        const d_dW = eng.work_arena.alloc(T * D * 4);
        const d_dU = eng.work_arena.alloc(T * D * 4);
        const d_dB = eng.work_arena.alloc(T * D * 4);
        const d_dHh = eng.work_arena.alloc(NC * M * D * 4);
        const d_dQA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_dAA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_dQ = eng.work_arena.alloc(T * M * 4);
        const d_dA = eng.work_arena.alloc(T * M * 4);
        const d_dP = eng.work_arena.alloc(P_f32.len * 2);
        const d_dgw = eng.work_arena.alloc(T * 4 * 4);

        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_P, P_f32.ptr, P_f32.len * 4, eng.stream), "q2dc_P");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_bg, &bg_f32, D * 4, eng.stream), "q2dc_bg");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_dY, dY_f32.ptr, dY_f32.len * 4, eng.stream), "q2dc_dY");
        cu.checkCu(cu.cuMemsetD8Async(d_H, 0, M * D * 4, eng.stream), "q2dc_H0");

        const st_32d: usize = 32 * @as(usize, D);
        const st_32m: usize = 32 * @as(usize, M);
        const st_32_4m: usize = 32 * 4 * @as(usize, M);
        const st_md: usize = @as(usize, M) * @as(usize, D);
        const st_mm4: usize = @as(usize, M) * 4 * @as(usize, M);
        const st_3232: usize = 1024;
        const st_128_128: usize = 16384;
        {
            var pP = d_P;
            var pbg = d_bg;
            var pU = d_U;
            var pA = d_A;
            var pQ = d_Q;
            var pars = d_ars;
            var pqrs = d_qrs;
            var pgw = d_gw;
            var pbt = d_bt;
            var pasc = d_Asc;
            var pusc = d_Usc;
            var pT = T;
            var pD = D;
            var pM = M;
            var pPs = P_s;
            var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pbt), @ptrCast(&pasc), @ptrCast(&pusc), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_prep_fwd_wy, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2dc_pf");
        }
        {
            var pA = d_A;
            var pQ = d_Q;
            var pbt = d_bt;
            var pTi = d_TiL;
            var pQA = d_QA;
            var pAA = d_AA;
            var pNC = NC;
            var pM = M;
            var args = [_]*anyopaque{ @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pTi), @ptrCast(&pQA), @ptrCast(&pAA), @ptrCast(&pNC), @ptrCast(&pM) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_build_T_inv_L_and_QA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_ti");
        }
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, M, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_Asc, cu.CUDA_R_32F, st_32_4m, 0.0, d_K0, cu.CUDA_R_32F, st_32_4m, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_Usc, cu.CUDA_R_32F, st_32d, 0.0, d_W, cu.CUDA_R_32F, st_32d, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, 4 * M, 32, -1.0, d_A, cu.CUDA_R_32F, st_32m, d_K0, cu.CUDA_R_32F, st_32_4m, 0.0, d_Mm, cu.CUDA_R_32F, st_mm4, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_A, cu.CUDA_R_32F, st_32m, d_W, cu.CUDA_R_32F, st_32d, 0.0, d_Qc, cu.CUDA_R_32F, st_md, NC);
        mslot.q2dKoggeStoneScan(eng.blas, eng.stream, pk.q2d_expand_M_to_A256, d_Mm, d_Qc, d_Q1, d_A0, d_A1, d_H, d_Hh, 1, NC, D, 0);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A, cu.CUDA_R_32F, st_32m, d_Hh, cu.CUDA_R_32F, st_md, 0.0, d_AH0, cu.CUDA_R_32F, st_32d, NC);
        {
            var pa = d_U;
            var pb = d_AH0;
            var pc = d_AH0;
            var pbt = d_bt;
            var po = d_Usc;
            var pT = T;
            var pD = D;
            var pmode: u32 = 0;
            var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_B");
        }
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_Usc, cu.CUDA_R_32F, st_32d, 0.0, d_W, cu.CUDA_R_32F, st_32d, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_Q, cu.CUDA_R_32F, st_32m, d_Hh, cu.CUDA_R_32F, st_md, 0.0, d_Usc, cu.CUDA_R_32F, st_32d, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA, cu.CUDA_R_32F, st_3232, d_W, cu.CUDA_R_32F, st_32d, 1.0, d_Usc, cu.CUDA_R_32F, st_32d, NC);
        {
            var ps = d_Usc;
            var pdf = d_Y;
            var pdb = d_Yb;
            var pT = T;
            var pD = D;
            var pti: u32 = 1;
            var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_planar_interleave, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_Yo");
        }
        // Backward
        {
            var ps = d_dY;
            var pdf = d_Usc;
            var pdb: cu.CUdeviceptr = 0;
            var pT = T;
            var pD = D;
            var pti: u32 = 0;
            var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_planar_interleave, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_dYi");
        }
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA, cu.CUDA_R_32F, st_3232, d_Usc, cu.CUDA_R_32F, st_32d, 0.0, d_dW, cu.CUDA_R_32F, st_32d, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_dW, cu.CUDA_R_32F, st_32d, 0.0, d_dB, cu.CUDA_R_32F, st_32d, NC);
        {
            var pa = d_dB;
            var pb = d_dB;
            var pc = d_dB;
            var pbt = d_bt;
            var po = d_dU;
            var pT = T;
            var pD = D;
            var pmode: u32 = 1;
            var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_dUb");
        }
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_Q, cu.CUDA_R_32F, st_32m, d_Usc, cu.CUDA_R_32F, st_32d, 0.0, d_Qc, cu.CUDA_R_32F, st_md, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, -1.0, d_A, cu.CUDA_R_32F, st_32m, d_dU, cu.CUDA_R_32F, st_32d, 1.0, d_Qc, cu.CUDA_R_32F, st_md, NC);
        mslot.q2dKoggeStoneScan(eng.blas, eng.stream, pk.q2d_expand_M_to_A256, d_Mm, d_Qc, d_Q1, d_A0, d_A1, 0, d_dHh, 1, NC, D, 1);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A, cu.CUDA_R_32F, st_32m, d_dHh, cu.CUDA_R_32F, st_md, 1.0, d_dW, cu.CUDA_R_32F, st_32d, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_dW, cu.CUDA_R_32F, st_32d, 0.0, d_dB, cu.CUDA_R_32F, st_32d, NC);
        {
            var pa = d_dB;
            var pb = d_dB;
            var pc = d_dB;
            var pbt = d_bt;
            var po = d_dU;
            var pT = T;
            var pD = D;
            var pmode: u32 = 1;
            var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_dUf");
        }
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, 1.0, d_Usc, cu.CUDA_R_32F, st_32d, d_W, cu.CUDA_R_32F, st_32d, 0.0, d_dQA, cu.CUDA_R_32F, st_3232, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, -1.0, d_dU, cu.CUDA_R_32F, st_32d, d_W, cu.CUDA_R_32F, st_32d, 0.0, d_dAA, cu.CUDA_R_32F, st_3232, NC);
        {
            var pdqa = d_dQA;
            var pdaa = d_dAA;
            var pNC = NC;
            var args = [_]*anyopaque{ @ptrCast(&pdqa), @ptrCast(&pdaa), @ptrCast(&pNC) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_mask_dQA_dAA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_mask");
        }
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_Usc, cu.CUDA_R_32F, st_32d, d_Hh, cu.CUDA_R_32F, st_md, 0.0, d_dQ, cu.CUDA_R_32F, st_32m, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, cu.CUDA_R_32F, st_3232, d_A, cu.CUDA_R_32F, st_32m, 1.0, d_dQ, cu.CUDA_R_32F, st_32m, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_W, cu.CUDA_R_32F, st_32d, d_dHh, cu.CUDA_R_32F, st_md, 0.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, -1.0, d_dU, cu.CUDA_R_32F, st_32d, d_Hh, cu.CUDA_R_32F, st_md, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, cu.CUDA_R_32F, st_3232, d_Q, cu.CUDA_R_32F, st_32m, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dAA, cu.CUDA_R_32F, st_3232, d_A, cu.CUDA_R_32F, st_32m, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
        cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_AA, cu.CUDA_R_32F, st_3232, d_W, cu.CUDA_R_32F, st_32d, 0.0, d_df, cu.CUDA_R_32F, st_32d, NC);
        {
            var pa = d_U;
            var pb = d_AH0;
            var pc = d_df;
            var pbt = d_bt;
            var po = d_df;
            var pT = T;
            var pD = D;
            var pmode: u32 = 2;
            var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2dc_df");
        }
        {
            var pdU = d_dU;
            var pdA = d_dA;
            var pdQ = d_dQ;
            var pdB = d_dB;
            var pdf = d_df;
            var pA = d_A;
            var pQ = d_Q;
            var pars = d_ars;
            var pqrs = d_qrs;
            var pgw = d_gw;
            var pdP = d_dP;
            var pdgw = d_dgw;
            var pT = T;
            var pD = D;
            var pM = M;
            var pPs = P_s;
            var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&pdA), @ptrCast(&pdQ), @ptrCast(&pdB), @ptrCast(&pdf), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pdP), @ptrCast(&pdgw), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
            cu.checkCu(cu.cuLaunchKernel(pk.q2d_chunk_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2dc_pb");
        }

        const Y_gpu = try gpa.alloc(f32, T * D);
        defer gpa.free(Y_gpu);
        const dP_bf16 = try gpa.alloc(u16, P_f32.len);
        defer gpa.free(dP_bf16);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(Y_gpu.ptr, d_Y, Y_gpu.len * 4, eng.stream), "q2dc_rY");
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(dP_bf16.ptr, d_dP, dP_bf16.len * 2, eng.stream), "q2dc_rdP");
        cu.checkCu(cu.cuStreamSynchronize(eng.stream), "q2dc_sync");

        const q2dLoss = struct {
            fn eval(alloc: std.mem.Allocator, P: []const f64, bg: [4]f64, dY: []const f64, c_l: usize, d_l: usize, m_l: usize, ps_l: usize) !f64 {
                const H = try alloc.alloc(f64, m_l * d_l);
                defer alloc.free(H);
                @memset(H, 0.0);
                var loss: f64 = 0.0;
                for (0..c_l) |t| {
                    const pb = t * ps_l;
                    var asq: f64 = 0.0;
                    var qsq: f64 = 0.0;
                    for (0..m_l) |m| {
                        asq += P[pb + d_l + m] * P[pb + d_l + m];
                        qsq += P[pb + d_l + m_l + m] * P[pb + d_l + m_l + m];
                    }
                    const ars = 1.0 / @sqrt(asq + 1.0e-6);
                    const qrs = 1.0 / @sqrt(qsq + 1.0e-6);
                    const g = P[pb + d_l + 2 * m_l] + bg[0];
                    const wx = P[pb + d_l + 2 * m_l + 1] + bg[1];
                    const wy = P[pb + d_l + 2 * m_l + 2] + bg[2];
                    const wz = P[pb + d_l + 2 * m_l + 3] + bg[3];
                    const p = 1.0 + g * g;
                    const inv = 1.0 / (p * p + wx * wx + wy * wy + wz * wz);
                    const br = 1.0 - (2.0 * p * inv - 1.0);
                    const bx = 2.0 * wx * inv;
                    const by = 2.0 * wy * inv;
                    const bz = 2.0 * wz * inv;
                    for (0..d_l / 4) |k| {
                        var kr: f64 = 0.0;
                        var kx: f64 = 0.0;
                        var ky: f64 = 0.0;
                        var kz: f64 = 0.0;
                        for (0..m_l) |m| {
                            const am = P[pb + d_l + m] * ars;
                            kr += am * H[m * d_l + 4 * k];
                            kx += am * H[m * d_l + 4 * k + 1];
                            ky += am * H[m * d_l + 4 * k + 2];
                            kz += am * H[m * d_l + 4 * k + 3];
                        }
                        const dr = P[pb + 4 * k] - kr;
                        const dx = P[pb + 4 * k + 1] - kx;
                        const dy0 = P[pb + 4 * k + 2] - ky;
                        const dz = P[pb + 4 * k + 3] - kz;
                        const dltr = br * dr - bx * dx - by * dy0 - bz * dz;
                        const dltx = br * dx + bx * dr + by * dz - bz * dy0;
                        const dlty = br * dy0 - bx * dz + by * dr + bz * dx;
                        const dltz = br * dz + bx * dy0 - by * dx + bz * dr;
                        var yr: f64 = 0.0;
                        var yx: f64 = 0.0;
                        var yy: f64 = 0.0;
                        var yz: f64 = 0.0;
                        for (0..m_l) |m| {
                            const am = P[pb + d_l + m] * ars;
                            const qm = P[pb + d_l + m_l + m] * qrs;
                            H[m * d_l + 4 * k] += am * dltr;
                            H[m * d_l + 4 * k + 1] += am * dltx;
                            H[m * d_l + 4 * k + 2] += am * dlty;
                            H[m * d_l + 4 * k + 3] += am * dltz;
                            yr += qm * H[m * d_l + 4 * k];
                            yx += qm * H[m * d_l + 4 * k + 1];
                            yy += qm * H[m * d_l + 4 * k + 2];
                            yz += qm * H[m * d_l + 4 * k + 3];
                        }
                        loss += yr * dY[t * d_l + 4 * k] + yx * dY[t * d_l + 4 * k + 1] + yy * dY[t * d_l + 4 * k + 2] + yz * dY[t * d_l + 4 * k + 3];
                    }
                }
                return loss;
            }
        }.eval;

        var loss_gpu: f64 = 0.0;
        for (Y_gpu, dY_f64) |yv, dyv| loss_gpu += @as(f64, yv) * dyv;
        const loss_ref = try q2dLoss(gpa, P_f64, bg4, dY_f64, C, D, M, P_s);

        const eps: f64 = 1.0e-5;
        var dot_g: f64 = 0.0;
        var n_gpu: f64 = 0.0;
        var n_fd: f64 = 0.0;
        var chk: usize = 0;
        for (0..P_f64.len) |idx| {
            const g_gpu: f64 = @floatCast(bf16BitsToF32(dP_bf16[idx]));
            if (@abs(g_gpu) < 1.0e-5 and (idx % 37) != 0) continue;
            const orig = P_f64[idx];
            P_f64[idx] = orig + eps;
            const lp = try q2dLoss(gpa, P_f64, bg4, dY_f64, C, D, M, P_s);
            P_f64[idx] = orig - eps;
            const lm = try q2dLoss(gpa, P_f64, bg4, dY_f64, C, D, M, P_s);
            P_f64[idx] = orig;
            const g_fd = (lp - lm) / (2.0 * eps);
            dot_g += g_gpu * g_fd;
            n_gpu += g_gpu * g_gpu;
            n_fd += g_fd * g_fd;
            chk += 1;
            if (chk >= 160) break;
        }
        std.debug.print(
            "[QUAT-2D-CHUNK PROOF] D={d} M={d} C={d} (NC={d}) | Loss(FP64={d:.6}, GPU={d:.6}, diff={e:.2}) | cos(GPU_grad, FP64_FD)={d:.6} ({d} checked)\n",
            .{ D, M, C, NC, loss_ref, loss_gpu, @abs(loss_ref - loss_gpu), dot_g / (@sqrt(n_gpu * n_fd) + 1e-30), chk },
        );
    }

    // 8. Exact RTX 5090 microsecond breakdown for Q2D WY (`D=512, M=64, C=4096, NC=128`)
    {
        const D: u32 = 512;
        const M: u32 = 64;
        const C: u32 = 4096;
        const T: u32 = C;
        const NC: u32 = C / 32;
        const P_s: u32 = 2 * D;
        const qd: u32 = D >> 2;
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_P = eng.work_arena.alloc(T * P_s * 4);
        const d_bg = eng.work_arena.alloc(D * 4);
        const d_U = eng.work_arena.alloc(T * D * 4);
        const d_A = eng.work_arena.alloc(T * M * 4);
        const d_Q = eng.work_arena.alloc(T * M * 4);
        const d_ars = eng.work_arena.alloc(T * 4);
        const d_qrs = eng.work_arena.alloc(T * 4);
        const d_gw = eng.work_arena.alloc(T * 4 * 4);
        const d_bt = eng.work_arena.alloc(T * 4 * 4);
        const d_TiL = eng.work_arena.alloc(NC * 16384 * 4);
        const d_Mm = eng.work_arena.alloc(NC * M * 4 * M * 4);
        const d_A0 = eng.work_arena.alloc(2 * NC * 65536 * 4);
        const d_A1: cu.CUdeviceptr = 0;
        const d_Q1: cu.CUdeviceptr = 0;
        const d_Asc = eng.work_arena.alloc(T * 4 * M * 4);
        const d_K0 = eng.work_arena.alloc(T * 4 * M * 4);
        const d_Usc = eng.work_arena.alloc(T * D * 4);
        const d_Qc = eng.work_arena.alloc(NC * M * D * 4);
        const d_QA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_AA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_H = eng.work_arena.alloc(M * D * 4);
        const d_Hh = eng.work_arena.alloc(NC * M * D * 4);
        const d_W = eng.work_arena.alloc(T * D * 4);
        const d_AH0 = eng.work_arena.alloc(T * D * 4);
        const d_Y = eng.work_arena.alloc(T * D * 4);
        const d_Yb = eng.work_arena.alloc(T * D * 2);
        const d_dY = eng.work_arena.alloc(T * D * 4);
        const d_dW = eng.work_arena.alloc(T * D * 4);
        const d_dU = eng.work_arena.alloc(T * D * 4);
        const d_dB = eng.work_arena.alloc(T * D * 4);
        const d_dHh = eng.work_arena.alloc(NC * M * D * 4);
        const d_dQA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_dAA = eng.work_arena.alloc(NC * 1024 * 4);
        const d_dQ = eng.work_arena.alloc(T * M * 4);
        const d_dA = eng.work_arena.alloc(T * M * 4);
        const d_dP = eng.work_arena.alloc(T * P_s * 2);
        const d_dgw = eng.work_arena.alloc(T * 4 * 4);
        cu.checkCu(cu.cuMemsetD8Async(d_P, 0, T * P_s * 4, eng.stream), "t_zero");
        cu.checkCu(cu.cuMemsetD8Async(d_H, 0, M * D * 4, eng.stream), "t_zeroH");
        cu.checkCu(cu.cuStreamSynchronize(eng.stream), "t_sync0");

        var ev: [8]cu.CUevent = undefined;
        for (0..8) |i| cu.checkCu(cu.cuEventCreate(&ev[i], 0), "ev");
        defer for (0..8) |i| { _ = cu.cuEventDestroy_v2(ev[i]); };

        const st_32d: usize = 32 * @as(usize, D);
        const st_32m: usize = 32 * @as(usize, M);
        const st_32_4m: usize = 32 * 4 * @as(usize, M);
        const st_md: usize = @as(usize, M) * @as(usize, D);
        const st_mm4: usize = @as(usize, M) * 4 * @as(usize, M);
        const st_3232: usize = 1024;
        const st_128_128: usize = 16384;

        var t_acc: [7]f32 = @splat(0.0);
        const reps: usize = 20;
        for (0..reps + 2) |rep| {
            cu.checkCu(cu.cuEventRecord(ev[0], eng.stream), "e0");
            {
                var pP = d_P; var pbg = d_bg; var pU = d_U; var pA = d_A; var pQ = d_Q;
                var pars = d_ars; var pqrs = d_qrs; var pgw = d_gw; var pbt = d_bt;
                var pasc = d_Asc; var pusc = d_Usc; var pT = T; var pD = D; var pM = M; var pPs = P_s;
                var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pbt), @ptrCast(&pasc), @ptrCast(&pusc), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
                cu.checkCu(cu.cuLaunchKernel(pk.q2d_prep_fwd_wy, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pf");
            }
            cu.checkCu(cu.cuEventRecord(ev[1], eng.stream), "e1");
            {
                var pA = d_A; var pQ = d_Q; var pbt = d_bt; var pTi = d_TiL; var pQA = d_QA; var pAA = d_AA; var pNC = NC; var pM = M;
                var args = [_]*anyopaque{ @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pTi), @ptrCast(&pQA), @ptrCast(&pAA), @ptrCast(&pNC), @ptrCast(&pM) };
                cu.checkCu(cu.cuLaunchKernel(pk.q2d_build_T_inv_L_and_QA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "ti");
            }
            cu.checkCu(cu.cuEventRecord(ev[2], eng.stream), "e2");
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, M, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_Asc, cu.CUDA_R_32F, st_32_4m, 0.0, d_K0, cu.CUDA_R_32F, st_32_4m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_Usc, cu.CUDA_R_32F, st_32d, 0.0, d_W, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, 4 * M, 32, -1.0, d_A, cu.CUDA_R_32F, st_32m, d_K0, cu.CUDA_R_32F, st_32_4m, 0.0, d_Mm, cu.CUDA_R_32F, st_mm4, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_A, cu.CUDA_R_32F, st_32m, d_W, cu.CUDA_R_32F, st_32d, 0.0, d_Qc, cu.CUDA_R_32F, st_md, NC);
            cu.checkCu(cu.cuEventRecord(ev[3], eng.stream), "e3");
            mslot.q2dKoggeStoneScan(eng.blas, eng.stream, pk.q2d_expand_M_to_A256, d_Mm, d_Qc, d_Q1, d_A0, d_A1, d_H, d_Hh, 1, NC, D, 0);
            cu.checkCu(cu.cuEventRecord(ev[4], eng.stream), "e4");
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A, cu.CUDA_R_32F, st_32m, d_Hh, cu.CUDA_R_32F, st_md, 0.0, d_AH0, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL, cu.CUDA_R_32F, st_128_128, d_Usc, cu.CUDA_R_32F, st_32d, 0.0, d_W, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_Q, cu.CUDA_R_32F, st_32m, d_Hh, cu.CUDA_R_32F, st_md, 0.0, d_Y, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA, cu.CUDA_R_32F, st_3232, d_W, cu.CUDA_R_32F, st_32d, 1.0, d_Y, cu.CUDA_R_32F, st_32d, NC);
            _ = d_Yb;
            cu.checkCu(cu.cuEventRecord(ev[5], eng.stream), "e5");
            mslot.q2dKoggeStoneScan(eng.blas, eng.stream, pk.q2d_expand_M_to_A256, d_Mm, d_Qc, d_Q1, d_A0, d_A1, 0, d_dHh, 1, NC, D, 1);
            cu.checkCu(cu.cuEventRecord(ev[6], eng.stream), "e6");
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, 1.0, d_dY, cu.CUDA_R_32F, st_32d, d_W, cu.CUDA_R_32F, st_32d, 0.0, d_dQA, cu.CUDA_R_32F, st_3232, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, -1.0, d_dU, cu.CUDA_R_32F, st_32d, d_W, cu.CUDA_R_32F, st_32d, 0.0, d_dAA, cu.CUDA_R_32F, st_3232, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_dY, cu.CUDA_R_32F, st_32d, d_Hh, cu.CUDA_R_32F, st_md, 0.0, d_dQ, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, cu.CUDA_R_32F, st_3232, d_A, cu.CUDA_R_32F, st_32m, 1.0, d_dQ, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_W, cu.CUDA_R_32F, st_32d, d_dHh, cu.CUDA_R_32F, st_md, 0.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, -1.0, d_dU, cu.CUDA_R_32F, st_32d, d_Hh, cu.CUDA_R_32F, st_md, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, cu.CUDA_R_32F, st_3232, d_Q, cu.CUDA_R_32F, st_32m, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dAA, cu.CUDA_R_32F, st_3232, d_A, cu.CUDA_R_32F, st_32m, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            _ = d_dW; _ = d_dB; _ = d_dP; _ = d_dgw;
            cu.checkCu(cu.cuEventRecord(ev[7], eng.stream), "e7");
            cu.checkCu(cu.cuStreamSynchronize(eng.stream), "tsync");
            if (rep >= 2) {
                for (0..7) |i| {
                    var ms: f32 = 0.0;
                    cu.checkCu(cu.cuEventElapsedTime(&ms, ev[i], ev[i + 1]), "el");
                    t_acc[i] += ms;
                }
            }
        }
        const rf: f32 = @floatFromInt(reps);
        std.debug.print(
            "[Q2D-WY PROFILE D=512 C=4096] prep={d:.3}ms | TinvL={d:.3}ms | gemm_pre={d:.3}ms | scan_fwd={d:.3}ms | gemm_post={d:.3}ms | scan_bwd={d:.3}ms | gemm_bwd={d:.3}ms\n",
            .{ t_acc[0] / rf, t_acc[1] / rf, t_acc[2] / rf, t_acc[3] / rf, t_acc[4] / rf, t_acc[5] / rf, t_acc[6] / rf },
        );
    }

    // 9. Prove Dendritic Coincidence (`y = h * (1 + u / (1 + |u|))`) against FP64 finite differences
    {
        const T: u32 = 32;
        const D: u32 = 64;
        var prng = std.Random.DefaultPrng.init(0x2026_DE4D);
        const rng = prng.random();
        const H_f32 = try gpa.alloc(f32, T * D);
        defer gpa.free(H_f32);
        const UG_f32 = try gpa.alloc(f32, T * 2 * D);
        defer gpa.free(UG_f32);
        const dY_f32 = try gpa.alloc(f32, T * D);
        defer gpa.free(dY_f32);
        for (0..H_f32.len) |i| {
            H_f32[i] = @floatCast(rng.floatNorm(f64));
            dY_f32[i] = @floatCast(rng.floatNorm(f64));
        }
        for (0..UG_f32.len) |i| UG_f32[i] = @floatCast(rng.floatNorm(f64) * 1.5);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_H = eng.work_arena.alloc(T * D * 4);
        const d_UG = eng.work_arena.alloc(T * 2 * D * 4);
        const d_Yb = eng.work_arena.alloc(T * D * 2);
        const d_dY = eng.work_arena.alloc(T * D * 4);
        const d_dU = eng.work_arena.alloc(T * D * 4);
        const d_dUG = eng.work_arena.alloc(T * 2 * D * 2);
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_H, H_f32.ptr, T * D * 4, eng.stream), "dn_H");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_UG, UG_f32.ptr, T * 2 * D * 4, eng.stream), "dn_UG");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_dY, dY_f32.ptr, T * D * 4, eng.stream), "dn_dY");
        cu.checkCu(cu.cuMemsetD8Async(d_dUG, 0, T * 2 * D * 2, eng.stream), "dn_z");
        {
            var ph = d_H; var pug = d_UG; var pyb = d_Yb; var pt = T; var pd = D;
            var args = [_]*anyopaque{ @ptrCast(&ph), @ptrCast(&pug), @ptrCast(&pyb), @ptrCast(&pt), @ptrCast(&pd) };
            cu.checkCu(cu.cuLaunchKernel(pk.dendritic_1d_fwd, (T * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dn_f");
        }
        {
            var pdy = d_dY; var ph = d_H; var pug = d_UG; var pdu = d_dU; var pt = T; var pd = D;
            var args = [_]*anyopaque{ @ptrCast(&pdy), @ptrCast(&ph), @ptrCast(&pug), @ptrCast(&pdu), @ptrCast(&pt), @ptrCast(&pd) };
            cu.checkCu(cu.cuLaunchKernel(pk.dendritic_1d_bwd_dy, (T * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dn_b");
        }
        {
            var pdu = d_dU; var pdug = d_dUG; var pt = T; var pd = D;
            var args = [_]*anyopaque{ @ptrCast(&pdu), @ptrCast(&pdug), @ptrCast(&pt), @ptrCast(&pd) };
            cu.checkCu(cu.cuLaunchKernel(pk.dendritic_1d_add_du_bf16, (T * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dn_a");
        }
        const Y_b = try gpa.alloc(u16, T * D);
        defer gpa.free(Y_b);
        const dH_g = try gpa.alloc(f32, T * D);
        defer gpa.free(dH_g);
        const dUG_b = try gpa.alloc(u16, T * 2 * D);
        defer gpa.free(dUG_b);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(Y_b.ptr, d_Yb, T * D * 2, eng.stream), "dn_rY");
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(dH_g.ptr, d_dY, T * D * 4, eng.stream), "dn_rdH");
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(dUG_b.ptr, d_dUG, T * 2 * D * 2, eng.stream), "dn_rdU");
        cu.checkCu(cu.cuStreamSynchronize(eng.stream), "dn_s");
        var dot_h: f64 = 0.0; var nh_g: f64 = 0.0; var nh_f: f64 = 0.0;
        var dot_u: f64 = 0.0; var nu_g: f64 = 0.0; var nu_f: f64 = 0.0;
        var max_y: f64 = 0.0;
        const eps: f64 = 1.0e-5;
        for (0..T) |t| {
            for (0..D) |d| {
                const idx = t * D + d;
                const h: f64 = @floatCast(H_f32[idx]);
                const u: f64 = @floatCast(UG_f32[t * 2 * D + d]);
                const dy: f64 = @floatCast(dY_f32[idx]);
                const y_ref = h * (1.0 + u / (1.0 + @abs(u)));
                max_y = @max(max_y, @abs(y_ref - @as(f64, bf16BitsToF32(Y_b[idx]))));
                const dh_fd = dy * (1.0 + u / (1.0 + @abs(u)));
                const y_p = h * (1.0 + (u + eps) / (1.0 + @abs(u + eps)));
                const y_m = h * (1.0 + (u - eps) / (1.0 + @abs(u - eps)));
                const du_fd = dy * (y_p - y_m) / (2.0 * eps);
                const dh_v: f64 = @floatCast(dH_g[idx]);
                const du_v: f64 = @floatCast(bf16BitsToF32(dUG_b[t * 2 * D + d]));
                dot_h += dh_v * dh_fd; nh_g += dh_v * dh_v; nh_f += dh_fd * dh_fd;
                dot_u += du_v * du_fd; nu_g += du_v * du_v; nu_f += du_fd * du_fd;
            }
        }
        std.debug.print(
            "[DENDRITIC PROOF] T={d} D={d} | max_y_bf16_err={e:.2} | cos(dH)={d:.6} | cos(dU)={d:.6}\n",
            .{ T, D, max_y, dot_h / (@sqrt(nh_g * nh_f) + 1e-30), dot_u / (@sqrt(nu_g * nu_f) + 1e-30) },
        );
    }
}
