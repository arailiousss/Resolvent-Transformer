//! Standalone enwik8 GPU Benchmark for Resolvent Transformer (HxH + Muon / MXFP8)
//! Official Hutter Prize split: Train [0..90M), Val [90M..95M), Test [95M..100M).
//! Supports batched parallel continuous streams (--batch-size B, default 8) with CUDA Graphs.
const std = @import("std");
const cu = @import("cuda_sys.zig");
const mg = @import("model_gpu.zig");
const mslot = @import("mslot_model.zig");

const TRAIN_LEN: usize = 90_000_000;
const VAL_LEN: usize = 5_000_000;
const TEST_LEN: usize = 5_000_000;
const TOTAL_LEN: usize = 100_000_000;

fn evalSplitBpb(
    mod: *const mslot.MslotModel,
    eng: *mg.GpuEngineV6,
    d_eval_state: cu.CUdeviceptr,
    data: []const u8,
    chunk_bytes: usize,
    seq_buf: []i16,
    tgt_buf: []i32,
    loss_buf: []f32,
) f64 {
    cu.checkCu(cu.cuMemsetD32Async(d_eval_state, 0, @intCast(mod.stateFloatsPerBatch()), eng.stream), "z eval_st");
    var nll_sum: f64 = 0.0;
    var n_toks: usize = 0;
    var pos: usize = 0;
    while (pos + 1 < data.len) {
        const rem = data.len - 1 - pos;
        const c = @min(chunk_bytes, rem);
        if (c < 32) break;
        const c_aligned = (c / 32) * 32;
        for (0..c_aligned) |i| {
            seq_buf[i] = @as(i16, data[pos + i]);
            tgt_buf[i] = @as(i32, data[pos + i + 1]);
        }
        mod.forwardBackwardBatchGpu(
            eng,
            seq_buf[0..c_aligned],
            tgt_buf[0..c_aligned],
            d_eval_state,
            1,
            @intCast(c_aligned),
            false,
            loss_buf[0..c_aligned],
            null,
        );
        for (0..c_aligned) |i| nll_sum += @as(f64, loss_buf[i]);
        n_toks += c_aligned;
        pos += c_aligned;
    }
    return nll_sum / (@as(f64, @floatFromInt(@max(@as(usize, 1), n_toks))) * std.math.ln2);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var D: u32 = 1024;
    var L: u32 = 8;
    var M: u32 = 64;
    var B: u32 = 8;
    var C: u32 = 2048;
    var lr_max: f32 = 1.0e-3;
    var wd: f32 = 0.05;
    var epochs: usize = 25;
    var patience: usize = 3;
    var max_minutes: f64 = 45.0;
    var use_fp8: bool = false;
    var data_path: []const u8 = "eval_data/enwik8";

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--d")) {
            D = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--l")) {
            L = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--m")) {
            M = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--batch-size")) {
            B = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--chunk")) {
            C = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr_max = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            wd = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--epochs")) {
            epochs = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--patience")) {
            patience = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--max-minutes")) {
            max_minutes = try std.fmt.parseFloat(f64, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--fp8")) {
            use_fp8 = true;
        } else if (std.mem.eql(u8, arg, "--data")) {
            data_path = args_it.next() orelse return error.MissingArg;
        }
    }

    const file = try std.Io.Dir.cwd().openFile(io, data_path, .{});
    defer file.close(io);
    const raw = try gpa.alloc(u8, TOTAL_LEN);
    defer gpa.free(raw);
    var rbuf: [65536]u8 = undefined;
    var rdr = file.reader(io, &rbuf);
    try rdr.interface.readSliceAll(raw);

    const train_data = raw[0..TRAIN_LEN];
    const val_data = raw[TRAIN_LEN .. TRAIN_LEN + VAL_LEN];
    const test_data = raw[TRAIN_LEN + VAL_LEN .. TOTAL_LEN];

    const opt_kind: mg.OptKind = .muon;
    const m_lay = mslot.MslotLayout.computeFull(D, L, M, null, true);
    const state_bytes_1: usize = @as(usize, L) * @as(usize, M) * @as(usize, D) * 4;
    const perm_bytes = m_lay.n_total * 14 + m_lay.resolventAdamState().n_floats * 4 + state_bytes_1 * (@as(usize, B) + 4) + 64 * 1024 * 1024;
    const total_toks: usize = @as(usize, B) * @as(usize, C);
    const est_work: usize = @max(@as(usize, 4096 * 1024 * 1024), total_toks * @as(usize, D) * @as(usize, L) * 80 + 1024 * 1024 * 1024);

    var eng = mg.GpuEngineV6.init(perm_bytes, est_work);
    defer eng.deinit();
    var mod = try mslot.MslotModel.initWithOptAndPk(&eng, gpa, D, L, M, 42, opt_kind, null);
    mod.quat_1d = true;
    mod.quat_2d = true;
    if (use_fp8) mod.enableFp8(&eng);

    const hot_l2 = m_lay.n_decay * @sizeOf(u16) + state_bytes_1 * @as(usize, B);
    _ = eng.pinPersistentRangeInL2(hot_l2);
    const d_batch_state = eng.perm_arena.alloc(state_bytes_1 * @as(usize, B));
    const d_eval_state = eng.perm_arena.alloc(state_bytes_1);

    const seq_buf = try gpa.alloc(i16, total_toks);
    defer gpa.free(seq_buf);
    const tgt_buf = try gpa.alloc(i32, total_toks);
    defer gpa.free(tgt_buf);
    const eval_chunk: usize = 4096;
    const eval_seq = try gpa.alloc(i16, eval_chunk);
    defer gpa.free(eval_seq);
    const eval_tgt = try gpa.alloc(i32, eval_chunk);
    defer gpa.free(eval_tgt);
    const eval_loss = try gpa.alloc(f32, eval_chunk);
    defer gpa.free(eval_loss);

    const stride = TRAIN_LEN / @as(usize, B);
    const steps_per_epoch = (stride - 1) / @as(usize, C);
    const total_steps = epochs * steps_per_epoch;
    std.debug.print(
        "====================================================================\n" ++
            "RESOLVENT HxH enwik8 BENCHMARK | {s}\n" ++
            "D={d} L={d} M={d} ({d:.2}M params) | Muon lr={e:.2} wd={d:.3} | gemm={s}\n" ++
            "Batch: B={d} x C={d} ({d} B/step, {d} steps/ep) | Epochs={d} (patience={d})\n" ++
            "====================================================================\n",
        .{
            eng.gpuNameSlice(),
            D,
            L,
            M,
            @as(f64, @floatFromInt(m_lay.n_total)) / 1.0e6,
            lr_max,
            wd,
            if (use_fp8) "MXFP8" else "BF16",
            B,
            C,
            total_toks,
            steps_per_epoch,
            epochs,
            patience,
        },
    );

    const t0_ns = std.Io.Clock.awake.now(io).nanoseconds;
    var gstep: usize = 0;
    var best_val: f64 = 99.0;
    var best_test: f64 = 99.0;
    var best_ep: usize = 0;
    var no_improve: usize = 0;

    for (0..epochs) |ep| {
        cu.checkCu(cu.cuMemsetD32Async(d_batch_state, 0, @intCast(mod.stateFloatsPerBatch() * @as(usize, B)), eng.stream), "z ep_bst");
        // Shift starting offset each epoch so stream boundaries never repeat identically
        const ep_shift: usize = (ep * 1_048_573) % TRAIN_LEN;
        for (0..steps_per_epoch) |st| {
            for (0..@as(usize, B)) |bi| {
                const base = (ep_shift + bi * stride + st * @as(usize, C)) % (TRAIN_LEN - @as(usize, C) - 1);
                for (0..@as(usize, C)) |ci| {
                    seq_buf[bi * @as(usize, C) + ci] = @as(i16, train_data[base + ci]);
                    tgt_buf[bi * @as(usize, C) + ci] = @as(i32, train_data[base + ci + 1]);
                }
            }
            // Quantize LR updates to every 100 steps so CUDA Graph stays 99% hot
            const qstep = (gstep / 100) * 100;
            const wf: f32 = if (qstep < 200) @as(f32, @floatFromInt(qstep + 100)) / 300.0 else 1.0;
            const prog: f64 = @min(1.0, @as(f64, @floatFromInt(qstep)) / @as(f64, @floatFromInt(@max(@as(usize, 1), total_steps))));
            const cos_f: f32 = @floatCast(0.05 + 0.95 * 0.5 * (1.0 + @cos(std.math.pi * prog)));
            const cur_lr = lr_max * wf * cos_f;

            const do_log = (st + 1 == steps_per_epoch) or (gstep > 0 and (gstep % 1000 == 0));
            const res = mod.stepTrainBatchPipeAsyncGpu(
                &eng,
                seq_buf,
                tgt_buf,
                d_batch_state,
                B,
                C,
                cur_lr,
                0.9,
                0.999,
                1.0e-8,
                wd,
                1.0,
                do_log,
            );
            gstep += 1;

            if (do_log) {
                const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0_ns)) / 1.0e9;
                const mbs = (@as(f64, @floatFromInt(gstep * total_toks)) / 1.0e6) / @max(0.01, elapsed_s);
                std.debug.print(
                    "[ep {d:2}.{d:02}] step={d:6} | ema_bpb={d:.4} | gnorm={d:.3} | lr={e:.2} | {d:.2} MB/s | {d:.1}s\n",
                    .{ ep + 1, ((st + 1) * 100) / steps_per_epoch, gstep, res.ema_bpb, res.grad_norm, cur_lr, mbs, elapsed_s },
                );
            }
        }

        const full_val = evalSplitBpb(&mod, &eng, d_eval_state, val_data, eval_chunk, eval_seq, eval_tgt, eval_loss);
        const full_test = evalSplitBpb(&mod, &eng, d_eval_state, test_data, eval_chunk, eval_seq, eval_tgt, eval_loss);
        const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0_ns)) / 1.0e9;
        if (full_val + 0.0005 < best_val) {
            best_val = full_val;
            best_test = full_test;
            best_ep = ep + 1;
            no_improve = 0;
        } else {
            no_improve += 1;
        }
        std.debug.print(
            "*** [EP {d:2} @ {d:6.1}s] 5MB VAL={d:.4} | 5MB TEST={d:.4} | BEST VAL={d:.4} TEST={d:.4} (ep {d}) ***\n",
            .{ ep + 1, elapsed_s, full_val, full_test, best_val, best_test, best_ep },
        );
        if (no_improve >= patience or elapsed_s >= max_minutes * 60.0) {
            std.debug.print(">>> STOPPING (no_improve={d}/{d}, elapsed={d:.1} min)\n", .{ no_improve, patience, elapsed_s / 60.0 });
            break;
        }
    }
}
