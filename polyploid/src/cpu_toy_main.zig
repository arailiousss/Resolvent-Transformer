//! Tiny Pure-CPU Resolvent HxH Trainer + DNA Circuit-Seeded Scaling (`src/cpu_toy_main.zig`).
//! Trains micro HxH models on 0 GPU for rapid H3 (Circuit Universality) and H5 (DNA Seeding) A/B tests.

const std = @import("std");
const hxh = @import("hxh_engine.zig");

fn evalValBpb(mod: *const hxh.HxhModel, gpa: std.mem.Allocator, val_data: []const u8) !f64 {
    const h_st = try gpa.alloc(f32, mod.L * mod.M * mod.D);
    defer gpa.free(h_st);
    @memset(h_st, 0.0);
    var logits: [256]f32 = undefined;
    var nll: f64 = 0.0;
    for (0..val_data.len - 1) |t| {
        try mod.stepByte(gpa, h_st, val_data[t], &logits);
        var max_l = logits[0];
        for (logits[1..]) |v| if (v > max_l) {
            max_l = v;
        };
        var sum_e: f64 = 0.0;
        for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
        nll += -(@as(f64, logits[val_data[t + 1]] - max_l) - @log(sum_e));
    }
    return nll / (@as(f64, @floatFromInt(val_data.len - 1)) * std.math.ln2);
}

/// Function-preserving Net2Wider + Net2Deeper DNA transplant from `src` (Ds, Ls, Ms) into `dst` (Db, Lb, Mb).
fn transplantDna(src: *const hxh.HxhModel, dst: *hxh.HxhModel) void {
    const ds = src.D;
    const db = dst.D;
    const ls = src.L;
    const lb = dst.L;
    const ms = src.M;
    const mb = dst.M;
    std.debug.assert(db >= ds and lb >= ls and mb >= ms);
    const inv_rms_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(db)) / @as(f64, @floatFromInt(ds))));

    // 1. Embeddings E_in[256 x Db]: copy 0..ds, shrink new cols to tiny symmetry-breaking noise
    for (0..256) |v| {
        for (0..ds) |c| dst.W[v * db + c] = src.W[v * ds + c];
        for (ds..db) |c| dst.W[v * db + c] *= 0.01;
    }

    // 2. Layers 0..ls-1: block-copy W_in (scaled by 1/sqrt(Db/Ds)), block-copy W_out (zero-init new rows/cols)
    var s_win = src.base_W_in;
    var d_win = dst.base_W_in;
    for (0..lb) |l| {
        const is_1d = (l & 1) == 0;
        const d_rows: usize = if (is_1d) 2 * db else dst.P;
        const d_wout = dst.base_W_out + l * db * db;

        if (l < ls) {
            const s_rows: usize = if (is_1d) 2 * ds else src.P;
            const s_wout = src.base_W_out + l * ds * ds;
            if (is_1d) {
                const qds = ds >> 2;
                const qdb = db >> 2;
                // u[0..ds]
                for (0..ds) |r| {
                    for (0..ds) |c| dst.W[d_win + r * db + c] = src.W[s_win + r * ds + c] * inv_rms_scale;
                    for (ds..db) |c| dst.W[d_win + r * db + c] = 0.0;
                }
                // g, wx, wy, wz for rotors 0..qds
                for (0..4) |part| {
                    for (0..qds) |k| {
                        const sr = ds + part * qds + k;
                        const dr = db + part * qdb + k;
                        for (0..ds) |c| dst.W[d_win + dr * db + c] = src.W[s_win + sr * ds + c] * inv_rms_scale;
                        for (ds..db) |c| dst.W[d_win + dr * db + c] = 0.0;
                        dst.W[dst.n_decay + l * db + part * qdb + k] = src.W[src.n_decay + l * ds + part * qds + k];
                    }
                }
            } else {
                // 2D Householder: u[0..ds], a[0..ms], q[0..ms], (g,wx,wy,wz)[0..4]
                for (0..ds) |r| {
                    for (0..ds) |c| dst.W[d_win + r * db + c] = src.W[s_win + r * ds + c] * inv_rms_scale;
                    for (ds..db) |c| dst.W[d_win + r * db + c] = 0.0;
                }
                for (0..ms) |mi| {
                    for (0..ds) |c| {
                        dst.W[d_win + (db + mi) * db + c] = src.W[s_win + (ds + mi) * ds + c] * inv_rms_scale;
                        dst.W[d_win + (db + mb + mi) * db + c] = src.W[s_win + (ds + ms + mi) * ds + c] * inv_rms_scale;
                    }
                    for (ds..db) |c| {
                        dst.W[d_win + (db + mi) * db + c] = 0.0;
                        dst.W[d_win + (db + mb + mi) * db + c] = 0.0;
                    }
                }
                for (0..4) |qi| {
                    const sr = ds + 2 * ms + qi;
                    const dr = db + 2 * mb + qi;
                    for (0..ds) |c| dst.W[d_win + dr * db + c] = src.W[s_win + sr * ds + c] * inv_rms_scale;
                    for (ds..db) |c| dst.W[d_win + dr * db + c] = 0.0;
                    dst.W[dst.n_decay + l * db + qi] = src.W[src.n_decay + l * ds + qi];
                }
            }
            // W_out[l]: zero-init entire matrix, then copy top-left [0..ds, 0..ds]
            @memset(dst.W[d_wout .. d_wout + db * db], 0.0);
            for (0..ds) |r| {
                for (0..ds) |c| dst.W[d_wout + r * db + c] = src.W[s_wout + r * ds + c];
            }
            s_win += s_rows * ds;
        } else {
            // New upper layers l >= ls: exact identity residual via W_out[l] = 0
            @memset(dst.W[d_wout .. d_wout + db * db], 0.0);
        }
        d_win += d_rows * db;
    }
}

/// Block-diagonal dual-parent chromosomal crossover: Parent A -> [0..ds), Parent B -> [ds..2*ds).
fn crossoverDna(src_a: *const hxh.HxhModel, src_b: *const hxh.HxhModel, dst: *hxh.HxhModel) void {
    const ds = src_a.D;
    const db = dst.D;
    const ls = src_a.L;
    const lb = dst.L;
    const ms = src_a.M;
    const mb = dst.M;
    std.debug.assert(src_b.D == ds and src_b.L == ls and src_b.M == ms);
    std.debug.assert(db == 2 * ds and mb == 2 * ms and lb >= ls);

    // 1. Embeddings: [E_A | E_B]
    for (0..256) |v| {
        for (0..ds) |c| {
            dst.W[v * db + c] = src_a.W[v * ds + c];
            dst.W[v * db + ds + c] = src_b.W[v * ds + c];
        }
    }

    // 2. Layers 0..ls-1: exact block-diagonal [Parent A, 0; 0, Parent B]
    var a_win = src_a.base_W_in;
    var b_win = src_b.base_W_in;
    var d_win = dst.base_W_in;
    for (0..lb) |l| {
        const is_1d = (l & 1) == 0;
        const d_rows: usize = if (is_1d) 2 * db else dst.P;
        const d_wout = dst.base_W_out + l * db * db;
        if (l < ls) {
            const s_rows: usize = if (is_1d) 2 * ds else src_a.P;
            const a_wout = src_a.base_W_out + l * ds * ds;
            const b_wout = src_b.base_W_out + l * ds * ds;
            @memset(dst.W[d_win .. d_win + d_rows * db], 0.0);
            if (is_1d) {
                const qds = ds >> 2;
                const qdb = db >> 2;
                for (0..ds) |r| {
                    for (0..ds) |c| {
                        dst.W[d_win + r * db + c] = src_a.W[a_win + r * ds + c];
                        dst.W[d_win + (ds + r) * db + (ds + c)] = src_b.W[b_win + r * ds + c];
                    }
                }
                for (0..4) |part| {
                    for (0..qds) |k| {
                        const sr = ds + part * qds + k;
                        const dr_a = db + part * qdb + k;
                        const dr_b = db + part * qdb + qds + k;
                        for (0..ds) |c| {
                            dst.W[d_win + dr_a * db + c] = src_a.W[a_win + sr * ds + c];
                            dst.W[d_win + dr_b * db + (ds + c)] = src_b.W[b_win + sr * ds + c];
                        }
                        dst.W[dst.n_decay + l * db + part * qdb + k] = src_a.W[src_a.n_decay + l * ds + part * qds + k];
                        dst.W[dst.n_decay + l * db + part * qdb + qds + k] = src_b.W[src_b.n_decay + l * ds + part * qds + k];
                    }
                }
            } else {
                // 2D Householder: u=[u_A|u_B], a=[a_A|a_B], q=[q_A|q_B], shared (g,w) = 0.5*(A+B)
                for (0..ds) |r| {
                    for (0..ds) |c| {
                        dst.W[d_win + r * db + c] = src_a.W[a_win + r * ds + c];
                        dst.W[d_win + (ds + r) * db + (ds + c)] = src_b.W[b_win + r * ds + c];
                    }
                }
                for (0..ms) |mi| {
                    for (0..ds) |c| {
                        dst.W[d_win + (db + mi) * db + c] = src_a.W[a_win + (ds + mi) * ds + c];
                        dst.W[d_win + (db + ms + mi) * db + (ds + c)] = src_b.W[b_win + (ds + mi) * ds + c];
                        dst.W[d_win + (db + mb + mi) * db + c] = src_a.W[a_win + (ds + ms + mi) * ds + c];
                        dst.W[d_win + (db + mb + ms + mi) * db + (ds + c)] = src_b.W[b_win + (ds + ms + mi) * ds + c];
                    }
                }
                for (0..4) |qi| {
                    const sr = ds + 2 * ms + qi;
                    const dr = db + 2 * mb + qi;
                    for (0..ds) |c| {
                        dst.W[d_win + dr * db + c] = 0.5 * src_a.W[a_win + sr * ds + c];
                        dst.W[d_win + dr * db + (ds + c)] = 0.5 * src_b.W[b_win + sr * ds + c];
                    }
                    dst.W[dst.n_decay + l * db + qi] = 0.5 * (src_a.W[src_a.n_decay + l * ds + qi] + src_b.W[src_b.n_decay + l * ds + qi]);
                }
            }
            @memset(dst.W[d_wout .. d_wout + db * db], 0.0);
            for (0..ds) |r| {
                for (0..ds) |c| {
                    dst.W[d_wout + r * db + c] = src_a.W[a_wout + r * ds + c];
                    dst.W[d_wout + (ds + r) * db + (ds + c)] = src_b.W[b_wout + r * ds + c];
                }
            }
            a_win += s_rows * ds;
            b_win += s_rows * ds;
        } else {
            @memset(dst.W[d_wout .. d_wout + db * db], 0.0);
        }
        d_win += d_rows * db;
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var D: usize = 64;
    var L: usize = 4;
    var M: usize = 16;
    var seed: u64 = 42;
    var chunk: usize = 128;
    var steps: usize = 2000;
    var lr: f32 = 3.0e-3;
    var wd: f32 = 0.01;
    var data_path: []const u8 = "eval_data/enwik8";
    var data_path_b: []const u8 = "";
    var seed_from: []const u8 = "";
    var seed_from_b: []const u8 = "";
    var out_ckpt: []const u8 = "eval_data/toy.v6ckpt";

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--d")) {
            D = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--l")) {
            L = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--m")) {
            M = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--chunk")) {
            chunk = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            steps = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            wd = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--data")) {
            data_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--data-b")) {
            data_path_b = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--seed-from")) {
            seed_from = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--seed-from-b")) {
            seed_from_b = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_ckpt = args_it.next() orelse return error.MissingArg;
        }
    }

    const file = try std.Io.Dir.cwd().openFile(io, data_path, .{});
    defer file.close(io);
    const train_len: usize = 512 * 1024;
    const val_len: usize = 8192;
    const raw = try gpa.alloc(u8, train_len + val_len);
    defer gpa.free(raw);
    var rbuf: [65536]u8 = undefined;
    var rdr = file.reader(io, &rbuf);
    try rdr.interface.readSliceAll(raw);
    const train_data = raw[0..train_len];
    const val_data = raw[train_len .. train_len + val_len];

    var raw_b: ?[]u8 = null;
    defer if (raw_b) |rb| gpa.free(rb);
    if (data_path_b.len > 0) {
        const fb = try std.Io.Dir.cwd().openFile(io, data_path_b, .{});
        defer fb.close(io);
        const rb = try gpa.alloc(u8, train_len + val_len);
        var rbuf_b: [65536]u8 = undefined;
        var rdr_b = fb.reader(io, &rbuf_b);
        try rdr_b.interface.readSliceAll(rb);
        raw_b = rb;
    }

    var mod = try hxh.HxhModel.initRandom(gpa, D, L, M, seed);
    defer mod.deinit(gpa);

    const mode_label: []const u8 = if (seed_from.len > 0 and seed_from_b.len > 0) "CROSSOVER" else if (seed_from.len > 0) "DNA-SEED" else "RANDOM  ";
    if (seed_from.len > 0 and seed_from_b.len > 0) {
        var pa = try hxh.HxhModel.loadCkpt(gpa, io, seed_from, true);
        defer pa.deinit(gpa);
        var pb = try hxh.HxhModel.loadCkpt(gpa, io, seed_from_b, true);
        defer pb.deinit(gpa);
        crossoverDna(&pa, &pb, &mod);
        std.debug.print("[CROSSOVER] ParentA({s}) + ParentB({s}) -> {d}xL{d}xM{d}\n", .{ seed_from, seed_from_b, D, L, M });
    } else if (seed_from.len > 0) {
        var parent = try hxh.HxhModel.loadCkpt(gpa, io, seed_from, true);
        defer parent.deinit(gpa);
        transplantDna(&parent, &mod);
        std.debug.print("[DNA-SEED] Transplanted ({d}xL{d}xM{d}) -> ({d}xL{d}xM{d}) from {s}\n", .{
            parent.D, parent.L, parent.M, D, L, M, seed_from,
        });
    }

    const val0_a = try evalValBpb(&mod, gpa, val_data);
    const val0_b: f64 = if (raw_b) |rb| try evalValBpb(&mod, gpa, rb[train_len .. train_len + val_len]) else 0.0;
    if (raw_b != null) {
        std.debug.print("[CPU-TOY] D={d} L={d} M={d} ({d} params) | mode={s} | step=0 VAL_A={d:.4} VAL_B={d:.4} (AVG={d:.4})\n", .{
            D, L, M, mod.n_total, mode_label, val0_a, val0_b, 0.5 * (val0_a + val0_b),
        });
    } else {
        std.debug.print("[CPU-TOY] D={d} L={d} M={d} ({d} params) | mode={s} | step=0 VAL={d:.4}\n", .{
            D, L, M, mod.n_total, mode_label, val0_a,
        });
    }

    const t0_ns = std.Io.Clock.awake.now(io).nanoseconds;
    var ema_bpb: f64 = val0_a;
    var prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b97f4a7c15);
    const rng = prng.random();

    for (0..steps) |st| {
        @memset(mod.grad, 0.0);
        const use_b = (raw_b != null) and ((st & 1) == 1);
        const src_slice = if (use_b) raw_b.?[0..train_len] else train_data;
        const off = rng.uintLessThan(usize, train_len - chunk - 1);
        const seq = src_slice[off .. off + chunk + 1];
        const nll = try mod.accumulateBackward(gpa, seq, 1, null, 0.0, 0.2, 1.0, true);
        const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
        const gnorm = mod.stepAdamW(lr * wf, wd, 1.0);
        const bpb = nll / std.math.ln2;
        ema_bpb = if (st == 0) bpb else 0.95 * ema_bpb + 0.05 * bpb;
        if ((st + 1) % 250 == 0) {
            const va = try evalValBpb(&mod, gpa, val_data);
            const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0_ns)) / 1.0e9;
            if (raw_b) |rb| {
                const vb = try evalValBpb(&mod, gpa, rb[train_len .. train_len + val_len]);
                std.debug.print("  [{s}] step={d:4}/{d} | VAL_A={d:.4} VAL_B={d:.4} (AVG={d:.4}) | gnorm={d:.3} | {d:.1}s\n", .{
                    mode_label, st + 1, steps, va, vb, 0.5 * (va + vb), gnorm, elapsed_s,
                });
            } else {
                std.debug.print("  [{s}] step={d:4}/{d} | ema_bpb={d:.4} | VAL={d:.4} | gnorm={d:.3} | {d:.1}s\n", .{
                    mode_label, st + 1, steps, ema_bpb, va, gnorm, elapsed_s,
                });
            }
        }
    }
    mod.opt_step = steps;
    try mod.saveCkpt(io, out_ckpt);
}
