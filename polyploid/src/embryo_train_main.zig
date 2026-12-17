//! Pure-CPU Chronological Gen-0 Embryo Trainer with B=4 Golden-Ratio Spaced-Repetition Sleep
//! (`src/embryo_train_main.zig`, 0 GPU).
//!
//! Lane 0 (Awake):  Strict chronological stream `0 -> N`          | weight = 1
//! Lane 1 (Short):  Recent past ripples (last 64 KB)              | weight = phi^-1 (0.618)
//! Lane 2 (Mid):    Mid-term past ripples (last 512 KB)           | weight = phi^-2 (0.382)
//! Lane 3 (Deep):   Full ancestral history ripples (0 .. pos)     | weight = phi^-3 (0.236)
//! All dream lanes use parameter-free Tournament-of-2 surprise selection (100% causal: off < pos).

const std = @import("std");
const hxh = @import("hxh_engine.zig");

const PHI_INV1: f32 = 0.6180339887;
const PHI_INV2: f32 = 0.3819660113;
const PHI_INV3: f32 = 0.2360679775;

fn evalValBpb(mod: *const hxh.HxhModel, gpa: std.mem.Allocator, data: []const u8) !f64 {
    const h_st = try gpa.alloc(f32, mod.L * mod.M * mod.D);
    defer gpa.free(h_st);
    @memset(h_st, 0.0);
    var logits: [256]f32 = undefined;
    var nll: f64 = 0.0;
    for (0..data.len - 1) |t| {
        try mod.stepByte(gpa, h_st, data[t], &logits);
        var max_l = logits[0];
        for (logits[1..]) |v| if (v > max_l) {
            max_l = v;
        };
        var sum_e: f64 = 0.0;
        for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
        nll += -(@as(f64, logits[data[t + 1]] - max_l) - @log(sum_e));
    }
    return nll / (@as(f64, @floatFromInt(data.len - 1)) * std.math.ln2);
}

const Ripple = struct { off: usize, bpb: f64 };

fn pickTournament(ring: []const Ripple, len: usize, rng: std.Random) Ripple {
    const r1 = ring[rng.uintLessThan(usize, len)];
    const r2 = ring[rng.uintLessThan(usize, len)];
    return if (r1.bpb >= r2.bpb) r1 else r2;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var D: usize = 64;
    var L: usize = 2;
    var M: usize = 8;
    var seed: u64 = 42;
    const chunk: usize = 128;
    var train_bytes: usize = 2_560_000; // 2.56 MB chronological awake (+ 7.68 MB dream = 10.24 MB total)
    var lr: f32 = 4.0e-3;
    const wd: f32 = 0.02;
    var data_path: []const u8 = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/c_lineage_complete/c_lineage_complete_code.bin";
    var out_ckpt: []const u8 = "eval_data/embryo_c_linux_64l2_full.v6ckpt";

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
        } else if (std.mem.eql(u8, arg, "--bytes")) {
            train_bytes = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--data")) {
            data_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_ckpt = args_it.next() orelse return error.MissingArg;
        }
    }

    const val_len: usize = 8192;
    const file = try std.Io.Dir.cwd().openFile(io, data_path, .{});
    defer file.close(io);
    const raw = try gpa.alloc(u8, train_bytes + val_len + chunk + 2);
    defer gpa.free(raw);
    var rbuf: [65536]u8 = undefined;
    var rdr = file.reader(io, &rbuf);
    try rdr.interface.readSliceAll(raw);
    const train_data = raw[0..train_bytes];
    const val_data = raw[train_bytes .. train_bytes + val_len];

    var mod = try hxh.HxhModel.initRandom(gpa, D, L, M, seed);
    defer mod.deinit(gpa);

    const total_steps = (train_bytes - chunk - 1) / chunk;
    const w_sum: f32 = 1.0 + PHI_INV1 + PHI_INV2 + PHI_INV3;
    const w0: f32 = 1.0 / w_sum;
    const w1: f32 = PHI_INV1 / w_sum;
    const w2: f32 = PHI_INV2 / w_sum;
    const w3: f32 = PHI_INV3 / w_sum;

    std.debug.print(
        "========================================================================\n" ++
            "EMBRYO HATCHERY: B=4 GOLDEN-RATIO AWAKE + 3-TIMESCALE SLEEP (0 GPU)\n" ++
            "Arch: D={d} L={d} M={d} ({d} params, {d:.1} KB) | seed={d}\n" ++
            "Weights: Awake={d:.3} | Short={d:.3} | Mid={d:.3} | Deep={d:.3}\n" ++
            "Chronological Stream: {d:.2} MB awake (+ {d:.2} MB dream = {d:.2} MB total, {d} steps)\n" ++
            "========================================================================\n",
        .{
            D, L, M, mod.n_total, @as(f64, @floatFromInt(mod.n_total * 4)) / 1024.0, seed,
            w0, w1, w2, w3,
            @as(f64, @floatFromInt(train_bytes)) / 1.0e6,
            @as(f64, @floatFromInt(train_bytes * 3)) / 1.0e6,
            @as(f64, @floatFromInt(train_bytes * 4)) / 1.0e6,
            total_steps,
        },
    );

    // 3 Causal Past-Surprise Ring Buffers: Short (64), Mid (256), Deep (1024 reservoir)
    var short_ring: [64]Ripple = undefined;
    var short_len: usize = 0;
    var short_head: usize = 0;
    var mid_ring: [256]Ripple = undefined;
    var mid_len: usize = 0;
    var mid_head: usize = 0;
    var deep_ring: [1024]Ripple = undefined;
    var deep_len: usize = 0;

    var prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b97f4a7c15);
    const rng = prng.random();
    const t0_ns = std.Io.Clock.awake.now(io).nanoseconds;
    var ema_bpb: f64 = 8.0;
    var best_val: f64 = 99.0;
    var no_improve: usize = 0;
    const patience: usize = 4;

    for (0..total_steps) |st| {
        const pos = st * chunk;
        @memset(mod.grad, 0.0);

        // Lane 0: Strict chronological awake chunk
        const nll0 = try mod.accumulateBackward(gpa, train_data[pos .. pos + chunk + 1], 1, null, 0.0, 0.2, w0, true);
        const bpb0 = nll0 / std.math.ln2;
        ema_bpb = if (st == 0) bpb0 else 0.97 * ema_bpb + 0.03 * bpb0;

        // Lane 1: Short-term dream (recent ~8 KB window)
        if (short_len >= 8) {
            const p1 = pickTournament(&short_ring, short_len, rng);
            _ = try mod.accumulateBackward(gpa, train_data[p1.off .. p1.off + chunk + 1], 1, null, 0.0, 0.2, w1, true);
        }
        // Lane 2: Mid-term dream (recent ~32 KB-512 KB window)
        if (mid_len >= 16) {
            const p2 = pickTournament(&mid_ring, mid_len, rng);
            _ = try mod.accumulateBackward(gpa, train_data[p2.off .. p2.off + chunk + 1], 1, null, 0.0, 0.2, w2, true);
        }
        // Lane 3: Deep ancestral dream (0 .. pos reservoir)
        if (deep_len >= 32) {
            const p3 = pickTournament(&deep_ring, deep_len, rng);
            _ = try mod.accumulateBackward(gpa, train_data[p3.off .. p3.off + chunk + 1], 1, null, 0.0, 0.2, w3, true);
        }

        // Push current awake chunk into all 3 causal rings
        const rip = Ripple{ .off = pos, .bpb = bpb0 };
        short_ring[short_head] = rip;
        short_head = (short_head + 1) % short_ring.len;
        if (short_len < short_ring.len) short_len += 1;

        if ((st % 4) == 0) {
            mid_ring[mid_head] = rip;
            mid_head = (mid_head + 1) % mid_ring.len;
            if (mid_len < mid_ring.len) mid_len += 1;
        }
        if (deep_len < deep_ring.len) {
            deep_ring[deep_len] = rip;
            deep_len += 1;
        } else {
            const j = rng.uintLessThan(usize, st + 1);
            if (j < deep_ring.len) deep_ring[j] = rip;
        }

        const wf: f32 = if (st < 200) @as(f32, @floatFromInt(st + 1)) / 200.0 else 1.0;
        const gnorm = mod.stepAdamW(lr * wf, wd, 1.0);

        if ((st + 1) % 2500 == 0 or st + 1 == total_steps) {
            const vb = try evalValBpb(&mod, gpa, val_data);
            if (vb + 0.002 < best_val) {
                best_val = vb;
                no_improve = 0;
                mod.opt_step = st + 1;
                try mod.saveCkpt(io, out_ckpt);
            } else {
                no_improve += 1;
            }
            const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0_ns)) / 1.0e9;
            const tot_kbs = (@as(f64, @floatFromInt((st + 1) * chunk * 4)) / 1000.0) / @max(0.01, elapsed_s);
            std.debug.print(
                "  step={d:5}/{d} ({d:5.2} MB awake) | ema={d:.4} | VAL_8KB={d:.4} (best={d:.4}, stall={d}/{d}) | gnorm={d:.2} | {d:.1} KB/s | {d:.1}s\n",
                .{ st + 1, total_steps, @as(f64, @floatFromInt(pos)) / 1.0e6, ema_bpb, vb, best_val, no_improve, patience, gnorm, tot_kbs, elapsed_s },
            );
            if (no_improve >= patience) {
                std.debug.print("  >>> BOTTOMED OUT (patience={d}/{d}) -> kept best={d:.4} BPB at {s}\n", .{ no_improve, patience, best_val, out_ckpt });
                break;
            }
        }
    }
}
