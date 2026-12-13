//! 6-Probe Mechanistic Expressivity Suite for the Resolvent Transformer (`src/probes_main.zig`).
//!
//! Benchmarks the `7`-line `1D` Living Resolvent architecture from scratch on 6 canonical
//! mechanistic probes on Blackwell `sm_120a`:
//!   1. Induction Heads            (in-dist `L=128` -> `4x` OOD `L=512`)
//!   2. MQAR Associative Recall    (`4`, `8`, `16`, and `24`-pair `L=160` capacity ladder)
//!   3. Selective Copying / Passkey(`16`-byte payload across `L=256` -> `4x` OOD `L=1024`)
//!   4. Running Parity (`Z_2`)     (`L=64` in-dist -> `4x` OOD `L=256`, final 8 tokens)
//!   5. `S_5` Group Permutations   (`32` swaps in-dist -> `3x` OOD `96` swaps, exact 120-way match)
//!   6. Dyck-3 Nested Brackets     (`L=128, d<=10` -> OOD `L=512, d<=22, min_d=14`)

const std = @import("std");
const model_gpu = @import("model_gpu.zig");
const cu = model_gpu.cu;

const print = std.debug.print;

const Config = struct {
    D: u32 = 512,
    L: u32 = 4,
    lr: f32 = 3.0e-3,
    wd: f32 = 0.01,
    grad_clip: f32 = 1.0,
    seed: u64 = 2026,
    opt_kind: model_gpu.OptKind = .adamw,
    only: ?[]const u8 = null,
    steps_mult: usize = 1,
};

fn parseArgs(init: std.process.Init, gpa: std.mem.Allocator) !Config {
    var cfg = Config{};
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--d")) {
            cfg.D = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--l")) {
            cfg.L = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            cfg.lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            cfg.wd = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            cfg.grad_clip = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            cfg.seed = try std.fmt.parseInt(u64, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--optimizer")) {
            const v = args.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, v, "adamw")) {
                cfg.opt_kind = .adamw;
            } else if (std.mem.eql(u8, v, "resolvent-adam")) {
                cfg.opt_kind = .resolvent_adam;
            } else {
                return error.InvalidOptimizer;
            }
        } else if (std.mem.eql(u8, arg, "--only")) {
            cfg.only = try gpa.dupe(u8, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--steps-mult")) {
            cfg.steps_mult = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);
        } else {
            print("Unknown arg: {s}\n", .{arg});
            return error.UnknownArg;
        }
    }
    return cfg;
}

fn shouldRun(cfg: Config, name: []const u8) bool {
    if (cfg.only) |sub| {
        return std.mem.indexOf(u8, name, sub) != null;
    }
    return true;
}

fn cosineLr(base_lr: f32, step: usize, total_steps: usize) f32 {
    const warmup: usize = @min(@as(usize, 40), total_steps / 10);
    if (step < warmup) {
        return base_lr * (@as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(@max(@as(usize, 1), warmup))));
    }
    const denom = @max(@as(usize, 1), total_steps - warmup);
    const prog = @as(f64, @floatFromInt(step - warmup)) / @as(f64, @floatFromInt(denom));
    const cos_v = 0.5 * (1.0 + @cos(std.math.pi * prog));
    return base_lr * @as(f32, @floatCast(0.1 + 0.9 * cos_v));
}

const EvalMetrics = struct {
    acc_pct: f64,
    loss_nats: f64,
    n_correct: usize,
    n_total: usize,
};

/// Evaluates exact top-1 accuracy (`argmax` over `0..255` == `tgt`) on `n_episodes` episodes
/// of length `C`, resetting `h = 0` for every episode.
fn evaluateProbe(
    model: *const model_gpu.GpuModelV6,
    eng: *model_gpu.GpuEngineV6,
    gpa: std.mem.Allocator,
    comptime GenFn: type,
    gen_fn: GenFn,
    n_episodes: usize,
    C: u32,
    eval_seed: u64,
    eval_tail_only: ?usize, // if set, only score targets in `[C - tail .. C)`
) !EvalMetrics {
    const c_usz: usize = C;
    const max_bs: usize = @max(@as(usize, 1), @min(n_episodes, model_gpu.DMA_MAX_TOKS / c_usz));
    const seq = try gpa.alloc(i16, max_bs * c_usz);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, max_bs * c_usz);
    defer gpa.free(tgt);
    const loss_buf = try gpa.alloc(f32, max_bs * c_usz);
    defer gpa.free(loss_buf);
    const scores_buf = try gpa.alloc(f32, max_bs * c_usz * 256);
    defer gpa.free(scores_buf);

    const mark = eng.work_arena.mark();
    defer eng.work_arena.resetTo(mark);
    const h_elems = @as(usize, model.layout.L) * max_bs * @as(usize, model.layout.D);
    const d_batch_h = eng.work_arena.alloc(h_elems * @sizeOf(f32));

    var prng = std.Random.DefaultPrng.init(eval_seed);
    const rng = prng.random();

    var n_correct: usize = 0;
    var n_total: usize = 0;
    var sum_loss: f64 = 0.0;

    var done: usize = 0;
    while (done < n_episodes) {
        const bs = @min(max_bs, n_episodes - done);
        const t_usz = bs * c_usz;
        gen_fn.fillBatch(rng, seq[0..t_usz], tgt[0..t_usz], bs, c_usz);

        cu.checkCu(
            cu.cuMemsetD32Async(d_batch_h, 0, @as(usize, model.layout.L) * bs * @as(usize, model.layout.D), eng.stream),
            "zero eval h",
        );
        model.forwardScoresBatchGpu(
            eng,
            seq[0..t_usz],
            tgt[0..t_usz],
            d_batch_h,
            @intCast(bs),
            C,
            loss_buf[0..t_usz],
            scores_buf[0 .. t_usz * 256],
        );

        const t_start: usize = if (eval_tail_only) |tail| (if (c_usz > tail) c_usz - tail else 0) else 0;
        for (0..bs) |bi| {
            for (t_start..c_usz) |ti| {
                const idx = bi * c_usz + ti;
                const y = tgt[idx];
                if (y >= 0 and y < 256) {
                    const row = scores_buf[idx * 256 ..][0..256];
                    var best_k: i32 = 0;
                    var best_v: f32 = row[0];
                    for (1..256) |k| {
                        if (row[k] > best_v) {
                            best_v = row[k];
                            best_k = @intCast(k);
                        }
                    }
                    if (best_k == y) n_correct += 1;
                    sum_loss += loss_buf[idx];
                    n_total += 1;
                }
            }
        }
        done += bs;
    }

    return .{
        .acc_pct = if (n_total > 0) 100.0 * @as(f64, @floatFromInt(n_correct)) / @as(f64, @floatFromInt(n_total)) else 0.0,
        .loss_nats = if (n_total > 0) sum_loss / @as(f64, @floatFromInt(n_total)) else 0.0,
        .n_correct = n_correct,
        .n_total = n_total,
    };
}

/// Trains a fresh Resolvent Transformer from scratch on a probe generator (`h = 0` every episode).
fn trainProbe(
    eng: *model_gpu.GpuEngineV6,
    gpa: std.mem.Allocator,
    cfg: Config,
    comptime GenFn: type,
    gen_fn: GenFn,
    B: u32,
    C: u32,
    steps: usize,
    train_seed: u64,
) !struct { model: model_gpu.GpuModelV6, elapsed_s: f64, final_train_loss: f64 } {
    var model = try model_gpu.GpuModelV6.initSeedOnGpuWithOpt(eng, gpa, cfg.D, cfg.L, 1, cfg.seed, cfg.opt_kind);
    const b_usz: usize = B;
    const c_usz: usize = C;
    const t_usz: usize = b_usz * c_usz;

    const seq = try gpa.alloc(i16, t_usz);
    defer gpa.free(seq);
    const tgt = try gpa.alloc(i32, t_usz);
    defer gpa.free(tgt);
    const loss_host = try gpa.alloc(f32, t_usz);
    defer gpa.free(loss_host);

    const mark = eng.work_arena.mark();
    defer eng.work_arena.resetTo(mark);
    const h_elems = @as(usize, model.layout.L) * b_usz * @as(usize, model.layout.D);
    const d_batch_h = eng.work_arena.alloc(h_elems * @sizeOf(f32));
    const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));

    var prng = std.Random.DefaultPrng.init(train_seed);
    const rng = prng.random();

    const t0 = model_gpu.monotonicNowNs();
    var last_loss: f64 = 0.0;

    for (0..steps) |step| {
        gen_fn.fillBatch(rng, seq, tgt, b_usz, c_usz);
        var n_valid: usize = 0;
        for (tgt) |y| {
            if (y >= 0 and y < 256) n_valid += 1;
        }
        if (n_valid == 0) continue;

        model.zeroGrads(eng);
        cu.checkCu(cu.cuMemsetD32Async(d_batch_h, 0, h_elems, eng.stream), "zero train h");
        model.enqueueForwardBackwardGpu(eng, seq, tgt, true, d_batch_h, B, C, true, d_loss, null);

        const lr_cur = cosineLr(cfg.lr, step, steps);
        model.enqueueAdamWGpu(eng, n_valid, 0, 0, lr_cur, 0.9, 0.95, 1.0e-8, cfg.wd, cfg.grad_clip);

        if (step + 1 == steps or ((step + 1) % @max(@as(usize, 1), steps / 4) == 0)) {
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(loss_host.ptr, d_loss, t_usz * @sizeOf(f32), eng.stream), "dl loss");
            eng.sync();
            var s_l: f64 = 0.0;
            for (0..t_usz) |i| {
                if (tgt[i] >= 0 and tgt[i] < 256) s_l += loss_host[i];
            }
            last_loss = s_l / @as(f64, @floatFromInt(n_valid));
        }
    }
    eng.sync();
    const elapsed_s = @as(f64, @floatFromInt(model_gpu.monotonicNowNs() - t0)) / 1.0e9;
    return .{ .model = model, .elapsed_s = elapsed_s, .final_train_loss = last_loss };
}

// =============================================================================
// Probe 1: Induction Heads (`[... A B ... A ?] -> B`)
// =============================================================================
const InductionGen = struct {
    vocab: u8 = 64,

    pub fn fillBatch(self: InductionGen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            @memset(y, -1);

            const key: i16 = 1 + @as(i16, @intCast(rng.uintLessThan(u8, self.vocab)));
            var val: i16 = 1 + @as(i16, @intCast(rng.uintLessThan(u8, self.vocab - 1)));
            if (val >= key) val += 1;

            // Fill background with symbols != key
            for (0..C) |ti| {
                var sym: i16 = 1 + @as(i16, @intCast(rng.uintLessThan(u8, self.vocab - 1)));
                if (sym >= key) sym += 1;
                s[ti] = sym;
            }

            // Place (key, val) in the first half, and trigger `key` in the second half
            const p1 = rng.uintLessThan(usize, C / 2 - 2);
            const p2 = (C / 2) + rng.uintLessThan(usize, C / 2 - 1);
            s[p1] = key;
            s[p1 + 1] = val;
            s[p2] = key;
            y[p2] = @intCast(val);
        }
    }
};

// =============================================================================
// Probe 2: MQAR (Exact `v2.5` Spec: keys `1..64`, vals `65..128`, pad `0`)
// =============================================================================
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
                const k = keys_pool[pi];
                const v: u8 = 65 + rng.uintLessThan(u8, 64);
                vals[pi] = v;
                s[2 * pi] = k;
                s[2 * pi + 1] = v;
                q_order[pi] = pi;
            }

            // Pick `n_pairs` distinct query positions in `[2*n_pairs + 8, C - 1)`
            const q_lo = 2 * self.n_pairs + 8;
            const q_hi = C - 1;
            const n_avail = q_hi - q_lo;
            std.debug.assert(n_avail >= self.n_pairs and n_avail <= pos_pool.len);
            for (0..n_avail) |i| pos_pool[i] = q_lo + i;
            rng.shuffle(usize, pos_pool[0..n_avail]);
            const chosen = pos_pool[0..self.n_pairs];
            std.mem.sort(usize, chosen, {}, std.sort.asc(usize));

            rng.shuffle(usize, q_order[0..self.n_pairs]);
            for (0..self.n_pairs) |qi| {
                const p_idx = q_order[qi];
                const pos = chosen[qi];
                s[pos] = keys_pool[p_idx];
                y[pos] = vals[p_idx];
            }
        }
    }
};

// =============================================================================
// Probe 3: Selective Copying / Passkey (`16`-byte payload across noise)
// =============================================================================
const SelectiveCopyGen = struct {
    payload_len: usize = 16,

    pub fn fillBatch(self: SelectiveCopyGen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        const plen = self.payload_len;
        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];
            @memset(s, 0);
            @memset(y, -1);

            const cue_pos = C - plen - 1;
            const max_start = cue_pos - plen - 16;
            const start = 4 + rng.uintLessThan(usize, max_start - 4);

            s[start] = 1; // start-of-payload marker
            var payload: [32]u8 = undefined;
            for (0..plen) |i| {
                const sym: u8 = 65 + rng.uintLessThan(u8, 16); // 'A'..'P'
                payload[i] = sym;
                s[start + 1 + i] = sym;
            }

            s[cue_pos] = 2; // recall cue marker
            for (0..plen) |i| {
                y[cue_pos + i] = payload[i];
                // Open-loop recall: feed 0 during recall slots
                if (i + 1 < plen) s[cue_pos + 1 + i] = 0;
            }
        }
    }
};

// =============================================================================
// Probe 4: Running Parity (`Z_2` XOR automaton)
// =============================================================================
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

// =============================================================================
// Probe 5: `S_5` Non-Abelian Group Permutations (Exact `v2.5` 11-op Spec)
// =============================================================================
const S5_SWAPS = [10][2]u8{
    .{ 0, 1 }, .{ 0, 2 }, .{ 0, 3 }, .{ 0, 4 },
    .{ 1, 2 }, .{ 1, 3 }, .{ 1, 4 },
    .{ 2, 3 }, .{ 2, 4 },
    .{ 3, 4 },
};

fn permToLehmer5(p: [5]u8) i32 {
    const facts = [5]i32{ 24, 6, 2, 1, 1 };
    var code: i32 = 0;
    for (0..5) |i| {
        var smaller: i32 = 0;
        for (i + 1..5) |j| {
            if (p[j] < p[i]) smaller += 1;
        }
        code += smaller * facts[i];
    }
    return code; // 0..119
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

// =============================================================================
// Probe 6: Dyck-3 Nested Brackets (Exact `v2.5` Generator Spec)
// =============================================================================
const Dyck3Gen = struct {
    max_d: usize,
    min_d: usize,

    pub fn fillBatch(self: Dyck3Gen, rng: std.Random, seq: []i16, tgt: []i32, B: usize, C: usize) void {
        const opens = [3]u8{ 40, 91, 123 }; // '(', '[', '{'
        const closes = [3]u8{ 41, 93, 125 }; // ')', ']', '}'
        var stack: [64]u8 = undefined;

        for (0..B) |bi| {
            const s = seq[bi * C ..][0..C];
            const y = tgt[bi * C ..][0..C];

            while (true) {
                @memset(s, 32); // space pad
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
                        s[pos] = 35; // '#' query marker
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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;

    const cfg = try parseArgs(init, gpa);
    defer if (cfg.only) |s| gpa.free(s);

    const layout = model_gpu.ParamLayout.compute(cfg.D, cfg.L);
    const opt_str = if (cfg.opt_kind == .adamw) "adamw" else "resolvent-adam";

    var eng = model_gpu.GpuEngineV6.init(256 * 1024 * 1024, 1024 * 1024 * 1024);
    defer eng.deinit();

    print(
        \\================================================================================
        \\  RESOLVENT TRANSFORMER — 6-PROBE MECHANISTIC BENCHMARK SUITE
        \\  GPU: {s}
        \\  Model: D={d}, L={d} ({d:.2}M params) | Opt: {s} | LR={d:.4} | WD={d:.3} | Clip={d:.2}
        \\================================================================================
        \\
    , .{
        eng.gpuNameSlice(),
        cfg.D,
        cfg.L,
        @as(f64, @floatFromInt(layout.n_total)) / 1.0e6,
        opt_str,
        cfg.lr,
        cfg.wd,
        cfg.grad_clip,
    });

    const perm_mark = eng.perm_arena.mark();

    // -------------------------------------------------------------------------
    // 1. Induction Heads (L=128 in-dist -> L=512 4x OOD)
    // -------------------------------------------------------------------------
    if (shouldRun(cfg, "induction")) {
        eng.perm_arena.resetTo(perm_mark);
        const gen = InductionGen{};
        const tr = try trainProbe(&eng, gpa, cfg, InductionGen, gen, 64, 128, 800 * cfg.steps_mult, 1001);
        const ev_id = try evaluateProbe(&tr.model, &eng, gpa, InductionGen, gen, 256, 128, 9101, null);
        const ev_ood = try evaluateProbe(&tr.model, &eng, gpa, InductionGen, gen, 256, 512, 9102, null);
        print(
            "[1. Induction Heads   ] ({d:5.2}s, tr_loss={d:.3}) | L=128 ID: {d:6.2}% | L=512 (4x OOD): {d:6.2}%  (chance 1.56%)\n",
            .{ tr.elapsed_s, tr.final_train_loss, ev_id.acc_pct, ev_ood.acc_pct },
        );
    }

    // -------------------------------------------------------------------------
    // 2. MQAR Capacity Ladder (4p, 8p, 16p, and exact v2.5 24-pair L=160)
    // -------------------------------------------------------------------------
    if (shouldRun(cfg, "mqar")) {
        const specs = [_]struct { pairs: usize, C: u32, B: u32, steps: usize }{
            .{ .pairs = 4, .C = 64, .B = 64, .steps = 600 },
            .{ .pairs = 8, .C = 96, .B = 64, .steps = 800 },
            .{ .pairs = 16, .C = 128, .B = 64, .steps = 1000 },
            .{ .pairs = 24, .C = 160, .B = 32, .steps = 1200 },
        };
        for (specs) |sp| {
            eng.perm_arena.resetTo(perm_mark);
            const gen = MqarGen{ .n_pairs = sp.pairs };
            const tr = try trainProbe(&eng, gpa, cfg, MqarGen, gen, sp.B, sp.C, sp.steps * cfg.steps_mult, 2000 + sp.pairs);
            const ev = try evaluateProbe(&tr.model, &eng, gpa, MqarGen, gen, 256, sp.C, 9200 + sp.pairs, null);
            print(
                "[2. MQAR-{d:2} pairs     ] ({d:5.2}s, tr_loss={d:.3}) | L={d:3} Acc: {d:6.2}%  (chance 1.56%, n={d})\n",
                .{ sp.pairs, tr.elapsed_s, tr.final_train_loss, sp.C, ev.acc_pct, ev.n_total },
            );
        }
    }

    // -------------------------------------------------------------------------
    // 3. Selective Copying / Passkey (16B payload across L=256 -> L=1024 4x OOD)
    // -------------------------------------------------------------------------
    if (shouldRun(cfg, "copy")) {
        eng.perm_arena.resetTo(perm_mark);
        const gen = SelectiveCopyGen{ .payload_len = 16 };
        const tr = try trainProbe(&eng, gpa, cfg, SelectiveCopyGen, gen, 32, 256, 1000 * cfg.steps_mult, 3001);
        const ev_id = try evaluateProbe(&tr.model, &eng, gpa, SelectiveCopyGen, gen, 256, 256, 9301, null);
        const ev_ood = try evaluateProbe(&tr.model, &eng, gpa, SelectiveCopyGen, gen, 256, 1024, 9302, null);
        print(
            "[3. Selective Copy 16B] ({d:5.2}s, tr_loss={d:.3}) | L=256 ID: {d:6.2}% | L=1024 (4x OOD): {d:6.2}%  (chance 6.25%)\n",
            .{ tr.elapsed_s, tr.final_train_loss, ev_id.acc_pct, ev_ood.acc_pct },
        );
    }

    // -------------------------------------------------------------------------
    // 4. Running Parity (Z_2) (L=64 in-dist -> L=256 4x OOD, last 8 tokens)
    // -------------------------------------------------------------------------
    if (shouldRun(cfg, "parity")) {
        eng.perm_arena.resetTo(perm_mark);
        const gen = ParityGen{};
        const tr = try trainProbe(&eng, gpa, cfg, ParityGen, gen, 64, 64, 1000 * cfg.steps_mult, 4001);
        const ev_id = try evaluateProbe(&tr.model, &eng, gpa, ParityGen, gen, 256, 64, 9401, 8);
        const ev_ood = try evaluateProbe(&tr.model, &eng, gpa, ParityGen, gen, 256, 256, 9402, 8);
        print(
            "[4. Running Parity Z2 ] ({d:5.2}s, tr_loss={d:.3}) | L=64 ID:  {d:6.2}% | L=256 (4x OOD):  {d:6.2}%  (chance 50.0%)\n",
            .{ tr.elapsed_s, tr.final_train_loss, ev_id.acc_pct, ev_ood.acc_pct },
        );
    }

    // -------------------------------------------------------------------------
    // 5. S_5 Permutations (32 swaps in-dist -> 96 swaps 3x OOD, last 8 tokens)
    // -------------------------------------------------------------------------
    if (shouldRun(cfg, "s5")) {
        eng.perm_arena.resetTo(perm_mark);
        const gen = S5Gen{};
        const tr = try trainProbe(&eng, gpa, cfg, S5Gen, gen, 128, 32, 1200 * cfg.steps_mult, 5001);
        const ev_id = try evaluateProbe(&tr.model, &eng, gpa, S5Gen, gen, 512, 32, 9501, 8);
        const ev_ood = try evaluateProbe(&tr.model, &eng, gpa, S5Gen, gen, 512, 96, 9502, 8);
        print(
            "[5. S_5 Permutations  ] ({d:5.2}s, tr_loss={d:.3}) | 32-sw ID: {d:6.2}% | 96-sw (3x OOD):  {d:6.2}%  (chance 0.83%)\n",
            .{ tr.elapsed_s, tr.final_train_loss, ev_id.acc_pct, ev_ood.acc_pct },
        );
    }

    // -------------------------------------------------------------------------
    // 6. Dyck-3 Nested Brackets (L=128 d<=10 -> OOD L=512 d<=22, min_d=14)
    // -------------------------------------------------------------------------
    if (shouldRun(cfg, "dyck")) {
        eng.perm_arena.resetTo(perm_mark);
        const gen_tr = Dyck3Gen{ .max_d = 10, .min_d = 3 };
        const gen_ood = Dyck3Gen{ .max_d = 22, .min_d = 14 };
        const tr = try trainProbe(&eng, gpa, cfg, Dyck3Gen, gen_tr, 40, 128, 800 * cfg.steps_mult, 6001);
        const ev_id = try evaluateProbe(&tr.model, &eng, gpa, Dyck3Gen, gen_tr, 160, 128, 9601, null);
        const ev_ood = try evaluateProbe(&tr.model, &eng, gpa, Dyck3Gen, gen_ood, 160, 512, 9602, null);
        print(
            "[6. Dyck-3 Brackets   ] ({d:5.2}s, tr_loss={d:.3}) | L=128 ID: {d:6.2}% | L=512 d<=22 OOD: {d:6.2}%  (chance 33.3%)\n",
            .{ tr.elapsed_s, tr.final_train_loss, ev_id.acc_pct, ev_ood.acc_pct },
        );
    }

    print("================================================================================\n", .{});
}
