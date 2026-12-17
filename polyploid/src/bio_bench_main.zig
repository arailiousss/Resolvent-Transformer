//! Pure-CPU Controlled Organism-Level Benchmarks (`src/bio_bench_main.zig`, 0 GPU):
//!   - H13: Self-Healing / Neuroplasticity (surgical lobotomy of top-3 L0 SO(3) rotors + 250-step recovery)
//!   - H14: Native Early-Exit Training vs Post-Hoc Frozen-State Early Exit (D=64 L=8 M=16)
//!   - H15: Surprise-Ripple Sleep Consolidation (new-doc absorption vs prior-domain forgetting)

const std = @import("std");
const hxh = @import("hxh_engine.zig");

inline fn dot(a: []const f32, b: []const f32) f32 {
    var s: f32 = 0.0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn rmsNorm(src: []const f32, dst: []f32) void {
    var sq: f32 = 0.0;
    for (src) |v| sq += v * v;
    const rstd = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(src.len)) + 1.0e-6);
    for (src, dst) |v, *o| o.* = v * rstd;
}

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

fn evalFrozenExit(mod: *const hxh.HxhModel, gpa: std.mem.Allocator, data: []const u8, split_l: usize, tau: f32) !struct { bpb: f64, skip_pct: f64 } {
    const D = mod.D;
    const L = mod.L;
    const M = mod.M;
    const h_st = try gpa.alloc(f32, L * M * D);
    defer gpa.free(h_st);
    @memset(h_st, 0.0);
    const x_buf = try gpa.alloc(f32, D);
    defer gpa.free(x_buf);
    const xn_buf = try gpa.alloc(f32, D);
    defer gpa.free(xn_buf);
    const ug_buf = try gpa.alloc(f32, @max(2 * D, mod.P));
    defer gpa.free(ug_buf);
    const hq_buf = try gpa.alloc(f32, D);
    defer gpa.free(hq_buf);
    const a_buf = try gpa.alloc(f32, M);
    defer gpa.free(a_buf);
    const q_buf = try gpa.alloc(f32, M);
    defer gpa.free(q_buf);
    const k_buf = try gpa.alloc(f32, D);
    defer gpa.free(k_buf);
    const y_buf = try gpa.alloc(f32, D);
    defer gpa.free(y_buf);
    var logits: [256]f32 = undefined;

    var nll_sum: f64 = 0.0;
    var skipped: usize = 0;
    const n = data.len - 1;
    for (0..n) |t| {
        @memcpy(x_buf, mod.W[@as(usize, data[t]) * D ..][0..D]);
        var win_off = mod.base_W_in;
        var exited = false;
        for (0..L) |l| {
            const is_1d = (l & 1) == 0;
            const win_rows: usize = if (is_1d) 2 * D else mod.P;
            const W_in = mod.W[win_off .. win_off + win_rows * D];
            win_off += win_rows * D;
            const W_out = mod.W[mod.base_W_out + l * D * D ..][0 .. D * D];
            const bg = mod.W[mod.n_decay + l * D ..][0..D];
            rmsNorm(x_buf, xn_buf);
            if (is_1d) {
                const h_l = h_st[l * M * D ..][0..D];
                for (0..2 * D) |r| ug_buf[r] = dot(W_in[r * D ..][0..D], xn_buf);
                const qd = D >> 2;
                for (0..qd) |k| {
                    const ur = ug_buf[4 * k];
                    const ux = ug_buf[4 * k + 1];
                    const uy = ug_buf[4 * k + 2];
                    const uz = ug_buf[4 * k + 3];
                    const g = ug_buf[D + k] + bg[k];
                    const wx = ug_buf[D + qd + k] + bg[qd + k];
                    const wy = ug_buf[D + 2 * qd + k] + bg[2 * qd + k];
                    const wz = ug_buf[D + 3 * qd + k] + bg[3 * qd + k];
                    const pv = 1.0 + g * g;
                    const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                    const mr = 2.0 * pv * inv - 1.0;
                    const mx = -2.0 * wx * inv;
                    const my = -2.0 * wy * inv;
                    const mz = -2.0 * wz * inv;
                    const omr = 1.0 - mr;
                    const hr = h_l[4 * k];
                    const hx = h_l[4 * k + 1];
                    const hy = h_l[4 * k + 2];
                    const hz = h_l[4 * k + 3];
                    const nr = (mr * hr - mx * hx - my * hy - mz * hz) + (omr * ur + mx * ux + my * uy + mz * uz);
                    const nx = (mr * hx + mx * hr + my * hz - mz * hy) + (omr * ux - mx * ur - my * uz + mz * uy);
                    const ny = (mr * hy - mx * hz + my * hr + mz * hx) + (omr * uy + mx * uz - my * ur - mz * ux);
                    const nz = (mr * hz + mx * hy - my * hx + mz * hr) + (omr * uz - mx * uy + my * ux - mz * ur);
                    h_l[4 * k] = nr;
                    h_l[4 * k + 1] = nx;
                    h_l[4 * k + 2] = ny;
                    h_l[4 * k + 3] = nz;
                    hq_buf[4 * k] = nr;
                    hq_buf[4 * k + 1] = nx;
                    hq_buf[4 * k + 2] = ny;
                    hq_buf[4 * k + 3] = nz;
                }
            } else {
                const H_l = h_st[l * M * D ..][0 .. M * D];
                const rows_act = D + 2 * M + 4;
                for (0..rows_act) |r| ug_buf[r] = dot(W_in[r * D ..][0..D], xn_buf);
                var a_sq: f32 = 0.0;
                var q_sq: f32 = 0.0;
                for (0..M) |mi| {
                    a_sq += ug_buf[D + mi] * ug_buf[D + mi];
                    q_sq += ug_buf[D + M + mi] * ug_buf[D + M + mi];
                }
                const a_rs = 1.0 / @sqrt(a_sq + 1.0e-6);
                const q_rs = 1.0 / @sqrt(q_sq + 1.0e-6);
                for (0..M) |mi| {
                    a_buf[mi] = ug_buf[D + mi] * a_rs;
                    q_buf[mi] = ug_buf[D + M + mi] * q_rs;
                }
                @memset(k_buf, 0.0);
                for (0..M) |mi| {
                    const am = a_buf[mi];
                    const row = H_l[mi * D ..][0..D];
                    for (0..D) |j| k_buf[j] += am * row[j];
                }
                const g = ug_buf[D + 2 * M] + bg[0];
                const wx = ug_buf[D + 2 * M + 1] + bg[1];
                const wy = ug_buf[D + 2 * M + 2] + bg[2];
                const wz = ug_buf[D + 2 * M + 3] + bg[3];
                const pv = 1.0 + g * g;
                const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                const br = 2.0 - 2.0 * pv * inv;
                const bx = 2.0 * wx * inv;
                const by = 2.0 * wy * inv;
                const bz = 2.0 * wz * inv;
                const qd = D >> 2;
                for (0..qd) |k| {
                    const er = ug_buf[4 * k] - k_buf[4 * k];
                    const ex = ug_buf[4 * k + 1] - k_buf[4 * k + 1];
                    const ey = ug_buf[4 * k + 2] - k_buf[4 * k + 2];
                    const ez = ug_buf[4 * k + 3] - k_buf[4 * k + 3];
                    hq_buf[4 * k] = br * er - bx * ex - by * ey - bz * ez;
                    hq_buf[4 * k + 1] = br * ex + bx * er + by * ez - bz * ey;
                    hq_buf[4 * k + 2] = br * ey - bx * ez + by * er + bz * ex;
                    hq_buf[4 * k + 3] = br * ez + bx * ey - by * ex + bz * er;
                }
                @memset(y_buf, 0.0);
                for (0..M) |mi| {
                    const am = a_buf[mi];
                    const qm = q_buf[mi];
                    const row = H_l[mi * D ..][0..D];
                    for (0..D) |j| {
                        row[j] += am * hq_buf[j];
                        y_buf[j] += qm * row[j];
                    }
                }
                @memcpy(hq_buf, y_buf);
            }
            for (0..D) |r| x_buf[r] += dot(W_out[r * D ..][0..D], hq_buf);

            if (l == split_l and tau <= 1.0) {
                rmsNorm(x_buf, xn_buf);
                var max_l: f32 = -1.0e30;
                for (0..256) |v| {
                    const lv = dot(mod.W[v * D ..][0..D], xn_buf);
                    logits[v] = lv;
                    if (lv > max_l) max_l = lv;
                }
                var sum_e: f64 = 0.0;
                for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
                const p_max: f32 = @floatCast(1.0 / sum_e);
                if (p_max >= tau) {
                    nll_sum += -(@as(f64, logits[data[t + 1]] - max_l) - @log(sum_e));
                    skipped += 1;
                    exited = true;
                    break;
                }
            }
        }
        if (!exited) {
            rmsNorm(x_buf, xn_buf);
            var max_l: f32 = -1.0e30;
            for (0..256) |v| {
                const lv = dot(mod.W[v * D ..][0..D], xn_buf);
                logits[v] = lv;
                if (lv > max_l) max_l = lv;
            }
            var sum_e: f64 = 0.0;
            for (logits) |v| sum_e += @exp(@as(f64, v - max_l));
            nll_sum += -(@as(f64, logits[data[t + 1]] - max_l) - @log(sum_e));
        }
    }
    return .{
        .bpb = nll_sum / (@as(f64, @floatFromInt(n)) * std.math.ln2),
        .skip_pct = 100.0 * @as(f64, @floatFromInt(skipped)) / @as(f64, @floatFromInt(n)),
    };
}

fn runH13SelfHealing(gpa: std.mem.Allocator, io: std.Io, wiki_train: []const u8, wiki_val: []const u8) !void {
    std.debug.print("\n========================================================================\n", .{});
    std.debug.print("[H13] SELF-HEALING / NEUROPLASTICITY (SURGICAL LOBOTOMY RECOVERY)\n", .{});
    std.debug.print("========================================================================\n", .{});

    var mod = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/toy_d64_l4_m16_s1337.v6ckpt", true);
    defer mod.deinit(gpa);
    const D = mod.D;
    const qd = D >> 2;
    const base_val = try evalValBpb(&mod, gpa, wiki_val);

    // Surgically lobotomize the Top-3 load-bearing L0 rotors (q10, q15, q4): zero their omega W_in rows + b_g!
    const victims = [_]usize{ 10, 15, 4 };
    for (victims) |vk| {
        for (1..4) |part| {
            const row = D + part * qd + vk;
            @memset(mod.W[mod.base_W_in + row * D ..][0..D], 0.0);
            mod.W[mod.n_decay + part * qd + vk] = 0.0;
        }
    }
    const lobo_val = try evalValBpb(&mod, gpa, wiki_val);
    std.debug.print("  Baseline VAL     : {d:.4} BPB\n", .{base_val});
    std.debug.print("  After Lobotomy   : {d:.4} BPB (damage = +{d:.4} BPB from zeroing q10, q15, q4!)\n", .{ lobo_val, lobo_val - base_val });

    var prng = std.Random.DefaultPrng.init(2026);
    const rng = prng.random();
    for (0..300) |st| {
        @memset(mod.grad, 0.0);
        const off = rng.uintLessThan(usize, wiki_train.len - 130);
        _ = try mod.accumulateBackward(gpa, wiki_train[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
        _ = mod.stepAdamW(3.0e-3, 0.01, 1.0);
        if (st == 49 or st == 149 or st == 299) {
            const rv = try evalValBpb(&mod, gpa, wiki_val);
            // Measure how much L2 norm regrew inside the lobotomized rotor rows
            var regrow_sq: f64 = 0.0;
            for (victims) |vk| {
                for (1..4) |part| {
                    const row = D + part * qd + vk;
                    for (mod.W[mod.base_W_in + row * D ..][0..D]) |w| regrow_sq += @as(f64, w) * @as(f64, w);
                }
            }
            std.debug.print("  Recovery step {d:3}: VAL={d:.4} BPB (delta vs baseline={d:.4}) | regrown ||W_omega||={d:.3}\n", .{
                st + 1, rv, rv - base_val, @sqrt(regrow_sq),
            });
        }
    }
}

fn runH14NativeEarlyExit(gpa: std.mem.Allocator, io: std.Io, code_val: []const u8) !void {
    std.debug.print("\n========================================================================\n", .{});
    std.debug.print("[H14] NATIVE EARLY-EXIT (DNA-SEEDED L0..L3 ALREADY SPEAKS LOGITS!)\n", .{});
    std.debug.print("========================================================================\n", .{});
    // Genius Occam test: Compare frozen L3 early-exit on:
    //   (A) Random-trained 64xL8 (L3 was never trained to output logits!)
    //   (B) DNA-Grown 64xL8 (L0..L3 WAS trained as a complete model before L4..L7 were grown on top!)
    var m_rand = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/gen2_rand.v6ckpt", true);
    defer m_rand.deinit(gpa);
    var m_dna = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/gen2_grown.v6ckpt", true);
    defer m_dna.deinit(gpa);

    const taus = [_]f32{ 1.01, 0.90, 0.80, 0.65 };
    std.debug.print("  (A) Standard Random-Init 64xL8 (L3 never trained to speak logits):\n", .{});
    for (taus) |tau| {
        const r = try evalFrozenExit(&m_rand, gpa, code_val[0..2048], 3, tau);
        std.debug.print("    tau={d:.2} | BPB={d:.4} | upper-skipped={d:5.1}%\n", .{ tau, r.bpb, r.skip_pct });
    }
    std.debug.print("  (B) DNA-Grown 64xL8 (L0..L3 inherited native logit competence!):\n", .{});
    for (taus) |tau| {
        const r = try evalFrozenExit(&m_dna, gpa, code_val[0..2048], 3, tau);
        std.debug.print("    tau={d:.2} | BPB={d:.4} | upper-skipped={d:5.1}%\n", .{ tau, r.bpb, r.skip_pct });
    }
}

fn runH15SleepConsolidation(gpa: std.mem.Allocator, io: std.Io, wiki_train: []const u8, wiki_val: []const u8, code_doc: []const u8) !void {
    std.debug.print("\n========================================================================\n", .{});
    std.debug.print("[H15] SLEEP / SURPRISE-RIPPLE CONSOLIDATION (NEW DOC vs PRIOR MEMORY)\n", .{});
    std.debug.print("========================================================================\n", .{});

    // Base model: Wikipedia-only 63.7K model
    var m_base = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/toy_d64_l4_m16_s1337.v6ckpt", true);
    defer m_base.deinit(gpa);
    const base_wiki = try evalValBpb(&m_base, gpa, wiki_val);
    const base_doc = try evalValBpb(&m_base, gpa, code_doc);
    std.debug.print("  Before Sleep (Wiki-only) : PRIOR_WIKI={d:.4} BPB | NEW_CODE_DOC={d:.4} BPB\n", .{ base_wiki, base_doc });

    // Score each 128-byte chunk of the 4KB code_doc by surprise!
    const n_chunks = (code_doc.len - 1) / 128;
    const ChunkScore = struct { idx: usize, bpb: f64 };
    const scores = try gpa.alloc(ChunkScore, n_chunks);
    defer gpa.free(scores);
    for (0..n_chunks) |ci| {
        scores[ci] = .{ .idx = ci, .bpb = try evalValBpb(&m_base, gpa, code_doc[ci * 128 .. ci * 128 + 129]) };
    }
    std.mem.sort(ChunkScore, scores, {}, struct {
        fn lessThan(_: void, a: ChunkScore, b: ChunkScore) bool {
            return a.bpb > b.bpb;
        }
    }.lessThan);

    // (A) Naive Full Replay (all 31 chunks x 2 passes = 62 steps, no anchor)
    {
        var m_naive = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/toy_d64_l4_m16_s1337.v6ckpt", true);
        defer m_naive.deinit(gpa);
        for (0..2) |_| {
            for (0..n_chunks) |ci| {
                @memset(m_naive.grad, 0.0);
                _ = try m_naive.accumulateBackward(gpa, code_doc[ci * 128 .. ci * 128 + 129], 1, null, 0.0, 0.2, 1.0, true);
                _ = m_naive.stepAdamW(2.0e-3, 0.01, 1.0);
            }
        }
        const nw = try evalValBpb(&m_naive, gpa, wiki_val);
        const nd = try evalValBpb(&m_naive, gpa, code_doc);
        std.debug.print("  (A) Naive Full Replay (62 steps)    : PRIOR_WIKI={d:.4} (+{d:.4} forgot) | NEW_DOC={d:.4} ({d:.4})\n", .{
            nw, nw - base_wiki, nd, nd - base_doc,
        });
    }

    // (B) Surprise-Ripple Sleep (top-50% highest-surprise chunks x 2 = 30 steps + 10 anchor steps = 40 steps!)
    {
        var m_sleep = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/toy_d64_l4_m16_s1337.v6ckpt", true);
        defer m_sleep.deinit(gpa);
        var prng = std.Random.DefaultPrng.init(99);
        const rng = prng.random();
        const top_k = n_chunks / 2;
        for (0..2) |_| {
            for (0..top_k) |ri| {
                const ci = scores[ri].idx;
                @memset(m_sleep.grad, 0.0);
                _ = try m_sleep.accumulateBackward(gpa, code_doc[ci * 128 .. ci * 128 + 129], 1, null, 0.0, 0.2, 1.0, true);
                _ = m_sleep.stepAdamW(2.0e-3, 0.01, 1.0);
                if ((ri % 3) == 0) {
                    @memset(m_sleep.grad, 0.0);
                    const off = rng.uintLessThan(usize, wiki_train.len - 130);
                    _ = try m_sleep.accumulateBackward(gpa, wiki_train[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
                    _ = m_sleep.stepAdamW(2.0e-3, 0.01, 1.0);
                }
            }
        }
        const sw = try evalValBpb(&m_sleep, gpa, wiki_val);
        const sd = try evalValBpb(&m_sleep, gpa, code_doc);
        std.debug.print("  (B) Surprise-Ripple Sleep (40 steps): PRIOR_WIKI={d:.4} (+{d:.4} forgot) | NEW_DOC={d:.4} ({d:.4})\n", .{
            sw, sw - base_wiki, sd, sd - base_doc,
        });
    }
}

fn runH16ParallelSleep(
    gpa: std.mem.Allocator,
    wiki_tr: []const u8,
    wiki_va: []const u8,
    math_tr: []const u8,
    math_va: []const u8,
    code_tr: []const u8,
    code_va: []const u8,
) !void {
    std.debug.print("\n========================================================================\n", .{});
    std.debug.print("[H16] B=2 AWAKE CHRONOLOGICAL + PARALLEL PAST-SURPRISE DREAM LANE\n", .{});
    std.debug.print("  Sequential 3-Era Stream: Era1=Wiki(500) -> Era2=Math(500) -> Era3=Code(500)\n", .{});
    std.debug.print("========================================================================\n", .{});

    const eras = [_][]const u8{ wiki_tr, math_tr, code_tr };
    const D: usize = 64;
    const L: usize = 4;
    const M: usize = 16;

    // (A) Control: B=1 Pure Sequential Chronological (flat LR=3e-3)
    {
        var mod = try hxh.HxhModel.initRandom(gpa, D, L, M, 42);
        defer mod.deinit(gpa);
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();
        for (0..3) |ei| {
            for (0..500) |_| {
                @memset(mod.grad, 0.0);
                const off = rng.uintLessThan(usize, eras[ei].len - 130);
                _ = try mod.accumulateBackward(gpa, eras[ei][off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
                _ = mod.stepAdamW(3.0e-3, 0.01, 1.0);
            }
        }
        const vw = try evalValBpb(&mod, gpa, wiki_va);
        const vm = try evalValBpb(&mod, gpa, math_va);
        const vc = try evalValBpb(&mod, gpa, code_va);
        std.debug.print("  (A) B=1 Pure Chronological : WIKI={d:.4} | MATH={d:.4} | CODE={d:.4} | 3-ERA AVG={d:.4} BPB\n", .{
            vw, vm, vc, (vw + vm + vc) / 3.0,
        });
    }

    // (B) Treatment: B=2 Awake Chronological (Lane 0) + Parallel Past-Surprise Dream (Lane 1, strictly causal!)
    {
        var mod = try hxh.HxhModel.initRandom(gpa, D, L, M, 42);
        defer mod.deinit(gpa);
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();
        const Ripple = struct { era: usize, off: usize, bpb: f64 };
        var ring = try gpa.alloc(Ripple, 256);
        defer gpa.free(ring);
        var ring_len: usize = 0;

        for (0..3) |ei| {
            for (0..500) |st| {
                @memset(mod.grad, 0.0);
                // Lane 0: Awake strictly chronological chunk
                const off = rng.uintLessThan(usize, eras[ei].len - 130);
                const nll0 = try mod.accumulateBackward(gpa, eras[ei][off .. off + 129], 1, null, 0.0, 0.2, 0.5, true);
                const bpb0 = nll0 / std.math.ln2;

                // Record high-surprise chunk into causal past ring (replace lowest-surprise slot if full, or reservoir)
                if (ring_len < ring.len) {
                    ring[ring_len] = .{ .era = ei, .off = off, .bpb = bpb0 };
                    ring_len += 1;
                } else {
                    const slot = rng.uintLessThan(usize, ring.len);
                    if (bpb0 >= ring[slot].bpb * 0.85 or rng.uintLessThan(usize, 4) == 0) {
                        ring[slot] = .{ .era = ei, .off = off, .bpb = bpb0 };
                    }
                }

                // Lane 1: Dream — pick the higher-surprise of 2 random past ripples (strictly past!)
                if (ring_len > 16 and (ei > 0 or st > 16)) {
                    const r1 = ring[rng.uintLessThan(usize, ring_len)];
                    const r2 = ring[rng.uintLessThan(usize, ring_len)];
                    const pick = if (r1.bpb >= r2.bpb) r1 else r2;
                    _ = try mod.accumulateBackward(gpa, eras[pick.era][pick.off .. pick.off + 129], 1, null, 0.0, 0.2, 0.5, true);
                }
                _ = mod.stepAdamW(3.0e-3, 0.01, 1.0);
            }
        }
        const vw = try evalValBpb(&mod, gpa, wiki_va);
        const vm = try evalValBpb(&mod, gpa, math_va);
        const vc = try evalValBpb(&mod, gpa, code_va);
        std.debug.print("  (B) B=2 Awake + Dream Lane : WIKI={d:.4} | MATH={d:.4} | CODE={d:.4} | 3-ERA AVG={d:.4} BPB\n", .{
            vw, vm, vc, (vw + vm + vc) / 3.0,
        });
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    const fw = try std.Io.Dir.cwd().openFile(io, "eval_data/enwik8", .{});
    defer fw.close(io);
    const wiki_raw = try gpa.alloc(u8, 520 * 1024);
    defer gpa.free(wiki_raw);
    var rbuf1: [65536]u8 = undefined;
    var rdr1 = fw.reader(io, &rbuf1);
    try rdr1.interface.readSliceAll(wiki_raw);

    const fc = try std.Io.Dir.cwd().openFile(io, "eval_data/code_520k.bin", .{});
    defer fc.close(io);
    const code_raw = try gpa.alloc(u8, 520 * 1024);
    defer gpa.free(code_raw);
    var rbuf2: [65536]u8 = undefined;
    var rdr2 = fc.reader(io, &rbuf2);
    try rdr2.interface.readSliceAll(code_raw);

    const fm = try std.Io.Dir.cwd().openFile(io, "eval_data/math_520k.bin", .{});
    defer fm.close(io);
    const math_raw = try gpa.alloc(u8, 520 * 1024);
    defer gpa.free(math_raw);
    var rbuf3: [65536]u8 = undefined;
    var rdr3 = fm.reader(io, &rbuf3);
    try rdr3.interface.readSliceAll(math_raw);

    const wiki_train = wiki_raw[0 .. 512 * 1024];
    const wiki_val = wiki_raw[512 * 1024 .. 512 * 1024 + 4096];
    const math_train = math_raw[0 .. 512 * 1024];
    const math_val = math_raw[512 * 1024 .. 512 * 1024 + 4096];
    const code_train = code_raw[0 .. 512 * 1024];
    const code_val = code_raw[512 * 1024 .. 512 * 1024 + 4096];

    try runH16ParallelSleep(gpa, wiki_train, wiki_val, math_train, math_val, code_train, code_val);
}
