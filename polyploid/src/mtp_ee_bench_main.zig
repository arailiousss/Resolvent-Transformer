//! Pure-CPU Controlled A/B Benchmarks for:
//!   - H6: Multi-Byte Prediction (MTP-4: 4-byte draft heads + speculative acceptance rate)
//!   - H7: Surprise-Gated Early Exit (L0..L3 autopilot + event-driven L4..L7 wakeup, subsuming H-Net)

const std = @import("std");
const hxh = @import("hxh_engine.zig");

inline fn dot(a: []const f32, b: []const f32) f32 {
    var s: f32 = 0.0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn rmsNorm(src: []const f32, dst: []f32) f32 {
    var sq: f32 = 0.0;
    for (src) |v| sq += v * v;
    const rstd = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(src.len)) + 1.0e-6);
    for (src, dst) |v, *o| o.* = v * rstd;
    return rstd;
}

fn softmaxNll(logits: []const f32, target: u8, probs_out: []f32) struct { nll: f64, argmax: u8, p_max: f32 } {
    var max_l = logits[0];
    var am: u8 = 0;
    for (logits, 0..) |v, i| {
        if (v > max_l) {
            max_l = v;
            am = @intCast(i);
        }
    }
    var sum_e: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v - max_l));
        probs_out[i] = @floatCast(e);
        sum_e += e;
    }
    const inv: f32 = @floatCast(1.0 / sum_e);
    for (probs_out) |*p| p.* *= inv;
    const nll = -(@as(f64, logits[target] - max_l) - @log(sum_e));
    return .{ .nll = nll, .argmax = am, .p_max = probs_out[am] };
}

/// Forward pass of `mod` returning normalized hidden states after layer `split_l` and final layer `L-1`.
fn stepByteSplit(
    mod: *const hxh.HxhModel,
    h_st: []f32,
    byte: u8,
    split_l: usize,
    skip_upper: bool,
    x_buf: []f32,
    xn_buf: []f32,
    ug_buf: []f32,
    hq_buf: []f32,
    a_buf: []f32,
    q_buf: []f32,
    k_buf: []f32,
    y_buf: []f32,
    x_split_out: []f32,
    x_final_out: []f32,
) void {
    const D = mod.D;
    const M = mod.M;
    @memcpy(x_buf, mod.W[@as(usize, byte) * D ..][0..D]);
    var win_off = mod.base_W_in;
    for (0..mod.L) |l| {
        const is_1d = (l & 1) == 0;
        const win_rows: usize = if (is_1d) 2 * D else mod.P;
        const W_in = mod.W[win_off .. win_off + win_rows * D];
        win_off += win_rows * D;
        const W_out = mod.W[mod.base_W_out + l * D * D ..][0 .. D * D];
        const bg = mod.W[mod.n_decay + l * D ..][0..D];

        if (skip_upper and l > split_l) continue;

        _ = rmsNorm(x_buf, xn_buf);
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
        if (l == split_l) _ = rmsNorm(x_buf, x_split_out);
    }
    _ = rmsNorm(x_buf, x_final_out);
}

fn runH6Mtp(gpa: std.mem.Allocator, train_data: []const u8, val_data: []const u8) !void {
    std.debug.print("\n========================================================================\n", .{});
    std.debug.print("[H6] MULTI-BYTE PREDICTION (MTP-4) BENCHMARK (D=64 L=4 M=16, 0 GPU)\n", .{});
    std.debug.print("========================================================================\n", .{});

    const D: usize = 64;
    const L: usize = 4;
    const M: usize = 16;
    const K: usize = 4; // predict t+1, t+2, t+3, t+4

    // Train base HxH model (2000 steps)
    var mod = try hxh.HxhModel.initRandom(gpa, D, L, M, 42);
    defer mod.deinit(gpa);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (0..2000) |_| {
        @memset(mod.grad, 0.0);
        const off = rng.uintLessThan(usize, train_data.len - 130);
        _ = try mod.accumulateBackward(gpa, train_data[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
        _ = mod.stepAdamW(3.0e-3, 0.01, 1.0);
    }

    // Fit 3 lightweight MTP linear heads H_k (k=1..3 -> t+2, t+3, t+4): logits_k = E_out * (P_k * x_n)
    // Pure Occam's razor: each head is just a D x D matrix (16 KB each = 48 KB total!)
    const P = try gpa.alloc(f32, (K - 1) * D * D);
    defer gpa.free(P);
    const P_m = try gpa.alloc(f32, (K - 1) * D * D);
    defer gpa.free(P_m);
    const P_v = try gpa.alloc(f32, (K - 1) * D * D);
    defer gpa.free(P_v);
    @memset(P, 0.0);
    @memset(P_m, 0.0);
    @memset(P_v, 0.0);
    for (0..K - 1) |ki| {
        for (0..D) |i| P[ki * D * D + i * D + i] = 0.25; // near-identity init
    }

    const h_st = try gpa.alloc(f32, L * M * D);
    defer gpa.free(h_st);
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
    const xs_buf = try gpa.alloc(f32, D);
    defer gpa.free(xs_buf);
    const xf_buf = try gpa.alloc(f32, D);
    defer gpa.free(xf_buf);
    const proj = try gpa.alloc(f32, D);
    defer gpa.free(proj);
    const dproj = try gpa.alloc(f32, D);
    defer gpa.free(dproj);
    const P_g = try gpa.alloc(f32, (K - 1) * D * D);
    defer gpa.free(P_g);
    var logits: [256]f32 = undefined;
    var probs: [256]f32 = undefined;

    // Train MTP heads P_2..P_4 on 400 chunks of 128 bytes (~51 KB)
    for (0..400) |st| {
        @memset(P_g, 0.0);
        @memset(h_st, 0.0);
        const off = rng.uintLessThan(usize, train_data.len - 140);
        const seq = train_data[off .. off + 132];
        for (0..128) |t| {
            stepByteSplit(&mod, h_st, seq[t], L - 1, false, x_buf, xn_buf, ug_buf, hq_buf, a_buf, q_buf, k_buf, y_buf, xs_buf, xf_buf);
            for (0..K - 1) |ki| {
                const tgt = seq[t + 2 + ki];
                const Pk = P[ki * D * D ..][0 .. D * D];
                const Pgk = P_g[ki * D * D ..][0 .. D * D];
                for (0..D) |r| proj[r] = dot(Pk[r * D ..][0..D], xf_buf);
                for (0..256) |v| logits[v] = dot(mod.W[v * D ..][0..D], proj);
                _ = softmaxNll(&logits, tgt, &probs);
                probs[tgt] -= 1.0;
                @memset(dproj, 0.0);
                for (0..256) |v| {
                    const dv = probs[v] / 128.0;
                    const ew = mod.W[v * D ..][0..D];
                    for (0..D) |r| dproj[r] += dv * ew[r];
                }
                for (0..D) |r| {
                    const dr = dproj[r];
                    for (0..D) |c| Pgk[r * D + c] += dr * xf_buf[c];
                }
            }
        }
        const sf: f64 = @floatFromInt(st + 1);
        const ibc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.9, sf)));
        const ibc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.999, sf)));
        for (0..P.len) |i| {
            const g = P_g[i];
            P_m[i] = 0.9 * P_m[i] + 0.1 * g;
            P_v[i] = 0.999 * P_v[i] + 0.001 * g * g;
            P[i] -= 1.0e-2 * (P_m[i] * ibc1) / (@sqrt(P_v[i] * ibc2) + 1.0e-8);
        }
    }

    // Evaluate MTP-4 on held-out val_data: per-horizon BPB + greedy speculative acceptance rate!
    @memset(h_st, 0.0);
    var bpb_h = [_]f64{ 0, 0, 0, 0 };
    var exact_h = [_]usize{ 0, 0, 0, 0 };
    var accepted_chain_sum: usize = 0;
    const eval_n = val_data.len - K;
    for (0..eval_n) |t| {
        stepByteSplit(&mod, h_st, val_data[t], L - 1, false, x_buf, xn_buf, ug_buf, hq_buf, a_buf, q_buf, k_buf, y_buf, xs_buf, xf_buf);
        // Horizon 1 (base head)
        for (0..256) |v| logits[v] = dot(mod.W[v * D ..][0..D], xf_buf);
        const r0 = softmaxNll(&logits, val_data[t + 1], &probs);
        bpb_h[0] += r0.nll / std.math.ln2;
        if (r0.argmax == val_data[t + 1]) exact_h[0] += 1;

        // Speculative chain: count how many consecutive drafted bytes (t+2..t+4) match ground truth (exact greedy accept!)
        var chain: usize = 1; // t+1 is always emitted by base step
        var chain_alive = true;
        for (0..K - 1) |ki| {
            const Pk = P[ki * D * D ..][0 .. D * D];
            for (0..D) |r| proj[r] = dot(Pk[r * D ..][0..D], xf_buf);
            for (0..256) |v| logits[v] = dot(mod.W[v * D ..][0..D], proj);
            const rk = softmaxNll(&logits, val_data[t + 2 + ki], &probs);
            bpb_h[1 + ki] += rk.nll / std.math.ln2;
            const hit = (rk.argmax == val_data[t + 2 + ki]);
            if (hit) exact_h[1 + ki] += 1;
            if (chain_alive and hit) {
                chain += 1;
            } else {
                chain_alive = false;
            }
        }
        accepted_chain_sum += chain;
    }
    const enf: f64 = @floatFromInt(eval_n);
    std.debug.print("  Held-out Code ({d} B) MTP-4 Results (head overhead = 48 KB = 3 D x D matrices):\n", .{eval_n});
    for (0..K) |hi| {
        std.debug.print("    Horizon t+{d}: BPB={d:.4} | top-1 exact match={d:.1}%\n", .{
            hi + 1, bpb_h[hi] / enf, 100.0 * @as(f64, @floatFromInt(exact_h[hi])) / enf,
        });
    }
    const mean_bytes = @as(f64, @floatFromInt(accepted_chain_sum)) / enf;
    std.debug.print("  => SPECULATIVE SPEEDUP: {d:.2}x bytes/step (mean accepted chain = {d:.2} / 4.00 bytes)\n", .{ mean_bytes, mean_bytes });
}

fn runH7EarlyExit(gpa: std.mem.Allocator, io: std.Io, ckpt_path: []const u8, val_data: []const u8) !void {
    std.debug.print("\n========================================================================\n", .{});
    std.debug.print("[H7] SURPRISE-GATED EARLY EXIT & FROZEN UPPER-STATE TEST (0 GPU)\n", .{});
    std.debug.print("========================================================================\n", .{});

    var mod = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_path, true);
    defer mod.deinit(gpa);
    const D = mod.D;
    const L = mod.L;
    const M = mod.M;
    const split_l = (L / 2) - 1; // e.g. L3 for L=8 (skipping L4..L7 = 50% of layers!)

    const h_st = try gpa.alloc(f32, L * M * D);
    defer gpa.free(h_st);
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
    const xs_buf = try gpa.alloc(f32, D);
    defer gpa.free(xs_buf);
    const xf_buf = try gpa.alloc(f32, D);
    defer gpa.free(xf_buf);
    var logits: [256]f32 = undefined;
    var probs: [256]f32 = undefined;

    // Test real frozen-state early exit across thresholds tau = 1.01 (dense baseline), 0.95, 0.90, 0.80, 0.60
    const taus = [_]f32{ 1.01, 0.95, 0.90, 0.80, 0.60 };
    std.debug.print("  Model: {s} (D={d} L={d} M={d}, exit after L{d} -> skips L{d}..L{d} & FREEZES H_{d}..H_{d})\n", .{
        ckpt_path, D, L, M, split_l, split_l + 1, L - 1, split_l + 1, L - 1,
    });
    for (taus) |tau| {
        @memset(h_st, 0.0);
        var nll_sum: f64 = 0.0;
        var skipped: usize = 0;
        const eval_n = val_data.len - 1;
        for (0..eval_n) |t| {
            // Run lower layers 0..split_l first to check L_split confidence
            // (We run full pass if p_max < tau, else exit & freeze upper H!)
            // Clean two-phase check: first check split_l with skip_upper=true on a temp? No, lower layers don't touch upper H!
            // If we need upper layers, we run L_{split+1}..L-1 right after. To keep it 1-pass exact, let's check p_max at split_l:
            // Here we run lower layers 0..split_l, compute L_split probs; if p_max >= tau we EXIT and keep H_{split+1..L-1} FROZEN!
            // Else we continue L_{split+1}..L-1 from the exact x_buf!
            const byte = val_data[t];
            @memcpy(x_buf, mod.W[@as(usize, byte) * D ..][0..D]);
            var win_off = mod.base_W_in;
            var exited = false;
            var step_nll: f64 = 0.0;
            for (0..L) |l| {
                const is_1d = (l & 1) == 0;
                const win_rows: usize = if (is_1d) 2 * D else mod.P;
                const W_in = mod.W[win_off .. win_off + win_rows * D];
                win_off += win_rows * D;
                const W_out = mod.W[mod.base_W_out + l * D * D ..][0 .. D * D];
                const bg = mod.W[mod.n_decay + l * D ..][0..D];

                _ = rmsNorm(x_buf, xn_buf);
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
                    _ = rmsNorm(x_buf, xs_buf);
                    for (0..256) |v| logits[v] = dot(mod.W[v * D ..][0..D], xs_buf);
                    const rs = softmaxNll(&logits, val_data[t + 1], &probs);
                    if (rs.p_max >= tau) {
                        step_nll = rs.nll;
                        exited = true;
                        skipped += 1;
                        break;
                    }
                }
            }
            if (!exited) {
                _ = rmsNorm(x_buf, xf_buf);
                for (0..256) |v| logits[v] = dot(mod.W[v * D ..][0..D], xf_buf);
                step_nll = softmaxNll(&logits, val_data[t + 1], &probs).nll;
            }
            nll_sum += step_nll;
        }
        const bpb = nll_sum / (@as(f64, @floatFromInt(eval_n)) * std.math.ln2);
        const skip_pct = 100.0 * @as(f64, @floatFromInt(skipped)) / @as(f64, @floatFromInt(eval_n));
        const active_layers = @as(f64, @floatFromInt(L)) * (1.0 - 0.5 * skip_pct / 100.0);
        const speedup = @as(f64, @floatFromInt(L)) / active_layers;
        std.debug.print("    tau={d:.2} ({s}) | BPB={d:.4} | upper-skipped={d:5.1}% | effective_L={d:.2}/{d} ({d:.2}x compute)\n", .{
            tau, if (tau > 1.0) "DENSE  " else "GATED  ", bpb, skip_pct, active_layers, L, speedup,
        });
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    const file = try std.Io.Dir.cwd().openFile(io, "eval_data/code_520k.bin", .{});
    defer file.close(io);
    const raw = try gpa.alloc(u8, 520 * 1024);
    defer gpa.free(raw);
    var rbuf: [65536]u8 = undefined;
    var rdr = file.reader(io, &rbuf);
    try rdr.interface.readSliceAll(raw);
    const train_data = raw[0 .. 512 * 1024];
    const val_data = raw[512 * 1024 .. 512 * 1024 + 4096];

    try runH6Mtp(gpa, train_data, val_data);
    // Test H7 real frozen-state early exit on the LIVE 21.8M flagship checkpoint!
    try runH7EarlyExit(gpa, io, "/linuxstorage/arailious/projects/neumann-love-resolvent-v6/checkpoints/hxh_muon_d1024_l8_chronicle/latest.v6ckpt", val_data[0..1024]);
}
