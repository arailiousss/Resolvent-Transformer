//! Universal Zero-Magic-Number Haploid & Polyploid Checkpoint Fuser (`src/poly_fuse_main.zig`).
//!
//! Works at ANY scale (64xL2 -> 128xL4 -> 256xL8 -> 512xL16 -> 1024xL32 -> 2048xL64):
//!   resolvent-poly-fuse --haploid   <parent_a.v6ckpt> <parent_b.v6ckpt> <out.v6ckpt>
//!   resolvent-poly-fuse --polyploid <parent_a.v6ckpt> <parent_b.v6ckpt> <out.v6ckpt> [--seed N]
//!
//! Polyploid uses exact native 1/sqrt(2*L*D) residual init on fresh upper layers (0 magic numbers!).

const std = @import("std");
const hxh = @import("hxh_engine.zig");
const dev = @import("dev_ops.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    const mode = args_it.next() orelse {
        std.debug.print("Usage:\n  resolvent-poly-fuse <--haploid|--polyploid> <parent_a.v6ckpt> <parent_b.v6ckpt> <out.v6ckpt> [--seed N]\n  resolvent-poly-fuse --init-random <D> <L> <M> <out.v6ckpt> [--seed N]\n", .{});
        return;
    };
    if (std.mem.eql(u8, mode, "--gen")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        const prompt = args_it.next() orelse "From: ";
        const n_gen = try std.fmt.parseInt(usize, args_it.next() orelse "300", 10);
        const temp = try std.fmt.parseFloat(f32, args_it.next() orelse "0.5");
        var mod = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer mod.deinit(gpa);
        const h_st = try gpa.alloc(f32, mod.L * mod.M * mod.D);
        defer gpa.free(h_st);
        @memset(h_st, 0.0);
        var logits: [256]f32 = undefined;
        for (prompt) |b| try mod.stepByte(gpa, h_st, b, &logits);
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();
        std.debug.print("{s}", .{prompt});
        for (0..n_gen) |_| {
            var max_l = logits[0];
            for (logits[1..]) |v| if (v > max_l) { max_l = v; };
            var probs: [256]f64 = undefined;
            var sum_e: f64 = 0.0;
            const inv_t: f64 = 1.0 / @as(f64, @max(temp, 0.05));
            for (0..256) |i| {
                probs[i] = @exp(@as(f64, logits[i] - max_l) * inv_t);
                sum_e += probs[i];
            }
            var r = rng.float(f64) * sum_e;
            var next_b: u8 = 0;
            for (0..256) |i| {
                r -= probs[i];
                if (r <= 0.0) { next_b = @intCast(i); break; }
            }
            if ((next_b >= 32 and next_b <= 126) or next_b == '\n' or next_b == '\t') {
                std.debug.print("{c}", .{next_b});
            } else {
                std.debug.print("\\x{x:0>2}", .{next_b});
            }
            try mod.stepByte(gpa, h_st, next_b, &logits);
        }
        std.debug.print("\n", .{});
        return;
    }
    if (std.mem.eql(u8, mode, "--gen")) {
        // Greedy generation: --gen <ckpt> <prompt> <n_bytes>
        const ck_p = args_it.next() orelse return error.MissingArg;
        const prompt = args_it.next() orelse return error.MissingArg;
        const n_gen = try std.fmt.parseInt(usize, args_it.next() orelse "256", 10);
        var mod = try hxh.HxhModel.loadCkpt(gpa, io, ck_p, true);
        defer mod.deinit(gpa);
        const h_st = try gpa.alloc(f32, mod.L * mod.M * mod.D);
        defer gpa.free(h_st);
        @memset(h_st, 0.0);
        var lg: [256]f32 = undefined;
        for (prompt) |ch| try mod.stepByte(gpa, h_st, ch, &lg);
        var out = try gpa.alloc(u8, n_gen);
        defer gpa.free(out);
        for (0..n_gen) |t| {
            var best_b: u8 = 0;
            var best_v: f32 = lg[0];
            for (1..256) |bi| {
                if (lg[bi] > best_v) { best_v = lg[bi]; best_b = @intCast(bi); }
            }
            out[t] = best_b;
            try mod.stepByte(gpa, h_st, best_b, &lg);
        }
        std.debug.print("PROMPT: {s}\nGEN   : {s}\n", .{ prompt, out });
        return;
    }
    if (std.mem.eql(u8, mode, "--bio-autopsy")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        const data_path = args_it.next() orelse return error.MissingArg;
        const data_off = try std.fmt.parseInt(u64, args_it.next() orelse "0", 10);
        const out_json = args_it.next() orelse "";

        var mod = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer mod.deinit(gpa);
        const D = mod.D;
        const qd = D >> 2;
        const M = mod.M;
        const P_len: usize = 1024;

        const probe = try gpa.alloc(u8, P_len + 1);
        defer gpa.free(probe);
        {
            const f = try std.Io.Dir.cwd().openFile(io, data_path, .{});
            defer f.close(io);
            var rb: [8192]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.seekTo(data_off);
            try rdr.interface.readSliceAll(probe);
        }

        const Pheno = struct {
            total: f64,
            cls: [5]f64, // 0=Syntax/Brk, 1=Whitespace, 2=Digits/Ops, 3=Letters, 4=HighByte
            cnt: [5]usize,
        };
        const evalFn = struct {
            fn classify(b: u8) usize {
                if (b >= 0x80 or (b < 0x20 and b != 0x0a and b != 0x0d and b != 0x09)) return 4;
                if (b == 0x0a or b == 0x0d or b == 0x09 or b == 0x20) return 1;
                if ((b >= 'A' and b <= 'Z') or (b >= 'a' and b <= 'z')) return 3;
                if ((b >= '0' and b <= '9') or b == '+' or b == '-' or b == '*' or b == '/' or b == '=' or b == ':' or b == '|' or b == '&' or b == '^' or b == '%' or b == '!') return 2;
                return 0;
            }
            fn run(m_ptr: *hxh.HxhModel, alloc: std.mem.Allocator, seq: []const u8, h_st: []f32) !Pheno {
                @memset(h_st, 0.0);
                var logits: [256]f32 = undefined;
                var sum_all: f64 = 0.0;
                var sum_c = [5]f64{ 0, 0, 0, 0, 0 };
                var cnt_c = [5]usize{ 0, 0, 0, 0, 0 };
                const inv_ln2: f64 = 1.4426950408889634;
                for (0..seq.len - 1) |t| {
                    try m_ptr.stepByte(alloc, h_st, seq[t], &logits);
                    const tgt = seq[t + 1];
                    var mx = logits[0];
                    for (logits[1..]) |v| if (v > mx) { mx = v; };
                    var se: f64 = 0.0;
                    for (logits) |v| se += @exp(@as(f64, v - mx));
                    const bpb = (@log(se) - @as(f64, logits[tgt] - mx)) * inv_ln2;
                    sum_all += bpb;
                    const ci = classify(tgt);
                    sum_c[ci] += bpb;
                    cnt_c[ci] += 1;
                }
                var out = Pheno{ .total = sum_all / @as(f64, @floatFromInt(seq.len - 1)), .cls = .{ 0, 0, 0, 0, 0 }, .cnt = cnt_c };
                for (0..5) |i| out.cls[i] = if (cnt_c[i] > 0) sum_c[i] / @as(f64, @floatFromInt(cnt_c[i])) else 0.0;
                return out;
            }
        };

        const h_st = try gpa.alloc(f32, mod.L * M * D);
        defer gpa.free(h_st);
        const W_orig = try gpa.dupe(f32, mod.W);
        defer gpa.free(W_orig);

        const base = try evalFn.run(&mod, gpa, probe, h_st);
        std.debug.print("\n=== MOLECULAR BIOLOGY AUTOPSY: {s} (D={d} L={d} M={d}) ===\n", .{ path_in, D, mod.L, M });
        std.debug.print("  Baseline BPB ({d}B): total={d:.4} | Brk={d:.3} WS={d:.3} Num={d:.3} Let={d:.3} Hi={d:.3}\n", .{
            P_len, base.total, base.cls[0], base.cls[1], base.cls[2], base.cls[3], base.cls[4],
        });

        // 1. L0 Rotor Alanine Scanning (Knockout k = 0..qd-1)
        const off_wout0 = mod.offWOut(0);
        const off_bg0 = mod.offBG(0);
        const r_dbpb = try gpa.alloc(f64, qd);
        defer gpa.free(r_dbpb);
        const r_dcls = try gpa.alloc([5]f64, qd);
        defer gpa.free(r_dcls);
        const r_ram = try gpa.alloc([4]f64, qd); // [r, omega, theta, phi]
        defer gpa.free(r_ram);

        for (0..qd) |k| {
            // Ramachandran SU(2) coords from b_g[0]
            const g: f64 = W_orig[off_bg0 + k];
            const wx: f64 = W_orig[off_bg0 + qd + k];
            const wy: f64 = W_orig[off_bg0 + 2 * qd + k];
            const wz: f64 = W_orig[off_bg0 + 3 * qd + k];
            const pv = 1.0 + g * g;
            const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
            const mr = 2.0 * pv * inv - 1.0;
            const mx = -2.0 * wx * inv;
            const my = -2.0 * wy * inv;
            const mz = -2.0 * wz * inv;
            const r_p = @sqrt(mr * mr + mx * mx + my * my + mz * mz);
            const w_n = @sqrt(mx * mx + my * my + mz * mz);
            const om = std.math.atan2(w_n, mr);
            const th = if (w_n > 1e-9) std.math.acos(std.math.clamp(mz / w_n, -1.0, 1.0)) else 0.0;
            const ph = if (w_n > 1e-9) std.math.atan2(my, mx) else 0.0;
            r_ram[k] = .{ r_p, om, th, ph };

            // Zero out W_out[0] columns [4k..4k+4]
            for (0..D) |row| {
                for (0..4) |c| mod.W[off_wout0 + row * D + 4 * k + c] = 0.0;
            }
            const ko = try evalFn.run(&mod, gpa, probe, h_st);
            r_dbpb[k] = ko.total - base.total;
            for (0..5) |ci| r_dcls[k][ci] = ko.cls[ci] - base.cls[ci];
            // Restore
            for (0..D) |row| {
                for (0..4) |c| mod.W[off_wout0 + row * D + 4 * k + c] = W_orig[off_wout0 + row * D + 4 * k + c];
            }
        }

        // 2. L1 M-Slot Memory Knockouts (m = 0..M-1)
        const off_win1 = mod.offWIn(1);
        const m_dbpb = try gpa.alloc(f64, M);
        defer gpa.free(m_dbpb);
        for (0..M) |mi| {
            for (0..D) |col| {
                mod.W[off_win1 + (D + mi) * D + col] = 0.0;
                mod.W[off_win1 + (D + M + mi) * D + col] = 0.0;
            }
            const ko = try evalFn.run(&mod, gpa, probe, h_st);
            m_dbpb[mi] = ko.total - base.total;
            for (0..D) |col| {
                mod.W[off_win1 + (D + mi) * D + col] = W_orig[off_win1 + (D + mi) * D + col];
                mod.W[off_win1 + (D + M + mi) * D + col] = W_orig[off_win1 + (D + M + mi) * D + col];
            }
        }

        // Rank Top-16 L0 genes by knockout lethality
        const order = try gpa.alloc(usize, qd);
        defer gpa.free(order);
        for (0..qd) |k| order[k] = k;
        for (0..qd) |i| {
            for (i + 1..qd) |j| {
                if (r_dbpb[order[j]] > r_dbpb[order[i]]) {
                    const tmp = order[i];
                    order[i] = order[j];
                    order[j] = tmp;
                }
            }
        }
        const pnames = [5][]const u8{ "Syntax/Brk", "Whitespace", "Digits/Ops", "Letters", "HighByte" };
        var n_ess: usize = 0;
        var n_sil: usize = 0;
        for (0..qd) |k| {
            if (r_dbpb[k] > 0.03) n_ess += 1;
            if (r_dbpb[k] < 0.005) n_sil += 1;
        }
        std.debug.print("  [1. ALANINE SCAN L0] Essential(>0.03)={d}/{d} | Silent(<0.005)={d}/{d} | Top-8 Causal Genes:\n", .{ n_ess, qd, n_sil, qd });
        for (0..@min(8, qd)) |rank| {
            const k = order[rank];
            var bp: usize = 0;
            for (1..5) |ci| if (r_dcls[k][ci] > r_dcls[k][bp]) { bp = ci; };
            std.debug.print("    #{d:2} Rotor k={d:2} | dBPB={d:.4} | Top Phenotype: {s} ({d:.4}) | r={d:.3} w={d:.3}rad\n", .{
                rank + 1, k, r_dbpb[k], pnames[bp], r_dcls[k][bp], r_ram[k][0], r_ram[k][1],
            });
        }
        var m_max: f64 = -99.0;
        var m_sum: f64 = 0.0;
        var m_top: usize = 0;
        for (0..M) |mi| {
            m_sum += m_dbpb[mi];
            if (m_dbpb[mi] > m_max) { m_max = m_dbpb[mi]; m_top = mi; }
        }
        std.debug.print("  [1b. L1 MEMORY SLOTS] Mean dBPB={d:.4} | Peak Slot m={d:2} (dBPB={d:.4})\n", .{ m_sum / @as(f64, @floatFromInt(M)), m_top, m_max });

        // 3. Epistasis & Synthetic Lethality Matrix (Top-16 x Top-16 = 120 double-knockouts)
        const K_EPI: usize = @min(16, qd);
        var epi: [16][16]f64 = std.mem.zeroes([16][16]f64);
        var max_syn: f64 = -99.0;
        var max_syn_i: usize = 0;
        var max_syn_j: usize = 0;
        var min_cpl: f64 = 99.0;
        var min_cpl_i: usize = 0;
        var min_cpl_j: usize = 0;
        for (0..K_EPI) |a| {
            const ka = order[a];
            for (a + 1..K_EPI) |b| {
                const kb = order[b];
                for (0..D) |row| {
                    for (0..4) |c| {
                        mod.W[off_wout0 + row * D + 4 * ka + c] = 0.0;
                        mod.W[off_wout0 + row * D + 4 * kb + c] = 0.0;
                    }
                }
                const ko2 = try evalFn.run(&mod, gpa, probe, h_st);
                const eps = (ko2.total - base.total) - (r_dbpb[ka] + r_dbpb[kb]);
                epi[a][b] = eps;
                epi[b][a] = eps;
                if (eps > max_syn) { max_syn = eps; max_syn_i = ka; max_syn_j = kb; }
                if (eps < min_cpl) { min_cpl = eps; min_cpl_i = ka; min_cpl_j = kb; }
                for (0..D) |row| {
                    for (0..4) |c| {
                        mod.W[off_wout0 + row * D + 4 * ka + c] = W_orig[off_wout0 + row * D + 4 * ka + c];
                        mod.W[off_wout0 + row * D + 4 * kb + c] = W_orig[off_wout0 + row * D + 4 * kb + c];
                    }
                }
            }
        }
        std.debug.print("  [2. EPISTASIS (120 pairs)] Peak Synthetic Lethality: (k={d}, k={d}) eps={d:.4} | Peak Serial Coupling: (k={d}, k={d}) eps={d:.4}\n", .{
            max_syn_i, max_syn_j, max_syn, min_cpl_i, min_cpl_j, min_cpl,
        });

        // Write JSON if requested
        if (out_json.len > 0) {
            var jb: std.ArrayList(u8) = .empty;
            defer jb.deinit(gpa);
            var buf: [512]u8 = undefined;
            try jb.appendSlice(gpa, try std.fmt.bufPrint(&buf, "{{\"ckpt\":\"{s}\",\"D\":{d},\"L\":{d},\"M\":{d},\"base_bpb\":{d:.5},\"rotors\":[", .{ path_in, D, mod.L, M, base.total }));
            for (0..qd) |k| {
                if (k > 0) try jb.append(gpa, ',');
                try jb.appendSlice(gpa, try std.fmt.bufPrint(&buf, "{{\"k\":{d},\"dbpb\":{d:.5},\"dcls\":[{d:.4},{d:.4},{d:.4},{d:.4},{d:.4}],\"r\":{d:.4},\"w\":{d:.4},\"th\":{d:.4},\"ph\":{d:.4}}}", .{
                    k, r_dbpb[k], r_dcls[k][0], r_dcls[k][1], r_dcls[k][2], r_dcls[k][3], r_dcls[k][4], r_ram[k][0], r_ram[k][1], r_ram[k][2], r_ram[k][3],
                }));
            }
            try jb.appendSlice(gpa, "],\"slots\":[");
            for (0..M) |mi| {
                if (mi > 0) try jb.append(gpa, ',');
                try jb.appendSlice(gpa, try std.fmt.bufPrint(&buf, "{d:.5}", .{m_dbpb[mi]}));
            }
            try jb.appendSlice(gpa, "],\"epi_ids\":[");
            for (0..K_EPI) |a| {
                if (a > 0) try jb.append(gpa, ',');
                try jb.appendSlice(gpa, try std.fmt.bufPrint(&buf, "{d}", .{order[a]}));
            }
            try jb.appendSlice(gpa, "],\"epi\":[");
            for (0..K_EPI) |a| {
                if (a > 0) try jb.append(gpa, ',');
                try jb.append(gpa, '[');
                for (0..K_EPI) |b| {
                    if (b > 0) try jb.append(gpa, ',');
                    try jb.appendSlice(gpa, try std.fmt.bufPrint(&buf, "{d:.5}", .{epi[a][b]}));
                }
                try jb.append(gpa, ']');
            }
            try jb.appendSlice(gpa, "]}\n");
            const of = try std.Io.Dir.cwd().createFile(io, out_json, .{});
            defer of.close(io);
            try of.writeStreamingAll(io, jb.items);
            std.debug.print("  [SAVED] Molecular Biology JSON -> {s}\n", .{out_json});
        }
        return;
    }
    if (std.mem.eql(u8, mode, "--patch-clamp")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        const data_path = args_it.next() orelse return error.MissingArg;
        const data_off = try std.fmt.parseInt(u64, args_it.next() orelse "0", 10);
        const p_len = try std.fmt.parseInt(usize, args_it.next() orelse "256", 10);

        var mod = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer mod.deinit(gpa);
        const D = mod.D;
        const qd = D >> 2;
        const M = mod.M;
        const P_rows = D + ((2 * M + 4 + 15) / 16) * 16;

        const seq = try gpa.alloc(u8, p_len + 1);
        defer gpa.free(seq);
        {
            const f = try std.Io.Dir.cwd().openFile(io, data_path, .{});
            defer f.close(io);
            var rb: [8192]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.seekTo(data_off);
            try rdr.interface.readSliceAll(seq);
        }

        // Exact L0 + L1 patch-clamp trace: records ionic current ||v - a^T H||, top M-slot channel, and BPB per byte!
        const E = mod.W[0 .. 256 * D];
        const Win0 = mod.W[mod.offWIn(0) .. mod.offWIn(0) + 2 * D * D];
        const Wout0 = mod.W[mod.offWOut(0) .. mod.offWOut(0) + D * D];
        const bg0 = mod.W[mod.offBG(0) .. mod.offBG(0) + D];
        const Win1 = mod.W[mod.offWIn(1) .. mod.offWIn(1) + P_rows * D];
        const Wout1 = mod.W[mod.offWOut(1) .. mod.offWOut(1) + D * D];
        const bg1 = mod.W[mod.offBG(1) .. mod.offBG(1) + 4];

        const h0 = try gpa.alloc(f32, D);
        defer gpa.free(h0);
        @memset(h0, 0.0);
        const H1 = try gpa.alloc(f32, M * D);
        defer gpa.free(H1);
        @memset(H1, 0.0);
        const x = try gpa.alloc(f32, D);
        defer gpa.free(x);
        const xn = try gpa.alloc(f32, D);
        defer gpa.free(xn);
        const ug = try gpa.alloc(f32, @max(2 * D, P_rows));
        defer gpa.free(ug);
        const kv = try gpa.alloc(f32, D);
        defer gpa.free(kv);
        const a_v = try gpa.alloc(f32, M);
        defer gpa.free(a_v);
        const q_v = try gpa.alloc(f32, M);
        defer gpa.free(q_v);

        var slot_hits = try gpa.alloc(usize, M);
        defer gpa.free(slot_hits);
        @memset(slot_hits, 0);
        var slot_delta = try gpa.alloc(f64, M);
        defer gpa.free(slot_delta);
        @memset(slot_delta, 0.0);
        var slot_sample = try gpa.alloc(u8, M);
        defer gpa.free(slot_sample);
        @memset(slot_sample, ' ');

        var d_norms = try gpa.alloc(f64, p_len);
        defer gpa.free(d_norms);
        var d_bpbs = try gpa.alloc(f64, p_len);
        defer gpa.free(d_bpbs);
        var top_slots = try gpa.alloc(usize, p_len);
        defer gpa.free(top_slots);

        const qmul = struct {
            inline fn f(ar: f32, ax: f32, ay: f32, az: f32, br: f32, bx: f32, by: f32, bz: f32) [4]f32 {
                return .{
                    ar * br - ax * bx - ay * by - az * bz,
                    ar * bx + ax * br + ay * bz - az * by,
                    ar * by - ax * bz + ay * br + az * bx,
                    ar * bz + ax * by - ay * bx + az * br,
                };
            }
        }.f;

        const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D));
        const inv_ln2: f64 = 1.4426950408889634;
        var sum_d: f64 = 0.0;
        var max_d: f64 = 0.0;

        for (0..p_len) |t| {
            const tok = seq[t];
            @memcpy(x, E[@as(usize, tok) * D .. (@as(usize, tok) + 1) * D]);
            // L0 1D
            var ss: f32 = 0.0;
            for (x) |v| ss += v * v;
            const r0 = 1.0 / @sqrt(ss * inv_D + 1e-5);
            for (0..D) |j| xn[j] = x[j] * r0;
            for (0..2 * D) |r| {
                var s: f32 = 0.0;
                const row = Win0[r * D .. (r + 1) * D];
                for (0..D) |j| s += row[j] * xn[j];
                ug[r] = s;
            }
            for (0..qd) |k| {
                const g = ug[D + k] + bg0[k];
                const wx = ug[D + qd + k] + bg0[qd + k];
                const wy = ug[D + 2 * qd + k] + bg0[2 * qd + k];
                const wz = ug[D + 3 * qd + k] + bg0[3 * qd + k];
                const pv = 1.0 + g * g;
                const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                const mr = 2.0 * pv * inv - 1.0;
                const mx = -2.0 * wx * inv;
                const my = -2.0 * wy * inv;
                const mz = -2.0 * wz * inv;
                const b0 = 4 * k;
                const qh = qmul(mr, mx, my, mz, h0[b0], h0[b0 + 1], h0[b0 + 2], h0[b0 + 3]);
                const qu = qmul(1.0 - mr, -mx, -my, -mz, ug[b0], ug[b0 + 1], ug[b0 + 2], ug[b0 + 3]);
                h0[b0] = qh[0] + qu[0];
                h0[b0 + 1] = qh[1] + qu[1];
                h0[b0 + 2] = qh[2] + qu[2];
                h0[b0 + 3] = qh[3] + qu[3];
            }
            for (0..D) |r| {
                var s: f32 = 0.0;
                const row = Wout0[r * D .. (r + 1) * D];
                for (0..D) |j| s += row[j] * h0[j];
                x[r] += s;
            }
            // L1 2D Householder (Ionic Write Current!)
            ss = 0.0;
            for (x) |v| ss += v * v;
            const r1 = 1.0 / @sqrt(ss * inv_D + 1e-5);
            for (0..D) |j| xn[j] = x[j] * r1;
            for (0..P_rows) |r| {
                var s: f32 = 0.0;
                const row = Win1[r * D .. (r + 1) * D];
                for (0..D) |j| s += row[j] * xn[j];
                ug[r] = s;
            }
            var asq: f32 = 0.0;
            var qsq: f32 = 0.0;
            for (0..M) |mi| {
                asq += ug[D + mi] * ug[D + mi];
                qsq += ug[D + M + mi] * ug[D + M + mi];
            }
            const ars = 1.0 / @sqrt(asq + 1e-6);
            const qrs = 1.0 / @sqrt(qsq + 1e-6);
            var best_m: usize = 0;
            var best_a: f32 = -1.0;
            for (0..M) |mi| {
                a_v[mi] = ug[D + mi] * ars;
                q_v[mi] = ug[D + M + mi] * qrs;
                if (@abs(a_v[mi]) > best_a) { best_a = @abs(a_v[mi]); best_m = mi; }
            }
            @memset(kv, 0.0);
            for (0..M) |mi| {
                const av = a_v[mi];
                const row = H1[mi * D .. (mi + 1) * D];
                for (0..D) |j| kv[j] += av * row[j];
            }
            // Measure exact ionic prediction residual ||v_t - a_t^T H_{t-1}||!
            var d_sq: f64 = 0.0;
            for (0..D) |j| {
                const diff: f64 = @as(f64, ug[j] - kv[j]);
                d_sq += diff * diff;
            }
            const d_n = @sqrt(d_sq);
            d_norms[t] = d_n;
            top_slots[t] = best_m;
            sum_d += d_n;
            if (d_n > max_d) max_d = d_n;
            slot_hits[best_m] += 1;
            slot_delta[best_m] += d_n;
            if (tok >= 33 and tok <= 126) slot_sample[best_m] = tok;

            // Complete L1 update & logits for BPB
            const g1 = ug[D + 2 * M] + bg1[0];
            const wx1 = ug[D + 2 * M + 1] + bg1[1];
            const wy1 = ug[D + 2 * M + 2] + bg1[2];
            const wz1 = ug[D + 2 * M + 3] + bg1[3];
            const p1 = 1.0 + g1 * g1;
            const inv1 = 1.0 / (p1 * p1 + wx1 * wx1 + wy1 * wy1 + wz1 * wz1);
            const br1 = 2.0 - 2.0 * p1 * inv1;
            const bx1 = 2.0 * wx1 * inv1;
            const by1 = 2.0 * wy1 * inv1;
            const bz1 = 2.0 * wz1 * inv1;
            var y1: [256]f32 = @splat(0.0);
            for (0..qd) |k| {
                const b0 = 4 * k;
                const dlt = qmul(br1, bx1, by1, bz1, ug[b0] - kv[b0], ug[b0 + 1] - kv[b0 + 1], ug[b0 + 2] - kv[b0 + 2], ug[b0 + 3] - kv[b0 + 3]);
                for (0..M) |mi| {
                    const o = mi * D + b0;
                    for (0..4) |c| {
                        H1[o + c] += a_v[mi] * dlt[c];
                        y1[b0 + c] += q_v[mi] * H1[o + c];
                    }
                }
            }
            for (0..D) |r| {
                var s: f32 = 0.0;
                const row = Wout1[r * D .. (r + 1) * D];
                for (0..D) |j| s += row[j] * y1[j];
                x[r] += s;
            }
            ss = 0.0;
            for (x) |v| ss += v * v;
            const r2 = 1.0 / @sqrt(ss * inv_D + 1e-5);
            for (0..D) |j| xn[j] = x[j] * r2;
            var logits: [256]f32 = undefined;
            for (0..256) |v| {
                var s: f32 = 0.0;
                const row = E[v * D .. (v + 1) * D];
                for (0..D) |j| s += row[j] * xn[j];
                logits[v] = s;
            }
            var mx = logits[0];
            for (logits[1..]) |v| if (v > mx) { mx = v; };
            var se: f64 = 0.0;
            for (logits) |v| se += @exp(@as(f64, v - mx));
            d_bpbs[t] = (@log(se) - @as(f64, logits[seq[t + 1]] - mx)) * inv_ln2;
        }

        std.debug.print("\n=== PATCH-CLAMP ELECTROPHYSIOLOGY: {s} ({d}B) ===\n", .{ path_in, p_len });
        std.debug.print("  Ionic Write Current ||Delta||: mean={d:.3} | peak={d:.3}\n", .{ sum_d / @as(f64, @floatFromInt(p_len)), max_d });
        // Top-8 highest-current action-potential spikes!
        std.debug.print("  [TOP ACTION-POTENTIAL SPIKES (highest ||v_t - a_t^T H||)]\n", .{});
        var used_sp = try gpa.alloc(bool, p_len);
        defer gpa.free(used_sp);
        @memset(used_sp, false);
        for (0..@min(8, p_len)) |rk| {
            var bi: usize = 0;
            var bv: f64 = -1.0;
            for (0..p_len) |t| if (!used_sp[t] and d_norms[t] > bv) { bv = d_norms[t]; bi = t; };
            used_sp[bi] = true;
            const ch = seq[bi];
            const c_disp: u8 = if (ch >= 33 and ch <= 126) ch else '.';
            const ctx_lo = if (bi >= 8) bi - 8 else 0;
            const ctx_hi = @min(p_len, bi + 9);
            var cbuf: [24]u8 = @splat(' ');
            for (ctx_lo..ctx_hi, 0..) |ci, k| cbuf[k] = if (seq[ci] >= 32 and seq[ci] <= 126) seq[ci] else '.';
            std.debug.print("    #{d} t={d:3} byte='{c}' (0x{x:0>2}) | ||Delta||={d:.3} | BPB={d:.2} | Slot m={d:2} | ctx=\"{s}\"\n", .{
                rk + 1, bi, c_disp, ch, bv, d_bpbs[bi], top_slots[bi], cbuf[0 .. ctx_hi - ctx_lo],
            });
        }
        // Top-6 most active M=32 Ion Channels
        std.debug.print("  [TOP M=32 ION CHANNELS (by firing count)]\n", .{});
        var used_m = try gpa.alloc(bool, M);
        defer gpa.free(used_m);
        @memset(used_m, false);
        for (0..@min(6, M)) |_| {
            var bm: usize = 0;
            var bh: usize = 0;
            for (0..M) |mi| if (!used_m[mi] and slot_hits[mi] > bh) { bh = slot_hits[mi]; bm = mi; };
            if (bh == 0) break;
            used_m[bm] = true;
            std.debug.print("    Slot m={d:2} | fires={d:3}/{d} ({d:.1}%) | mean_||Delta||={d:.3} | sample_ion='{c}'\n", .{
                bm, bh, p_len, 100.0 * @as(f64, @floatFromInt(bh)) / @as(f64, @floatFromInt(p_len)), slot_delta[bm] / @as(f64, @floatFromInt(bh)), slot_sample[bm],
            });
        }
        // Charge-Neutralization Half-Life: "{" + N spaces -> log2 P('}')!
        std.debug.print("  [CHARGE-NEUTRALIZATION HALF-LIFE: '{{' + N spaces -> P('}}')]\n    ", .{});
        const h_st = try gpa.alloc(f32, mod.L * M * D);
        defer gpa.free(h_st);
        const ns = [_]usize{ 1, 4, 16, 32, 64, 128, 256 };
        for (ns) |n_sp| {
            @memset(h_st, 0.0);
            var lg: [256]f32 = undefined;
            try mod.stepByte(gpa, h_st, '{', &lg);
            for (0..n_sp) |_| try mod.stepByte(gpa, h_st, ' ', &lg);
            var mx = lg[0];
            for (lg[1..]) |v| if (v > mx) { mx = v; };
            var se: f64 = 0.0;
            for (lg) |v| se += @exp(@as(f64, v - mx));
            const p_close = @exp(@as(f64, lg['}'] - mx)) / se;
            std.debug.print("N={d}:{d:.2}%  ", .{ n_sp, p_close * 100.0 });
        }
        std.debug.print("\n", .{});
        return;
    }
    if (std.mem.eql(u8, mode, "--test-h33")) {
        // H33: Sparse top-k Householder M-Slot MoE vs Random-k Null Control (zero retraining!)
        const ck_p = args_it.next() orelse return error.MissingArg;
        const data_p = args_it.next() orelse return error.MissingArg;
        const off = try std.fmt.parseInt(u64, args_it.next() orelse "0", 10);
        const plen: usize = 2048;

        var mod = try hxh.HxhModel.loadCkpt(gpa, io, ck_p, true);
        defer mod.deinit(gpa);
        const D = mod.D;
        const qd = D >> 2;
        const M = mod.M;
        const P_rows = D + ((2 * M + 4 + 15) / 16) * 16;

        const seq = try gpa.alloc(u8, plen + 1);
        defer gpa.free(seq);
        {
            const f = try std.Io.Dir.cwd().openFile(io, data_p, .{});
            defer f.close(io);
            var rb: [8192]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.seekTo(off);
            try rdr.interface.readSliceAll(seq);
        }

        const runSparse = struct {
            fn eval(m_ptr: *const hxh.HxhModel, alloc: std.mem.Allocator, s_in: []const u8, k_keep: usize, random_null: bool) !f64 {
                const D_ = m_ptr.D;
                const qd_ = D_ >> 2;
                const M_ = m_ptr.M;
                const P_ = D_ + ((2 * M_ + 4 + 15) / 16) * 16;
                const E = m_ptr.W[0 .. 256 * D_];
                const Win0 = m_ptr.W[m_ptr.offWIn(0) .. m_ptr.offWIn(0) + 2 * D_ * D_];
                const Wout0 = m_ptr.W[m_ptr.offWOut(0) .. m_ptr.offWOut(0) + D_ * D_];
                const bg0 = m_ptr.W[m_ptr.offBG(0) .. m_ptr.offBG(0) + D_];
                const Win1 = m_ptr.W[m_ptr.offWIn(1) .. m_ptr.offWIn(1) + P_ * D_];
                const Wout1 = m_ptr.W[m_ptr.offWOut(1) .. m_ptr.offWOut(1) + D_ * D_];
                const bg1 = m_ptr.W[m_ptr.offBG(1) .. m_ptr.offBG(1) + 4];

                const h0 = try alloc.alloc(f32, D_);
                defer alloc.free(h0);
                @memset(h0, 0.0);
                const H1 = try alloc.alloc(f32, M_ * D_);
                defer alloc.free(H1);
                @memset(H1, 0.0);
                const x = try alloc.alloc(f32, D_);
                defer alloc.free(x);
                const xn = try alloc.alloc(f32, D_);
                defer alloc.free(xn);
                const ug = try alloc.alloc(f32, @max(2 * D_, P_));
                defer alloc.free(ug);
                const kv = try alloc.alloc(f32, D_);
                defer alloc.free(kv);
                const a_v = try alloc.alloc(f32, M_);
                defer alloc.free(a_v);
                const q_v = try alloc.alloc(f32, M_);
                defer alloc.free(q_v);

                const qm = struct {
                    inline fn f(ar: f32, ax: f32, ay: f32, az: f32, br: f32, bx: f32, by: f32, bz: f32) [4]f32 {
                        return .{
                            ar * br - ax * bx - ay * by - az * bz,
                            ar * bx + ax * br + ay * bz - az * by,
                            ar * by - ax * bz + ay * br + az * bx,
                            ar * bz + ax * by - ay * bx + az * br,
                        };
                    }
                }.f;

                var prng = std.Random.DefaultPrng.init(777);
                const rng = prng.random();
                const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D_));
                var sum_bpb: f64 = 0.0;
                for (0..s_in.len - 1) |t| {
                    @memcpy(x, E[@as(usize, s_in[t]) * D_ .. (@as(usize, s_in[t]) + 1) * D_]);
                    var ss: f32 = 0.0;
                    for (x) |v| ss += v * v;
                    const r0 = 1.0 / @sqrt(ss * inv_D + 1e-5);
                    for (0..D_) |j| xn[j] = x[j] * r0;
                    for (0..2 * D_) |r| {
                        var acc: f32 = 0.0;
                        const row = Win0[r * D_ .. (r + 1) * D_];
                        for (0..D_) |j| acc += row[j] * xn[j];
                        ug[r] = acc;
                    }
                    for (0..qd_) |k| {
                        const g = ug[D_ + k] + bg0[k];
                        const wx = ug[D_ + qd_ + k] + bg0[qd_ + k];
                        const wy = ug[D_ + 2 * qd_ + k] + bg0[2 * qd_ + k];
                        const wz = ug[D_ + 3 * qd_ + k] + bg0[3 * qd_ + k];
                        const pv = 1.0 + g * g;
                        const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
                        const mr = 2.0 * pv * inv - 1.0;
                        const mx = -2.0 * wx * inv;
                        const my = -2.0 * wy * inv;
                        const mz = -2.0 * wz * inv;
                        const b0 = 4 * k;
                        const qh = qm(mr, mx, my, mz, h0[b0], h0[b0 + 1], h0[b0 + 2], h0[b0 + 3]);
                        const qu = qm(1.0 - mr, -mx, -my, -mz, ug[b0], ug[b0 + 1], ug[b0 + 2], ug[b0 + 3]);
                        h0[b0] = qh[0] + qu[0];
                        h0[b0 + 1] = qh[1] + qu[1];
                        h0[b0 + 2] = qh[2] + qu[2];
                        h0[b0 + 3] = qh[3] + qu[3];
                    }
                    for (0..D_) |r| {
                        var acc: f32 = 0.0;
                        const row = Wout0[r * D_ .. (r + 1) * D_];
                        for (0..D_) |j| acc += row[j] * h0[j];
                        x[r] += acc;
                    }
                    ss = 0.0;
                    for (x) |v| ss += v * v;
                    const r1 = 1.0 / @sqrt(ss * inv_D + 1e-5);
                    for (0..D_) |j| xn[j] = x[j] * r1;
                    for (0..P_) |r| {
                        var acc: f32 = 0.0;
                        const row = Win1[r * D_ .. (r + 1) * D_];
                        for (0..D_) |j| acc += row[j] * xn[j];
                        ug[r] = acc;
                    }
                    // Sparsify a_v and q_v to k_keep slots (either top-k by |val| OR random-k Null!)
                    for (0..M_) |mi| { a_v[mi] = ug[D_ + mi]; q_v[mi] = ug[D_ + M_ + mi]; }
                    if (k_keep < M_) {
                        if (random_null) {
                            var keep_a: [64]bool = @splat(false);
                            var keep_q: [64]bool = @splat(false);
                            var cnt: usize = 0;
                            while (cnt < k_keep) {
                                const idx = rng.uintLessThan(usize, M_);
                                if (!keep_a[idx]) { keep_a[idx] = true; cnt += 1; }
                            }
                            cnt = 0;
                            while (cnt < k_keep) {
                                const idx = rng.uintLessThan(usize, M_);
                                if (!keep_q[idx]) { keep_q[idx] = true; cnt += 1; }
                            }
                            for (0..M_) |mi| {
                                if (!keep_a[mi]) a_v[mi] = 0.0;
                                if (!keep_q[mi]) q_v[mi] = 0.0;
                            }
                        } else {
                            // Keep top-k by |a_v| and top-k by |q_v|
                            var keep_a: [64]bool = @splat(false);
                            var keep_q: [64]bool = @splat(false);
                            for (0..k_keep) |_| {
                                var ba: usize = 0; var bva: f32 = -1.0;
                                var bq: usize = 0; var bvq: f32 = -1.0;
                                for (0..M_) |mi| {
                                    if (!keep_a[mi] and @abs(a_v[mi]) > bva) { bva = @abs(a_v[mi]); ba = mi; }
                                    if (!keep_q[mi] and @abs(q_v[mi]) > bvq) { bvq = @abs(q_v[mi]); bq = mi; }
                                }
                                keep_a[ba] = true; keep_q[bq] = true;
                            }
                            for (0..M_) |mi| {
                                if (!keep_a[mi]) a_v[mi] = 0.0;
                                if (!keep_q[mi]) q_v[mi] = 0.0;
                            }
                        }
                    }
                    var asq: f32 = 0.0; var qsq: f32 = 0.0;
                    for (0..M_) |mi| { asq += a_v[mi] * a_v[mi]; qsq += q_v[mi] * q_v[mi]; }
                    const ars = 1.0 / @sqrt(asq + 1e-6);
                    const qrs = 1.0 / @sqrt(qsq + 1e-6);
                    for (0..M_) |mi| { a_v[mi] *= ars; q_v[mi] *= qrs; }

                    @memset(kv, 0.0);
                    for (0..M_) |mi| {
                        if (a_v[mi] == 0.0) continue;
                        const av = a_v[mi];
                        const row = H1[mi * D_ .. (mi + 1) * D_];
                        for (0..D_) |j| kv[j] += av * row[j];
                    }
                    const g1 = ug[D_ + 2 * M_] + bg1[0];
                    const wx1 = ug[D_ + 2 * M_ + 1] + bg1[1];
                    const wy1 = ug[D_ + 2 * M_ + 2] + bg1[2];
                    const wz1 = ug[D_ + 2 * M_ + 3] + bg1[3];
                    const p1 = 1.0 + g1 * g1;
                    const inv1 = 1.0 / (p1 * p1 + wx1 * wx1 + wy1 * wy1 + wz1 * wz1);
                    const br1 = 2.0 - 2.0 * p1 * inv1;
                    const bx1 = 2.0 * wx1 * inv1;
                    const by1 = 2.0 * wy1 * inv1;
                    const bz1 = 2.0 * wz1 * inv1;
                    var y1: [256]f32 = @splat(0.0);
                    for (0..qd_) |k| {
                        const b0 = 4 * k;
                        const dlt = qm(br1, bx1, by1, bz1, ug[b0] - kv[b0], ug[b0 + 1] - kv[b0 + 1], ug[b0 + 2] - kv[b0 + 2], ug[b0 + 3] - kv[b0 + 3]);
                        for (0..M_) |mi| {
                            if (a_v[mi] == 0.0 and q_v[mi] == 0.0) continue;
                            const o = mi * D_ + b0;
                            if (a_v[mi] != 0.0) {
                                for (0..4) |c| H1[o + c] += a_v[mi] * dlt[c];
                            }
                            if (q_v[mi] != 0.0) {
                                for (0..4) |c| y1[b0 + c] += q_v[mi] * H1[o + c];
                            }
                        }
                    }
                    for (0..D_) |r| {
                        var acc: f32 = 0.0;
                        const row = Wout1[r * D_ .. (r + 1) * D_];
                        for (0..D_) |j| acc += row[j] * y1[j];
                        x[r] += acc;
                    }
                    ss = 0.0;
                    for (x) |v| ss += v * v;
                    const r2 = 1.0 / @sqrt(ss * inv_D + 1e-5);
                    for (0..D_) |j| xn[j] = x[j] * r2;
                    var logits: [256]f32 = undefined;
                    for (0..256) |v| {
                        var acc: f32 = 0.0;
                        const row = E[v * D_ .. (v + 1) * D_];
                        for (0..D_) |j| acc += row[j] * xn[j];
                        logits[v] = acc;
                    }
                    var mx = logits[0];
                    for (logits[1..]) |v| if (v > mx) { mx = v; };
                    var se: f64 = 0.0;
                    for (logits) |v| se += @exp(@as(f64, v - mx));
                    sum_bpb += (@log(se) - @as(f64, logits[s_in[t + 1]] - mx)) * 1.4426950408889634;
                }
                return sum_bpb / @as(f64, @floatFromInt(s_in.len - 1));
            }
        }.eval;

        _ = qd; _ = P_rows;
        const dense = try runSparse(&mod, gpa, seq, M, false);
        std.debug.print("\n=== H33 TEST: SPARSE TOP-K HOUSEHOLDER M-SLOT MoE ({s}, M={d}) ===\n", .{ ck_p, M });
        std.debug.print("  Dense (k={d:2}/{d}): BPB = {d:.4}\n", .{ M, M, dense });
        for ([_]usize{ 16, 8, 4, 2 }) |kk| {
            const topk = try runSparse(&mod, gpa, seq, kk, false);
            const rnull = try runSparse(&mod, gpa, seq, kk, true);
            std.debug.print("  k={d:2}/{d} ({d}x sparser) | Top-k={d:.4} (d={d:.4}) | Random-k Null={d:.4} (d={d:.4}) | Advantage={d:.4}\n", .{
                kk, M, M / kk, topk, topk - dense, rnull, rnull - dense, rnull - topk,
            });
        }
        return;
    }
    if (std.mem.eql(u8, mode, "--test-h34")) {
        // H34: Exact Bayesian Surprise-Routed Chromosomal MoE (ZERO learned router weights!)
        // Args: <mixed_stream.bin> <ckpt0> <ckpt1> <ckpt2> <ckpt3>
        const stream_p = args_it.next() orelse return error.MissingArg;
        var ck_paths: [4][]const u8 = undefined;
        for (0..4) |i| ck_paths[i] = args_it.next() orelse return error.MissingArg;

        var mods: [4]hxh.HxhModel = undefined;
        var h_sts: [4][]f32 = undefined;
        for (0..4) |i| {
            mods[i] = try hxh.HxhModel.loadCkpt(gpa, io, ck_paths[i], true);
            h_sts[i] = try gpa.alloc(f32, mods[i].L * mods[i].M * mods[i].D);
            @memset(h_sts[i], 0.0);
        }
        defer for (0..4) |i| { mods[i].deinit(gpa); gpa.free(h_sts[i]); };

        const st_file = try std.Io.Dir.cwd().openFile(io, stream_p, .{});
        defer st_file.close(io);
        var rb: [8192]u8 = undefined;
        var rdr = st_file.reader(io, &rb);
        const stream = try gpa.alloc(u8, 4096);
        defer gpa.free(stream);
        try rdr.interface.readSliceAll(stream);

        var indiv_bpb = [4]f64{ 0, 0, 0, 0 };
        var unif_bpb: f64 = 0.0;
        var bayes_bpb: f64 = 0.0;
        var ema_s = [4]f64{ 4.0, 4.0, 4.0, 4.0 };
        const alpha: f64 = 0.15; // ~6-byte adaptation window
        const gamma: f64 = 3.0;  // Bayesian inverse temperature
        const inv_ln2: f64 = 1.4426950408889634;
        var dom_wins = [4]usize{ 0, 0, 0, 0 };

        for (0..stream.len - 1) |t| {
            const b = stream[t];
            const tgt = stream[t + 1];
            var probs: [4][256]f64 = undefined;
            var cur_s: [4]f64 = undefined;
            for (0..4) |i| {
                var lg: [256]f32 = undefined;
                try mods[i].stepByte(gpa, h_sts[i], b, &lg);
                var mx = lg[0];
                for (lg[1..]) |v| if (v > mx) { mx = v; };
                var se: f64 = 0.0;
                for (0..256) |v| { probs[i][v] = @exp(@as(f64, lg[v] - mx)); se += probs[i][v]; }
                for (0..256) |v| probs[i][v] /= se;
                const p_t = @max(probs[i][tgt], 1e-30);
                cur_s[i] = -@log(p_t) * inv_ln2;
                indiv_bpb[i] += cur_s[i];
            }
            // Uniform Null (w = 1/4)
            const p_u = 0.25 * (probs[0][tgt] + probs[1][tgt] + probs[2][tgt] + probs[3][tgt]);
            unif_bpb += -@log(@max(p_u, 1e-30)) * inv_ln2;

            // Bayesian Surprise-Routed MoE (causal: uses ema_s from t-1 ONLY!)
            var min_s = ema_s[0];
            for (ema_s[1..]) |v| if (v < min_s) { min_s = v; };
            var w: [4]f64 = undefined;
            var sw: f64 = 0.0;
            for (0..4) |i| { w[i] = @exp(-gamma * (ema_s[i] - min_s)); sw += w[i]; }
            var p_b: f64 = 0.0;
            var best_w: usize = 0;
            for (0..4) |i| {
                w[i] /= sw;
                p_b += w[i] * probs[i][tgt];
                if (w[i] > w[best_w]) best_w = i;
            }
            bayes_bpb += -@log(@max(p_b, 1e-30)) * inv_ln2;
            const seg = t / 1024;
            if (seg < 4 and best_w == seg) dom_wins[seg] += 1;

            // Update causal EMA after observing tgt
            for (0..4) |i| ema_s[i] = (1.0 - alpha) * ema_s[i] + alpha * cur_s[i];
        }
        const n_f: f64 = @floatFromInt(stream.len - 1);
        std.debug.print("\n=== H34 TEST: ZERO-PARAMETER BAYESIAN SURPRISE-ROUTED CHROMOSOMAL MoE (4 KB MIXED STREAM) ===\n", .{});
        for (0..4) |i| {
            std.debug.print("  Single Organ #{d} ({s}) : BPB = {d:.4}\n", .{ i, ck_paths[i], indiv_bpb[i] / n_f });
        }
        std.debug.print("  Uniform Mixture Null (w=1/4)           : BPB = {d:.4}\n", .{ unif_bpb / n_f });
        std.debug.print("  BAYESIAN SURPRISE-ROUTED MoE (0 params): BPB = {d:.4}\n", .{ bayes_bpb / n_f });
        std.debug.print("  Automatic Domain Routing Accuracy      : Seg0={d}/1024  Seg1={d}/1024  Seg2={d}/1024  Seg3={d}/1024\n", .{
            dom_wins[0], dom_wins[1], dom_wins[2], dom_wins[3],
        });
        return;
    }
    if (std.mem.eql(u8, mode, "--test-h35")) {
        // H35: Haploid L>=4 Chromosomal Recombination via Bayesian Surprise MoE
        // Args: <stream_ab.bin> <stream_cd.bin> <stream_4k.bin> <C0_code> <C1_debate> <C2_math> <C3_textbook>
        // Parent A = {C0, C1}, Parent B = {C2, C3}
        // Haploid Child AB = {C0, C2}, Haploid Child A'B' = {C1, C3}
        const st_ab_p = args_it.next() orelse return error.MissingArg;
        const st_cd_p = args_it.next() orelse return error.MissingArg;
        const st_4k_p = args_it.next() orelse return error.MissingArg;
        var ck_paths: [4][]const u8 = undefined;
        for (0..4) |i| ck_paths[i] = args_it.next() orelse return error.MissingArg;

        var mods: [4]hxh.HxhModel = undefined;
        for (0..4) |i| mods[i] = try hxh.HxhModel.loadCkpt(gpa, io, ck_paths[i], true);
        defer for (0..4) |i| mods[i].deinit(gpa);

        const EvalHelper = struct {
            fn evalStream(
                alloc: std.mem.Allocator,
                io_h: std.Io,
                path: []const u8,
                n_bytes: usize,
                models: *[4]hxh.HxhModel,
                label: []const u8,
            ) !void {
                const f = try std.Io.Dir.cwd().openFile(io_h, path, .{});
                defer f.close(io_h);
                var rb: [8192]u8 = undefined;
                var rdr = f.reader(io_h, &rb);
                const stream = try alloc.alloc(u8, n_bytes);
                defer alloc.free(stream);
                try rdr.interface.readSliceAll(stream);

                var h_sts: [4][]f32 = undefined;
                for (0..4) |i| {
                    h_sts[i] = try alloc.alloc(f32, models[i].L * models[i].M * models[i].D);
                    @memset(h_sts[i], 0.0);
                }
                defer for (0..4) |i| alloc.free(h_sts[i]);

                const inv_ln2: f64 = 1.4426950408889634;
                const alpha: f64 = 0.15;
                const gamma: f64 = 3.0;

                var indiv = [4]f64{ 0, 0, 0, 0 };
                // Pairs: 0=ParentA(0,1), 1=ParentB(2,3), 2=ChildAB(0,2), 3=ChildA'B'(1,3)
                const pairs = [4][2]usize{ .{ 0, 1 }, .{ 2, 3 }, .{ 0, 2 }, .{ 1, 3 } };
                var pair_unif = [4]f64{ 0, 0, 0, 0 };
                var pair_bayes = [4]f64{ 0, 0, 0, 0 };
                var ema_s = [4]f64{ 4.0, 4.0, 4.0, 4.0 };
                var dip_unif: f64 = 0.0;
                var dip_bayes: f64 = 0.0;

                for (0..stream.len - 1) |t| {
                    const b = stream[t];
                    const tgt = stream[t + 1];
                    var p_tgt: [4]f64 = undefined;
                    var cur_s: [4]f64 = undefined;
                    for (0..4) |i| {
                        var lg: [256]f32 = undefined;
                        try models[i].stepByte(alloc, h_sts[i], b, &lg);
                        var mx = lg[0];
                        for (lg[1..]) |v| if (v > mx) { mx = v; };
                        var se: f64 = 0.0;
                        for (0..256) |v| se += @exp(@as(f64, lg[v] - mx));
                        p_tgt[i] = @max(@exp(@as(f64, lg[tgt] - mx)) / se, 1e-30);
                        cur_s[i] = -@log(p_tgt[i]) * inv_ln2;
                        indiv[i] += cur_s[i];
                    }
                    // Evaluate 2-chromosome organisms (same parameter budget!)
                    for (0..4) |pi| {
                        const a = pairs[pi][0];
                        const c = pairs[pi][1];
                        const pu = 0.5 * (p_tgt[a] + p_tgt[c]);
                        pair_unif[pi] += -@log(@max(pu, 1e-30)) * inv_ln2;
                        const mn = @min(ema_s[a], ema_s[c]);
                        const wa = @exp(-gamma * (ema_s[a] - mn));
                        const wc = @exp(-gamma * (ema_s[c] - mn));
                        const pb = (wa * p_tgt[a] + wc * p_tgt[c]) / (wa + wc);
                        pair_bayes[pi] += -@log(@max(pb, 1e-30)) * inv_ln2;
                    }
                    // Evaluate 4-chromosome Diploid
                    const p4u = 0.25 * (p_tgt[0] + p_tgt[1] + p_tgt[2] + p_tgt[3]);
                    dip_unif += -@log(@max(p4u, 1e-30)) * inv_ln2;
                    var mn4 = ema_s[0];
                    for (ema_s[1..]) |v| if (v < mn4) { mn4 = v; };
                    var w4: [4]f64 = undefined;
                    var sw4: f64 = 0.0;
                    for (0..4) |i| { w4[i] = @exp(-gamma * (ema_s[i] - mn4)); sw4 += w4[i]; }
                    var p4b: f64 = 0.0;
                    for (0..4) |i| p4b += (w4[i] / sw4) * p_tgt[i];
                    dip_bayes += -@log(@max(p4b, 1e-30)) * inv_ln2;

                    for (0..4) |i| ema_s[i] = (1.0 - alpha) * ema_s[i] + alpha * cur_s[i];
                }
                const nf: f64 = @floatFromInt(stream.len - 1);
                std.debug.print("\n--- H35 STREAM: {s} (D={d} L={d} M={d}, {d} bytes) ---\n", .{
                    label, models[0].D, models[0].L, models[0].M, n_bytes,
                });
                std.debug.print("  Single L=4 Organs : Code={d:.4}  Debate={d:.4}  Math={d:.4}  Textbook={d:.4}\n", .{
                    indiv[0] / nf, indiv[1] / nf, indiv[2] / nf, indiv[3] / nf,
                });
                std.debug.print("  Parent A {{Code,Debate}}       : Bayes={d:.4} | Unif={d:.4}\n", .{ pair_bayes[0] / nf, pair_unif[0] / nf });
                std.debug.print("  Parent B {{Math,Textbook}}     : Bayes={d:.4} | Unif={d:.4}\n", .{ pair_bayes[1] / nf, pair_unif[1] / nf });
                std.debug.print("  HAPLOID CHILD AB {{Code,Math}} : Bayes={d:.4} | Unif={d:.4}\n", .{ pair_bayes[2] / nf, pair_unif[2] / nf });
                std.debug.print("  HAPLOID CHILD A'B' {{Deb,Txt}} : Bayes={d:.4} | Unif={d:.4}\n", .{ pair_bayes[3] / nf, pair_unif[3] / nf });
                std.debug.print("  Full 4-Chr Diploid {{All 4}}   : Bayes={d:.4} | Unif={d:.4}\n", .{ dip_bayes / nf, dip_unif / nf });
            }
        };

        try EvalHelper.evalStream(gpa, io, st_ab_p, 2048, &mods, "HYBRID NICHE 1: Code + Math (2 KB unseen)");
        try EvalHelper.evalStream(gpa, io, st_cd_p, 2048, &mods, "HYBRID NICHE 2: Debate + Textbook (2 KB unseen)");
        try EvalHelper.evalStream(gpa, io, st_4k_p, 4096, &mods, "ALL-4 MIXED STREAM: Code+Debate+Math+Textbook (4 KB unseen)");
        return;
    }
    if (std.mem.eql(u8, mode, "--test-h36")) {
        // H36: Tiny 256xL2 Ancestor Scout Routing for Deep 512xL4 Organs (Zero Router Weights!)
        // Args: <stream_4k.bin> <scout0..3> <deep0..3>
        const st_p = args_it.next() orelse return error.MissingArg;
        var sc_p: [4][]const u8 = undefined;
        var dp_p: [4][]const u8 = undefined;
        for (0..4) |i| sc_p[i] = args_it.next() orelse return error.MissingArg;
        for (0..4) |i| dp_p[i] = args_it.next() orelse return error.MissingArg;

        var scouts: [4]hxh.HxhModel = undefined;
        var deeps: [4]hxh.HxhModel = undefined;
        var h_sc: [4][]f32 = undefined;
        var h_dp: [4][]f32 = undefined;
        for (0..4) |i| {
            scouts[i] = try hxh.HxhModel.loadCkpt(gpa, io, sc_p[i], true);
            deeps[i] = try hxh.HxhModel.loadCkpt(gpa, io, dp_p[i], true);
            h_sc[i] = try gpa.alloc(f32, scouts[i].L * scouts[i].M * scouts[i].D);
            h_dp[i] = try gpa.alloc(f32, deeps[i].L * deeps[i].M * deeps[i].D);
            @memset(h_sc[i], 0.0);
            @memset(h_dp[i], 0.0);
        }
        defer for (0..4) |i| {
            scouts[i].deinit(gpa); deeps[i].deinit(gpa);
            gpa.free(h_sc[i]); gpa.free(h_dp[i]);
        };

        const f = try std.Io.Dir.cwd().openFile(io, st_p, .{});
        defer f.close(io);
        var rb: [8192]u8 = undefined;
        var rdr = f.reader(io, &rb);
        const stream = try gpa.alloc(u8, 4096);
        defer gpa.free(stream);
        try rdr.interface.readSliceAll(stream);

        const inv_ln2: f64 = 1.4426950408889634;
        const alpha: f64 = 0.15;
        const gamma: f64 = 3.0;
        var ema_sc = [4]f64{ 4.0, 4.0, 4.0, 4.0 };
        var ema_dp = [4]f64{ 4.0, 4.0, 4.0, 4.0 };

        var indiv_dp = [4]f64{ 0, 0, 0, 0 };
        var unif_dp: f64 = 0.0;
        var oracle_dp_bayes: f64 = 0.0;
        var oracle_dp_top1: f64 = 0.0;
        var scout_top1_dp: f64 = 0.0;
        var rand_top1_dp: f64 = 0.0;
        var scout_acc = [4]usize{ 0, 0, 0, 0 };
        var scout_agree_oracle: usize = 0;
        var rng = std.Random.DefaultPrng.init(42);
        const rand = rng.random();

        for (0..stream.len - 1) |t| {
            const b = stream[t];
            const tgt = stream[t + 1];

            // Causal routing decisions from t-1 EMAs
            var best_sc: usize = 0;
            var best_dp: usize = 0;
            for (1..4) |i| {
                if (ema_sc[i] < ema_sc[best_sc]) best_sc = i;
                if (ema_dp[i] < ema_dp[best_dp]) best_dp = i;
            }
            const seg = t / 1024;
            if (seg < 4 and best_sc == seg) scout_acc[seg] += 1;
            if (best_sc == best_dp) scout_agree_oracle += 1;
            const r_pick: usize = rand.uintLessThan(usize, 4);

            var p_dp: [4]f64 = undefined;
            var s_dp: [4]f64 = undefined;
            for (0..4) |i| {
                var lg_s: [256]f32 = undefined;
                try scouts[i].stepByte(gpa, h_sc[i], b, &lg_s);
                var mxs = lg_s[0];
                for (lg_s[1..]) |v| if (v > mxs) { mxs = v; };
                var ses: f64 = 0.0;
                for (0..256) |v| ses += @exp(@as(f64, lg_s[v] - mxs));
                const ps = @max(@exp(@as(f64, lg_s[tgt] - mxs)) / ses, 1e-30);
                ema_sc[i] = (1.0 - alpha) * ema_sc[i] + alpha * (-@log(ps) * inv_ln2);

                var lg_d: [256]f32 = undefined;
                try deeps[i].stepByte(gpa, h_dp[i], b, &lg_d);
                var mxd = lg_d[0];
                for (lg_d[1..]) |v| if (v > mxd) { mxd = v; };
                var sed: f64 = 0.0;
                for (0..256) |v| sed += @exp(@as(f64, lg_d[v] - mxd));
                p_dp[i] = @max(@exp(@as(f64, lg_d[tgt] - mxd)) / sed, 1e-30);
                s_dp[i] = -@log(p_dp[i]) * inv_ln2;
                indiv_dp[i] += s_dp[i];
            }

            // Evaluate Top-1 Deep routed by: (1) Tiny 256xL2 Scout, (2) Deep Oracle, (3) Random Null
            scout_top1_dp += s_dp[best_sc];
            oracle_dp_top1 += s_dp[best_dp];
            rand_top1_dp += s_dp[r_pick];

            // Uniform Mixture Null (4x deep compute) & Deep Bayesian Oracle (4x deep compute)
            const pu = 0.25 * (p_dp[0] + p_dp[1] + p_dp[2] + p_dp[3]);
            unif_dp += -@log(@max(pu, 1e-30)) * inv_ln2;
            var mn = ema_dp[0];
            for (ema_dp[1..]) |v| if (v < mn) { mn = v; };
            var sw: f64 = 0.0;
            var w: [4]f64 = undefined;
            for (0..4) |i| { w[i] = @exp(-gamma * (ema_dp[i] - mn)); sw += w[i]; }
            var pb: f64 = 0.0;
            for (0..4) |i| pb += (w[i] / sw) * p_dp[i];
            oracle_dp_bayes += -@log(@max(pb, 1e-30)) * inv_ln2;

            for (0..4) |i| ema_dp[i] = (1.0 - alpha) * ema_dp[i] + alpha * s_dp[i];
        }
        const nf: f64 = @floatFromInt(stream.len - 1);
        const tot_acc = scout_acc[0] + scout_acc[1] + scout_acc[2] + scout_acc[3];
        std.debug.print("\n=== H36 TEST: TINY 256xL2 ANCESTOR SCOUT ROUTING FOR 512xL4 DEEP ORGANS ===\n", .{});
        std.debug.print("  Best Single 512xL4 Organ                : BPB = {d:.4}\n", .{ @min(@min(indiv_dp[0], indiv_dp[1]), @min(indiv_dp[2], indiv_dp[3])) / nf });
        std.debug.print("  Random-Organ Top-1 Null (H36_0a)        : BPB = {d:.4}\n", .{ rand_top1_dp / nf });
        std.debug.print("  Uniform 4x Deep Mixture Null (H36_0b)   : BPB = {d:.4} (4.0x deep compute)\n", .{ unif_dp / nf });
        std.debug.print("  256xL2-SCOUT TOP-1 512xL4 (H36, 0 prms) : BPB = {d:.4} (1.0x deep compute!)\n", .{ scout_top1_dp / nf });
        std.debug.print("  Deep-Oracle Top-1 (upper bound, 4x)     : BPB = {d:.4}\n", .{ oracle_dp_top1 / nf });
        std.debug.print("  Deep-Oracle Soft Bayes (upper bound, 4x): BPB = {d:.4}\n", .{ oracle_dp_bayes / nf });
        std.debug.print("  256xL2 Scout Domain Accuracy            : {d}/4095 ({d:.1}%) [Seg0={d} Seg1={d} Seg2={d} Seg3={d}]\n", .{
            tot_acc, 100.0 * @as(f64, @floatFromInt(tot_acc)) / nf, scout_acc[0], scout_acc[1], scout_acc[2], scout_acc[3],
        });
        std.debug.print("  Scout <-> Deep-Oracle Agreement         : {d}/4095 ({d:.1}%)\n", .{
            scout_agree_oracle, 100.0 * @as(f64, @floatFromInt(scout_agree_oracle)) / nf,
        });
        return;
    }
    if (std.mem.eql(u8, mode, "--test-h37")) {
        // H37: True O(1) Sparse Deep Execution + Ring-Buffer State Replay (W = 0, 8, 16, 32, 64) vs Stale Null & Always-Warm 4x Oracle
        // Uses 256xL2 scouts with hysteresis (switch only if new scout beats active by margin for dwell steps)
        // Args: <stream_4k.bin> <scout0..3> <deep0..3>
        const st_p = args_it.next() orelse return error.MissingArg;
        var sc_p: [4][]const u8 = undefined;
        var dp_p: [4][]const u8 = undefined;
        for (0..4) |i| sc_p[i] = args_it.next() orelse return error.MissingArg;
        for (0..4) |i| dp_p[i] = args_it.next() orelse return error.MissingArg;

        var scouts: [4]hxh.HxhModel = undefined;
        var deeps: [4]hxh.HxhModel = undefined;
        for (0..4) |i| {
            scouts[i] = try hxh.HxhModel.loadCkpt(gpa, io, sc_p[i], true);
            deeps[i] = try hxh.HxhModel.loadCkpt(gpa, io, dp_p[i], true);
        }
        defer for (0..4) |i| { scouts[i].deinit(gpa); deeps[i].deinit(gpa); };

        const f = try std.Io.Dir.cwd().openFile(io, st_p, .{});
        defer f.close(io);
        var rb: [8192]u8 = undefined;
        var rdr = f.reader(io, &rb);
        const stream = try gpa.alloc(u8, 4096);
        defer gpa.free(stream);
        try rdr.interface.readSliceAll(stream);

        // Precompute exact per-byte scout surprise s_sc[t][i] once (causal!)
        const inv_ln2: f64 = 1.4426950408889634;
        var s_sc = try gpa.alloc([4]f64, stream.len);
        defer gpa.free(s_sc);
        {
            var h_sc: [4][]f32 = undefined;
            for (0..4) |i| {
                h_sc[i] = try gpa.alloc(f32, scouts[i].L * scouts[i].M * scouts[i].D);
                @memset(h_sc[i], 0.0);
            }
            defer for (0..4) |i| gpa.free(h_sc[i]);
            for (0..stream.len - 1) |t| {
                const b = stream[t];
                const tgt = stream[t + 1];
                for (0..4) |i| {
                    var lg: [256]f32 = undefined;
                    try scouts[i].stepByte(gpa, h_sc[i], b, &lg);
                    var mx = lg[0];
                    for (lg[1..]) |v| if (v > mx) { mx = v; };
                    var se: f64 = 0.0;
                    for (0..256) |v| se += @exp(@as(f64, lg[v] - mx));
                    const p = @max(@exp(@as(f64, lg[tgt] - mx)) / se, 1e-30);
                    s_sc[t][i] = -@log(p) * inv_ln2;
                }
            }
        }

        const nf: f64 = @floatFromInt(stream.len - 1);
        std.debug.print("\n=== H37-CUSUM TEST: EXACT MDL PAGE-CUSUM (G_i >= W BITS, 0 EXTRA HYPERPARAMS) ===\n", .{});

        // Modes: -2=Always-Warm 4x (W=32 route), -1=Stale Null (W=32 route), 0=Cold Null (W=32 route), 8/16/32/64=CUSUM(G_i >= W) + Replay W
        const modes = [_]i32{ -2, -1, 0, 8, 16, 32, 64 };
        for (modes) |m_val| {
            // Compute causal CUSUM route with threshold = (W if W > 0 else 32) bits
            const thresh: f64 = if (m_val > 0) @floatFromInt(m_val) else 32.0;
            var route = try gpa.alloc(usize, stream.len);
            defer gpa.free(route);
            var G = [4]f64{ 0, 0, 0, 0 };
            var cur_act: usize = 0;
            for (0..stream.len - 1) |t| {
                route[t] = cur_act;
                // Update causal CUSUM AFTER observing s_sc[t]
                var best_i: usize = cur_act;
                var best_g: f64 = 0.0;
                for (0..4) |i| {
                    if (i == cur_act) { G[i] = 0.0; continue; }
                    G[i] = @max(0.0, G[i] + (s_sc[t][cur_act] - s_sc[t][i]));
                    if (G[i] > best_g) { best_g = G[i]; best_i = i; }
                }
                if (best_g >= thresh) {
                    cur_act = best_i;
                    G = [4]f64{ 0, 0, 0, 0 };
                }
            }

            var h_dp: [4][]f32 = undefined;
            for (0..4) |i| {
                h_dp[i] = try gpa.alloc(f32, deeps[i].L * deeps[i].M * deeps[i].D);
                @memset(h_dp[i], 0.0);
            }
            defer for (0..4) |i| gpa.free(h_dp[i]);

            var bpb_sum: f64 = 0.0;
            var deep_steps: usize = 0;
            var switches: usize = 0;
            var prev_active: usize = route[0];

            for (0..stream.len - 1) |t| {
                const act = route[t];
                const b = stream[t];
                const tgt = stream[t + 1];
                if (m_val == -2) {
                    var lg_act: [256]f32 = undefined;
                    for (0..4) |i| {
                        var lg: [256]f32 = undefined;
                        try deeps[i].stepByte(gpa, h_dp[i], b, &lg);
                        deep_steps += 1;
                        if (i == act) lg_act = lg;
                    }
                    var mx = lg_act[0];
                    for (lg_act[1..]) |v| if (v > mx) { mx = v; };
                    var se: f64 = 0.0;
                    for (0..256) |v| se += @exp(@as(f64, lg_act[v] - mx));
                    const p = @max(@exp(@as(f64, lg_act[tgt] - mx)) / se, 1e-30);
                    bpb_sum += -@log(p) * inv_ln2;
                } else {
                    if (t > 0 and act != prev_active) {
                        switches += 1;
                        if (m_val >= 0) {
                            @memset(h_dp[act], 0.0);
                            const W: usize = @intCast(m_val);
                            const start = if (t > W) t - W else 0;
                            var dummy: [256]f32 = undefined;
                            for (start..t) |rt| {
                                try deeps[act].stepByte(gpa, h_dp[act], stream[rt], &dummy);
                                deep_steps += 1;
                            }
                        }
                    }
                    var lg: [256]f32 = undefined;
                    try deeps[act].stepByte(gpa, h_dp[act], b, &lg);
                    deep_steps += 1;
                    var mx = lg[0];
                    for (lg[1..]) |v| if (v > mx) { mx = v; };
                    var se: f64 = 0.0;
                    for (0..256) |v| se += @exp(@as(f64, lg[v] - mx));
                    const p = @max(@exp(@as(f64, lg[tgt] - mx)) / se, 1e-30);
                    bpb_sum += -@log(p) * inv_ln2;
                    prev_active = act;
                }
            }
            const ratio = @as(f64, @floatFromInt(deep_steps)) / nf;
            if (m_val == -2) {
                std.debug.print("  Always-Warm 4x Ref (CUSUM-32 route)   : BPB = {d:.4} | Deep Calls/byte = {d:.3}x | Switches = -\n", .{ bpb_sum / nf, ratio });
            } else if (m_val == -1) {
                std.debug.print("  Stale-State Null (CUSUM-32, no reset) : BPB = {d:.4} | Deep Calls/byte = {d:.3}x | Switches = {d}\n", .{ bpb_sum / nf, ratio, switches });
            } else if (m_val == 0) {
                std.debug.print("  Cold-Start Null (CUSUM-32, W=0)       : BPB = {d:.4} | Deep Calls/byte = {d:.3}x | Switches = {d}\n", .{ bpb_sum / nf, ratio, switches });
            } else {
                std.debug.print("  MDL-CUSUM (G>={d:2}b) + Replay (W={d:2})   : BPB = {d:.4} | Deep Calls/byte = {d:.3}x | Switches = {d}\n", .{ m_val, m_val, bpb_sum / nf, ratio, switches });
            }
        }
        return;
    }
    if (std.mem.eql(u8, mode, "--polyploid-vh")) {
        const p_la = args_it.next() orelse return error.MissingArg;
        const p_lb = args_it.next() orelse return error.MissingArg;
        const p_ha = args_it.next() orelse return error.MissingArg;
        const p_hb = args_it.next() orelse return error.MissingArg;
        const path_out = args_it.next() orelse return error.MissingArg;
        var seed: u64 = 1337;
        while (args_it.next()) |arg| {
            if (std.mem.eql(u8, arg, "--seed")) {
                seed = try std.fmt.parseInt(u64, args_it.next() orelse "1337", 10);
            }
        }
        var la = try hxh.HxhModel.loadCkpt(gpa, io, p_la, true);
        defer la.deinit(gpa);
        var lb = try hxh.HxhModel.loadCkpt(gpa, io, p_lb, true);
        defer lb.deinit(gpa);
        var ha = try hxh.HxhModel.loadCkpt(gpa, io, p_ha, true);
        defer ha.deinit(gpa);
        var hb = try hxh.HxhModel.loadCkpt(gpa, io, p_hb, true);
        defer hb.deinit(gpa);
        var dst = try hxh.HxhModel.initRandom(gpa, 2 * la.D, 2 * la.L, 2 * la.M, seed);
        defer dst.deinit(gpa);
        dev.polyploidFuseVH(&la, &lb, &ha, &hb, &dst);
        try dst.saveCkpt(io, path_out);
        std.debug.print("[POLYPLOID-VH] ({s}+{s}) / ({s}+{s}) -> {s} (D={d} L={d} M={d}, 25% pre-trained)\n", .{
            p_la, p_lb, p_ha, p_hb, path_out, dst.D, dst.L, dst.M,
        });
        return;
    }
    if (std.mem.eql(u8, mode, "--atomic")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        const D = m.D;
        const qd = D >> 2;

        // 1. Atomic Spectral Lines: L0 rotor phase angles omega_k = 2*atan2(||w||, 1 - g^2)
        var w_min: f64 = 1e9;
        var w_max: f64 = -1e9;
        var w_sum: f64 = 0.0;
        var bins: [16]usize = @splat(0);
        for (0..qd) |k| {
            const g = @as(f64, m.W[m.n_decay + k]);
            const wx = @as(f64, m.W[m.n_decay + qd + k]);
            const wy = @as(f64, m.W[m.n_decay + 2 * qd + k]);
            const wz = @as(f64, m.W[m.n_decay + 3 * qd + k]);
            const wn = @sqrt(wx * wx + wy * wy + wz * wz);
            const om = 2.0 * std.math.atan2(wn, @max(1.0 - g * g, 1e-6));
            if (om < w_min) w_min = om;
            if (om > w_max) w_max = om;
            w_sum += om;
            const bi: usize = @min(15, @as(usize, @intFromFloat(@max(0.0, om / std.math.pi * 16.0))));
            bins[bi] += 1;
        }
        var spec_ent: f64 = 0.0;
        for (bins) |cnt| {
            if (cnt > 0) {
                const p = @as(f64, @floatFromInt(cnt)) / @as(f64, @floatFromInt(qd));
                spec_ent -= p * @log(p);
            }
        }
        const spec_sharp = 1.0 - spec_ent / @log(16.0); // 0=flat metallic band, 1=single atomic line

        // 2. Live L0 Rollout for Anderson IPR + 1-Byte OTOC Butterfly Scrambling
        const T_len: usize = 128;
        var s1: [T_len]u8 = undefined;
        var s2: [T_len]u8 = undefined;
        const sf = std.Io.Dir.cwd().openFile(io, "eval_data/enwik8_bench/test_5m.bin", .{}) catch null;
        if (sf) |f| {
            defer f.close(io);
            var r = f.reader(io, &.{});
            r.interface.readSliceAll(&s1) catch {
                for (0..T_len) |i| s1[i] = @intCast((i * 37 + 32) & 0x7f);
            };
        } else {
            for (0..T_len) |i| s1[i] = @intCast((i * 37 + 32) & 0x7f);
        }
        @memcpy(&s2, &s1);
        s2[32] ^= 0x20; // 1-byte flip at t=32!

        const h1 = try gpa.alloc(f64, D);
        defer gpa.free(h1);
        const h2 = try gpa.alloc(f64, D);
        defer gpa.free(h2);
        const xn = try gpa.alloc(f64, D);
        defer gpa.free(xn);
        @memset(h1, 0.0);
        @memset(h2, 0.0);

        const stepOne = struct {
            fn f(mod: *const hxh.HxhModel, b: u8, h: []f64, x_norm: []f64) void {
                const dd = mod.D;
                const qq = dd >> 2;
                var sq: f64 = 0.0;
                for (0..dd) |c| {
                    const v = @as(f64, mod.W[@as(usize, b) * dd + c]);
                    x_norm[c] = v;
                    sq += v * v;
                }
                const rstd = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dd)) + 1e-6);
                for (x_norm) |*x| x.* *= rstd;
                for (0..qq) |k| {
                    var u: [4]f64 = .{ 0, 0, 0, 0 };
                    var gw: [4]f64 = .{ 0, 0, 0, 0 };
                    for (0..4) |part| {
                        const ur_off = mod.base_W_in + (4 * k + part) * dd;
                        const gr_off = mod.base_W_in + (dd + part * qq + k) * dd;
                        var su: f64 = 0.0;
                        var sg: f64 = @as(f64, mod.W[mod.n_decay + part * qq + k]);
                        for (0..dd) |c| {
                            su += @as(f64, mod.W[ur_off + c]) * x_norm[c];
                            sg += @as(f64, mod.W[gr_off + c]) * x_norm[c];
                        }
                        u[part] = su;
                        gw[part] = sg;
                    }
                    const g2 = gw[0] * gw[0];
                    const w2 = gw[1] * gw[1] + gw[2] * gw[2] + gw[3] * gw[3];
                    const den = (1.0 + g2) * (1.0 + g2) + w2;
                    const mr = (1.0 - g2) / den;
                    const mx = -2.0 * gw[1] / den;
                    const my = -2.0 * gw[2] / den;
                    const mz = -2.0 * gw[3] / den;
                    const hr = h[4 * k + 0];
                    const hx = h[4 * k + 1];
                    const hy = h[4 * k + 2];
                    const hz = h[4 * k + 3];
                    h[4 * k + 0] = (mr * hr - mx * hx - my * hy - mz * hz) + ((1.0 - mr) * u[0] + mx * u[1] + my * u[2] + mz * u[3]);
                    h[4 * k + 1] = (mr * hx + mx * hr + my * hz - mz * hy) + ((1.0 - mr) * u[1] - mx * u[0] - my * u[3] + mz * u[2]);
                    h[4 * k + 2] = (mr * hy - mx * hz + my * hr + mz * hx) + ((1.0 - mr) * u[2] + mx * u[3] - my * u[0] - mz * u[1]);
                    h[4 * k + 3] = (mr * hz + mx * hy - my * hx + mz * hr) + ((1.0 - mr) * u[3] - mx * u[2] + my * u[1] - mz * u[0]);
                }
            }
        }.f;

        var ipr_sum: f64 = 0.0;
        var ipr_cnt: usize = 0;
        var otoc: [5]f64 = @splat(0.0); // dt = 0, 1, 4, 16, 64
        for (0..T_len) |t| {
            stepOne(&m, s1[t], h1, xn);
            stepOne(&m, s2[t], h2, xn);
            if (t >= 32) {
                var e_sum: f64 = 0.0;
                var e2_sum: f64 = 0.0;
                var d_sq: f64 = 0.0;
                for (0..qd) |k| {
                    var ek: f64 = 0.0;
                    for (0..4) |p| {
                        const a = h1[4 * k + p];
                        const df = a - h2[4 * k + p];
                        ek += a * a;
                        d_sq += df * df;
                    }
                    e_sum += ek;
                    e2_sum += ek * ek;
                }
                const ipr = e2_sum / @max(e_sum * e_sum, 1e-18);
                ipr_sum += ipr;
                ipr_cnt += 1;
                const rel_d = @sqrt(d_sq / @max(e_sum, 1e-18));
                const dt = t - 32;
                if (dt == 0) otoc[0] = rel_d;
                if (dt == 1) otoc[1] = rel_d;
                if (dt == 4) otoc[2] = rel_d;
                if (dt == 16) otoc[3] = rel_d;
                if (dt == 64) otoc[4] = rel_d;
            }
        }
        const mean_ipr = ipr_sum / @as(f64, @floatFromInt(ipr_cnt));
        const loc_factor = @as(f64, @floatFromInt(qd)) * mean_ipr; // 1.0=metallic, >3=Anderson localized
        const n_eff = 1.0 / @max(mean_ipr, 1e-9);
        const loc_tag = if (loc_factor < 2.0) "Metallic (distributed)" else if (loc_factor < 5.0) "Mobility Edge (hybrid!)" else "Anderson Localized (symbolic!)";

        std.debug.print("=== ATOMIC / ANDERSON / OTOC AUDIT: {s} (D={d} L={d}) ===\n", .{ path_in, D, m.L });
        std.debug.print("  Atomic Lines (L0) : omega=[{d:.2}, {d:.2}] mean={d:.2} rad | Sharpness={d:.3} (0=band, 1=line)\n", .{
            w_min, w_max, w_sum / @as(f64, @floatFromInt(qd)), spec_sharp,
        });
        std.debug.print("  Anderson IPR (L0) : qd*IPR={d:.2}x [{s}] | Active Rotors={d:.1} / {d}\n", .{
            loc_factor, loc_tag, n_eff, qd,
        });
        std.debug.print("  1-Byte OTOC Front : dt=0:{d:.3} | dt=1:{d:.3} | dt=4:{d:.3} | dt=16:{d:.3} | dt=64:{d:.3}\n\n", .{
            otoc[0], otoc[1], otoc[2], otoc[3], otoc[4],
        });
        return;
    }
    if (std.mem.eql(u8, mode, "--qft")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        const D = m.D;
        const T_len: usize = 512;
        var sample: [T_len]u8 = undefined;
        const sf = std.Io.Dir.cwd().openFile(io, "eval_data/enwik8_bench/test_5m.bin", .{}) catch null;
        if (sf) |f| {
            defer f.close(io);
            var r = f.reader(io, &.{});
            r.interface.readSliceAll(&sample) catch {
                for (0..T_len) |i| sample[i] = @intCast((i * 37 + 32) & 0x7f);
            };
        } else {
            for (0..T_len) |i| sample[i] = @intCast((i * 37 + 32) & 0x7f);
        }

        const stepL0 = struct {
            fn run(mod: *const hxh.HxhModel, bytes: []const u8, h: []f64, traj: ?[]f64, xn: []f64) void {
                const dd = mod.D;
                const qq = dd >> 2;
                @memset(h, 0.0);
                for (bytes, 0..) |b, t| {
                    var sq: f64 = 0.0;
                    for (0..dd) |c| {
                        const v = @as(f64, mod.W[@as(usize, b) * dd + c]);
                        xn[c] = v;
                        sq += v * v;
                    }
                    const rstd = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dd)) + 1e-6);
                    for (xn) |*x| x.* *= rstd;
                    for (0..qq) |k| {
                        var u: [4]f64 = .{ 0, 0, 0, 0 };
                        var gw: [4]f64 = .{ 0, 0, 0, 0 };
                        for (0..4) |part| {
                            const ur_off = mod.base_W_in + (4 * k + part) * dd;
                            const gr_off = mod.base_W_in + (dd + part * qq + k) * dd;
                            var su: f64 = 0.0;
                            var sg: f64 = @as(f64, mod.W[mod.n_decay + part * qq + k]);
                            for (0..dd) |c| {
                                su += @as(f64, mod.W[ur_off + c]) * xn[c];
                                sg += @as(f64, mod.W[gr_off + c]) * xn[c];
                            }
                            u[part] = su;
                            gw[part] = sg;
                        }
                        const g2 = gw[0] * gw[0];
                        const w2 = gw[1] * gw[1] + gw[2] * gw[2] + gw[3] * gw[3];
                        const den = (1.0 + g2) * (1.0 + g2) + w2;
                        const mr = (1.0 - g2) / den;
                        const mx = -2.0 * gw[1] / den;
                        const my = -2.0 * gw[2] / den;
                        const mz = -2.0 * gw[3] / den;
                        const hr = h[4 * k + 0];
                        const hx = h[4 * k + 1];
                        const hy = h[4 * k + 2];
                        const hz = h[4 * k + 3];
                        h[4 * k + 0] = (mr * hr - mx * hx - my * hy - mz * hz) + ((1.0 - mr) * u[0] + mx * u[1] + my * u[2] + mz * u[3]);
                        h[4 * k + 1] = (mr * hx + mx * hr + my * hz - mz * hy) + ((1.0 - mr) * u[1] - mx * u[0] - my * u[3] + mz * u[2]);
                        h[4 * k + 2] = (mr * hy - mx * hz + my * hr + mz * hx) + ((1.0 - mr) * u[2] + mx * u[3] - my * u[0] - mz * u[1]);
                        h[4 * k + 3] = (mr * hz + mx * hy - my * hx + mz * hr) + ((1.0 - mr) * u[3] - mx * u[2] + my * u[1] - mz * u[0]);
                    }
                    if (traj) |tr| @memcpy(tr[t * dd ..][0..dd], h);
                }
            }
        }.run;

        const h_fwd = try gpa.alloc(f64, D);
        defer gpa.free(h_fwd);
        const traj = try gpa.alloc(f64, T_len * D);
        defer gpa.free(traj);
        const xn = try gpa.alloc(f64, D);
        defer gpa.free(xn);

        // 1. Two-Point Propagator G(dt) on forward stream
        stepL0(&m, &sample, h_fwd, traj, xn);
        const lags = [_]usize{ 1, 4, 16, 64 };
        var g_vals: [4]f64 = undefined;
        for (lags, 0..) |dt, li| {
            var acc: f64 = 0.0;
            var cnt: usize = 0;
            for (32..T_len - dt) |t| {
                var dot: f64 = 0.0;
                var n1: f64 = 0.0;
                var n2: f64 = 0.0;
                for (0..D) |c| {
                    const a = traj[t * D + c];
                    const b = traj[(t + dt) * D + c];
                    dot += a * b;
                    n1 += a * a;
                    n2 += b * b;
                }
                acc += dot / @sqrt(@max(n1 * n2, 1e-12));
                cnt += 1;
            }
            g_vals[li] = acc / @as(f64, @floatFromInt(cnt));
        }
        const mass_gap = -@log(@max(@abs(g_vals[2]) / @max(@abs(g_vals[0]), 1e-6), 1e-6)) / 15.0;
        const xi = 1.0 / @max(mass_gap, 1e-4);

        std.debug.print("=== QFT LIVE PROPAGATOR: {s} (D={d} L={d}) ===\n", .{ path_in, D, m.L });
        std.debug.print("  Propagator G(dt)  : dt=1:{d:.3} | dt=4:{d:.3} | dt=16:{d:.3} | dt=64:{d:.3} => live xi={d:.1} B (m={d:.4})\n\n", .{
            g_vals[0], g_vals[1], g_vals[2], g_vals[3], xi, mass_gap,
        });
        return;
    }
    if (std.mem.eql(u8, mode, "--nuclear")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        const D = m.D;
        const N: usize = @min(D, 64); // 64x64 Gram block -> exact cyclic Jacobi in <50ms
        var A = try gpa.alloc(f64, N * N);
        defer gpa.free(A);
        var eigs = try gpa.alloc(f64, N);
        defer gpa.free(eigs);

        std.debug.print("=== NUCLEAR RMT (WIGNER-DYSON <r>) AUDIT: {s} (D={d} L={d}) ===\n", .{ path_in, D, m.L });
        std.debug.print("  Ref: Poisson(unmixed)=0.3863 | GOE(real)=0.5307 | GUE(complex)=0.5996 | GSE(quat)=0.6744\n", .{});
        const layers_to_check = [_]usize{ 0, @min(m.L - 1, 1), @min(m.L - 1, m.L / 2), m.L - 1 };
        var prev_l: usize = 999999;
        for (layers_to_check) |l| {
            if (l == prev_l) continue;
            prev_l = l;
            const wo = m.base_W_out + l * D * D;
            // Gram matrix A = W_sub * W_sub^T (N x N symmetric)
            for (0..N) |i| {
                for (i..N) |j| {
                    var s: f64 = 0.0;
                    for (0..D) |c| s += @as(f64, m.W[wo + i * D + c]) * @as(f64, m.W[wo + j * D + c]);
                    A[i * N + j] = s;
                    A[j * N + i] = s;
                }
            }
            // Cyclic Jacobi diagonalization (25 sweeps -> machine precision on 64x64)
            for (0..25) |_| {
                var off_max: f64 = 0.0;
                for (0..N) |p| {
                    for (p + 1..N) |q| {
                        const apq = A[p * N + q];
                        if (@abs(apq) > off_max) off_max = @abs(apq);
                        if (@abs(apq) < 1e-10) continue;
                        const app = A[p * N + p];
                        const aqq = A[q * N + q];
                        const tau = (aqq - app) / (2.0 * apq);
                        const t = if (tau >= 0.0) 1.0 / (tau + @sqrt(1.0 + tau * tau)) else -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                        const c = 1.0 / @sqrt(1.0 + t * t);
                        const s = t * c;
                        A[p * N + p] = app - t * apq;
                        A[q * N + q] = aqq + t * apq;
                        A[p * N + q] = 0.0;
                        A[q * N + p] = 0.0;
                        for (0..N) |r| {
                            if (r == p or r == q) continue;
                            const arp = A[r * N + p];
                            const arq = A[r * N + q];
                            const nrp = c * arp - s * arq;
                            const nrq = s * arp + c * arq;
                            A[r * N + p] = nrp;
                            A[p * N + r] = nrp;
                            A[r * N + q] = nrq;
                            A[q * N + r] = nrq;
                        }
                    }
                }
                if (off_max < 1e-9) break;
            }
            for (0..N) |i| eigs[i] = A[i * N + i];
            std.mem.sort(f64, eigs, {}, std.sort.asc(f64));
            // Compute Wigner-Dyson <r> in the bulk (drop bottom/top 10% edge eigenvalues)
            const lo = N / 10;
            const hi = N - N / 10;
            var r_sum: f64 = 0.0;
            var r_cnt: usize = 0;
            var idx = lo;
            while (idx + 2 < hi) : (idx += 1) {
                const s1 = eigs[idx + 1] - eigs[idx];
                const s2 = eigs[idx + 2] - eigs[idx + 1];
                const mx = @max(s1, s2);
                if (mx > 1e-12) {
                    r_sum += @min(s1, s2) / mx;
                    r_cnt += 1;
                }
            }
            const r_mean = if (r_cnt > 0) r_sum / @as(f64, @floatFromInt(r_cnt)) else 0.0;
            const regime = if (r_mean < 0.45) "Poisson (decoupled)" else if (r_mean < 0.565) "GOE (fused nucleus!)" else if (r_mean < 0.635) "GUE (strong unitary)" else "GSE (quaternionic!)";
            std.debug.print("  L{d:0>2} ({s}) | <r> = {d:.4}  [{s}] | eig range=[{d:.2}, {d:.2}]\n", .{
                l, if ((l & 1) == 0) "1D" else "2D", r_mean, regime, eigs[0], eigs[N - 1],
            });
        }
        std.debug.print("\n", .{});
        return;
    }
    if (std.mem.eql(u8, mode, "--curvature")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        const D = m.D;
        const qd = D >> 2;
        // Precompute L0 w(v) = [qd][3] for all 256 bytes v
        const wv = try gpa.alloc([3]f32, 256 * qd);
        defer gpa.free(wv);
        for (0..256) |v| {
            for (0..qd) |k| {
                var w3: [3]f32 = .{ 0, 0, 0 };
                for (0..3) |pi| {
                    const r_off = m.base_W_in + (D + (pi + 1) * qd + k) * D;
                    var s: f32 = 0.0;
                    for (0..D) |c| s += m.W[r_off + c] * m.W[v * D + c];
                    w3[pi] = s;
                }
                wv[v * qd + k] = w3;
            }
        }
        // Find top-10 highest non-Abelian curvature pairs F_ab = max_k ||w_k(a) x w_k(b)|| across all 256x256 pairs!
        const Pair = struct { a: u8, b: u8, k: usize, curv: f32 };
        var top: [10]Pair = @splat(.{ .a = 0, .b = 0, .k = 0, .curv = -1.0 });
        var mean_curv: f64 = 0.0;
        var n_pairs: usize = 0;
        for (0..256) |a| {
            for (a + 1..256) |b| {
                var best_c: f32 = 0.0;
                var best_k: usize = 0;
                for (0..qd) |k| {
                    const wa = wv[a * qd + k];
                    const wb = wv[b * qd + k];
                    const cx = wa[1] * wb[2] - wa[2] * wb[1];
                    const cy = wa[2] * wb[0] - wa[0] * wb[2];
                    const cz = wa[0] * wb[1] - wa[1] * wb[0];
                    const cn = @sqrt(cx * cx + cy * cy + cz * cz);
                    if (cn > best_c) {
                        best_c = cn;
                        best_k = k;
                    }
                }
                mean_curv += @as(f64, best_c);
                n_pairs += 1;
                if (best_c > top[9].curv) {
                    var pos: usize = 9;
                    while (pos > 0 and best_c > top[pos - 1].curv) : (pos -= 1) {
                        top[pos] = top[pos - 1];
                    }
                    top[pos] = .{ .a = @intCast(a), .b = @intCast(b), .k = best_k, .curv = best_c };
                }
            }
        }
        std.debug.print("=== NON-ABELIAN CURVATURE TENSOR F_ab = ||w(a) x w(b)||: {s} ===\n", .{path_in});
        std.debug.print("  Global mean F_ab = {d:.4} (over {d} byte pairs) | Top-10 Curvature Singularities:\n", .{
            mean_curv / @as(f64, @floatFromInt(n_pairs)), n_pairs,
        });
        for (top, 0..) |p, idx| {
            const ca: u8 = if (p.a >= 33 and p.a <= 126) p.a else '.';
            const cb: u8 = if (p.b >= 33 and p.b <= 126) p.b else '.';
            std.debug.print("    #{d:2}: (0x{x:0>2} '{c}', 0x{x:0>2} '{c}') | F_ab={d:.4} ({d:.1}x mean) | rotor q{d}\n", .{
                idx + 1, p.a, ca, p.b, cb, p.curv, p.curv / @as(f32, @floatCast(mean_curv / @as(f64, @floatFromInt(n_pairs)))), p.k,
            });
        }
        std.debug.print("\n", .{});
        return;
    }
    if (std.mem.eql(u8, mode, "--physics")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        const D = m.D;
        const qd = D >> 2;

        // 1. Exact Lyapunov Spectrum lambda_k = ln(|mu_k|) + Casimir Susceptibility across all 1D layers
        var lam_sum: f64 = 0.0;
        var lam_max: f64 = -1e9;
        var edge_cnt: usize = 0;
        var tot_rotors: usize = 0;
        var c2_sum: f64 = 0.0;
        var c2_sq: f64 = 0.0;
        for (0..m.L) |l| {
            if ((l & 1) != 0) continue;
            const bg_off = m.n_decay + l * D;
            for (0..qd) |k| {
                const g = @as(f64, m.W[bg_off + k]);
                const wx = @as(f64, m.W[bg_off + qd + k]);
                const wy = @as(f64, m.W[bg_off + 2 * qd + k]);
                const wz = @as(f64, m.W[bg_off + 3 * qd + k]);
                const g2 = g * g;
                const w2 = wx * wx + wy * wy + wz * wz;
                const den = (1.0 + g2) * (1.0 + g2) + w2;
                const num = @sqrt((1.0 - g2) * (1.0 - g2) + 4.0 * w2);
                const rad = @min(1.0, num / @max(den, 1e-12));
                const lam = @log(@max(rad, 1e-12));
                lam_sum += lam;
                if (lam > lam_max) lam_max = lam;
                if (@abs(lam) < 0.05) edge_cnt += 1;
                c2_sum += w2;
                c2_sq += w2 * w2;
                tot_rotors += 1;
            }
        }
        const mean_lam = lam_sum / @as(f64, @floatFromInt(tot_rotors));
        const edge_pct = 100.0 * @as(f64, @floatFromInt(edge_cnt)) / @as(f64, @floatFromInt(tot_rotors));
        const mean_c2 = c2_sum / @as(f64, @floatFromInt(tot_rotors));
        const var_c2 = @max(0.0, c2_sq / @as(f64, @floatFromInt(tot_rotors)) - mean_c2 * mean_c2);
        const susc = var_c2 / @max(mean_c2, 1e-9);

        // 2. Exact SU(2) Wilson Loops on L0: W('()'), W('(x)'), W('{}')
        const qMul4 = struct {
            fn f(a: [4]f64, b: [4]f64) [4]f64 {
                return .{
                    a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
                    a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
                    a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
                    a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
                };
            }
        }.f;
        const unitRotor = struct {
            fn f(mod: *const hxh.HxhModel, k: usize, ch: u8) [4]f64 {
                const dd = mod.D;
                const qq = dd >> 2;
                var v: [4]f64 = .{ 0, 0, 0, 0 };
                for (0..4) |part| {
                    const r_off = mod.base_W_in + (dd + part * qq + k) * dd;
                    var s: f64 = @as(f64, mod.W[mod.n_decay + part * qq + k]);
                    for (0..dd) |c| s += @as(f64, mod.W[r_off + c]) * @as(f64, mod.W[@as(usize, ch) * dd + c]);
                    v[part] = s;
                }
                const g2 = v[0] * v[0];
                const w2 = v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
                const den = (1.0 + g2) * (1.0 + g2) + w2;
                var q: [4]f64 = .{ (1.0 - g2) / den, -2.0 * v[1] / den, -2.0 * v[2] / den, -2.0 * v[3] / den };
                const n = @sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
                if (n > 1e-12) for (&q) |*x| { x.* /= n; };
                return q;
            }
        }.f;
        var best_w_paren: f64 = -1.0;
        var curv_pxp: f64 = 0.0;
        var best_w_brace: f64 = -1.0;
        for (0..qd) |k| {
            const ql = unitRotor(&m, k, '(');
            const qr = unitRotor(&m, k, ')');
            const qx = unitRotor(&m, k, 'x');
            const w_empty = qMul4(ql, qr)[0];
            if (w_empty > best_w_paren) {
                best_w_paren = w_empty;
                const w_pay = qMul4(qMul4(ql, qx), qr)[0];
                curv_pxp = @abs(w_empty - w_pay);
            }
            const w_br = qMul4(unitRotor(&m, k, '{'), unitRotor(&m, k, '}'))[0];
            if (w_br > best_w_brace) best_w_brace = w_br;
        }

        // 3. Spectral Effective Rank of L0 W_out (Frobenius^2 / Spectral^2 proxy via 16-step power iteration)
        const wout_off = m.base_W_out;
        var frob_sq: f64 = 0.0;
        for (0..D * D) |i| {
            const v = @as(f64, m.W[wout_off + i]);
            frob_sq += v * v;
        }
        const v_p = try gpa.alloc(f64, D);
        defer gpa.free(v_p);
        const u_p = try gpa.alloc(f64, D);
        defer gpa.free(u_p);
        for (0..D) |i| v_p[i] = if ((i & 1) == 0) 1.0 / @sqrt(@as(f64, @floatFromInt(D))) else -1.0 / @sqrt(@as(f64, @floatFromInt(D)));
        var s_max: f64 = 0.0;
        for (0..12) |_| {
            for (0..D) |r| {
                var acc: f64 = 0.0;
                for (0..D) |c| acc += @as(f64, m.W[wout_off + r * D + c]) * v_p[c];
                u_p[r] = acc;
            }
            var un: f64 = 0.0;
            for (u_p) |x| un += x * x;
            s_max = @sqrt(@max(un, 1e-12));
            for (u_p) |*x| x.* /= s_max;
            for (0..D) |c| {
                var acc: f64 = 0.0;
                for (0..D) |r| acc += @as(f64, m.W[wout_off + r * D + c]) * u_p[r];
                v_p[c] = acc;
            }
            var vn: f64 = 0.0;
            for (v_p) |x| vn += x * x;
            const sn = @sqrt(@max(vn, 1e-12));
            for (v_p) |*x| x.* /= sn;
        }
        const stable_rank = frob_sq / @max(s_max * s_max, 1e-12);

        std.debug.print("=== PHYSICS AUDIT: {s} ({d:.2}M, D={d} L={d}) ===\n", .{ path_in, @as(f64, @floatFromInt(m.W.len)) / 1.0e6, D, m.L });
        std.debug.print("  Lyapunov Spectrum : mean_lambda={d:.4} | max_lambda={d:.4} | Edge-of-Chaos (|lam|<0.05)={d:.1}% ({d}/{d})\n", .{
            mean_lam, lam_max, edge_pct, edge_cnt, tot_rotors,
        });
        std.debug.print("  Casimir Order     : <||w||^2>={d:.4} | Susceptibility chi=Var/Mean={d:.4}\n", .{ mean_c2, susc });
        std.debug.print("  SU(2) Wilson Loops: Re(W['()'])={d:.4} (payload curv dW={d:.4}) | Re(W['{{}}'])={d:.4}\n", .{
            best_w_paren, curv_pxp, best_w_brace,
        });
        std.debug.print("  RMT L0 W_out      : sigma_max={d:.4} | Stable Rank (Frob^2/s_max^2)={d:.1} / {d}\n\n", .{
            s_max, stable_rank, D,
        });
        return;
    }
    if (std.mem.eql(u8, mode, "--spectroscopy")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        const D = m.D;
        const qd = D >> 2;
        std.debug.print("=== SU(2) SPECTROSCOPY & RG FLOW: {s} (D={d} L={d} M={d}, {d:.2}M) ===\n", .{
            path_in, D, m.L, m.M, @as(f64, @floatFromInt(m.W.len)) / 1.0e6,
        });
        std.debug.print("layer\ttype\tmass<g^2>\thorizon_tau\tcasimir<||w||^2>\tinv_paren\tcomm_slash_star\n", .{});
        var win_off = m.base_W_in;
        for (0..m.L) |l| {
            const is_1d = (l & 1) == 0;
            const rows: usize = if (is_1d) 2 * D else m.P;
            const bg_off = m.n_decay + l * D;
            if (is_1d) {
                var g2_sum: f64 = 0.0;
                var w2_sum: f64 = 0.0;
                for (0..qd) |k| {
                    const g = @as(f64, m.W[bg_off + k]);
                    g2_sum += g * g;
                    for (1..4) |part| {
                        const w = @as(f64, m.W[bg_off + part * qd + k]);
                        w2_sum += w * w;
                    }
                }
                const g2 = g2_sum / @as(f64, @floatFromInt(qd));
                const c2 = w2_sum / @as(f64, @floatFromInt(qd));
                const tau = 1.0 / @max(2.0 * g2, 1e-6);
                // On L0 only, compute exact byte-level inv_paren & non-Abelian commutator ||w('/') x w('*')||
                var inv_p: f64 = 0.0;
                var comm_ss: f64 = 0.0;
                if (l == 0) {
                    inv_p = 1.0;
                    for (0..qd) |k| {
                        var wa: [3]f64 = .{ 0, 0, 0 };
                        var wb: [3]f64 = .{ 0, 0, 0 };
                        var ws: [3]f64 = .{ 0, 0, 0 };
                        var wt: [3]f64 = .{ 0, 0, 0 };
                        for (0..3) |pi| {
                            const row = D + (pi + 1) * qd + k;
                            const r_off = win_off + row * D;
                            for (0..D) |c| {
                                const wv = @as(f64, m.W[r_off + c]);
                                wa[pi] += wv * @as(f64, m.W['(' * D + c]);
                                wb[pi] += wv * @as(f64, m.W[')' * D + c]);
                                ws[pi] += wv * @as(f64, m.W['/' * D + c]);
                                wt[pi] += wv * @as(f64, m.W['*' * D + c]);
                            }
                        }
                        const na = @sqrt(wa[0] * wa[0] + wa[1] * wa[1] + wa[2] * wa[2]);
                        const nb = @sqrt(wb[0] * wb[0] + wb[1] * wb[1] + wb[2] * wb[2]);
                        if (na > 1e-4 and nb > 1e-4) {
                            const cs = (wa[0] * wb[0] + wa[1] * wb[1] + wa[2] * wb[2]) / (na * nb);
                            if (cs < inv_p) inv_p = cs;
                        }
                        const cx = ws[1] * wt[2] - ws[2] * wt[1];
                        const cy = ws[2] * wt[0] - ws[0] * wt[2];
                        const cz = ws[0] * wt[1] - ws[1] * wt[0];
                        const cn = @sqrt(cx * cx + cy * cy + cz * cz);
                        if (cn > comm_ss) comm_ss = cn;
                    }
                }
                if (l == 0 or l == 2 or l == m.L / 2 or l + 2 == m.L) {
                    std.debug.print("L{d:0>2}\t1D\t{d:.5}\t{d:7.1}\t{d:.5}\t\t{d:7.4}\t\t{d:.4}\n", .{
                        l, g2, tau, c2, inv_p, comm_ss,
                    });
                }
            }
            win_off += rows * D;
        }
        return;
    }
    if (std.mem.eql(u8, mode, "--collect-circuits")) {
        const out_tsv = args_it.next() orelse return error.MissingArg;
        const thresh: f64 = 0.70;
        const Proto = struct {
            vec: [256]f32,
            src: []const u8,
            niche: usize,
            k: usize,
            bg: f32,
            omega: f32,
            top_b: [3]u8,
            count: usize,
        };
        var protos: std.ArrayList(Proto) = .empty;
        defer protos.deinit(gpa);
        var total_rotors: usize = 0;

        while (args_it.next()) |dir_path| {
            var dir_rotors: usize = 0;
            var dir_new: usize = 0;
            for (0..1024) |ni| {
                var pbuf: [512]u8 = undefined;
                const p4 = std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>4}.v6ckpt", .{ dir_path, ni }) catch continue;
                var m = hxh.HxhModel.loadCkpt(gpa, io, p4, true) catch blk: {
                    const p3 = std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>3}.v6ckpt", .{ dir_path, ni }) catch continue;
                    break :blk hxh.HxhModel.loadCkpt(gpa, io, p3, true) catch blk2: {
                        const p2 = std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>2}.v6ckpt", .{ dir_path, ni }) catch continue;
                        break :blk2 hxh.HxhModel.loadCkpt(gpa, io, p2, true) catch continue;
                    };
                };
                defer m.deinit(gpa);
                const D = m.D;
                const qd = D >> 2;
                for (0..qd) |k| {
                    // Exact SO(3)-invariant 256-byte rotation-magnitude profile ||w(byte)|| (zero-mean, unit L2 = Pearson r)
                    var sig: [256]f32 = undefined;
                    var b_score: [256]f32 = undefined;
                    var mean_s: f64 = 0.0;
                    for (0..256) |v| {
                        var w_sq: f32 = 0.0;
                        for (1..4) |part| {
                            const row = D + part * qd + k;
                            var dot: f32 = 0.0;
                            for (0..D) |c| dot += m.W[m.base_W_in + row * D + c] * m.W[v * D + c];
                            w_sq += dot * dot;
                        }
                        const mag = @sqrt(w_sq);
                        b_score[v] = mag;
                        sig[v] = mag;
                        mean_s += @as(f64, mag);
                    }
                    mean_s /= 256.0;
                    var norm_sq: f64 = 0.0;
                    for (&sig) |*x| {
                        const c = @as(f64, x.*) - mean_s;
                        x.* = @floatCast(c);
                        norm_sq += c * c;
                    }
                    if (norm_sq < 1e-8) continue;
                    const inv_n: f32 = @floatCast(1.0 / @sqrt(norm_sq));
                    for (&sig) |*x| x.* *= inv_n;

                    total_rotors += 1;
                    dir_rotors += 1;

                    var best_idx: ?usize = null;
                    var best_sim: f64 = 0.0;
                    for (protos.items, 0..) |*pr, pi| {
                        var dot: f64 = 0.0;
                        for (0..256) |j| dot += @as(f64, sig[j]) * @as(f64, pr.vec[j]);
                        if (dot > best_sim) {
                            best_sim = dot;
                            best_idx = pi;
                        }
                    }
                    if (best_sim >= thresh) {
                        protos.items[best_idx.?].count += 1;
                    } else {
                        var tb: [3]u8 = .{ 0, 0, 0 };
                        var ts: [3]f32 = .{ -1, -1, -1 };
                        for (0..256) |v| {
                            if (b_score[v] > ts[0]) {
                                ts[2] = ts[1]; tb[2] = tb[1];
                                ts[1] = ts[0]; tb[1] = tb[0];
                                ts[0] = b_score[v]; tb[0] = @intCast(v);
                            } else if (b_score[v] > ts[1]) {
                                ts[2] = ts[1]; tb[2] = tb[1];
                                ts[1] = b_score[v]; tb[1] = @intCast(v);
                            } else if (b_score[v] > ts[2]) {
                                ts[2] = b_score[v]; tb[2] = @intCast(v);
                            }
                        }
                        const gb: f64 = @as(f64, m.W[m.n_decay + k]);
                        const wx: f64 = @as(f64, m.W[m.n_decay + qd + k]);
                        const wy: f64 = @as(f64, m.W[m.n_decay + 2 * qd + k]);
                        const wz: f64 = @as(f64, m.W[m.n_decay + 3 * qd + k]);
                        const om: f32 = @floatCast(2.0 * std.math.atan2(@sqrt(wx * wx + wy * wy + wz * wz), @max(1.0 - gb * gb, 1e-6)));
                        try protos.append(gpa, .{
                            .vec = sig,
                            .src = dir_path,
                            .niche = ni,
                            .k = k,
                            .bg = @abs(m.W[m.n_decay + k]),
                            .omega = om,
                            .top_b = tb,
                            .count = 1,
                        });
                        dir_new += 1;
                    }
                }
            }
            std.debug.print("[PERIODIC-TABLE] {s} | scanned={d} rotors | +{d} NEW unique circuits (total={d})\n", .{
                dir_path, dir_rotors, dir_new, protos.items.len,
            });
        }

        // Compute exact top-2 Principal Components (PC1, PC2) of the 256-byte SO(3) fingerprint manifold (Protein-Atlas Fold Space!)
        var mean_v: [256]f64 = @splat(0.0);
        const nf: f64 = @floatFromInt(@max(protos.items.len, 1));
        for (protos.items) |pr| {
            for (0..256) |j| mean_v[j] += @as(f64, pr.vec[j]);
        }
        for (&mean_v) |*mv| mv.* /= nf;
        var pc1: [256]f64 = undefined;
        var pc2: [256]f64 = undefined;
        for (0..256) |j| {
            pc1[j] = @sin(@as(f64, @floatFromInt(j + 1)) * 0.13);
            pc2[j] = @cos(@as(f64, @floatFromInt(j + 1)) * 0.29);
        }
        // 15 power iterations on centered X^T X for PC1, then deflate & 15 iterations for PC2
        for (0..2) |comp| {
            const v_cur = if (comp == 0) &pc1 else &pc2;
            for (0..15) |_| {
                var nxt: [256]f64 = @splat(0.0);
                for (protos.items) |pr| {
                    var dot: f64 = 0.0;
                    for (0..256) |j| dot += (@as(f64, pr.vec[j]) - mean_v[j]) * v_cur[j];
                    for (0..256) |j| nxt[j] += (@as(f64, pr.vec[j]) - mean_v[j]) * dot;
                }
                if (comp == 1) {
                    var ov: f64 = 0.0;
                    for (0..256) |j| ov += nxt[j] * pc1[j];
                    for (0..256) |j| nxt[j] -= ov * pc1[j];
                }
                var nsq: f64 = 0.0;
                for (0..256) |j| nsq += nxt[j] * nxt[j];
                const inv = 1.0 / @sqrt(@max(nsq, 1e-18));
                for (0..256) |j| v_cur[j] = nxt[j] * inv;
            }
        }

        // Write TSV
        var out_buf: std.ArrayList(u8) = .empty;
        defer out_buf.deinit(gpa);
        try out_buf.appendSlice(gpa, "circuit_id\tsource\tniche\trotor_k\tbg_abs\trediscoveries\ttop_byte_0\ttop_byte_1\ttop_byte_2\tomega\tpc1\tpc2\n");
        var line_buf: [512]u8 = undefined;
        for (protos.items, 0..) |pr, ci| {
            var c1: f64 = 0.0;
            var c2: f64 = 0.0;
            for (0..256) |j| {
                const d = @as(f64, pr.vec[j]) - mean_v[j];
                c1 += d * pc1[j];
                c2 += d * pc2[j];
            }
            const line = try std.fmt.bufPrint(&line_buf, "{d}\t{s}\t{d}\t{d}\t{d:.4}\t{d}\t0x{x:0>2}\t0x{x:0>2}\t0x{x:0>2}\t{d:.4}\t{d:.4}\t{d:.4}\n", .{
                ci, pr.src, pr.niche, pr.k, pr.bg, pr.count, pr.top_b[0], pr.top_b[1], pr.top_b[2], pr.omega, c1, c2,
            });
            try out_buf.appendSlice(gpa, line);
        }
        const f = try std.Io.Dir.cwd().createFile(io, out_tsv, .{});
        defer f.close(io);
        var w = f.writer(io, &.{});
        try w.interface.writeAll(out_buf.items);
        std.debug.print("[PERIODIC-TABLE] Saved {d} unique atomic SU(2) circuits (from {d} total rotors) -> {s}\n", .{
            protos.items.len, total_rotors, out_tsv,
        });
        return;
    }
    if (std.mem.eql(u8, mode, "--export-fab")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        const path_out = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        const D = m.D;
        const qd = D >> 2;
        const w_vec = try gpa.alloc([3]f64, 256 * qd);
        defer gpa.free(w_vec);
        for (0..256) |b| {
            const emb = m.W[b * D ..][0..D];
            for (0..qd) |k| {
                var wx: f64 = m.W[m.n_decay + qd + k];
                var wy: f64 = m.W[m.n_decay + 2 * qd + k];
                var wz: f64 = m.W[m.n_decay + 3 * qd + k];
                const rx = m.base_W_in + (D + qd + k) * D;
                const ry = m.base_W_in + (D + 2 * qd + k) * D;
                const rz = m.base_W_in + (D + 3 * qd + k) * D;
                for (0..D) |c| {
                    const e = @as(f64, emb[c]);
                    wx += @as(f64, m.W[rx + c]) * e;
                    wy += @as(f64, m.W[ry + c]) * e;
                    wz += @as(f64, m.W[rz + c]) * e;
                }
                w_vec[b * qd + k] = .{ wx, wy, wz };
            }
        }
        const fmat = try gpa.alloc(f64, 256 * 256);
        defer gpa.free(fmat);
        var fsum: f64 = 0.0;
        for (0..256) |a| {
            for (0..256) |b| {
                var mx: f64 = 0.0;
                for (0..qd) |k| {
                    const va = w_vec[a * qd + k];
                    const vb = w_vec[b * qd + k];
                    const cx = va[1] * vb[2] - va[2] * vb[1];
                    const cy = va[2] * vb[0] - va[0] * vb[2];
                    const cz = va[0] * vb[1] - va[1] * vb[0];
                    const v = @sqrt(cx * cx + cy * cy + cz * cz);
                    if (v > mx) mx = v;
                }
                fmat[a * 256 + b] = mx;
                fsum += mx;
            }
        }
        const mean_f = @max(fsum / 65536.0, 1e-12);
        var img: [65536]u8 = undefined;
        for (0..65536) |idx| {
            // Normalize: ratio = F_ab / mean_f; map [0..4.0x mean] -> [0..255]
            const v = @min(255.0, @max(0.0, (fmat[idx] / mean_f) * 63.75));
            img[idx] = @intFromFloat(v);
        }
        const f = try std.Io.Dir.cwd().createFile(io, path_out, .{});
        defer f.close(io);
        var w = f.writer(io, &.{});
        try w.interface.writeAll(&img);
        std.debug.print("[EXPORT-FAB] {s} -> {s} (mean_F={d:.4})\n", .{ path_in, path_out, mean_f });
        return;
    }
    if (std.mem.eql(u8, mode, "--dna-census")) {
        const dir_path = args_it.next() orelse return error.MissingArg;
        std.debug.print("niche_id\tascii_ratio\tbg_rms\tw_rms\tslot_rms\tinv_paren\tinv_brace\n", .{});
        var n_found: usize = 0;
        for (0..1024) |ni| {
            var pbuf: [512]u8 = undefined;
            const p4 = std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>4}.v6ckpt", .{ dir_path, ni }) catch continue;
            var m = hxh.HxhModel.loadCkpt(gpa, io, p4, true) catch blk: {
                const p3 = std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>3}.v6ckpt", .{ dir_path, ni }) catch continue;
                break :blk hxh.HxhModel.loadCkpt(gpa, io, p3, true) catch blk2: {
                    const p2 = std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>2}.v6ckpt", .{ dir_path, ni }) catch continue;
                    break :blk2 hxh.HxhModel.loadCkpt(gpa, io, p2, true) catch continue;
                };
            };
            defer m.deinit(gpa);
            n_found += 1;
            const D = m.D;
            const qd = D >> 2;
            // 1. ASCII [32..126] vs High-Byte [128..255] embedding energy ratio
            var e_asc: f64 = 0.0;
            var e_hi: f64 = 0.0;
            for (32..127) |v| for (0..D) |c| {
                const x = m.W[v * D + c];
                e_asc += @as(f64, x) * @as(f64, x);
            };
            for (128..256) |v| for (0..D) |c| {
                const x = m.W[v * D + c];
                e_hi += @as(f64, x) * @as(f64, x);
            };
            const ascii_ratio = @sqrt(e_asc / (e_hi + 1e-12));
            // 2. L0 dissipation (bg part=0) & rotation (part=1..3) RMS
            var bg_sq: f64 = 0.0;
            var w_sq: f64 = 0.0;
            for (0..qd) |k| {
                const g = m.W[m.n_decay + k];
                bg_sq += @as(f64, g) * @as(f64, g);
                for (1..4) |part| {
                    const w = m.W[m.n_decay + part * qd + k];
                    w_sq += @as(f64, w) * @as(f64, w);
                }
            }
            const bg_rms = @sqrt(bg_sq / @as(f64, @floatFromInt(qd)));
            const w_rms = @sqrt(w_sq / @as(f64, @floatFromInt(3 * qd)));
            // 3. L1 2D Householder slot W_in norm
            const l1_win = m.base_W_in + 2 * D * D;
            var s_sq: f64 = 0.0;
            if (m.L >= 2) {
                for (0..2 * m.M * D) |k| {
                    const v = m.W[l1_win + D * D + k];
                    s_sq += @as(f64, v) * @as(f64, v);
                }
            }
            const slot_rms = @sqrt(s_sq / @as(f64, @floatFromInt(@max(1, 2 * m.M * D))));
            // 4. Exact SU(2) group-inverse cosine on '(' vs ')' and '{' vs '}' in L0 W_in rotor rows
            const invPair = struct {
                fn calc(mod: *const hxh.HxhModel, ca: u8, cb: u8) f64 {
                    const dd = mod.D;
                    const qq = dd >> 2;
                    var best: f64 = 1.0;
                    for (0..qq) |k| {
                        var wa: [3]f64 = .{ 0, 0, 0 };
                        var wb: [3]f64 = .{ 0, 0, 0 };
                        for (0..3) |pi| {
                            const row = dd + (pi + 1) * qq + k;
                            for (0..dd) |c| {
                                const wv = @as(f64, mod.W[mod.base_W_in + row * dd + c]);
                                wa[pi] += wv * @as(f64, mod.W[@as(usize, ca) * dd + c]);
                                wb[pi] += wv * @as(f64, mod.W[@as(usize, cb) * dd + c]);
                            }
                        }
                        const na = @sqrt(wa[0] * wa[0] + wa[1] * wa[1] + wa[2] * wa[2]);
                        const nb = @sqrt(wb[0] * wb[0] + wb[1] * wb[1] + wb[2] * wb[2]);
                        if (na > 1e-4 and nb > 1e-4) {
                            const cs = (wa[0] * wb[0] + wa[1] * wb[1] + wa[2] * wb[2]) / (na * nb);
                            if (cs < best) best = cs;
                        }
                    }
                    return best;
                }
            }.calc;
            const inv_p = invPair(&m, '(', ')');
            const inv_b = invPair(&m, '{', '}');
            std.debug.print("{d}\t{d:.4}\t{d:.4}\t{d:.4}\t{d:.4}\t{d:.4}\t{d:.4}\n", .{
                ni, ascii_ratio, bg_rms, w_rms, slot_rms, inv_p, inv_b,
            });
        }
        std.debug.print("# Audited {d} apex organisms.\n", .{n_found});
        return;
    }
    if (std.mem.eql(u8, mode, "--audit")) {
        const path_in = args_it.next() orelse return error.MissingArg;
        var m = try hxh.HxhModel.loadCkpt(gpa, io, path_in, true);
        defer m.deinit(gpa);
        std.debug.print("[AUDIT] {s} (D={d} L={d} M={d}, {d} params)\n", .{ path_in, m.D, m.L, m.M, m.W.len });
        for (0..m.L) |l| {
            const is_1d = (l & 1) == 0;
            const bg_off = m.n_decay + l * m.D;
            const n_bg: usize = if (is_1d) m.D else 4;
            var mn: f32 = 1e9;
            var mx: f32 = -1e9;
            var sum_sq: f64 = 0.0;
            var near_zero: usize = 0;
            for (0..n_bg) |i| {
                const v = m.W[bg_off + i];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum_sq += @as(f64, v) * @as(f64, v);
                if (@abs(v) < 0.02) near_zero += 1;
            }
            const rms = @sqrt(sum_sq / @as(f64, @floatFromInt(n_bg)));
            std.debug.print("  L{d:0>2} ({s}) | bg min={d:7.4} max={d:7.4} rms={d:6.4} | |bg|<0.02: {d}/{d}\n", .{
                l, if (is_1d) "1D" else "2D", mn, mx, rms, near_zero, n_bg,
            });
        }
        return;
    }
    if (std.mem.eql(u8, mode, "--f-ab-sim")) {
        // H25: Pairwise Yang-Mills Curvature F_ab = ||w(a) x w(b)|| cosine similarity across checkpoints
        var paths: std.ArrayList([]const u8) = .empty;
        defer paths.deinit(gpa);
        while (args_it.next()) |p| try paths.append(gpa, p);
        const n = paths.items.len;
        if (n < 2) return error.MissingArg;
        const F_len: usize = 256 * 256;
        const F_all = try gpa.alloc(f64, n * F_len);
        defer gpa.free(F_all);
        const F_norms = try gpa.alloc(f64, n);
        defer gpa.free(F_norms);
        for (paths.items, 0..) |p, pi| {
            var m = try hxh.HxhModel.loadCkpt(gpa, io, p, true);
            defer m.deinit(gpa);
            const D = m.D;
            const qd = D >> 2;
            const w_vec = try gpa.alloc([3]f64, 256 * qd);
            defer gpa.free(w_vec);
            for (0..256) |b| {
                const emb = m.W[b * D ..][0..D];
                for (0..qd) |k| {
                    var wx: f64 = m.W[m.n_decay + qd + k];
                    var wy: f64 = m.W[m.n_decay + 2 * qd + k];
                    var wz: f64 = m.W[m.n_decay + 3 * qd + k];
                    const rx = m.base_W_in + (D + qd + k) * D;
                    const ry = m.base_W_in + (D + 2 * qd + k) * D;
                    const rz = m.base_W_in + (D + 3 * qd + k) * D;
                    for (0..D) |c| {
                        const e = @as(f64, emb[c]);
                        wx += @as(f64, m.W[rx + c]) * e;
                        wy += @as(f64, m.W[ry + c]) * e;
                        wz += @as(f64, m.W[rz + c]) * e;
                    }
                    w_vec[b * qd + k] = .{ wx, wy, wz };
                }
            }
            const dst_f = F_all[pi * F_len ..][0..F_len];
            var nsq: f64 = 0.0;
            for (0..256) |a| {
                for (0..256) |b| {
                    var acc: f64 = 0.0;
                    for (0..qd) |k| {
                        const va = w_vec[a * qd + k];
                        const vb = w_vec[b * qd + k];
                        const cx = va[1] * vb[2] - va[2] * vb[1];
                        const cy = va[2] * vb[0] - va[0] * vb[2];
                        const cz = va[0] * vb[1] - va[1] * vb[0];
                        acc += @sqrt(cx * cx + cy * cy + cz * cz);
                    }
                    dst_f[a * 256 + b] = acc;
                    nsq += acc * acc;
                }
            }
            F_norms[pi] = @sqrt(@max(nsq, 1e-18));
        }
        std.debug.print("[F_ab-SIM] Pairwise Yang-Mills Curvature Cosine Matrix ({d} models):\n", .{n});
        for (0..n) |i| {
            std.debug.print("  [{d}] {s}:", .{ i, paths.items[i] });
            for (0..n) |j| {
                var dot: f64 = 0.0;
                for (0..F_len) |idx| dot += F_all[i * F_len + idx] * F_all[j * F_len + idx];
                const cos = dot / (F_norms[i] * F_norms[j]);
                std.debug.print(" {d:.4}", .{cos});
            }
            std.debug.print("\n", .{});
        }
        return;
    }
    if (std.mem.eql(u8, mode, "--init-random")) {
        const d = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        const l = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        const m = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        const path_out = args_it.next() orelse return error.MissingArg;
        var seed: u64 = 42;
        while (args_it.next()) |arg| {
            if (std.mem.eql(u8, arg, "--seed")) {
                seed = try std.fmt.parseInt(u64, args_it.next() orelse "42", 10);
            }
        }
        var dst = try hxh.HxhModel.initRandom(gpa, d, l, m, seed);
        defer dst.deinit(gpa);
        try dst.saveCkpt(io, path_out);
        std.debug.print("[INIT-RANDOM] D={d} L={d} M={d} seed={d} -> {s} ({d} params)\n", .{
            dst.D, dst.L, dst.M, seed, path_out, dst.W.len,
        });
        return;
    }
    const path_a = args_it.next() orelse return error.MissingArg;
    const path_b = args_it.next() orelse return error.MissingArg;
    const path_out = args_it.next() orelse return error.MissingArg;
    var seed: u64 = 1337;
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, args_it.next() orelse "1337", 10);
        }
    }

    var pa = try hxh.HxhModel.loadCkpt(gpa, io, path_a, true);
    defer pa.deinit(gpa);
    var pb = try hxh.HxhModel.loadCkpt(gpa, io, path_b, true);
    defer pb.deinit(gpa);

    if (std.mem.eql(u8, mode, "--haploid")) {
        if (pa.L > 2 or pb.L > 2) {
            std.debug.print("[WARNING] --haploid on deep tier (L={d},{d} > 2) severs co-adapted L2+ wiring and causes multi-MB reset-free drift (H24: 4.27 BPB @ 5M)! Use --haploid ONLY at L=2 leaves and --polyploid-vh (H28) for L>=4.\n", .{ pa.L, pb.L });
        }
        var dst = try hxh.HxhModel.initRandom(gpa, pa.D, pa.L, pa.M, seed);
        defer dst.deinit(gpa);
        try dev.meiosisSplice(&pa, &pb, &dst, gpa);
        try dst.saveCkpt(io, path_out);
        std.debug.print("[HAPLOID] {s} (+) {s} -> {s} (D={d} L={d} M={d})\n", .{
            path_a, path_b, path_out, dst.D, dst.L, dst.M,
        });
    } else if (std.mem.eql(u8, mode, "--polyploid")) {
        const dst_d = 2 * pa.D;
        const dst_l = 2 * pa.L;
        const dst_m = 2 * pa.M;
        var dst = try hxh.HxhModel.initRandom(gpa, dst_d, dst_l, dst_m, seed);
        defer dst.deinit(gpa);
        // Zero-magic-number native 1/sqrt(2*L*D) on fresh upper layers (scale = 1.0)
        dev.polyploidFuse(&pa, &pb, &dst, 1.0);
        try dst.saveCkpt(io, path_out);
        std.debug.print("[POLYPLOID] {s} (+) {s} -> {s} (D={d} L={d} M={d}, {d} params)\n", .{
            path_a, path_b, path_out, dst.D, dst.L, dst.M, dst.W.len,
        });
    } else {
        std.debug.print("Unknown mode: {s}\n", .{mode});
    }
}
