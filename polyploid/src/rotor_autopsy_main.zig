//! White-Box Autopsy of the 16 Immortal SO(3) Rotors & 8 2D Slots in a 64xL2xM8 Haploid Champion
//! (`src/rotor_autopsy_main.zig`, 0 GPU).
//!
//! For every L0 rotor k in 0..15 (q0..q7 inherited from AB, q8..q15 inherited from CD):
//!   - Exact causal knockout delta-BPB across 4 domain families (CODE, PROSE, MATH, HW/SYS) + 32-dom mean
//!   - Base retention / memory half-life & rotation norm ||omega_bias||
//!   - Top-4 ASCII byte triggers (highest angular velocity ||omega(byte)|| kick)
//!   - Plus knockout of all 8 L1 2D Householder slots (m0..m7).

const std = @import("std");
const hxh = @import("hxh_engine.zig");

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

fn rmsNorm(x: []const f32, out: []f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + 1.0e-5);
    for (x, 0..) |v, i| out[i] = v * inv;
}

fn fmtByte(b: u8, buf: *[4]u8) []const u8 {
    return switch (b) {
        '\n' => "\\n",
        '\r' => "\\r",
        '\t' => "\\t",
        ' ' => "SP",
        else => if (b >= 33 and b <= 126) blk: {
            buf[0] = '\'';
            buf[1] = b;
            buf[2] = '\'';
            break :blk buf[0..3];
        } else std.fmt.bufPrint(buf, "{x:0>2}", .{b}) catch "??",
    };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var ckpt_path: []const u8 = "eval_data/haploid_32dom_grand_152kb.v6ckpt";
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    if (args_it.next()) |arg| ckpt_path = arg;

    var mod = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_path, true);
    defer mod.deinit(gpa);
    const D = mod.D;
    const M = mod.M;
    const qd = D >> 2;

    const root = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/";
    // 4 representative domain families (4 domains each = 16 diverse streams, 1024 B each)
    const fam_names = [_][]const u8{ "CODE", "PROSE", "MATH", "SYS/HW" };
    const fam_paths = [4][4][]const u8{
        .{
            root ++ "gcc/gcc_code.bin",
            root ++ "rust/rust_code.bin",
            root ++ "llvm_clang/llvm_clang_code.bin",
            root ++ "golang_proposals/golang_proposals_code.bin",
        },
        .{
            "eval_data/enwik8",
            root ++ "utzoo_full_1981_1991/utzoo_full_1981_1991_ml.bin",
            root ++ "foundational_cs_books/foundational_cs_books_code.bin",
            root ++ "ietf_net/ietf_net_code.bin",
        },
        .{
            root ++ "formal_proofs_metamath_coq/formal_proofs_metamath_coq_code.bin",
            root ++ "numeric_lapack_nadigest/numeric_lapack_nadigest_code.bin",
            root ++ "sel4_verified_kernel/sel4_verified_kernel_code.bin",
            root ++ "pdp10_its_sail_tex/pdp10_its_sail_tex_code.bin",
        },
        .{
            root ++ "unix_bsd/unix_bsd_code.bin",
            root ++ "plan9/plan9_code.bin",
            root ++ "riscv_silicon/riscv_silicon_code.bin",
            root ++ "verilator_eda/verilator_eda_code.bin",
        },
    };

    var slices: [4][4][]u8 = undefined;
    for (0..4) |f| {
        for (0..4) |s| {
            const file = try std.Io.Dir.cwd().openFile(io, fam_paths[f][s], .{});
            defer file.close(io);
            const raw = try gpa.alloc(u8, 514 * 1024);
            defer gpa.free(raw);
            var rb: [65536]u8 = undefined;
            var rdr = file.reader(io, &rb);
            try rdr.interface.readSliceAll(raw);
            slices[f][s] = try gpa.alloc(u8, 1024);
            @memcpy(slices[f][s], raw[512 * 1024 .. 512 * 1024 + 1024]);
        }
    }
    defer for (0..4) |f| {
        for (0..4) |s| gpa.free(slices[f][s]);
    };

    // Baseline BPB per family
    var base_fam: [4]f64 = .{ 0, 0, 0, 0 };
    for (0..4) |f| {
        for (0..4) |s| base_fam[f] += try evalValBpb(&mod, gpa, slices[f][s]);
        base_fam[f] /= 4.0;
    }
    const base_all = 0.25 * (base_fam[0] + base_fam[1] + base_fam[2] + base_fam[3]);

    std.debug.print("==========================================================================================\n", .{});
    std.debug.print("IMMORTAL ROTOR AUTOPSY: {s} (D={d} L={d} M={d})\n", .{ ckpt_path, D, mod.L, M });
    std.debug.print("Baseline BPB: ALL={d:.4} | CODE={d:.4} PROSE={d:.4} MATH={d:.4} SYS/HW={d:.4}\n", .{
        base_all, base_fam[0], base_fam[1], base_fam[2], base_fam[3],
    });
    std.debug.print("==========================================================================================\n", .{});

    const W_bak = try gpa.alloc(f32, mod.W.len);
    defer gpa.free(W_bak);
    @memcpy(W_bak, mod.W);

    // Precompute normalized embeddings for all 256 ASCII bytes
    var emb_n: [256][256]f32 = undefined;
    for (0..256) |b| rmsNorm(W_bak[b * D ..][0..D], emb_n[b][0..D]);

    const RotorInfo = struct {
        k: usize,
        d_all: f64,
        d_fam: [4]f64,
        t_half: f64,
        w_norm: f64,
        top_b: [4]u8,
        spec_fam: usize,
    };
    var rinfos = try gpa.alloc(RotorInfo, qd);
    defer gpa.free(rinfos);

    const W0 = W_bak[mod.base_W_in .. mod.base_W_in + 2 * D * D];
    for (0..qd) |k| {
        // Knockout rotor k: zero its W_out columns 4k..4k+3
        @memcpy(mod.W, W_bak);
        for (0..D) |r| {
            for (0..4) |c| mod.W[mod.base_W_out + r * D + 4 * k + c] = 0.0;
        }
        var dfam: [4]f64 = .{ 0, 0, 0, 0 };
        for (0..4) |f| {
            for (0..4) |s| dfam[f] += try evalValBpb(&mod, gpa, slices[f][s]);
            dfam[f] = dfam[f] / 4.0 - base_fam[f];
        }
        const dall = 0.25 * (dfam[0] + dfam[1] + dfam[2] + dfam[3]);

        // Base memory retention & half-life from bias (g, wx, wy, wz)
        const gb = @as(f64, W_bak[mod.n_decay + k]);
        const wx = @as(f64, W_bak[mod.n_decay + qd + k]);
        const wy = @as(f64, W_bak[mod.n_decay + 2 * qd + k]);
        const wz = @as(f64, W_bak[mod.n_decay + 3 * qd + k]);
        const pv = 1.0 + gb * gb;
        const inv = 1.0 / (pv * pv + wx * wx + wy * wy + wz * wz);
        const mr = 2.0 * pv * inv - 1.0;
        const mx = -2.0 * wx * inv;
        const my = -2.0 * wy * inv;
        const mz = -2.0 * wz * inv;
        const rho = @sqrt(mr * mr + mx * mx + my * my + mz * mz);
        const t_half: f64 = if (rho > 0.001 and rho < 0.9999) -std.math.ln2 / @log(rho) else if (rho >= 0.9999) 999.0 else 0.0;

        // Top-4 ASCII byte triggers by ||omega(byte)|| kick
        const ByteScore = struct { b: u8, s: f64 };
        var bscores: [256]ByteScore = undefined;
        for (0..256) |b| {
            var ow: [3]f64 = .{ wx, wy, wz };
            for (0..3) |p| {
                const row = W0[(D + (p + 1) * qd + k) * D ..][0..D];
                var d: f64 = 0.0;
                for (0..D) |c| d += @as(f64, row[c]) * @as(f64, emb_n[b][c]);
                ow[p] += d;
            }
            const mag = @sqrt(ow[0] * ow[0] + ow[1] * ow[1] + ow[2] * ow[2]);
            // Prioritize printable + whitespace bytes for readability
            const ok = (b == '\n' or b == '\t' or b == ' ' or (b >= 33 and b <= 126));
            bscores[b] = .{ .b = @intCast(b), .s = if (ok) mag else -1.0 };
        }
        std.mem.sort(ByteScore, &bscores, {}, struct {
            fn lessThan(_: void, a: ByteScore, b: ByteScore) bool {
                return a.s > b.s;
            }
        }.lessThan);

        // Energy norm of W_omega
        var wsq: f64 = 0.0;
        for (1..4) |part| {
            const row = W0[(D + part * qd + k) * D ..][0..D];
            for (row) |w| wsq += @as(f64, w) * @as(f64, w);
        }

        var sf: usize = 0;
        for (1..4) |f| if (dfam[f] > dfam[sf]) {
            sf = f;
        };

        rinfos[k] = .{
            .k = k,
            .d_all = dall,
            .d_fam = dfam,
            .t_half = t_half,
            .w_norm = @sqrt(wsq),
            .top_b = .{ bscores[0].b, bscores[1].b, bscores[2].b, bscores[3].b },
            .spec_fam = sf,
        };
    }

    std.mem.sort(RotorInfo, rinfos, {}, struct {
        fn lessThan(_: void, a: RotorInfo, b: RotorInfo) bool {
            return a.d_all > b.d_all;
        }
    }.lessThan);

    std.debug.print("\n--- ALL {d} SURVIVING L0 SO(3) ROTORS (Sorted by Causal Impact dBPB) ---\n", .{qd});
    std.debug.print("Rank | Rotor | Lineage | dALL    |  CODE   PROSE    MATH  SYS/HW | t1/2(B) | ||W_w|| | Peak Fam | Top Byte Triggers\n", .{});
    std.debug.print("-----+-------+---------+---------+---------------------------------+---------+---------+----------+------------------\n", .{});
    var active_cnt: usize = 0;
    var strong_cnt: usize = 0;
    for (rinfos, 0..) |ri, rank| {
        if (ri.d_all >= 0.002) active_cnt += 1;
        if (ri.d_all >= 0.005) strong_cnt += 1;
        const lin = if (ri.k < qd / 2) "AB-16" else "CD-16";
        var b0: [4]u8 = undefined;
        var b1: [4]u8 = undefined;
        var b2: [4]u8 = undefined;
        var b3: [4]u8 = undefined;
        std.debug.print(" #{d:2} |  q{d:0>2}  |  {s}  | +{d:.4} | +{d:.3}  +{d:.3}  +{d:.3}  +{d:.3} |  {d:5.1}  |  {d:5.2}  | {s:8} | {s} {s} {s} {s}\n", .{
            rank + 1,
            ri.k,
            lin,
            ri.d_all,
            ri.d_fam[0],
            ri.d_fam[1],
            ri.d_fam[2],
            ri.d_fam[3],
            ri.t_half,
            ri.w_norm,
            fam_names[ri.spec_fam],
            fmtByte(ri.top_b[0], &b0),
            fmtByte(ri.top_b[1], &b1),
            fmtByte(ri.top_b[2], &b2),
            fmtByte(ri.top_b[3], &b3),
        });
    }
    std.debug.print("\nL0 ROTOR UTILIZATION: {d}/{d} active (>=+0.002, {d:.1}%) | {d}/{d} STRONG (>=+0.005, {d:.1}%)!\n", .{
        active_cnt, qd, 100.0 * @as(f64, @floatFromInt(active_cnt)) / @as(f64, @floatFromInt(qd)),
        strong_cnt, qd, 100.0 * @as(f64, @floatFromInt(strong_cnt)) / @as(f64, @floatFromInt(qd)),
    });

    // Also knockout all M L1 2D Householder slots!
    std.debug.print("\n--- ALL {d} SURVIVING L1 2D HOUSEHOLDER SLOTS ---\n", .{M});
    const w1_off = mod.base_W_in + 2 * D * D;
    var s_active: usize = 0;
    var s_strong: usize = 0;
    for (0..M) |mi| {
        @memcpy(mod.W, W_bak);
        @memset(mod.W[w1_off + (D + mi) * D ..][0..D], 0.0);
        @memset(mod.W[w1_off + (D + M + mi) * D ..][0..D], 0.0);
        var dfam: [4]f64 = .{ 0, 0, 0, 0 };
        for (0..4) |f| {
            for (0..4) |s| dfam[f] += try evalValBpb(&mod, gpa, slices[f][s]);
            dfam[f] = dfam[f] / 4.0 - base_fam[f];
        }
        const dall = 0.25 * (dfam[0] + dfam[1] + dfam[2] + dfam[3]);
        if (dall >= 0.002) s_active += 1;
        if (dall >= 0.005) s_strong += 1;
        const lin = if (mi < M / 2) "AB-16" else "CD-16";
        std.debug.print("  Slot m{d:2} ({s}) | dALL = +{d:.4} | CODE=+{d:.3} PROSE=+{d:.3} MATH=+{d:.3} SYS/HW=+{d:.3}\n", .{
            mi, lin, dall, dfam[0], dfam[1], dfam[2], dfam[3],
        });
    }
    const tot_u = qd + M;
    std.debug.print("L1 SLOT UTILIZATION: {d}/{d} active (>=+0.002) | {d}/{d} STRONG (>=+0.005)!\n", .{ s_active, M, s_strong, M });
    std.debug.print("TOTAL SURVIVING UNIT DENSITY: {d}/{d} active ({d:.1}%) | {d}/{d} STRONG ({d:.1}%)!\n", .{
        active_cnt + s_active,
        tot_u,
        100.0 * @as(f64, @floatFromInt(active_cnt + s_active)) / @as(f64, @floatFromInt(tot_u)),
        strong_cnt + s_strong,
        tot_u,
        100.0 * @as(f64, @floatFromInt(strong_cnt + s_strong)) / @as(f64, @floatFromInt(tot_u)),
    });
}
