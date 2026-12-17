//! Pure-CPU 32-Domain Alternation-of-Generations Pipeline (`src/alternation_32_main.zig`, 0 GPU).
//!
//! Automated full climb:
//!   1. Branch C (8 domains): 28-pair matrix -> exact global max-weight Gen-1 matching -> Gen-2 -> Branch-C 152KB Champion
//!   2. Branch D (8 domains): 28-pair matrix -> exact global max-weight Gen-1 matching -> Gen-2 -> Branch-D 152KB Champion
//!   3. Gen-4 CD 16-Domain Haploid Champion (Branch C (+) Branch D -> 152.5 KB)
//!   4. Gen-5 32-Domain Showdown (AB (+) CD across ALL 32 domains):
//!        - HAPLOID-32   (64xL2xM8,  152.5 KB, 2400 steps) vs RAND64-2400
//!        - POLYPLOID-32 (128xL4xM16, ~1.1 MB, 1500 steps) vs RAND128-1500 & RAND128-3000 (2x compute!)

const std = @import("std");
const hxh = @import("hxh_engine.zig");
const dev = @import("dev_ops.zig");
const evalValBpb = dev.evalValBpb;
const meiosisSplice = dev.meiosisSplice;

fn polyploidFuse(src_a: *const hxh.HxhModel, src_b: *const hxh.HxhModel, dst: *hxh.HxhModel) void {
    dev.polyploidFuse(src_a, src_b, dst, 0.0);
}

fn trainMulti(mod: *hxh.HxhModel, gpa: std.mem.Allocator, streams: []const []const u8, steps: usize, seed: u64, lr: f32) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..steps) |st| {
        @memset(mod.grad, 0.0);
        const src = streams[st % streams.len];
        const off = rng.uintLessThan(usize, src.len - 130);
        _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
        const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
        _ = mod.stepAdamW(lr * wf, 0.01, 1.0);
    }
}

fn evalAllSummary(mod: *const hxh.HxhModel, gpa: std.mem.Allocator, vals: []const []const u8, label: []const u8) !f64 {
    var sum: f64 = 0.0;
    for (vals) |v| sum += try evalValBpb(mod, gpa, v);
    const avg = sum / @as(f64, @floatFromInt(vals.len));
    std.debug.print("  [{s:16}] {d:2}-DOM AVG = {d:.4} BPB\n", .{ label, vals.len, avg });
    return avg;
}

/// Exact global max-weight perfect matching over 8 vertices (all 105 matchings).
fn findExactMaxMatching(w: *const [8][8]f64) struct { pairs: [4][2]usize, sum: f64 } {
    var best_sum: f64 = -1.0e9;
    var best_pairs: [4][2]usize = undefined;
    var cur_pairs: [4][2]usize = undefined;
    var used: [8]bool = @splat(false);

    const Helper = struct {
        fn dfs(
            depth: usize,
            cur_sum: f64,
            mat: *const [8][8]f64,
            u: *[8]bool,
            cp: *[4][2]usize,
            bs: *f64,
            bp: *[4][2]usize,
        ) void {
            if (depth == 4) {
                if (cur_sum > bs.*) {
                    bs.* = cur_sum;
                    bp.* = cp.*;
                }
                return;
            }
            var first: usize = 0;
            while (first < 8 and u[first]) : (first += 1) {}
            u[first] = true;
            for (first + 1..8) |j| {
                if (!u[j]) {
                    u[j] = true;
                    cp[depth] = .{ first, j };
                    dfs(depth + 1, cur_sum + mat[first][j], mat, u, cp, bs, bp);
                    u[j] = false;
                }
            }
            u[first] = false;
        }
    };
    Helper.dfs(0, 0.0, w, &used, &cur_pairs, &best_sum, &best_pairs);
    return .{ .pairs = best_pairs, .sum = best_sum };
}

fn buildOptimalBranch(
    gpa: std.mem.Allocator,
    io: std.Io,
    branch_name: []const u8,
    names: []const []const u8,
    trs: []const []const u8,
    vas: []const []const u8,
    ckpt_paths: []const []const u8,
    out_ckpt: []const u8,
    seed_base: u64,
) !hxh.HxhModel {
    std.debug.print("========================================================================\n", .{});
    std.debug.print("[{s}] 28-PAIR MATRIX -> EXACT MAX-WEIGHT TREE -> 152.5 KB CHAMPION\n", .{branch_name});
    std.debug.print("========================================================================\n", .{});

    var embs: [8]hxh.HxhModel = undefined;
    for (0..8) |i| embs[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_paths[i], true);
    defer for (0..8) |i| embs[i].deinit(gpa);

    var lift_mat: [8][8]f64 = undefined;
    for (0..8) |i| {
        for (0..8) |j| lift_mat[i][j] = 0.0;
    }

    var pos_count: usize = 0;
    var max_lift: f64 = -99.0;
    var max_i: usize = 0;
    var max_j: usize = 1;
    var min_lift: f64 = 99.0;

    for (0..8) |i| {
        for (i + 1..8) |j| {
            const pair_tr = [_][]const u8{ trs[i], trs[j] };
            var m_mei = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 1);
            defer m_mei.deinit(gpa);
            try meiosisSplice(&embs[i], &embs[j], &m_mei, gpa);
            try trainMulti(&m_mei, gpa, &pair_tr, 300, seed_base + 2, 3.0e-3);
            const mei_avg = 0.5 * (try evalValBpb(&m_mei, gpa, vas[i]) + try evalValBpb(&m_mei, gpa, vas[j]));

            var m_rnd = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 1);
            defer m_rnd.deinit(gpa);
            try trainMulti(&m_rnd, gpa, &pair_tr, 300, seed_base + 2, 3.0e-3);
            const rnd_avg = 0.5 * (try evalValBpb(&m_rnd, gpa, vas[i]) + try evalValBpb(&m_rnd, gpa, vas[j]));

            const lift = rnd_avg - mei_avg;
            lift_mat[i][j] = lift;
            lift_mat[j][i] = lift;
            if (lift > 0.0) pos_count += 1;
            if (lift > max_lift) {
                max_lift = lift;
                max_i = i;
                max_j = j;
            }
            if (lift < min_lift) min_lift = lift;
        }
    }
    std.debug.print("  28-Pair Matrix: {d}/28 positive | Top={s}+{s} (+{d:.4} BPB) | Min=+{d:.4} BPB\n", .{
        pos_count, names[max_i], names[max_j], max_lift, min_lift,
    });

    const match = findExactMaxMatching(&lift_mat);
    std.debug.print("  Exact Global-Optimal Gen-1 Matching (mean lift=+{d:.4} BPB):\n", .{match.sum / 4.0});
    var g1: [4]hxh.HxhModel = undefined;
    for (0..4) |p| {
        const a = match.pairs[p][0];
        const b = match.pairs[p][1];
        g1[p] = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 10 + p);
        try meiosisSplice(&embs[a], &embs[b], &g1[p], gpa);
        const ptr = [_][]const u8{ trs[a], trs[b] };
        try trainMulti(&g1[p], gpa, &ptr, 800, seed_base + 20 + p, 3.0e-3);
        const avg = 0.5 * (try evalValBpb(&g1[p], gpa, vas[a]) + try evalValBpb(&g1[p], gpa, vas[b]));
        std.debug.print("    G1[{d}] {s:4}+{s:4} (28p lift=+{d:.4}) -> matured 2-dom AVG = {d:.4} BPB\n", .{
            p, names[a], names[b], lift_mat[a][b], avg,
        });
    }
    defer for (0..4) |p| g1[p].deinit(gpa);

    // Ablate all 6 Gen-2 pairs
    const G2Res = struct { i: usize, j: usize, lift: f64 };
    var g2_res: [6]G2Res = undefined;
    var gidx: usize = 0;
    for (0..4) |i| {
        for (i + 1..4) |j| {
            const qtr = [_][]const u8{ trs[match.pairs[i][0]], trs[match.pairs[i][1]], trs[match.pairs[j][0]], trs[match.pairs[j][1]] };
            const qva = [_][]const u8{ vas[match.pairs[i][0]], vas[match.pairs[i][1]], vas[match.pairs[j][0]], vas[match.pairs[j][1]] };
            var mm = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 30 + gidx);
            defer mm.deinit(gpa);
            try meiosisSplice(&g1[i], &g1[j], &mm, gpa);
            try trainMulti(&mm, gpa, &qtr, 600, seed_base + 40 + gidx, 3.0e-3);
            var sm: f64 = 0.0;
            for (qva) |v| sm += try evalValBpb(&mm, gpa, v);
            sm /= 4.0;

            var mr = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 30 + gidx);
            defer mr.deinit(gpa);
            try trainMulti(&mr, gpa, &qtr, 600, seed_base + 40 + gidx, 3.0e-3);
            var sr: f64 = 0.0;
            for (qva) |v| sr += try evalValBpb(&mr, gpa, v);
            sr /= 4.0;

            g2_res[gidx] = .{ .i = i, .j = j, .lift = sr - sm };
            gidx += 1;
        }
    }
    std.mem.sort(G2Res, &g2_res, {}, struct {
        fn lessThan(_: void, a: G2Res, b: G2Res) bool {
            return a.lift > b.lift;
        }
    }.lessThan);

    const p0a = g2_res[0].i;
    const p0b = g2_res[0].j;
    var p1a: usize = 99;
    var p1b: usize = 99;
    for (0..4) |k| {
        if (k != p0a and k != p0b) {
            if (p1a == 99) p1a = k else p1b = k;
        }
    }

    var r2a = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 50);
    defer r2a.deinit(gpa);
    try meiosisSplice(&g1[p0a], &g1[p0b], &r2a, gpa);
    const qtr_a = [_][]const u8{ trs[match.pairs[p0a][0]], trs[match.pairs[p0a][1]], trs[match.pairs[p0b][0]], trs[match.pairs[p0b][1]] };
    try trainMulti(&r2a, gpa, &qtr_a, 1000, seed_base + 51, 3.0e-3);

    var r2b = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 52);
    defer r2b.deinit(gpa);
    try meiosisSplice(&g1[p1a], &g1[p1b], &r2b, gpa);
    const qtr_b = [_][]const u8{ trs[match.pairs[p1a][0]], trs[match.pairs[p1a][1]], trs[match.pairs[p1b][0]], trs[match.pairs[p1b][1]] };
    try trainMulti(&r2b, gpa, &qtr_b, 1000, seed_base + 53, 3.0e-3);

    var champ = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 60);
    try meiosisSplice(&r2a, &r2b, &champ, gpa);
    try trainMulti(&champ, gpa, trs, 1500, seed_base + 61, 3.0e-3);
    const avg_c = try evalAllSummary(&champ, gpa, vas, branch_name);
    try champ.saveCkpt(io, out_ckpt);

    var rnd = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, seed_base + 60);
    defer rnd.deinit(gpa);
    try trainMulti(&rnd, gpa, trs, 1500, seed_base + 61, 3.0e-3);
    const avg_r = try evalAllSummary(&rnd, gpa, vas, "RAND-1500");
    std.debug.print("  >>> {s} VERDICT: MEIOSIS={d:.4} vs RANDOM-1500={d:.4} (LIFT=+{d:.4} BPB)\n\n", .{
        branch_name, avg_c, avg_r, avg_r - avg_c,
    });
    return champ;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var mode_asym_poly = false;
    var mode_asym_rand = false;
    var mode_t1_ab = false;
    var mode_t1_cd = false;
    var mode_t2_poly = false;
    var mode_t2_rand = false;
    var gen_ckpt: ?[]const u8 = null;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--asymptotic-poly")) mode_asym_poly = true;
        if (std.mem.eql(u8, arg, "--asymptotic-rand")) mode_asym_rand = true;
        if (std.mem.eql(u8, arg, "--tier1-ab")) mode_t1_ab = true;
        if (std.mem.eql(u8, arg, "--tier1-cd")) mode_t1_cd = true;
        if (std.mem.eql(u8, arg, "--tier2-poly")) mode_t2_poly = true;
        if (std.mem.eql(u8, arg, "--tier2-rand")) mode_t2_rand = true;
        if (std.mem.eql(u8, arg, "--gen")) gen_ckpt = args_it.next();
    }

    if (gen_ckpt) |ckpt| {
        var mod = try hxh.HxhModel.loadCkpt(gpa, io, ckpt, true);
        defer mod.deinit(gpa);
        const prompts = [_]struct { tag: []const u8, text: []const u8 }{
            .{ .tag = "C CODE", .text = "static int compute_sum(const int *arr, int n) {\n    int s = 0;\n    for (" },
            .{ .tag = "PROSE ", .text = "The history of Unix operating systems began in 1969 when " },
            .{ .tag = "RUST  ", .text = "pub fn find_max(slice: &[u32]) -> Option<u32> {\n    let mut " },
            .{ .tag = "LISP  ", .text = "(defun factorial (n)\n  (if (<= n 1)\n      " },
        };
        const h_st = try gpa.alloc(f32, mod.L * mod.M * mod.D);
        defer gpa.free(h_st);
        var logits: [256]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();
        std.debug.print("========================================================================\n", .{});
        std.debug.print("GENERATION SAMPLE: {s} (D={d} L={d} M={d}, T=0.5)\n", .{ ckpt, mod.D, mod.L, mod.M });
        std.debug.print("========================================================================\n", .{});
        for (prompts) |p| {
            @memset(h_st, 0.0);
            for (p.text) |b| try mod.stepByte(gpa, h_st, b, &logits);
            std.debug.print("\n--- [{s}] ---\n{s}", .{ p.tag, p.text });
            for (0..140) |_| {
                var max_l = logits[0];
                for (logits[1..]) |v| if (v > max_l) {
                    max_l = v;
                };
                var probs: [256]f64 = undefined;
                var sum_p: f64 = 0.0;
                for (0..256) |i| {
                    probs[i] = @exp(@as(f64, logits[i] - max_l) / 0.5);
                    sum_p += probs[i];
                }
                const r = rng.float(f64) * sum_p;
                var acc: f64 = 0.0;
                var next_b: u8 = ' ';
                for (0..256) |i| {
                    acc += probs[i];
                    if (acc >= r) {
                        next_b = @intCast(i);
                        break;
                    }
                }
                if (next_b == '\n' or next_b == '\t' or (next_b >= 32 and next_b <= 126)) {
                    std.debug.print("{c}", .{next_b});
                } else {
                    std.debug.print(".", .{});
                }
                try mod.stepByte(gpa, h_st, next_b, &logits);
            }
            std.debug.print("\n", .{});
        }
        return;
    }

    const names_32 = dev.NAMES_32;
    const data_paths_32 = dev.DATA_PATHS_32;
    const ckpt_c = [_][]const u8{
        "eval_data/branch_c/17_utzoo_usenet.v6ckpt",
        "eval_data/branch_c/18_golang.v6ckpt",
        "eval_data/branch_c/19_gpu_triton.v6ckpt",
        "eval_data/branch_c/20_perl_ocaml.v6ckpt",
        "eval_data/branch_c/21_riscv_rtl.v6ckpt",
        "eval_data/branch_c/22_sel4_verified.v6ckpt",
        "eval_data/branch_c/23_tex_pdp10.v6ckpt",
        "eval_data/branch_c/24_mesa_3d.v6ckpt",
    };
    const ckpt_d = [_][]const u8{
        "eval_data/branch_d/25_qemu_kvm.v6ckpt",
        "eval_data/branch_d/26_lua_tcc_vm.v6ckpt",
        "eval_data/branch_d/27_boot_fw.v6ckpt",
        "eval_data/branch_d/28_zfs_dtrace.v6ckpt",
        "eval_data/branch_d/29_sec_fuzz.v6ckpt",
        "eval_data/branch_d/30_xorg_alsa.v6ckpt",
        "eval_data/branch_d/31_multics_arpa.v6ckpt",
        "eval_data/branch_d/32_parc_alto.v6ckpt",
    };

    var raws: [32][]u8 = undefined;
    var trs: [32][]const u8 = undefined;
    var vas: [32][]const u8 = undefined;
    for (0..32) |i| {
        const f = try std.Io.Dir.cwd().openFile(io, data_paths_32[i], .{});
        defer f.close(io);
        raws[i] = try gpa.alloc(u8, 520 * 1024);
        var rb: [65536]u8 = undefined;
        var rdr = f.reader(io, &rb);
        try rdr.interface.readSliceAll(raws[i]);
        trs[i] = raws[i][0 .. 512 * 1024];
        vas[i] = raws[i][512 * 1024 .. 512 * 1024 + 2048];
    }
    defer for (0..32) |i| gpa.free(raws[i]);

    if (mode_asym_poly or mode_asym_rand) {
        const label = if (mode_asym_poly) "POLY128" else "RAND128";
        var mod = try hxh.HxhModel.initRandom(gpa, 128, 4, 16, 5000);
        defer mod.deinit(gpa);
        if (mode_asym_poly) {
            var champ_ab = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/haploid_16dom_grand_152kb.v6ckpt", true);
            defer champ_ab.deinit(gpa);
            var champ_cd = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/haploid_16dom_cd_152kb.v6ckpt", true);
            defer champ_cd.deinit(gpa);
            polyploidFuse(&champ_ab, &champ_cd, &mod);
        }

        const eval_steps = [_]usize{ 0, 1500, 3000, 6000, 9000, 12000 };
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[ASYMPTOTIC CURVE: {s}] 128xL4xM16 (1.1 MB) on ALL 32 DOMAINS (12k steps)\n", .{label});
        std.debug.print("========================================================================\n", .{});
        var prng = std.Random.DefaultPrng.init(5001);
        const rng = prng.random();
        var cur_step: usize = 0;
        for (eval_steps) |target_st| {
            while (cur_step < target_st) : (cur_step += 1) {
                @memset(mod.grad, 0.0);
                const src = trs[cur_step % trs.len];
                const off = rng.uintLessThan(usize, src.len - 130);
                _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
                const wf: f32 = if (cur_step < 100) @as(f32, @floatFromInt(cur_step + 1)) / 100.0 else 1.0;
                _ = mod.stepAdamW(2.5e-3 * wf, 0.01, 1.0);
            }
            var sum_bpb: f64 = 0.0;
            for (vas) |v| sum_bpb += try evalValBpb(&mod, gpa, v);
            const avg_bpb = sum_bpb / 32.0;
            std.debug.print("  [{s}] step={d:5} ({d:5.2} MB seen) | 32-DOM AVG = {d:.4} BPB\n", .{
                label, cur_step, @as(f64, @floatFromInt(cur_step * 128)) / 1.0e6, avg_bpb,
            });
        }
        const out_p = if (mode_asym_poly) "eval_data/polyploid_32dom_128l4_12k.v6ckpt" else "eval_data/rand_32dom_128l4_12k.v6ckpt";
        try mod.saveCkpt(io, out_p);
        std.debug.print("  Saved: {s}\n", .{out_p});
        return;
    }

    if (mode_t1_ab or mode_t1_cd) {
        const is_ab = mode_t1_ab;
        const p1 = if (is_ab) "eval_data/branch_a/haploid_8dom_optimal_152kb.v6ckpt" else "eval_data/branch_c/haploid_8dom_optimal_152kb.v6ckpt";
        const p2 = if (is_ab) "eval_data/branch_b/haploid_8dom_optimal_152kb.v6ckpt" else "eval_data/branch_d/haploid_8dom_optimal_152kb.v6ckpt";
        const out_p = if (is_ab) "eval_data/poly_ab_128l4.v6ckpt" else "eval_data/poly_cd_128l4.v6ckpt";
        const lbl = if (is_ab) "TIER1-AB-128L4" else "TIER1-CD-128L4";
        const tr_sub = if (is_ab) trs[0..16] else trs[16..32];
        const va_sub = if (is_ab) vas[0..16] else vas[16..32];

        var ma = try hxh.HxhModel.loadCkpt(gpa, io, p1, true);
        defer ma.deinit(gpa);
        var mb = try hxh.HxhModel.loadCkpt(gpa, io, p2, true);
        defer mb.deinit(gpa);
        var m128 = try hxh.HxhModel.initRandom(gpa, 128, 4, 16, if (is_ab) 6100 else 6200);
        defer m128.deinit(gpa);
        polyploidFuse(&ma, &mb, &m128);
        _ = try evalAllSummary(&m128, gpa, va_sub, lbl);
        try trainMulti(&m128, gpa, tr_sub, 3000, if (is_ab) 6101 else 6201, 2.5e-3);
        _ = try evalAllSummary(&m128, gpa, va_sub, lbl);
        try m128.saveCkpt(io, out_p);
        std.debug.print("  Saved: {s}\n", .{out_p});
        return;
    }

    if (mode_t2_poly or mode_t2_rand) {
        const label = if (mode_t2_poly) "POLY256" else "RAND256";
        var mod = try hxh.HxhModel.initRandom(gpa, 256, 8, 32, 7000);
        defer mod.deinit(gpa);
        if (mode_t2_poly) {
            var mab = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/poly_ab_128l4.v6ckpt", true);
            defer mab.deinit(gpa);
            var mcd = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/poly_cd_128l4.v6ckpt", true);
            defer mcd.deinit(gpa);
            polyploidFuse(&mab, &mcd, &mod);
        }

        const eval_steps = [_]usize{ 0, 500, 1500, 3000 };
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[TIER-2 POLYPLOID: {s}] 256xL8xM32 (~2.2M params, 8.8 MB) ALL 32 DOMAINS\n", .{label});
        std.debug.print("========================================================================\n", .{});
        var prng = std.Random.DefaultPrng.init(7001);
        const rng = prng.random();
        var cur_step: usize = 0;
        for (eval_steps) |target_st| {
            while (cur_step < target_st) : (cur_step += 1) {
                @memset(mod.grad, 0.0);
                const src = trs[cur_step % trs.len];
                const off = rng.uintLessThan(usize, src.len - 130);
                _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
                const wf: f32 = if (cur_step < 100) @as(f32, @floatFromInt(cur_step + 1)) / 100.0 else 1.0;
                _ = mod.stepAdamW(1.5e-3 * wf, 0.01, 1.0);
            }
            var sum_bpb: f64 = 0.0;
            for (vas) |v| sum_bpb += try evalValBpb(&mod, gpa, v);
            const avg_bpb = sum_bpb / 32.0;
            std.debug.print("  [{s}] step={d:5} ({d:5.2} MB seen) | 32-DOM AVG = {d:.4} BPB\n", .{
                label, cur_step, @as(f64, @floatFromInt(cur_step * 128)) / 1.0e6, avg_bpb,
            });
        }
        const out_p = if (mode_t2_poly) "eval_data/polyploid_32dom_256l8_3k.v6ckpt" else "eval_data/rand_32dom_256l8_3k.v6ckpt";
        try mod.saveCkpt(io, out_p);
        std.debug.print("  Saved: {s}\n", .{out_p});
        return;
    }

    // 1. Build Optimal Branch C & Branch D Champions (152.5 KB each)
    var champ_c = try buildOptimalBranch(
        gpa, io, "BRANCH-C", names_32[16..24], trs[16..24], vas[16..24], &ckpt_c,
        "eval_data/branch_c/haploid_8dom_optimal_152kb.v6ckpt", 1000,
    );
    defer champ_c.deinit(gpa);

    var champ_d = try buildOptimalBranch(
        gpa, io, "BRANCH-D", names_32[24..32], trs[24..32], vas[24..32], &ckpt_d,
        "eval_data/branch_d/haploid_8dom_optimal_152kb.v6ckpt", 2000,
    );
    defer champ_d.deinit(gpa);

    // 2. Gen-4 CD 16-Domain Haploid Champion (152.5 KB)
    std.debug.print("========================================================================\n", .{});
    std.debug.print("[GEN-4 CD HAPLOID] Branch-C (+) Branch-D -> 16-Domain 152.5 KB Champion\n", .{});
    std.debug.print("========================================================================\n", .{});
    var champ_cd = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 3000);
    defer champ_cd.deinit(gpa);
    try meiosisSplice(&champ_c, &champ_d, &champ_cd, gpa);
    _ = try evalAllSummary(&champ_cd, gpa, vas[16..32], "CD-STEP0");
    try trainMulti(&champ_cd, gpa, trs[16..32], 2000, 3001, 3.0e-3);
    const avg_cd = try evalAllSummary(&champ_cd, gpa, vas[16..32], "CD-MEIOSIS-2000");
    try champ_cd.saveCkpt(io, "eval_data/haploid_16dom_cd_152kb.v6ckpt");

    var rnd_cd = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 3000);
    defer rnd_cd.deinit(gpa);
    try trainMulti(&rnd_cd, gpa, trs[16..32], 2000, 3001, 3.0e-3);
    const avg_rcd = try evalAllSummary(&rnd_cd, gpa, vas[16..32], "CD-RANDOM-2000");
    std.debug.print("  >>> CD 16-DOM VERDICT: MEIOSIS={d:.4} vs RANDOM={d:.4} (LIFT=+{d:.4} BPB)\n\n", .{
        avg_cd, avg_rcd, avg_rcd - avg_cd,
    });

    // 3. Gen-5 GRAND 32-DOMAIN ALTERNATION-OF-GENERATIONS SHOWDOWN!
    var champ_ab = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/haploid_16dom_grand_152kb.v6ckpt", true);
    defer champ_ab.deinit(gpa);

    std.debug.print("========================================================================\n", .{});
    std.debug.print("[GEN-5 GRAND 32-DOMAIN SHOWDOWN] HAPLOID 152KB vs POLYPLOID 128xL4 (1.1MB)\n", .{});
    std.debug.print("========================================================================\n", .{});
    _ = try evalAllSummary(&champ_ab, gpa, &vas, "AB-16-ONLY");
    _ = try evalAllSummary(&champ_cd, gpa, &vas, "CD-16-ONLY");

    // (A) 32-Domain Haploid Grand Champion (64xL2xM8, 152.5 KB)
    var hap32 = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 4000);
    defer hap32.deinit(gpa);
    try meiosisSplice(&champ_ab, &champ_cd, &hap32, gpa);
    _ = try evalAllSummary(&hap32, gpa, &vas, "HAP32-STEP0");
    try trainMulti(&hap32, gpa, &trs, 2400, 4001, 3.0e-3);
    const avg_hap32 = try evalAllSummary(&hap32, gpa, &vas, "HAP32-2400");
    try hap32.saveCkpt(io, "eval_data/haploid_32dom_grand_152kb.v6ckpt");

    // (B) 64xL2 Random Control (2400 steps)
    var r64 = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 4000);
    defer r64.deinit(gpa);
    try trainMulti(&r64, gpa, &trs, 2400, 4001, 3.0e-3);
    const avg_r64 = try evalAllSummary(&r64, gpa, &vas, "RAND64-2400");

    // (C) FIRST POLYPLOID JUMP: AB (64xL2) (+) CD (64xL2) -> 128xL4xM16 (~1.1 MB)!
    var poly32 = try hxh.HxhModel.initRandom(gpa, 128, 4, 16, 5000);
    defer poly32.deinit(gpa);
    polyploidFuse(&champ_ab, &champ_cd, &poly32);
    _ = try evalAllSummary(&poly32, gpa, &vas, "POLY128-STEP0");
    try trainMulti(&poly32, gpa, &trs, 1500, 5001, 2.5e-3);
    const avg_poly32 = try evalAllSummary(&poly32, gpa, &vas, "POLY128-1500");
    try poly32.saveCkpt(io, "eval_data/polyploid_32dom_128l4.v6ckpt");

    // (D) 128xL4 Random Control (matched 1500 steps)
    var r128_15 = try hxh.HxhModel.initRandom(gpa, 128, 4, 16, 5000);
    defer r128_15.deinit(gpa);
    try trainMulti(&r128_15, gpa, &trs, 1500, 5001, 2.5e-3);
    const avg_r128_15 = try evalAllSummary(&r128_15, gpa, &vas, "RAND128-1500");

    // (E) 128xL4 Random Control (2x compute = 3000 steps!)
    var r128_30 = try hxh.HxhModel.initRandom(gpa, 128, 4, 16, 5000);
    defer r128_30.deinit(gpa);
    try trainMulti(&r128_30, gpa, &trs, 3000, 5001, 2.5e-3);
    const avg_r128_30 = try evalAllSummary(&r128_30, gpa, &vas, "RAND128-3000");

    std.debug.print("\n========================================================================\n", .{});
    std.debug.print("32-DOMAIN ALTERNATION-OF-GENERATIONS FINAL VERDICT:\n", .{});
    std.debug.print("  [152.5 KB] HAPLOID-32   (2400 steps) : {d:.4} BPB (vs RAND64={d:.4}, lift=+{d:.4})\n", .{
        avg_hap32, avg_r64, avg_r64 - avg_hap32,
    });
    std.debug.print("  [  1.1 MB] POLYPLOID-32 (1500 steps) : {d:.4} BPB\n", .{avg_poly32});
    std.debug.print("  [  1.1 MB] RAND128      (1500 steps) : {d:.4} BPB (POLYPLOID LIFT = +{d:.4} BPB!)\n", .{
        avg_r128_15, avg_r128_15 - avg_poly32,
    });
    std.debug.print("  [  1.1 MB] RAND128      (3000 steps) : {d:.4} BPB (POLYPLOID LIFT = +{d:.4} BPB!)\n", .{
        avg_r128_30, avg_r128_30 - avg_poly32,
    });
    std.debug.print("========================================================================\n", .{});
}
