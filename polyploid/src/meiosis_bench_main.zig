//! Pure-CPU Fixed-Size Haploid Splicing (Meiosis) Benchmark (`src/meiosis_bench_main.zig`, 0 GPU).
//!
//! Tests H17: Merging two D=64 L=2 M=8 (39K) specialists into ONE same-size D=64 L=2 M=8 (39K) child
//! with ZERO size increase by splicing each parent's Top-50% most important SO(3) rotors & 2D slots:
//!   (1) Random Init 64xL2xM8
//!   (2) Naive 50/50 Weight Average 64xL2xM8
//!   (3) Haploid Meiosis Splice (Top-8 rotors A + Top-8 rotors B, Top-4 slots A + Top-4 slots B)

const std = @import("std");
const hxh = @import("hxh_engine.zig");
const dev = @import("dev_ops.zig");
const evalValBpb = dev.evalValBpb;
const meiosisSplice = dev.meiosisSplice;

fn runChild(
    mod: *hxh.HxhModel,
    gpa: std.mem.Allocator,
    label: []const u8,
    tr_a: []const u8,
    va_a: []const u8,
    tr_b: []const u8,
    va_b: []const u8,
    steps: usize,
) !void {
    const v0a = try evalValBpb(mod, gpa, va_a);
    const v0b = try evalValBpb(mod, gpa, va_b);
    std.debug.print("  [{s}] step=   0 | VAL_UNIX={d:.4} VAL_RUST={d:.4} (AVG={d:.4})\n", .{ label, v0a, v0b, 0.5 * (v0a + v0b) });

    var prng = std.Random.DefaultPrng.init(777);
    const rng = prng.random();
    for (0..steps) |st| {
        @memset(mod.grad, 0.0);
        const src = if ((st & 1) == 0) tr_a else tr_b;
        const off = rng.uintLessThan(usize, src.len - 130);
        _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
        const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
        _ = mod.stepAdamW(3.0e-3 * wf, 0.01, 1.0);
    }
    const v1a = try evalValBpb(mod, gpa, va_a);
    const v1b = try evalValBpb(mod, gpa, va_b);
    std.debug.print("  [{s}] step={d:4} | VAL_UNIX={d:.4} VAL_RUST={d:.4} (AVG={d:.4})\n", .{ label, steps, v1a, v1b, 0.5 * (v1a + v1b) });
}

fn trainMulti(mod: *hxh.HxhModel, gpa: std.mem.Allocator, streams: []const []const u8, steps: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..steps) |st| {
        @memset(mod.grad, 0.0);
        const src = streams[st % streams.len];
        const off = rng.uintLessThan(usize, src.len - 130);
        _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
        const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
        _ = mod.stepAdamW(3.0e-3 * wf, 0.01, 1.0);
    }
}

fn evalAllN(mod: *const hxh.HxhModel, gpa: std.mem.Allocator, names: []const []const u8, vals: []const []const u8, label: []const u8) !f64 {
    var sum: f64 = 0.0;
    std.debug.print("  [{s}] ", .{label});
    for (0..names.len) |i| {
        const b = try evalValBpb(mod, gpa, vals[i]);
        sum += b;
        std.debug.print("{s}={d:.2} ", .{ names[i], b });
    }
    const avg = sum / @as(f64, @floatFromInt(names.len));
    std.debug.print("| {d}-DOM AVG = {d:.4} BPB\n", .{ names.len, avg });
    return avg;
}

fn evalAll8(mod: *const hxh.HxhModel, gpa: std.mem.Allocator, names: []const []const u8, vals: []const []const u8, label: []const u8) !f64 {
    return evalAllN(mod, gpa, names[0..8], vals[0..8], label);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var do_tourney = false;
    var do_ablate = false;
    var do_opt_tree = false;
    var do_zero_shot = false;
    var use_branch_b = false;
    var do_grand_16 = false;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--tournament")) do_tourney = true;
        if (std.mem.eql(u8, arg, "--ablate-pairs")) do_ablate = true;
        if (std.mem.eql(u8, arg, "--optimal-tree")) do_opt_tree = true;
        if (std.mem.eql(u8, arg, "--zero-shot-cascade")) do_zero_shot = true;
        if (std.mem.eql(u8, arg, "--branch-b")) use_branch_b = true;
        if (std.mem.eql(u8, arg, "--grand-haploid-16")) do_grand_16 = true;
    }

    if (do_grand_16) {
        const root = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/";
        const names_16 = [_][]const u8{
            "GCC", "ASM", "UNIX", "RUST", "PY", "SQL", "MATH", "BOOK",
            "WIKI", "LISP", "LLVM", "PLN9", "CRYP", "NUMR", "IETF", "VLOG",
        };
        const data_paths_16 = [_][]const u8{
            root ++ "gcc/gcc_code.bin",
            root ++ "binutils_isa/binutils_isa_code.bin",
            root ++ "unix_bsd/unix_bsd_code.bin",
            root ++ "rust/rust_code.bin",
            root ++ "cpython_peps/cpython_peps_code.bin",
            root ++ "postgres/postgres_code.bin",
            root ++ "formal_proofs_metamath_coq/formal_proofs_metamath_coq_code.bin",
            root ++ "foundational_cs_books/foundational_cs_books_code.bin",
            "eval_data/enwik8",
            root ++ "lisp_scheme_emacs/lisp_scheme_emacs_code.bin",
            root ++ "llvm_clang/llvm_clang_code.bin",
            root ++ "plan9/plan9_code.bin",
            root ++ "crypto_wireguard/crypto_wireguard_code.bin",
            root ++ "numeric_lapack_nadigest/numeric_lapack_nadigest_code.bin",
            root ++ "ietf_net/ietf_net_code.bin",
            root ++ "verilator_eda/verilator_eda_code.bin",
        };
        const ckpt_paths_b = [_][]const u8{
            "eval_data/branch_b/09_enwik8_wiki.v6ckpt",
            "eval_data/branch_b/10_lisp_emacs.v6ckpt",
            "eval_data/branch_b/11_llvm_clang.v6ckpt",
            "eval_data/branch_b/12_plan9_os.v6ckpt",
            "eval_data/branch_b/13_crypto_wg.v6ckpt",
            "eval_data/branch_b/14_numeric_lapack.v6ckpt",
            "eval_data/branch_b/15_ietf_rfcs.v6ckpt",
            "eval_data/branch_b/16_verilator_eda.v6ckpt",
        };

        var raws: [16][]u8 = undefined;
        var trs: [16][]const u8 = undefined;
        var vas: [16][]const u8 = undefined;
        for (0..16) |i| {
            const f = try std.Io.Dir.cwd().openFile(io, data_paths_16[i], .{});
            defer f.close(io);
            raws[i] = try gpa.alloc(u8, 520 * 1024);
            var rb: [65536]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.interface.readSliceAll(raws[i]);
            trs[i] = raws[i][0 .. 512 * 1024];
            vas[i] = raws[i][512 * 1024 .. 512 * 1024 + 2048];
        }
        defer for (0..16) |i| gpa.free(raws[i]);

        var embs_b: [8]hxh.HxhModel = undefined;
        for (0..8) |i| embs_b[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_paths_b[i], true);
        defer for (0..8) |i| embs_b[i].deinit(gpa);

        const names_b = names_16[8..16];
        const trs_b = trs[8..16];
        const vas_b = vas[8..16];

        // Global-Optimal Gen-1 Matching for Branch B (+0.7922 BPB mean):
        // (CRYP=4, NUMR=5), (PLN9=3, IETF=6), (LISP=1, LLVM=2), (WIKI=0, VLOG=7)
        const opt_pairs_b = [4][2]usize{ .{ 4, 5 }, .{ 3, 6 }, .{ 1, 2 }, .{ 0, 7 } };
        const g1_names_b = [4][]const u8{ "CRYP+NUMR", "PLN9+IETF", "LISP+LLVM", "WIKI+VLOG" };
        var g1_b: [4]hxh.HxhModel = undefined;
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[BRANCH-B OPTIMAL HAPLOID TREE] Gen-1 (+0.7922) -> Gen-2 -> Branch-B 152KB\n", .{});
        std.debug.print("========================================================================\n", .{});
        for (0..4) |p| {
            const a = opt_pairs_b[p][0];
            const b = opt_pairs_b[p][1];
            g1_b[p] = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 110 + p);
            try meiosisSplice(&embs_b[a], &embs_b[b], &g1_b[p], gpa);
            const ptr = [_][]const u8{ trs_b[a], trs_b[b] };
            try trainMulti(&g1_b[p], gpa, &ptr, 800, 210 + p);
            const avg = 0.5 * (try evalValBpb(&g1_b[p], gpa, vas_b[a]) + try evalValBpb(&g1_b[p], gpa, vas_b[b]));
            std.debug.print("  Gen-1 [{s:9}] 2-dom AVG = {d:.4} BPB\n", .{ g1_names_b[p], avg });
        }
        defer for (0..4) |p| g1_b[p].deinit(gpa);

        std.debug.print("\n--- Ablating All 6 Branch-B Gen-2 Offspring Pairs ---\n", .{});
        const G2Res = struct { i: usize, j: usize, mei: f64, rnd: f64, lift: f64 };
        var g2_res: [6]G2Res = undefined;
        var gidx: usize = 0;
        for (0..4) |i| {
            for (i + 1..4) |j| {
                const qtr = [_][]const u8{ trs_b[opt_pairs_b[i][0]], trs_b[opt_pairs_b[i][1]], trs_b[opt_pairs_b[j][0]], trs_b[opt_pairs_b[j][1]] };
                const qva = [_][]const u8{ vas_b[opt_pairs_b[i][0]], vas_b[opt_pairs_b[i][1]], vas_b[opt_pairs_b[j][0]], vas_b[opt_pairs_b[j][1]] };
                var mm = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 310 + gidx);
                defer mm.deinit(gpa);
                try meiosisSplice(&g1_b[i], &g1_b[j], &mm, gpa);
                try trainMulti(&mm, gpa, &qtr, 600, 410 + gidx);
                var sm: f64 = 0.0;
                for (qva) |v| sm += try evalValBpb(&mm, gpa, v);
                sm /= 4.0;

                var mr = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 310 + gidx);
                defer mr.deinit(gpa);
                try trainMulti(&mr, gpa, &qtr, 600, 410 + gidx);
                var sr: f64 = 0.0;
                for (qva) |v| sr += try evalValBpb(&mr, gpa, v);
                sr /= 4.0;

                g2_res[gidx] = .{ .i = i, .j = j, .mei = sm, .rnd = sr, .lift = sr - sm };
                std.debug.print("  ({s:9}) (+) ({s:9}) | MEIOSIS={d:.4} vs RANDOM={d:.4} | LIFT=+{d:.4} BPB\n", .{
                    g1_names_b[i], g1_names_b[j], sm, sr, sr - sm,
                });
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
        std.debug.print("\n>>> OPTIMAL BRANCH-B GEN-2: ({s} + {s}) AND ({s} + {s})\n", .{
            g1_names_b[p0a], g1_names_b[p0b], g1_names_b[p1a], g1_names_b[p1b],
        });

        var r2a = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 711);
        defer r2a.deinit(gpa);
        try meiosisSplice(&g1_b[p0a], &g1_b[p0b], &r2a, gpa);
        const qtr_a = [_][]const u8{ trs_b[opt_pairs_b[p0a][0]], trs_b[opt_pairs_b[p0a][1]], trs_b[opt_pairs_b[p0b][0]], trs_b[opt_pairs_b[p0b][1]] };
        try trainMulti(&r2a, gpa, &qtr_a, 1000, 711);

        var r2b = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 712);
        defer r2b.deinit(gpa);
        try meiosisSplice(&g1_b[p1a], &g1_b[p1b], &r2b, gpa);
        const qtr_b = [_][]const u8{ trs_b[opt_pairs_b[p1a][0]], trs_b[opt_pairs_b[p1a][1]], trs_b[opt_pairs_b[p1b][0]], trs_b[opt_pairs_b[p1b][1]] };
        try trainMulti(&r2b, gpa, &qtr_b, 1000, 712);

        // Gen-3: Branch-B 8-Domain Champion (152.5 KB)
        var champ_b = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 510);
        defer champ_b.deinit(gpa);
        try meiosisSplice(&r2a, &r2b, &champ_b, gpa);
        _ = try evalAll8(&champ_b, gpa, names_b, vas_b, "BR-B-STEP0    ");
        try trainMulti(&champ_b, gpa, trs_b, 1500, 610);
        const avg_b = try evalAll8(&champ_b, gpa, names_b, vas_b, "BR-B-MEIOSIS  ");
        try champ_b.saveCkpt(io, "eval_data/branch_b/haploid_8dom_optimal_152kb.v6ckpt");

        var rnd_b = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 510);
        defer rnd_b.deinit(gpa);
        try trainMulti(&rnd_b, gpa, trs_b, 1500, 610);
        const avg_rb = try evalAll8(&rnd_b, gpa, names_b, vas_b, "BR-B-RAND1500 ");
        std.debug.print("BRANCH-B VERDICT: MEIOSIS={d:.4} vs RANDOM-1500={d:.4} (LIFT=+{d:.4} BPB)\n\n", .{
            avg_b, avg_rb, avg_rb - avg_b,
        });

        // ====================================================================
        // GEN-4 GRAND FINALE: 16 DOMAINS -> ONE 152.5 KB HAPLOID ORGANISM!
        // ====================================================================
        var champ_a = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/branch_a/haploid_8dom_optimal_152kb.v6ckpt", true);
        defer champ_a.deinit(gpa);

        std.debug.print("========================================================================\n", .{});
        std.debug.print("[GEN-4 GRAND HAPLOID FINALE] 16 DOMAINS -> ONE 64xL2xM8 (152.5 KB!)\n", .{});
        std.debug.print("========================================================================\n", .{});
        _ = try evalAllN(&champ_a, gpa, &names_16, &vas, "PARENT-A-ONLY ");
        _ = try evalAllN(&champ_b, gpa, &names_16, &vas, "PARENT-B-ONLY ");

        var grand = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 900);
        defer grand.deinit(gpa);
        try meiosisSplice(&champ_a, &champ_b, &grand, gpa);
        _ = try evalAllN(&grand, gpa, &names_16, &vas, "GRAND-STEP0   ");
        try trainMulti(&grand, gpa, &trs, 2000, 950);
        const avg_grand = try evalAllN(&grand, gpa, &names_16, &vas, "GRAND-MEIOSIS ");
        try grand.saveCkpt(io, "eval_data/haploid_16dom_grand_152kb.v6ckpt");

        var navg = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 900);
        defer navg.deinit(gpa);
        for (0..navg.W.len) |i| navg.W[i] = 0.5 * (champ_a.W[i] + champ_b.W[i]);
        try trainMulti(&navg, gpa, &trs, 2000, 950);
        const avg_navg = try evalAllN(&navg, gpa, &names_16, &vas, "NAIVE-AVG2000 ");

        var r2k = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 900);
        defer r2k.deinit(gpa);
        try trainMulti(&r2k, gpa, &trs, 2000, 950);
        const avg_r2k = try evalAllN(&r2k, gpa, &names_16, &vas, "RANDOM-2000   ");

        var r5k = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 900);
        defer r5k.deinit(gpa);
        try trainMulti(&r5k, gpa, &trs, 5000, 950);
        const avg_r5k = try evalAllN(&r5k, gpa, &names_16, &vas, "RANDOM-5000   ");

        std.debug.print("========================================================================\n", .{});
        std.debug.print("16-DOMAIN GRAND VERDICT (152.5 KB FIXED SIZE):\n", .{});
        std.debug.print("  HAPLOID GRAND (2000 steps) : {d:.4} BPB\n", .{avg_grand});
        std.debug.print("  NAIVE 50/50   (2000 steps) : {d:.4} BPB (delta={d:.4})\n", .{ avg_navg, avg_grand - avg_navg });
        std.debug.print("  RANDOM INIT   (2000 steps) : {d:.4} BPB (delta={d:.4})\n", .{ avg_r2k, avg_grand - avg_r2k });
        std.debug.print("  RANDOM INIT   (5000 steps) : {d:.4} BPB (delta={d:.4})\n", .{ avg_r5k, avg_grand - avg_r5k });
        std.debug.print("========================================================================\n", .{});
        return;
    }

    if (do_zero_shot) {
        const root = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/";
        const names = [_][]const u8{ "GCC", "ASM", "UNIX", "RUST", "PY", "SQL", "MATH", "BOOK" };
        const data_paths = [_][]const u8{
            root ++ "gcc/gcc_code.bin",
            root ++ "binutils_isa/binutils_isa_code.bin",
            root ++ "unix_bsd/unix_bsd_code.bin",
            root ++ "rust/rust_code.bin",
            root ++ "cpython_peps/cpython_peps_code.bin",
            root ++ "postgres/postgres_code.bin",
            root ++ "formal_proofs_metamath_coq/formal_proofs_metamath_coq_code.bin",
            root ++ "foundational_cs_books/foundational_cs_books_code.bin",
        };
        const ckpt_paths = [_][]const u8{
            "eval_data/branch_a/01_gcc_c.v6ckpt",
            "eval_data/branch_a/02_binutils_asm.v6ckpt",
            "eval_data/branch_a/03_unix_kernel.v6ckpt",
            "eval_data/branch_a/04_rust_modern.v6ckpt",
            "eval_data/branch_a/05_python_script.v6ckpt",
            "eval_data/branch_a/06_postgres_sql.v6ckpt",
            "eval_data/branch_a/07_metamath_proofs.v6ckpt",
            "eval_data/branch_a/08_cs_books.v6ckpt",
        };
        var raws: [8][]u8 = undefined;
        var trs: [8][]const u8 = undefined;
        var vas: [8][]const u8 = undefined;
        var embs: [8]hxh.HxhModel = undefined;
        for (0..8) |i| {
            const f = try std.Io.Dir.cwd().openFile(io, data_paths[i], .{});
            defer f.close(io);
            raws[i] = try gpa.alloc(u8, 520 * 1024);
            var rb: [65536]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.interface.readSliceAll(raws[i]);
            trs[i] = raws[i][0 .. 512 * 1024];
            vas[i] = raws[i][512 * 1024 .. 512 * 1024 + 2048];
            embs[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_paths[i], true);
        }
        defer for (0..8) |i| {
            gpa.free(raws[i]);
            embs[i].deinit(gpa);
        };

        // Exact same optimal topology: (UNIX+BOOK)+(ASM+SQL) and (PY+MATH)+(GCC+RUST), ZERO intermediate steps!
        const opt_pairs = [4][2]usize{ .{ 2, 7 }, .{ 4, 6 }, .{ 1, 5 }, .{ 0, 3 } };
        var g1: [4]hxh.HxhModel = undefined;
        for (0..4) |p| {
            g1[p] = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 100 + p);
            try meiosisSplice(&embs[opt_pairs[p][0]], &embs[opt_pairs[p][1]], &g1[p], gpa);
        }
        defer for (0..4) |p| g1[p].deinit(gpa);

        var r2a = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 701);
        defer r2a.deinit(gpa);
        try meiosisSplice(&g1[0], &g1[2], &r2a, gpa); // (UNIX+BOOK) + (ASM+SQL)

        var r2b = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 702);
        defer r2b.deinit(gpa);
        try meiosisSplice(&g1[1], &g1[3], &r2b, gpa); // (PY+MATH) + (GCC+RUST)

        var champ = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 500);
        defer champ.deinit(gpa);
        try meiosisSplice(&r2a, &r2b, &champ, gpa);
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[ZERO-SHOT INSTANT CASCADE] 8 -> 4 -> 2 -> 1 (0 intermediate steps!)\n", .{});
        std.debug.print("========================================================================\n", .{});
        _ = try evalAll8(&champ, gpa, &names, &vas, "ZERO-STEP0    ");
        try trainMulti(&champ, gpa, &trs, 1500, 600);
        const avg_zs = try evalAll8(&champ, gpa, &names, &vas, "ZERO-1500     ");
        std.debug.print("VERDICT: ZERO-SHOT={d:.4} vs MATURED=3.7590 (delta={d:.4}) | RANDOM-1500=3.9433\n", .{
            avg_zs, avg_zs - 3.7590,
        });
        return;
    }

    if (do_opt_tree) {
        const root = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/";
        const names = [_][]const u8{ "GCC", "ASM", "UNIX", "RUST", "PY", "SQL", "MATH", "BOOK" };
        const data_paths = [_][]const u8{
            root ++ "gcc/gcc_code.bin",
            root ++ "binutils_isa/binutils_isa_code.bin",
            root ++ "unix_bsd/unix_bsd_code.bin",
            root ++ "rust/rust_code.bin",
            root ++ "cpython_peps/cpython_peps_code.bin",
            root ++ "postgres/postgres_code.bin",
            root ++ "formal_proofs_metamath_coq/formal_proofs_metamath_coq_code.bin",
            root ++ "foundational_cs_books/foundational_cs_books_code.bin",
        };
        const ckpt_paths = [_][]const u8{
            "eval_data/branch_a/01_gcc_c.v6ckpt",
            "eval_data/branch_a/02_binutils_asm.v6ckpt",
            "eval_data/branch_a/03_unix_kernel.v6ckpt",
            "eval_data/branch_a/04_rust_modern.v6ckpt",
            "eval_data/branch_a/05_python_script.v6ckpt",
            "eval_data/branch_a/06_postgres_sql.v6ckpt",
            "eval_data/branch_a/07_metamath_proofs.v6ckpt",
            "eval_data/branch_a/08_cs_books.v6ckpt",
        };
        var raws: [8][]u8 = undefined;
        var trs: [8][]const u8 = undefined;
        var vas: [8][]const u8 = undefined;
        var embs: [8]hxh.HxhModel = undefined;
        for (0..8) |i| {
            const f = try std.Io.Dir.cwd().openFile(io, data_paths[i], .{});
            defer f.close(io);
            raws[i] = try gpa.alloc(u8, 520 * 1024);
            var rb: [65536]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.interface.readSliceAll(raws[i]);
            trs[i] = raws[i][0 .. 512 * 1024];
            vas[i] = raws[i][512 * 1024 .. 512 * 1024 + 2048];
            embs[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_paths[i], true);
        }
        defer for (0..8) |i| {
            gpa.free(raws[i]);
            embs[i].deinit(gpa);
        };

        // Optimal 4 Gen-1 pairs from 28-pair matrix: (UNIX=2, BOOK=7), (PY=4, MATH=6), (ASM=1, SQL=5), (GCC=0, RUST=3)
        const opt_pairs = [4][2]usize{ .{ 2, 7 }, .{ 4, 6 }, .{ 1, 5 }, .{ 0, 3 } };
        const g1_names = [4][]const u8{ "UNIX+BOOK", "PY+MATH", "ASM+SQL", "GCC+RUST" };
        var g1: [4]hxh.HxhModel = undefined;
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[OPTIMAL OUTBREEDING HAPLOID TREE] Gen-1 -> Ablate 6 Gen-2 -> Final 152KB\n", .{});
        std.debug.print("========================================================================\n", .{});
        for (0..4) |p| {
            const a = opt_pairs[p][0];
            const b = opt_pairs[p][1];
            g1[p] = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 100 + p);
            try meiosisSplice(&embs[a], &embs[b], &g1[p], gpa);
            const ptr = [_][]const u8{ trs[a], trs[b] };
            try trainMulti(&g1[p], gpa, &ptr, 800, 200 + p);
            const avg = 0.5 * (try evalValBpb(&g1[p], gpa, vas[a]) + try evalValBpb(&g1[p], gpa, vas[b]));
            std.debug.print("  Gen-1 [{s:9}] 2-dom AVG = {d:.4} BPB\n", .{ g1_names[p], avg });
        }
        defer for (0..4) |p| g1[p].deinit(gpa);

        // Ablate all 6 Gen-2 Haploid pairings of the 4 Gen-1 offspring!
        std.debug.print("\n--- Ablating All 6 Gen-2 Offspring Pairs (4-domain AVG vs Random) ---\n", .{});
        const G2Res = struct { i: usize, j: usize, mei: f64, rnd: f64, lift: f64 };
        var g2_res: [6]G2Res = undefined;
        var gidx: usize = 0;
        for (0..4) |i| {
            for (i + 1..4) |j| {
                const qtr = [_][]const u8{ trs[opt_pairs[i][0]], trs[opt_pairs[i][1]], trs[opt_pairs[j][0]], trs[opt_pairs[j][1]] };
                const qva = [_][]const u8{ vas[opt_pairs[i][0]], vas[opt_pairs[i][1]], vas[opt_pairs[j][0]], vas[opt_pairs[j][1]] };
                var mm = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 300 + gidx);
                defer mm.deinit(gpa);
                try meiosisSplice(&g1[i], &g1[j], &mm, gpa);
                try trainMulti(&mm, gpa, &qtr, 600, 400 + gidx);
                var sm: f64 = 0.0;
                for (qva) |v| sm += try evalValBpb(&mm, gpa, v);
                sm /= 4.0;

                var mr = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 300 + gidx);
                defer mr.deinit(gpa);
                try trainMulti(&mr, gpa, &qtr, 600, 400 + gidx);
                var sr: f64 = 0.0;
                for (qva) |v| sr += try evalValBpb(&mr, gpa, v);
                sr /= 4.0;

                g2_res[gidx] = .{ .i = i, .j = j, .mei = sm, .rnd = sr, .lift = sr - sm };
                std.debug.print("  ({s:9}) (+) ({s:9}) | MEIOSIS={d:.4} vs RANDOM={d:.4} | LIFT=+{d:.4} BPB\n", .{
                    g1_names[i], g1_names[j], sm, sr, sr - sm,
                });
                gidx += 1;
            }
        }
        std.mem.sort(G2Res, &g2_res, {}, struct {
            fn lessThan(_: void, a: G2Res, b: G2Res) bool {
                return a.lift > b.lift;
            }
        }.lessThan);

        // Pick top disjoint Gen-2 pair (g2_res[0] and its complement!)
        const p0a = g2_res[0].i;
        const p0b = g2_res[0].j;
        var p1a: usize = 99;
        var p1b: usize = 99;
        for (0..4) |k| {
            if (k != p0a and k != p0b) {
                if (p1a == 99) p1a = k else p1b = k;
            }
        }
        std.debug.print("\n>>> OPTIMAL GEN-2 PAIRING: ({s} + {s}) AND ({s} + {s})\n", .{
            g1_names[p0a], g1_names[p0b], g1_names[p1a], g1_names[p1b],
        });

        var r2a = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 701);
        defer r2a.deinit(gpa);
        try meiosisSplice(&g1[p0a], &g1[p0b], &r2a, gpa);
        const qtr_a = [_][]const u8{ trs[opt_pairs[p0a][0]], trs[opt_pairs[p0a][1]], trs[opt_pairs[p0b][0]], trs[opt_pairs[p0b][1]] };
        try trainMulti(&r2a, gpa, &qtr_a, 1000, 701);

        var r2b = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 702);
        defer r2b.deinit(gpa);
        try meiosisSplice(&g1[p1a], &g1[p1b], &r2b, gpa);
        const qtr_b = [_][]const u8{ trs[opt_pairs[p1a][0]], trs[opt_pairs[p1a][1]], trs[opt_pairs[p1b][0]], trs[opt_pairs[p1b][1]] };
        try trainMulti(&r2b, gpa, &qtr_b, 1000, 702);

        // Final Gen-3 Optimal 8-Domain Haploid Champion (152.5 KB!)
        var champ = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 500);
        defer champ.deinit(gpa);
        try meiosisSplice(&r2a, &r2b, &champ, gpa);
        _ = try evalAll8(&champ, gpa, &names, &vas, "OPT-STEP0     ");
        try trainMulti(&champ, gpa, &trs, 1500, 600);
        const avg_opt = try evalAll8(&champ, gpa, &names, &vas, "OPT-MEIOSIS   ");
        try champ.saveCkpt(io, "eval_data/branch_a/haploid_8dom_optimal_152kb.v6ckpt");
        std.debug.print("========================================================================\n", .{});
        std.debug.print("OPTIMAL TREE = {d:.4} BPB (vs Naive Tree 3.8858 | Random-1500 3.9433)\n", .{avg_opt});
        std.debug.print("========================================================================\n", .{});
        return;
    }

    if (do_ablate) {
        const root = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/";
        const names_a = [_][]const u8{ "GCC", "ASM", "UNIX", "RUST", "PY", "SQL", "MATH", "BOOK" };
        const data_paths_a = [_][]const u8{
            root ++ "gcc/gcc_code.bin",
            root ++ "binutils_isa/binutils_isa_code.bin",
            root ++ "unix_bsd/unix_bsd_code.bin",
            root ++ "rust/rust_code.bin",
            root ++ "cpython_peps/cpython_peps_code.bin",
            root ++ "postgres/postgres_code.bin",
            root ++ "formal_proofs_metamath_coq/formal_proofs_metamath_coq_code.bin",
            root ++ "foundational_cs_books/foundational_cs_books_code.bin",
        };
        const ckpt_paths_a = [_][]const u8{
            "eval_data/branch_a/01_gcc_c.v6ckpt",
            "eval_data/branch_a/02_binutils_asm.v6ckpt",
            "eval_data/branch_a/03_unix_kernel.v6ckpt",
            "eval_data/branch_a/04_rust_modern.v6ckpt",
            "eval_data/branch_a/05_python_script.v6ckpt",
            "eval_data/branch_a/06_postgres_sql.v6ckpt",
            "eval_data/branch_a/07_metamath_proofs.v6ckpt",
            "eval_data/branch_a/08_cs_books.v6ckpt",
        };

        const names_b = [_][]const u8{ "WIKI", "LISP", "LLVM", "PLN9", "CRYP", "NUMR", "IETF", "VLOG" };
        const data_paths_b = [_][]const u8{
            "eval_data/enwik8",
            root ++ "lisp_scheme_emacs/lisp_scheme_emacs_code.bin",
            root ++ "llvm_clang/llvm_clang_code.bin",
            root ++ "plan9/plan9_code.bin",
            root ++ "crypto_wireguard/crypto_wireguard_code.bin",
            root ++ "numeric_lapack_nadigest/numeric_lapack_nadigest_code.bin",
            root ++ "ietf_net/ietf_net_code.bin",
            root ++ "verilator_eda/verilator_eda_code.bin",
        };
        const ckpt_paths_b = [_][]const u8{
            "eval_data/branch_b/09_enwik8_wiki.v6ckpt",
            "eval_data/branch_b/10_lisp_emacs.v6ckpt",
            "eval_data/branch_b/11_llvm_clang.v6ckpt",
            "eval_data/branch_b/12_plan9_os.v6ckpt",
            "eval_data/branch_b/13_crypto_wg.v6ckpt",
            "eval_data/branch_b/14_numeric_lapack.v6ckpt",
            "eval_data/branch_b/15_ietf_rfcs.v6ckpt",
            "eval_data/branch_b/16_verilator_eda.v6ckpt",
        };

        const names = if (use_branch_b) names_b else names_a;
        const data_paths = if (use_branch_b) data_paths_b else data_paths_a;
        const ckpt_paths = if (use_branch_b) ckpt_paths_b else ckpt_paths_a;

        var raws: [8][]u8 = undefined;
        var trs: [8][]const u8 = undefined;
        var vas: [8][]const u8 = undefined;
        var embs: [8]hxh.HxhModel = undefined;
        for (0..8) |i| {
            const f = try std.Io.Dir.cwd().openFile(io, data_paths[i], .{});
            defer f.close(io);
            raws[i] = try gpa.alloc(u8, 520 * 1024);
            var rb: [65536]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.interface.readSliceAll(raws[i]);
            trs[i] = raws[i][0 .. 512 * 1024];
            vas[i] = raws[i][512 * 1024 .. 512 * 1024 + 2048];
            embs[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_paths[i], true);
        }
        defer for (0..8) |i| {
            gpa.free(raws[i]);
            embs[i].deinit(gpa);
        };

        const PairRes = struct { i: usize, j: usize, mei: f64, rnd: f64, lift: f64 };
        var res_list: [28]PairRes = undefined;
        var idx: usize = 0;
        for (0..8) |i| {
            for (i + 1..8) |j| {
                const pair_tr = [_][]const u8{ trs[i], trs[j] };
                var m_mei = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 777);
                defer m_mei.deinit(gpa);
                try meiosisSplice(&embs[i], &embs[j], &m_mei, gpa);
                try trainMulti(&m_mei, gpa, &pair_tr, 300, 888);
                const mei_avg = 0.5 * (try evalValBpb(&m_mei, gpa, vas[i]) + try evalValBpb(&m_mei, gpa, vas[j]));

                var m_rnd = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 777);
                defer m_rnd.deinit(gpa);
                try trainMulti(&m_rnd, gpa, &pair_tr, 300, 888);
                const rnd_avg = 0.5 * (try evalValBpb(&m_rnd, gpa, vas[i]) + try evalValBpb(&m_rnd, gpa, vas[j]));

                res_list[idx] = .{ .i = i, .j = j, .mei = mei_avg, .rnd = rnd_avg, .lift = rnd_avg - mei_avg };
                idx += 1;
            }
        }
        std.mem.sort(PairRes, &res_list, {}, struct {
            fn lessThan(_: void, a: PairRes, b: PairRes) bool {
                return a.lift > b.lift;
            }
        }.lessThan);

        std.debug.print("========================================================================\n", .{});
        std.debug.print("ALL 28 PAIRWISE HAPLOID COMPATIBILITY MATRIX (Sorted by Hybrid Vigor!)\n", .{});
        std.debug.print("========================================================================\n", .{});
        for (res_list, 0..) |pr, r| {
            std.debug.print("  #{d:2} {s:4} + {s:4} | MEIOSIS={d:.4} vs RANDOM={d:.4} | LIFT = +{d:.4} BPB\n", .{
                r + 1, names[pr.i], names[pr.j], pr.mei, pr.rnd, pr.lift,
            });
        }
        std.debug.print("\n>>> OPTIMAL GREEDY 4-PAIR GEN-1 MATCHING (Max Hybrid Vigor):\n", .{});
        var used: [8]bool = @splat(false);
        var sum_lift: f64 = 0.0;
        for (res_list) |pr| {
            if (!used[pr.i] and !used[pr.j]) {
                used[pr.i] = true;
                used[pr.j] = true;
                sum_lift += pr.lift;
                std.debug.print("  PAIR: {s:4} (+) {s:4} | MEIOSIS={d:.4} vs RANDOM={d:.4} (LIFT=+{d:.4} BPB)\n", .{
                    names[pr.i], names[pr.j], pr.mei, pr.rnd, pr.lift,
                });
            }
        }
        std.debug.print("  Mean Hybrid-Vigor Lift across Optimal 4 Pairs: +{d:.4} BPB\n", .{sum_lift / 4.0});
        return;
    }

    if (do_tourney) {
        const root = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/";
        const names = [_][]const u8{ "GCC", "ASM", "UNIX", "RUST", "PY", "SQL", "MATH", "BOOK" };
        const data_paths = [_][]const u8{
            root ++ "gcc/gcc_code.bin",
            root ++ "binutils_isa/binutils_isa_code.bin",
            root ++ "unix_bsd/unix_bsd_code.bin",
            root ++ "rust/rust_code.bin",
            root ++ "cpython_peps/cpython_peps_code.bin",
            root ++ "postgres/postgres_code.bin",
            root ++ "formal_proofs_metamath_coq/formal_proofs_metamath_coq_code.bin",
            root ++ "foundational_cs_books/foundational_cs_books_code.bin",
        };
        const ckpt_paths = [_][]const u8{
            "eval_data/branch_a/01_gcc_c.v6ckpt",
            "eval_data/branch_a/02_binutils_asm.v6ckpt",
            "eval_data/branch_a/03_unix_kernel.v6ckpt",
            "eval_data/branch_a/04_rust_modern.v6ckpt",
            "eval_data/branch_a/05_python_script.v6ckpt",
            "eval_data/branch_a/06_postgres_sql.v6ckpt",
            "eval_data/branch_a/07_metamath_proofs.v6ckpt",
            "eval_data/branch_a/08_cs_books.v6ckpt",
        };

        var raws: [8][]u8 = undefined;
        var trs: [8][]const u8 = undefined;
        var vas: [8][]const u8 = undefined;
        for (0..8) |i| {
            const f = try std.Io.Dir.cwd().openFile(io, data_paths[i], .{});
            defer f.close(io);
            raws[i] = try gpa.alloc(u8, 520 * 1024);
            var rb: [65536]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.interface.readSliceAll(raws[i]);
            trs[i] = raws[i][0 .. 512 * 1024];
            vas[i] = raws[i][512 * 1024 .. 512 * 1024 + 2048];
        }
        defer for (0..8) |i| gpa.free(raws[i]);

        std.debug.print("========================================================================\n", .{});
        std.debug.print("[8-DOMAIN HAPLOID MEIOSIS TOURNAMENT] 8 -> 4 -> 2 -> 1 (ALL 152.5 KB!)\n", .{});
        std.debug.print("========================================================================\n", .{});

        // Round 1: 8 -> 4
        var r1: [4]hxh.HxhModel = undefined;
        for (0..4) |p| {
            var pa = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_paths[2 * p], true);
            defer pa.deinit(gpa);
            var pb = try hxh.HxhModel.loadCkpt(gpa, io, ckpt_paths[2 * p + 1], true);
            defer pb.deinit(gpa);
            r1[p] = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 100 + p);
            try meiosisSplice(&pa, &pb, &r1[p], gpa);
            const pair_tr = [_][]const u8{ trs[2 * p], trs[2 * p + 1] };
            try trainMulti(&r1[p], gpa, &pair_tr, 800, 200 + p);
        }
        defer for (0..4) |p| r1[p].deinit(gpa);

        // Round 2: 4 -> 2
        var r2: [2]hxh.HxhModel = undefined;
        for (0..2) |q| {
            r2[q] = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 300 + q);
            try meiosisSplice(&r1[2 * q], &r1[2 * q + 1], &r2[q], gpa);
            const quad_tr = [_][]const u8{ trs[4 * q], trs[4 * q + 1], trs[4 * q + 2], trs[4 * q + 3] };
            try trainMulti(&r2[q], gpa, &quad_tr, 1000, 400 + q);
        }
        defer for (0..2) |q| r2[q].deinit(gpa);

        // Round 3: 2 -> 1 Final 8-Domain Haploid Champion (152.5 KB!)
        var champ = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 500);
        defer champ.deinit(gpa);
        try meiosisSplice(&r2[0], &r2[1], &champ, gpa);
        _ = try evalAll8(&champ, gpa, &names, &vas, "MEIOSIS-STEP0 ");
        try trainMulti(&champ, gpa, &trs, 1500, 600);
        const avg_champ = try evalAll8(&champ, gpa, &names, &vas, "MEIOSIS-1500  ");
        try champ.saveCkpt(io, "eval_data/branch_a/haploid_8dom_152kb_champ.v6ckpt");

        // Control 1: Random-Init 152.5 KB trained 1500 steps on all 8 domains
        var rand1 = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 500);
        defer rand1.deinit(gpa);
        try trainMulti(&rand1, gpa, &trs, 1500, 600);
        const avg_r1 = try evalAll8(&rand1, gpa, &names, &vas, "RANDOM-1500   ");

        // Control 2: Random-Init 152.5 KB trained 4000 steps (more than 2.5x steps!)
        var rand2 = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 500);
        defer rand2.deinit(gpa);
        try trainMulti(&rand2, gpa, &trs, 4000, 600);
        const avg_r2 = try evalAll8(&rand2, gpa, &names, &vas, "RANDOM-4000   ");

        std.debug.print("========================================================================\n", .{});
        std.debug.print("VERDICT (152.5 KB fixed size): MEIOSIS={d:.4} vs RANDOM-1500={d:.4} (delta={d:.4}) | RANDOM-4000={d:.4}\n", .{
            avg_champ, avg_r1, avg_champ - avg_r1, avg_r2,
        });
        std.debug.print("========================================================================\n", .{});
        return;
    }

    const fa = try std.Io.Dir.cwd().openFile(io, "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/unix_bsd/unix_bsd_code.bin", .{});
    defer fa.close(io);
    const raw_a = try gpa.alloc(u8, 520 * 1024);
    defer gpa.free(raw_a);
    var rb1: [65536]u8 = undefined;
    var r1 = fa.reader(io, &rb1);
    try r1.interface.readSliceAll(raw_a);

    const fb = try std.Io.Dir.cwd().openFile(io, "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/rust/rust_code.bin", .{});
    defer fb.close(io);
    const raw_b = try gpa.alloc(u8, 520 * 1024);
    defer gpa.free(raw_b);
    var rb2: [65536]u8 = undefined;
    var r2 = fb.reader(io, &rb2);
    try r2.interface.readSliceAll(raw_b);

    const tr_a = raw_a[0 .. 512 * 1024];
    const va_a = raw_a[512 * 1024 .. 512 * 1024 + 4096];
    const tr_b = raw_b[0 .. 512 * 1024];
    const va_b = raw_b[512 * 1024 .. 512 * 1024 + 4096];

    var pa = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/branch_a/03_unix_kernel.v6ckpt", true);
    defer pa.deinit(gpa);
    var pb = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/branch_a/04_rust_modern.v6ckpt", true);
    defer pb.deinit(gpa);

    std.debug.print("========================================================================\n", .{});
    std.debug.print("[H17] FIXED-SIZE HAPLOID MEIOSIS (64xL2 + 64xL2 -> SAME 64xL2, 152 KB!)\n", .{});
    std.debug.print("  Parent A (Unix): UNIX={d:.4} | RUST={d:.4}\n", .{ try evalValBpb(&pa, gpa, va_a), try evalValBpb(&pa, gpa, va_b) });
    std.debug.print("  Parent B (Rust): UNIX={d:.4} | RUST={d:.4}\n", .{ try evalValBpb(&pb, gpa, va_a), try evalValBpb(&pb, gpa, va_b) });
    std.debug.print("========================================================================\n", .{});

    // 1. Random Init Control (64xL2xM8)
    var m_rand = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 777);
    defer m_rand.deinit(gpa);
    try runChild(&m_rand, gpa, "RANDOM   ", tr_a, va_a, tr_b, va_b, 1000);

    // 2. Naive 50/50 Weight Average (64xL2xM8)
    var m_avg = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 777);
    defer m_avg.deinit(gpa);
    for (0..m_avg.W.len) |i| m_avg.W[i] = 0.5 * (pa.W[i] + pb.W[i]);
    try runChild(&m_avg, gpa, "NAIVE-AVG", tr_a, va_a, tr_b, va_b, 1000);

    // 3. Haploid Meiosis Splice (Top-50% A + Top-50% B -> same 64xL2xM8!)
    var m_mei = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 777);
    defer m_mei.deinit(gpa);
    try meiosisSplice(&pa, &pb, &m_mei, gpa);
    try runChild(&m_mei, gpa, "MEIOSIS  ", tr_a, va_a, tr_b, va_b, 1000);
}
