//! Pure-CPU Scientific Ablation Suite for Developmental Scaling Laws (`src/ablation_laws_main.zig`, 0 GPU).
//!
//! Tests 4 core levers to derive the exact optimal recipe:
//!   --lever3 : Zero-shot pairing predictor (Cross-BPB, Self-Hardness) vs ground-truth 28-pair Branch-B lifts
//!   --lever1 <scale> <boost> : Upper-layer wakeup on POLY256 (W_out noise scale & L4..L7 grad boost)
//!   --lever4 <mode> : POLY128 chronological B=1 vs B=4 Golden-Ratio Awake+Sleep (1 : phi^-1 : phi^-2 : phi^-3)
//!   --lever5 : Zero-shot instant Haploid cascade -> Polyploid 128xL4 vs matured Haploid -> Polyploid 128xL4

const std = @import("std");
const hxh = @import("hxh_engine.zig");
const dev = @import("dev_ops.zig");

const PHI_INV1 = dev.PHI_INV1;
const PHI_INV2 = dev.PHI_INV2;
const PHI_INV3 = dev.PHI_INV3;
const evalValBpb = dev.evalValBpb;
const meiosisSplice = dev.meiosisSplice;
const polyploidFuse = dev.polyploidFuse;
const muonStepMatrix = dev.muonStepMatrix;

fn spearmanCorr(x: []const f64, y: []const f64) f64 {
    const n = x.len;
    var rx: [28]f64 = undefined;
    var ry: [28]f64 = undefined;
    for (0..n) |i| {
        var r1: f64 = 0.0;
        var r2: f64 = 0.0;
        for (0..n) |j| {
            if (x[j] < x[i]) r1 += 1.0;
            if (y[j] < y[i]) r2 += 1.0;
        }
        rx[i] = r1;
        ry[i] = r2;
    }
    var mx: f64 = 0.0;
    var my: f64 = 0.0;
    for (0..n) |i| {
        mx += rx[i];
        my += ry[i];
    }
    mx /= @floatFromInt(n);
    my /= @floatFromInt(n);
    var num: f64 = 0.0;
    var dx: f64 = 0.0;
    var dy: f64 = 0.0;
    for (0..n) |i| {
        const a = rx[i] - mx;
        const b = ry[i] - my;
        num += a * b;
        dx += a * a;
        dy += b * b;
    }
    return num / @sqrt(dx * dy + 1e-12);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const data_paths_32 = dev.DATA_PATHS_32;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    const mode = args_it.next() orelse return error.MissingMode;

    // =========================================================================
    // LEVER 3: Zero-Shot Pairing Predictor vs Ground-Truth Branch-B 28 Pairs
    // =========================================================================
    if (std.mem.eql(u8, mode, "--lever3")) {
        const ckpts_b = [_][]const u8{
            "eval_data/branch_b/09_enwik8_wiki.v6ckpt",
            "eval_data/branch_b/10_lisp_emacs.v6ckpt",
            "eval_data/branch_b/11_llvm_clang.v6ckpt",
            "eval_data/branch_b/12_plan9_os.v6ckpt",
            "eval_data/branch_b/13_crypto_wg.v6ckpt",
            "eval_data/branch_b/14_numeric_lapack.v6ckpt",
            "eval_data/branch_b/15_ietf_rfcs.v6ckpt",
            "eval_data/branch_b/16_verilator_eda.v6ckpt",
        };
        // Ground-truth measured Branch-B lifts for pairs (i < j):
        const gt_mat = [8][8]f64{
            .{ 0, 0.3521, 0.4511, 0.2543, 0.6618, 1.2324, 0.4934, 0.3871 },
            .{ 0, 0, 0.5840, 0.3318, 0.3531, 1.2783, 0.6006, 0.3593 },
            .{ 0, 0, 0, 0.5333, 0.5649, 1.0206, 0.6855, 0.4979 },
            .{ 0, 0, 0, 0, 0.4402, 0.7058, 0.6036, 0.3277 },
            .{ 0, 0, 0, 0, 0, 1.5941, 0.6102, 0.6914 },
            .{ 0, 0, 0, 0, 0, 0, 1.4647, 1.1326 },
            .{ 0, 0, 0, 0, 0, 0, 0, 0.5911 },
            .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        };
        var vas: [8][]u8 = undefined;
        var embs: [8]hxh.HxhModel = undefined;
        for (0..8) |i| {
            const f = try std.Io.Dir.cwd().openFile(io, data_paths_32[8 + i], .{});
            defer f.close(io);
            const raw = try gpa.alloc(u8, 514 * 1024);
            defer gpa.free(raw);
            var rb: [65536]u8 = undefined;
            var rdr = f.reader(io, &rb);
            try rdr.interface.readSliceAll(raw);
            vas[i] = try gpa.alloc(u8, 2048);
            @memcpy(vas[i], raw[512 * 1024 .. 512 * 1024 + 2048]);
            embs[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpts_b[i], true);
        }
        defer for (0..8) |i| {
            gpa.free(vas[i]);
            embs[i].deinit(gpa);
        };

        var bpb_mat: [8][8]f64 = undefined;
        for (0..8) |i| {
            for (0..8) |j| bpb_mat[i][j] = try evalValBpb(&embs[i], gpa, vas[j]);
        }

        var gt: [28]f64 = undefined;
        var m_cross: [28]f64 = undefined; // BPB(A on B) + BPB(B on A)
        var m_self: [28]f64 = undefined; // BPB(A on A) + BPB(B on B)
        var m_kl: [28]f64 = undefined; // (BPB(A on B) - BPB(B on B)) + (BPB(B on A) - BPB(A on A))
        var idx: usize = 0;
        for (0..8) |i| {
            for (i + 1..8) |j| {
                gt[idx] = gt_mat[i][j];
                m_cross[idx] = bpb_mat[i][j] + bpb_mat[j][i];
                m_self[idx] = bpb_mat[i][i] + bpb_mat[j][j];
                m_kl[idx] = (bpb_mat[i][j] - bpb_mat[j][j]) + (bpb_mat[j][i] - bpb_mat[i][i]);
                idx += 1;
            }
        }
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[LEVER 3] ZERO-SHOT PAIRING PREDICTOR vs GROUND-TRUTH 28-PAIR LIFTS\n", .{});
        std.debug.print("========================================================================\n", .{});
        std.debug.print("  Spearman rho(Cross-BPB  = BPB(A->B)+BPB(B->A), True Lift) = {d:.4}\n", .{spearmanCorr(&m_cross, &gt)});
        std.debug.print("  Spearman rho(Self-Hard  = BPB(A->A)+BPB(B->B), True Lift) = {d:.4}\n", .{spearmanCorr(&m_self, &gt)});
        std.debug.print("  Spearman rho(Sym-KL     = Cross - Self,        True Lift) = {d:.4}\n", .{spearmanCorr(&m_kl, &gt)});
        return;
    }

    // Load all 32 streams for Levers 1, 4, 5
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

    // =========================================================================
    // RESOLVENT ADAM + OCCAM SCALING CURVE (--radam-curve <128|256> <occam|rand>)
    // Exact bounded resolvent step: m / sqrt(m^2 + v + sigma0^2) in (-1, +1)!
    // =========================================================================
    if (std.mem.eql(u8, mode, "--radam-curve")) {
        const sz_s = args_it.next() orelse "256";
        const kind = args_it.next() orelse "occam";
        const is_256 = std.mem.eql(u8, sz_s, "256");
        const is_occam = std.mem.eql(u8, kind, "occam");
        const D: usize = if (is_256) 256 else 128;
        const L: usize = if (is_256) 8 else 4;
        const M: usize = if (is_256) 32 else 16;

        var mod = try hxh.HxhModel.initRandom(gpa, D, L, M, if (is_256) 7000 else 5000);
        defer mod.deinit(gpa);
        if (is_occam) {
            const p1 = if (is_256) "eval_data/poly_ab_128l4.v6ckpt" else "eval_data/haploid_16dom_grand_152kb.v6ckpt";
            const p2 = if (is_256) "eval_data/poly_cd_128l4.v6ckpt" else "eval_data/haploid_16dom_cd_152kb.v6ckpt";
            var ma = try hxh.HxhModel.loadCkpt(gpa, io, p1, true);
            defer ma.deinit(gpa);
            var mb = try hxh.HxhModel.loadCkpt(gpa, io, p2, true);
            defer mb.deinit(gpa);
            polyploidFuse(&ma, &mb, &mod, 1.0);
        }

        const lr_mult = try gpa.alloc(f32, mod.W.len);
        defer gpa.free(lr_mult);
        @memset(lr_mult, 1.0);
        if (is_occam) {
            const emb_m: f32 = if (is_256) PHI_INV2 else PHI_INV1;
            @memset(lr_mult[0..mod.base_W_in], emb_m);
            for (0..L) |l| {
                const mult: f32 = if (is_256)
                    (if (l < 2) PHI_INV2 else if (l < 4) PHI_INV1 else 1.0)
                else
                    (if (l < 2) PHI_INV1 else 1.0);
                const win_rows: usize = if ((l & 1) == 0) 2 * D else mod.P;
                @memset(lr_mult[mod.offWIn(l) .. mod.offWIn(l) + win_rows * D], mult);
                @memset(lr_mult[mod.offWOut(l) .. mod.offWOut(l) + D * D], mult);
                @memset(lr_mult[mod.offBG(l) .. mod.offBG(l) + D], mult);
            }
        }

        const base_lr_peak: f32 = if (is_256) 1.5e-3 else 2.5e-3;
        const eval_steps_128 = [_]usize{ 0, 500, 1500, 3000 };
        const eval_steps_256 = [_]usize{ 0, 500, 1500 };
        const eval_steps: []const usize = if (is_256) &eval_steps_256 else &eval_steps_128;

        std.debug.print("========================================================================\n", .{});
        std.debug.print("[RESOLVENT ADAM: {s}-{s}] D={d} L={d} M={d} (ALL 32 DOMAINS)\n", .{ kind, sz_s, D, L, M });
        std.debug.print("========================================================================\n", .{});

        var prng = std.Random.DefaultPrng.init(if (is_256) 7001 else 5001);
        const rng = prng.random();
        var cur_step: usize = 0;
        for (eval_steps) |target_st| {
            while (cur_step < target_st) : (cur_step += 1) {
                @memset(mod.grad, 0.0);
                const src = trs[cur_step % trs.len];
                const off = rng.uintLessThan(usize, src.len - 130);
                _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
                const wf: f32 = if (cur_step < 100) @as(f32, @floatFromInt(cur_step + 1)) / 100.0 else 1.0;
                const lr = base_lr_peak * wf;

                var sq: f64 = 0.0;
                for (mod.grad) |g| sq += @as(f64, g) * @as(f64, g);
                const gnorm = @sqrt(sq);
                const clip: f32 = if (gnorm > 1.0) @floatCast(1.0 / gnorm) else 1.0;

                for (0..mod.W.len) |i| {
                    const g = mod.grad[i] * clip;
                    const m_new = 0.9 * mod.m_opt[i] + 0.1 * g;
                    const v_new = 0.999 * mod.v_opt[i] + 0.001 * g * g;
                    mod.m_opt[i] = m_new;
                    mod.v_opt[i] = v_new;
                    const step = m_new / @sqrt(m_new * m_new + v_new + 1.0e-8);
                    const lr_i = lr * lr_mult[i];
                    mod.W[i] = mod.W[i] * (1.0 - lr_i * 0.01) - lr_i * step;
                }
            }
            var sum_bpb: f64 = 0.0;
            for (vas) |v| sum_bpb += try evalValBpb(&mod, gpa, v);
            std.debug.print("  [RADAM-{s}-{s}] step={d:4} | 32-DOM AVG = {d:.4} BPB\n", .{ kind, sz_s, cur_step, sum_bpb / 32.0 });
        }
        if (is_256 and is_occam) try mod.saveCkpt(io, "eval_data/poly256_occam_radam_1500.v6ckpt");
        return;
    }

    // =========================================================================
    // RESOLVENT MUON + OCCAM SCALING CURVE (--muon-curve <128|256> <occam|rand>)
    // =========================================================================
    if (std.mem.eql(u8, mode, "--muon-curve")) {
        const sz_s = args_it.next() orelse "256";
        const kind = args_it.next() orelse "occam";
        const is_256 = std.mem.eql(u8, sz_s, "256");
        const is_occam = std.mem.eql(u8, kind, "occam");
        const D: usize = if (is_256) 256 else 128;
        const L: usize = if (is_256) 8 else 4;
        const M: usize = if (is_256) 32 else 16;

        var mod = try hxh.HxhModel.initRandom(gpa, D, L, M, if (is_256) 7000 else 5000);
        defer mod.deinit(gpa);
        if (is_occam) {
            const p1 = if (is_256) "eval_data/poly_ab_128l4.v6ckpt" else "eval_data/haploid_16dom_grand_152kb.v6ckpt";
            const p2 = if (is_256) "eval_data/poly_cd_128l4.v6ckpt" else "eval_data/haploid_16dom_cd_152kb.v6ckpt";
            var ma = try hxh.HxhModel.loadCkpt(gpa, io, p1, true);
            defer ma.deinit(gpa);
            var mb = try hxh.HxhModel.loadCkpt(gpa, io, p2, true);
            defer mb.deinit(gpa);
            polyploidFuse(&ma, &mb, &mod, 1.0); // Native 1/sqrt(2LD)
        }

        const max_r = 2 * D;
        const buf_X = try gpa.alloc(f32, max_r * D);
        defer gpa.free(buf_X);
        const buf_XB = try gpa.alloc(f32, max_r * D);
        defer gpa.free(buf_XB);
        const buf_A = try gpa.alloc(f32, D * D);
        defer gpa.free(buf_A);
        const buf_B = try gpa.alloc(f32, D * D);
        defer gpa.free(buf_B);

        const base_lr_peak: f32 = if (is_256) 1.5e-3 else 2.5e-3;
        const depth_div: f32 = @max(@as(f32, 1.0), @as(f32, @floatFromInt(L)) * 0.25);
        const eval_steps_128 = [_]usize{ 0, 500, 1500, 3000 };
        const eval_steps_256 = [_]usize{ 0, 500, 1500 };
        const eval_steps: []const usize = if (is_256) &eval_steps_256 else &eval_steps_128;

        std.debug.print("========================================================================\n", .{});
        std.debug.print("[RESOLVENT MUON: {s}-{s}] D={d} L={d} M={d} (ALL 32 DOMAINS)\n", .{ kind, sz_s, D, L, M });
        std.debug.print("========================================================================\n", .{});

        var prng = std.Random.DefaultPrng.init(if (is_256) 7001 else 5001);
        const rng = prng.random();
        var cur_step: usize = 0;
        for (eval_steps) |target_st| {
            while (cur_step < target_st) : (cur_step += 1) {
                @memset(mod.grad, 0.0);
                const src = trs[cur_step % trs.len];
                const off = rng.uintLessThan(usize, src.len - 130);
                _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
                const wf: f32 = if (cur_step < 100) @as(f32, @floatFromInt(cur_step + 1)) / 100.0 else 1.0;
                const lr = base_lr_peak * wf;

                var sq: f64 = 0.0;
                for (mod.grad) |g| sq += @as(f64, g) * @as(f64, g);
                const gnorm = @sqrt(sq);
                const clip: f32 = if (gnorm > 1.0) @floatCast(1.0 / gnorm) else 1.0;

                // 1. AdamW for E_in and b_g (with geometric aging for OCCAM)
                mod.adam_step += 1;
                const t_f = @as(f64, @floatFromInt(mod.adam_step));
                const bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.9, t_f)));
                const bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.999, t_f)));
                const emb_mult: f32 = if (!is_occam) 1.0 else if (is_256) PHI_INV2 else PHI_INV1;
                for (0..mod.base_W_in) |i| {
                    const g = mod.grad[i] * clip;
                    mod.m_opt[i] = 0.9 * mod.m_opt[i] + 0.1 * g;
                    mod.v_opt[i] = 0.999 * mod.v_opt[i] + 0.001 * g * g;
                    mod.W[i] -= (lr * emb_mult) * ((mod.m_opt[i] * bc1) / (@sqrt(mod.v_opt[i] * bc2) + 1.0e-8) + 0.01 * mod.W[i]);
                }
                for (0..L) |l| {
                    const mult: f32 = if (!is_occam) 1.0 else if (is_256)
                        (if (l < 2) PHI_INV2 else if (l < 4) PHI_INV1 else 1.0)
                    else
                        (if (l < 2) PHI_INV1 else 1.0);
                    const bgo = mod.offBG(l);
                    for (bgo .. bgo + D) |i| {
                        const g = mod.grad[i] * clip;
                        mod.m_opt[i] = 0.9 * mod.m_opt[i] + 0.1 * g;
                        mod.v_opt[i] = 0.999 * mod.v_opt[i] + 0.001 * g * g;
                        mod.W[i] -= (lr * mult) * ((mod.m_opt[i] * bc1) / (@sqrt(mod.v_opt[i] * bc2) + 1.0e-8) + 0.01 * mod.W[i]);
                    }
                    // 2. Resolvent Muon for W_in and W_out!
                    const is_1d = (l & 1) == 0;
                    const win_r: usize = if (is_1d) 2 * D else (D + 2 * M + 4);
                    const win_off = mod.offWIn(l);
                    const lr_m_in = (0.2 * @sqrt(@as(f32, @floatFromInt(@max(win_r, D)))) / depth_div) * (lr * mult);
                    muonStepMatrix(
                        mod.W[win_off .. win_off + win_r * D],
                        mod.grad[win_off .. win_off + win_r * D],
                        mod.m_opt[win_off .. win_off + win_r * D],
                        win_r, D, clip, lr_m_in, (lr * mult) * 0.01,
                        buf_X, buf_A, buf_B, buf_XB,
                    );
                    const wout_off = mod.offWOut(l);
                    const lr_m_out = (0.2 * @sqrt(@as(f32, @floatFromInt(D))) / depth_div) * (lr * mult);
                    muonStepMatrix(
                        mod.W[wout_off .. wout_off + D * D],
                        mod.grad[wout_off .. wout_off + D * D],
                        mod.m_opt[wout_off .. wout_off + D * D],
                        D, D, clip, lr_m_out, (lr * mult) * 0.01,
                        buf_X, buf_A, buf_B, buf_XB,
                    );
                }
            }
            var sum_bpb: f64 = 0.0;
            for (vas) |v| sum_bpb += try evalValBpb(&mod, gpa, v);
            std.debug.print("  [MUON-{s}-{s}] step={d:4} | 32-DOM AVG = {d:.4} BPB\n", .{ kind, sz_s, cur_step, sum_bpb / 32.0 });
        }
        if (is_256 and is_occam) try mod.saveCkpt(io, "eval_data/poly256_occam_muon_1500.v6ckpt");
        return;
    }

    // =========================================================================
    // OCCAM ZERO-MAGIC-NUMBER POLY256: Native 1/sqrt(2LD) + lr_l = lr * phi^(-age_l)
    // =========================================================================
    if (std.mem.eql(u8, mode, "--occam-poly256")) {
        var mab = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/poly_ab_128l4.v6ckpt", true);
        defer mab.deinit(gpa);
        var mcd = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/poly_cd_128l4.v6ckpt", true);
        defer mcd.deinit(gpa);
        var mod = try hxh.HxhModel.initRandom(gpa, 256, 8, 32, 7000);
        defer mod.deinit(gpa);
        // Zero magic numbers: leave fresh L4..L7 at native 1/sqrt(2*L*D) (scale = 1.0)!
        polyploidFuse(&mab, &mcd, &mod, 1.0);

        // Build per-parameter age multiplier: age(E, L0..L1)=2 -> phi^-2, age(L2..L3)=1 -> phi^-1, age(L4..L7)=0 -> 1.0
        const lr_mult = try gpa.alloc(f32, mod.W.len);
        defer gpa.free(lr_mult);
        @memset(lr_mult, 1.0);
        @memset(lr_mult[0..mod.base_W_in], PHI_INV2); // E_in: age 2
        for (0..mod.L) |l| {
            const mult: f32 = if (l < 2) PHI_INV2 else if (l < 4) PHI_INV1 else 1.0;
            const win_rows: usize = if ((l & 1) == 0) 2 * mod.D else mod.P;
            @memset(lr_mult[mod.offWIn(l) .. mod.offWIn(l) + win_rows * mod.D], mult);
            @memset(lr_mult[mod.offWOut(l) .. mod.offWOut(l) + mod.D * mod.D], mult);
            @memset(lr_mult[mod.offBG(l) .. mod.offBG(l) + mod.D], mult);
        }

        std.debug.print("========================================================================\n", .{});
        std.debug.print("[OCCAM ZERO-MAGIC POLY256] Native 1/sqrt(2LD) + lr_l = lr * phi^(-age_l)\n", .{});
        std.debug.print("========================================================================\n", .{});
        const eval_steps = [_]usize{ 0, 500, 1500, 3000 };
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
                const base_lr = 1.5e-3 * wf;
                // Exact AdamW with global clip 1.0 and per-layer geometric aging lr_l = lr * phi^(-age_l)
                var sq: f64 = 0.0;
                for (mod.grad) |g| sq += @as(f64, g) * @as(f64, g);
                const gnorm = @sqrt(sq);
                const clip: f32 = if (gnorm > 1.0) @floatCast(1.0 / gnorm) else 1.0;
                mod.adam_step += 1;
                const t_f = @as(f64, @floatFromInt(mod.adam_step));
                const bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.9, t_f)));
                const bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, 0.999, t_f)));
                for (0..mod.W.len) |i| {
                    const g = mod.grad[i] * clip;
                    mod.m_opt[i] = 0.9 * mod.m_opt[i] + 0.1 * g;
                    mod.v_opt[i] = 0.999 * mod.v_opt[i] + 0.001 * g * g;
                    const mh = mod.m_opt[i] * bc1;
                    const vh = mod.v_opt[i] * bc2;
                    const lr_i = base_lr * lr_mult[i];
                    mod.W[i] -= lr_i * (mh / (@sqrt(vh) + 1.0e-8) + 0.01 * mod.W[i]);
                }
            }
            var sum_bpb: f64 = 0.0;
            for (vas) |v| sum_bpb += try evalValBpb(&mod, gpa, v);
            std.debug.print("  [OCCAM256] step={d:4} | 32-DOM AVG = {d:.4} BPB\n", .{ cur_step, sum_bpb / 32.0 });
        }
        try mod.saveCkpt(io, "eval_data/poly256_occam_3k.v6ckpt");
        return;
    }

    // =========================================================================
    // LEVER 1: Upper-Layer Wakeup on POLY256 (W_out init scale + grad boost)
    // =========================================================================
    if (std.mem.eql(u8, mode, "--lever1")) {
        const scale = try std.fmt.parseFloat(f32, args_it.next() orelse "0.05");
        const boost = try std.fmt.parseFloat(f32, args_it.next() orelse "1.0");
        const out_p = args_it.next() orelse "eval_data/poly256_wakeup.v6ckpt";

        var mab = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/poly_ab_128l4.v6ckpt", true);
        defer mab.deinit(gpa);
        var mcd = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/poly_cd_128l4.v6ckpt", true);
        defer mcd.deinit(gpa);
        var mod = try hxh.HxhModel.initRandom(gpa, 256, 8, 32, 7000);
        defer mod.deinit(gpa);
        polyploidFuse(&mab, &mcd, &mod, scale);

        // Find offset in W where layer 4 starts for W_in and W_out (for grad boost)
        const D = mod.D;
        var l4_win_off = mod.base_W_in;
        for (0..4) |l| {
            const rows: usize = if ((l & 1) == 0) 2 * D else mod.P;
            l4_win_off += rows * D;
        }
        const l4_wout_off = mod.base_W_out + 4 * D * D;

        std.debug.print("[LEVER 1: W_out_scale={d:.3}, upper_grad_boost={d:.1}x]\n", .{ scale, boost });
        const eval_steps = [_]usize{ 0, 1500, 3000 };
        var prng = std.Random.DefaultPrng.init(7001);
        const rng = prng.random();
        var cur_step: usize = 0;
        for (eval_steps) |target_st| {
            while (cur_step < target_st) : (cur_step += 1) {
                @memset(mod.grad, 0.0);
                const src = trs[cur_step % trs.len];
                const off = rng.uintLessThan(usize, src.len - 130);
                _ = try mod.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
                if (boost != 1.0) {
                    for (mod.grad[l4_win_off..mod.base_W_out]) |*g| g.* *= boost;
                    for (mod.grad[l4_wout_off..mod.W.len]) |*g| g.* *= boost;
                }
                const wf: f32 = if (cur_step < 100) @as(f32, @floatFromInt(cur_step + 1)) / 100.0 else 1.0;
                _ = mod.stepAdamW(1.5e-3 * wf, 0.01, 1.0);
            }
            var sum_bpb: f64 = 0.0;
            for (vas) |v| sum_bpb += try evalValBpb(&mod, gpa, v);
            std.debug.print("  step={d:4} | 32-DOM AVG = {d:.4} BPB\n", .{ cur_step, sum_bpb / 32.0 });
        }
        try mod.saveCkpt(io, out_p);
        return;
    }

    // =========================================================================
    // LEVER 4: B=1 Chronological vs B=4 Golden-Ratio Sleep on POLY128
    // =========================================================================
    if (std.mem.eql(u8, mode, "--lever4")) {
        const sub = args_it.next() orelse "b1";
        const use_sleep = std.mem.eql(u8, sub, "b4");
        var champ_ab = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/haploid_16dom_grand_152kb.v6ckpt", true);
        defer champ_ab.deinit(gpa);
        var champ_cd = try hxh.HxhModel.loadCkpt(gpa, io, "eval_data/haploid_16dom_cd_152kb.v6ckpt", true);
        defer champ_cd.deinit(gpa);
        var mod = try hxh.HxhModel.initRandom(gpa, 128, 4, 16, 5000);
        defer mod.deinit(gpa);
        polyploidFuse(&champ_ab, &champ_cd, &mod, 0.05);

        // Strict chronological cursor across all 32 domains (interleaved chronological progression)
        // Equal total bytes budget: B=1 runs 4000 steps (512 KB), B=4 runs 1000 steps x 4 lanes = 512 KB!
        const total_steps: usize = if (use_sleep) 1000 else 4000;
        const Ripple = struct { dom: usize, off: usize, bpb: f64 };
        var ring: [4096]Ripple = undefined;
        var rlen: usize = 0;
        var prng = std.Random.DefaultPrng.init(8080);
        const rng = prng.random();
        const w_sum = 1.0 + PHI_INV1 + PHI_INV2 + PHI_INV3;

        for (0..total_steps) |st| {
            @memset(mod.grad, 0.0);
            const dom = st % 32;
            const pos = (st / 32) * 128;
            const awake_bpb = try mod.accumulateBackward(gpa, trs[dom][pos .. pos + 129], 1, null, 0.0, 0.2, if (use_sleep) 1.0 / w_sum else 1.0, true);
            if (rlen < ring.len) {
                ring[rlen] = .{ .dom = dom, .off = pos, .bpb = awake_bpb };
                rlen += 1;
            }
            if (use_sleep and rlen >= 8) {
                const weights = [_]f32{ PHI_INV1 / w_sum, PHI_INV2 / w_sum, PHI_INV3 / w_sum };
                const spans = [_]usize{ 64, 256, rlen };
                for (0..3) |li| {
                    const span = @min(spans[li], rlen);
                    const lo = rlen - span;
                    const a = ring[lo + rng.uintLessThan(usize, span)];
                    const b = ring[lo + rng.uintLessThan(usize, span)];
                    const pick = if (a.bpb >= b.bpb) a else b;
                    _ = try mod.accumulateBackward(gpa, trs[pick.dom][pick.off .. pick.off + 129], 1, null, 0.0, 0.2, weights[li], true);
                }
            }
            const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
            _ = mod.stepAdamW(2.5e-3 * wf, 0.01, 1.0);
        }
        var sum_bpb: f64 = 0.0;
        for (vas) |v| sum_bpb += try evalValBpb(&mod, gpa, v);
        std.debug.print("[LEVER 4: {s} | equal 512 KB byte-compute] 32-DOM AVG = {d:.4} BPB\n", .{ sub, sum_bpb / 32.0 });
        return;
    }

    // =========================================================================
    // LEVER 5: Zero-Shot Instant Haploid Cascade -> Polyploid 128xL4 (vs Matured)
    // =========================================================================
    if (std.mem.eql(u8, mode, "--lever5")) {
        const ckpts_a = [_][]const u8{
            "eval_data/branch_a/01_gcc_c.v6ckpt",        "eval_data/branch_a/02_binutils_asm.v6ckpt",
            "eval_data/branch_a/03_unix_kernel.v6ckpt",  "eval_data/branch_a/04_rust_modern.v6ckpt",
            "eval_data/branch_a/05_python_script.v6ckpt", "eval_data/branch_a/06_postgres_sql.v6ckpt",
            "eval_data/branch_a/07_metamath_proofs.v6ckpt", "eval_data/branch_a/08_cs_books.v6ckpt",
        };
        const ckpts_b = [_][]const u8{
            "eval_data/branch_b/09_enwik8_wiki.v6ckpt",   "eval_data/branch_b/10_lisp_emacs.v6ckpt",
            "eval_data/branch_b/11_llvm_clang.v6ckpt",    "eval_data/branch_b/12_plan9_os.v6ckpt",
            "eval_data/branch_b/13_crypto_wg.v6ckpt",     "eval_data/branch_b/14_numeric_lapack.v6ckpt",
            "eval_data/branch_b/15_ietf_rfcs.v6ckpt",     "eval_data/branch_b/16_verilator_eda.v6ckpt",
        };
        // Zero-shot cascade Branch A (0 intermediate steps!)
        var ea: [8]hxh.HxhModel = undefined;
        var eb: [8]hxh.HxhModel = undefined;
        for (0..8) |i| {
            ea[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpts_a[i], true);
            eb[i] = try hxh.HxhModel.loadCkpt(gpa, io, ckpts_b[i], true);
        }
        defer for (0..8) |i| {
            ea[i].deinit(gpa);
            eb[i].deinit(gpa);
        };

        const zsCascade = struct {
            fn run(embs: *[8]hxh.HxhModel, pairs: [4][2]usize, g: std.mem.Allocator) !hxh.HxhModel {
                var g1: [4]hxh.HxhModel = undefined;
                for (0..4) |p| {
                    g1[p] = try hxh.HxhModel.initRandom(g, 64, 2, 8, 10 + p);
                    try meiosisSplice(&embs[pairs[p][0]], &embs[pairs[p][1]], &g1[p], g);
                }
                defer for (0..4) |p| g1[p].deinit(g);
                var r2a = try hxh.HxhModel.initRandom(g, 64, 2, 8, 20);
                defer r2a.deinit(g);
                try meiosisSplice(&g1[0], &g1[2], &r2a, g);
                var r2b = try hxh.HxhModel.initRandom(g, 64, 2, 8, 21);
                defer r2b.deinit(g);
                try meiosisSplice(&g1[1], &g1[3], &r2b, g);
                var ch = try hxh.HxhModel.initRandom(g, 64, 2, 8, 22);
                try meiosisSplice(&r2a, &r2b, &ch, g);
                return ch;
            }
        }.run;

        var zs_a = try zsCascade(&ea, .{ .{ 2, 7 }, .{ 4, 6 }, .{ 1, 5 }, .{ 0, 3 } }, gpa);
        defer zs_a.deinit(gpa);
        var zs_b = try zsCascade(&eb, .{ .{ 4, 5 }, .{ 3, 6 }, .{ 1, 2 }, .{ 0, 7 } }, gpa);
        defer zs_b.deinit(gpa);

        var m128 = try hxh.HxhModel.initRandom(gpa, 128, 4, 16, 6100);
        defer m128.deinit(gpa);
        polyploidFuse(&zs_a, &zs_b, &m128, 0.0);

        var prng = std.Random.DefaultPrng.init(6101);
        const rng = prng.random();
        for (0..3000) |st| {
            @memset(m128.grad, 0.0);
            const src = trs[st % 16];
            const off = rng.uintLessThan(usize, src.len - 130);
            _ = try m128.accumulateBackward(gpa, src[off .. off + 129], 1, null, 0.0, 0.2, 1.0, true);
            const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
            _ = m128.stepAdamW(2.5e-3 * wf, 0.01, 1.0);
        }
        var sum_bpb: f64 = 0.0;
        for (vas[0..16]) |v| sum_bpb += try evalValBpb(&m128, gpa, v);
        std.debug.print("[LEVER 5: ZERO-SHOT HAPLOID -> POLY128 (0 intermediate steps!)] 16-DOM AVG = {d:.4} BPB (vs Matured TIER1-AB = 3.8242 BPB)\n", .{sum_bpb / 16.0});
        return;
    }
}
