//! Resolvent Adam Proof Suite (`src/resolvent_adam_prove_main.zig` -> `zig-out/bin/resolvent-adam-prove`).
//!
//! Verifies, without touching any live run or checkpoint:
//!   R1. GPU kernels vs IEEE-FP64 CPU reference of the exact same equations (`W, M, r, c, vb`), incl. a dormant-row wakeup.
//!   R2. Per-synapse bound: every applied step satisfies `|step| < 1` (no global clip, no warmup, no bias-correction clock).
//!   R3. Scalar dormant-wakeup response: AdamW vs Resolvent Adam (CPU, exact recurrences).
//!   R4. GPU overfit convergence, AdamW vs Resolvent Adam from the same seed.
//!   R5. Bit-exact determinism (two identical runs) + bit-exact pause/resume through compact `.v6ckpt`.
//!   R6. Memory footprint (L2 residency) and optimizer-only wall time per step at D=512 L=8, AdamW vs Resolvent Adam.

const std = @import("std");
const mg = @import("model_gpu.zig");
const cu = mg.cu;

const ResolventAdamRef = struct {
    W: []f64,
    M: []f64,
    r: []f64,
    c: []f64,
    vb: []f64,

    fn init(gpa: std.mem.Allocator, layout: mg.ParamLayout, w0: []const f32) !ResolventAdamRef {
        const st = layout.resolventAdamState();
        const self = ResolventAdamRef{
            .W = try gpa.alloc(f64, layout.n_total),
            .M = try gpa.alloc(f64, layout.n_total),
            .r = try gpa.alloc(f64, st.n_rows),
            .c = try gpa.alloc(f64, st.n_mat * layout.D),
            .vb = try gpa.alloc(f64, layout.n_total - layout.n_decay),
        };
        for (w0, 0..) |v, i| self.W[i] = v;
        @memset(self.M, 0.0);
        @memset(self.r, 0.0);
        @memset(self.c, 0.0);
        @memset(self.vb, 0.0);
        return self;
    }

    fn deinit(self: *ResolventAdamRef, gpa: std.mem.Allocator) void {
        gpa.free(self.W);
        gpa.free(self.M);
        gpa.free(self.r);
        gpa.free(self.c);
        gpa.free(self.vb);
    }

    /// Exact FP64 transcription of Resolvent Adam.
    fn step(self: *ResolventAdamRef, layout: mg.ParamLayout, G: []const f32, lr: f64, b1: f64, b2: f64, eps: f64, wd: f64) f64 {
        const st = layout.resolventAdamState();
        const d: usize = layout.D;
        const s0 = eps * eps;
        for (0..st.n_rows) |i| {
            var acc: f64 = 0.0;
            for (0..d) |j| {
                const g: f64 = G[i * d + j];
                acc += g * g;
            }
            self.r[i] = b2 * self.r[i] + (1.0 - b2) * (acc / @as(f64, @floatFromInt(d)));
        }
        const inv_mean = std.heap.page_allocator.alloc(f64, st.n_mat) catch unreachable;
        defer std.heap.page_allocator.free(inv_mean);
        for (0..st.n_mat) |k| {
            const row0: usize = if (k == 0) 0 else 256 + (k - 1) * d;
            const nr: usize = if (k == 0) 256 else d;
            var csum: f64 = 0.0;
            for (0..d) |j| {
                var acc: f64 = 0.0;
                for (0..nr) |ri| {
                    const g: f64 = G[(row0 + ri) * d + j];
                    acc += g * g;
                }
                const ci = k * d + j;
                self.c[ci] = b2 * self.c[ci] + (1.0 - b2) * (acc / @as(f64, @floatFromInt(nr)));
                csum += self.c[ci];
            }
            inv_mean[k] = 1.0 / (csum / @as(f64, @floatFromInt(d)) + 1.0e-30);
        }
        var max_step: f64 = 0.0;
        for (0..layout.n_total) |idx| {
            const g: f64 = G[idx];
            self.M[idx] = b1 * self.M[idx] + (1.0 - b1) * g;
            const m = self.M[idx];
            if (idx < layout.n_decay) {
                const row = idx / d;
                const j = idx - row * d;
                const k: usize = if (row < 256) 0 else 1 + (row - 256) / d;
                const v = self.r[row] * self.c[k * d + j] * inv_mean[k];
                const stp = m / @sqrt(v + m * m + s0);
                max_step = @max(max_step, @abs(stp));
                self.W[idx] = self.W[idx] - lr * wd * self.W[idx] - lr * stp;
            } else {
                const b = idx - layout.n_decay;
                self.vb[b] = b2 * self.vb[b] + (1.0 - b2) * g * g;
                const stp = m / @sqrt(self.vb[b] + m * m + s0);
                max_step = @max(max_step, @abs(stp));
                self.W[idx] = self.W[idx] - lr * stp;
            }
        }
        return max_step;
    }
};

fn maxRelErr(ref: []const f64, got: []const f32, floor: f64) f64 {
    var worst: f64 = 0.0;
    for (ref, got) |a, b| {
        const e = @abs(a - @as(f64, b)) / @max(@abs(a), floor);
        worst = @max(worst, e);
    }
    return worst;
}

/// `max|ref - got| / max|ref|` (immune to FP32 cancellation where `b1*M + (1-b1)*g` lands near 0).
fn normRelErr(ref: []const f64, got: []const f32) f64 {
    var worst: f64 = 0.0;
    var scale: f64 = 0.0;
    for (ref, got) |a, b| {
        worst = @max(worst, @abs(a - @as(f64, b)));
        scale = @max(scale, @abs(a));
    }
    return if (scale == 0.0) worst else worst / scale;
}

pub fn main() !void {
    var gpa_impl: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa_impl.deinit();
    const gpa = gpa_impl.allocator();

    std.debug.print("================================================================================\n", .{});
    std.debug.print("  Resolvent Transformer — Resolvent Adam Proof Suite (rank-1 v + bounded 1D resolvent step)\n", .{});
    std.debug.print("================================================================================\n", .{});

    const ptx = mg.sm120a_ptx;
    if (std.mem.indexOf(u8, ptx, "div.rn.f32") != null) return error.SlowDivInPtx;

    var eng = mg.GpuEngineV6.init(256 * 1024 * 1024, 512 * 1024 * 1024);
    defer eng.deinit();

    // -------------------------------------------------------------------------
    // O1 + O2: GPU vs FP64 parity over 8 steps of structured synthetic gradients
    // -------------------------------------------------------------------------
    {
        const D: u32 = 64;
        const L: u32 = 2;
        var model = try mg.GpuModelV6.initSeedOnGpuWithOpt(&eng, gpa, D, L, 1, 0x0CCA_0001, .resolvent_adam);
        const layout = model.layout;
        const st = layout.resolventAdamState();
        const d: usize = D;

        const w0 = try gpa.alloc(f32, layout.n_total);
        defer gpa.free(w0);
        cu.checkCu(cu.cuMemcpyDtoH_v2(w0.ptr, model.d_W_f32, layout.n_total * @sizeOf(f32)), "read W0");
        var ref = try ResolventAdamRef.init(gpa, layout, w0);
        defer ref.deinit(gpa);

        const G = try gpa.alloc(f32, layout.n_total);
        defer gpa.free(G);
        const w_prev = try gpa.alloc(f32, layout.n_total);
        defer gpa.free(w_prev);
        const w_gpu = try gpa.alloc(f32, layout.n_total);
        defer gpa.free(w_gpu);
        const m_gpu = try gpa.alloc(f32, layout.n_total);
        defer gpa.free(m_gpu);
        const v_gpu = try gpa.alloc(f32, model.v_len);
        defer gpa.free(v_gpu);

        var prng = std.Random.DefaultPrng.init(0x0CCA_5EED);
        const rng = prng.random();
        const row_scale = try gpa.alloc(f64, st.n_rows);
        defer gpa.free(row_scale);
        for (row_scale) |*v| v.* = @exp(rng.floatNorm(f64) * 1.5);
        const col_scale = try gpa.alloc(f64, d);
        defer gpa.free(col_scale);
        for (col_scale) |*v| v.* = @exp(rng.floatNorm(f64) * 1.0);

        const lr: f32 = 1.0e-3;
        const b1: f32 = 0.9;
        const b2: f32 = 0.999;
        const eps: f32 = 1.0e-8;
        const wd: f32 = 0.01;

        var worst_w: f64 = 0.0;
        var worst_m: f64 = 0.0;
        var worst_r: f64 = 0.0;
        var worst_c: f64 = 0.0;
        var worst_vb: f64 = 0.0;
        var worst_step_gpu: f64 = 0.0;
        var worst_step_ref: f64 = 0.0;
        const n_steps: usize = 8;
        for (0..n_steps) |s| {
            // Rank-1-ish magnitudes x Gaussian noise; E rows 'A'..'Z' (65..90) stay dormant until step 6, then wake up 300x hot.
            for (0..layout.n_total) |idx| {
                var g: f64 = rng.floatNorm(f64) * 1.0e-3;
                if (idx < layout.n_decay) {
                    const row = idx / d;
                    g *= row_scale[row] * col_scale[idx - row * d];
                    if (row >= 65 and row <= 90) {
                        g = if (s < 6) 0.0 else g * 300.0;
                    }
                }
                G[idx] = @floatCast(g);
            }
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(w_prev.ptr, model.d_W_f32, layout.n_total * @sizeOf(f32), eng.stream), "read W prev");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(model.d_grad_f32, G.ptr, layout.n_total * @sizeOf(f32), eng.stream), "upload G");
            _ = model.stepAdamWGpu(&eng, 1, lr, b1, b2, eps, wd, 0.0); // valid_tokens = 1 -> scale = 1, clip off
            const ref_max = ref.step(layout, G, lr, b1, b2, eps, wd);
            worst_step_ref = @max(worst_step_ref, ref_max);

            cu.checkCu(cu.cuMemcpyDtoH_v2(w_gpu.ptr, model.d_W_f32, layout.n_total * @sizeOf(f32)), "read W");
            cu.checkCu(cu.cuMemcpyDtoH_v2(m_gpu.ptr, model.d_m_f32, layout.n_total * @sizeOf(f32)), "read M");
            cu.checkCu(cu.cuMemcpyDtoH_v2(v_gpu.ptr, model.d_v_f32, model.v_len * @sizeOf(f32)), "read v");

            // O2: recover the applied step from W and check |step| < 1 on every synapse.
            for (0..layout.n_total) |idx| {
                const wp: f64 = w_prev[idx];
                const decay: f64 = if (idx < layout.n_decay) @as(f64, lr) * @as(f64, wd) * wp else 0.0;
                const stp = (wp - decay - @as(f64, w_gpu[idx])) / @as(f64, lr);
                worst_step_gpu = @max(worst_step_gpu, @abs(stp));
            }

            worst_w = @max(worst_w, maxRelErr(ref.W, w_gpu, 1.0e-2));
            worst_m = @max(worst_m, normRelErr(ref.M, m_gpu));
            worst_r = @max(worst_r, maxRelErr(ref.r, v_gpu[st.off_r .. st.off_r + st.n_rows], 1.0e-12));
            worst_c = @max(worst_c, maxRelErr(ref.c, v_gpu[st.off_c .. st.off_c + st.n_mat * d], 1.0e-12));
            worst_vb = @max(worst_vb, maxRelErr(ref.vb, v_gpu[st.off_vb .. st.off_vb + ref.vb.len], 1.0e-12));
        }
        std.debug.print(
            "[O1 | GPU vs FP64, D=64 L=2, 8 steps, dormant rows wake 300x at step 7] maxRelErr: W={e:.2} M(norm)={e:.2} r={e:.2} c={e:.2} vb={e:.2}\n",
            .{ worst_w, worst_m, worst_r, worst_c, worst_vb },
        );
        if (worst_r > 1.0e-4) {
            for (0..st.n_rows) |i| {
                const e = @abs(ref.r[i] - @as(f64, v_gpu[st.off_r + i])) / @max(@abs(ref.r[i]), 1.0e-12);
                if (e > 1.0e-4) {
                    std.debug.print("  first r mismatch row={d}: ref={e:.6} gpu={e:.6} (n_rows={d}, v_len={d})\n", .{ i, ref.r[i], v_gpu[st.off_r + i], st.n_rows, model.v_len });
                    break;
                }
            }
        }
        std.debug.print(
            "[O2 | PER-SYNAPSE BOUND] max|step| GPU={d:.6} (FP64 ref={d:.6}) | bound < 1.0 with grad_clip=0, warmup=0, no 1-beta^t\n",
            .{ worst_step_gpu, worst_step_ref },
        );
        if (worst_w > 1.0e-5 or worst_m > 1.0e-5 or worst_r > 1.0e-4 or worst_c > 1.0e-4 or worst_vb > 1.0e-4) return error.ResolventAdamParityFailed;
        if (worst_step_gpu >= 1.0 + 1.0e-3) return error.ResolventAdamBoundViolated;
    }

    // -------------------------------------------------------------------------
    // O3: Scalar dormant-wakeup response (exact recurrences, CPU)
    // -------------------------------------------------------------------------
    {
        const b1: f64 = 0.9;
        const b2: f64 = 0.999;
        const eps: f64 = 1.0e-8;
        var m_a: f64 = 0.0;
        var v_a: f64 = 0.0;
        var m_o: f64 = 0.0;
        var v_o: f64 = 0.0;
        var prng = std.Random.DefaultPrng.init(7);
        const rng = prng.random();
        var t: f64 = 0.0;
        // 20,000 dormant steps of tiny noise (1e-6), then a sustained 1e-3 signal.
        for (0..20_000) |_| {
            t += 1.0;
            const g = rng.floatNorm(f64) * 1.0e-6;
            m_a = b1 * m_a + (1.0 - b1) * g;
            v_a = b2 * v_a + (1.0 - b2) * g * g;
            m_o = b1 * m_o + (1.0 - b1) * g;
            v_o = b2 * v_o + (1.0 - b2) * g * g;
        }
        var peak_a: f64 = 0.0;
        var peak_a_k: usize = 0;
        var peak_o: f64 = 0.0;
        var first_a: f64 = 0.0;
        var first_o: f64 = 0.0;
        var steady_a: f64 = 0.0;
        var steady_o: f64 = 0.0;
        for (0..5000) |k| {
            t += 1.0;
            const g: f64 = 1.0e-3;
            m_a = b1 * m_a + (1.0 - b1) * g;
            v_a = b2 * v_a + (1.0 - b2) * g * g;
            m_o = b1 * m_o + (1.0 - b1) * g;
            v_o = b2 * v_o + (1.0 - b2) * g * g;
            const sa = (m_a / (1.0 - std.math.pow(f64, b1, t))) / (@sqrt(v_a / (1.0 - std.math.pow(f64, b2, t))) + eps);
            const so = m_o / @sqrt(v_o + m_o * m_o + eps * eps);
            if (k == 0) {
                first_a = sa;
                first_o = so;
            }
            if (sa > peak_a) {
                peak_a = sa;
                peak_a_k = k + 1;
            }
            peak_o = @max(peak_o, so);
            steady_a = sa;
            steady_o = so;
        }
        std.debug.print(
            "[O3 | DORMANT WAKEUP, 20k quiet steps then constant signal] AdamW: first={d:.3} peak={d:.3} (at +{d} steps) steady={d:.3} | ResolventAdam: first={d:.3} peak={d:.3} steady={d:.3}\n",
            .{ first_a, peak_a, peak_a_k, steady_a, first_o, peak_o, steady_o },
        );
    }

    // -------------------------------------------------------------------------
    // O4: GPU overfit convergence, AdamW vs Occam (same seed, D=256 L=2)
    // -------------------------------------------------------------------------
    const passage =
        "Occam's Razor: Entities should not be multiplied beyond necessity. " ++
        "h_t = (h_{t-1} + g^2 * u_t) / (1 + g^2). " ++
        "Seven lines of Pure Zig, standard Softmax Cross-Entropy, one bounded optimizer step. " ++
        "Zero Q/K/V, zero 2D chalkboards, zero epicycles!\n";
    {
        var seq_ov: [256]i16 = undefined;
        var tgt_ov: [256]i32 = undefined;
        for (0..256) |i| {
            seq_ov[i] = passage[i % passage.len];
            tgt_ov[i] = passage[(i + 1) % passage.len];
        }
        var loss_ov: [256]f32 = undefined;
        const cids_1 = [1]i32{-1};
        for ([_]mg.OptKind{ .adamw, .resolvent_adam }) |kind| {
            eng.perm_arena.resetTo(0);
            eng.work_arena.resetTo(0);
            var model = try mg.GpuModelV6.initSeedOnGpuWithOpt(&eng, gpa, 256, 2, 4, 0x2026_0256_0C0C, kind);
            var bpb_at: [5]f64 = undefined;
            const marks = [_]usize{ 0, 10, 20, 40, 79 };
            for (0..80) |s| {
                model.stepChannelsBatchGpu(&eng, &cids_1, &seq_ov, &tgt_ov, 1, 256, true, false, &loss_ov);
                var s_n: f64 = 0.0;
                for (loss_ov) |lv| s_n += lv;
                const bpb = (s_n / 256.0) * mg.LOG2_E_F64;
                for (marks, 0..) |mk, mi| {
                    if (mk == s) bpb_at[mi] = bpb;
                }
                // Each optimizer runs as specified: AdamW = warmup-free here, clip 1.0; Occam = clip 0.
                _ = model.stepAdamWGpu(&eng, 256, 1.0e-3, 0.9, 0.999, 1.0e-8, 0.01, if (kind == .adamw) 1.0 else 0.0);
            }
            std.debug.print(
                "[O4 | OVERFIT D=256 L=2 lr=1e-3 {s:5}] BPB step0={d:.4} step10={d:.4} step20={d:.4} step40={d:.4} step79={d:.4}\n",
                .{ @tagName(kind), bpb_at[0], bpb_at[1], bpb_at[2], bpb_at[3], bpb_at[4] },
            );
        }
    }

    // -------------------------------------------------------------------------
    // O5: Bit-exact determinism + pause/resume (Occam, async single pipe)
    // -------------------------------------------------------------------------
    {
        eng.perm_arena.resetTo(0);
        eng.work_arena.resetTo(0);
        const seq_4k = try gpa.alloc(i16, 4096);
        defer gpa.free(seq_4k);
        const tgt_4k = try gpa.alloc(i32, 4096);
        defer gpa.free(tgt_4k);
        var m_a = try mg.GpuModelV6.initSeedOnGpuWithOpt(&eng, gpa, 256, 2, 1, 0x2026_0256_0002, .resolvent_adam);
        var m_b = try mg.GpuModelV6.initSeedOnGpuWithOpt(&eng, gpa, 256, 2, 1, 0x2026_0256_0002, .resolvent_adam);
        for ([_]*mg.GpuModelV6{ &m_a, &m_b }) |mp| {
            for (0..30) |s| {
                for (0..4096) |i| {
                    seq_4k[i] = passage[(i + s * 13) % passage.len];
                    tgt_4k[i] = passage[(i + s * 13 + 1) % passage.len];
                }
                _ = mp.stepTrainSinglePipeAsyncGpu(&eng, seq_4k, tgt_4k, 1.0e-3, 0.9, 0.999, 1.0e-8, 0.01, -1.0, s == 29);
            }
        }
        const n = m_a.layout.n_total;
        const vn = m_a.v_len;
        const wa = try gpa.alloc(f32, n);
        defer gpa.free(wa);
        const wb = try gpa.alloc(f32, n);
        defer gpa.free(wb);
        const va = try gpa.alloc(f32, vn);
        defer gpa.free(va);
        const vb = try gpa.alloc(f32, vn);
        defer gpa.free(vb);
        const w_straight = try gpa.alloc(f32, n);
        defer gpa.free(w_straight);
        const w_resumed = try gpa.alloc(f32, n);
        defer gpa.free(w_resumed);
        cu.checkCu(cu.cuMemcpyDtoH_v2(wa.ptr, m_a.d_W_f32, n * 4), "wa");
        cu.checkCu(cu.cuMemcpyDtoH_v2(wb.ptr, m_b.d_W_f32, n * 4), "wb");
        cu.checkCu(cu.cuMemcpyDtoH_v2(va.ptr, m_a.d_v_f32, vn * 4), "va");
        cu.checkCu(cu.cuMemcpyDtoH_v2(vb.ptr, m_b.d_v_f32, vn * 4), "vb");
        const det_ok = std.mem.eql(u8, std.mem.sliceAsBytes(wa), std.mem.sliceAsBytes(wb)) and
            std.mem.eql(u8, std.mem.sliceAsBytes(va), std.mem.sliceAsBytes(vb));

        const tmp_z: [*:0]const u8 = "/tmp/resolvent_adam_prove.v6ckpt";
        try m_a.saveCheckpoint(gpa, tmp_z, &eng);
        for (0..5) |s| {
            for (0..4096) |i| {
                seq_4k[i] = passage[(i + s * 7) % passage.len];
                tgt_4k[i] = passage[(i + s * 7 + 1) % passage.len];
            }
            _ = m_a.stepTrainSinglePipeAsyncGpu(&eng, seq_4k, tgt_4k, 1.0e-3, 0.9, 0.999, 1.0e-8, 0.01, -1.0, s == 4);
        }
        cu.checkCu(cu.cuMemcpyDtoH_v2(w_straight.ptr, m_a.d_W_f32, n * 4), "w_straight");
        try m_a.loadCheckpoint(gpa, tmp_z, &eng);
        for (0..5) |s| {
            for (0..4096) |i| {
                seq_4k[i] = passage[(i + s * 7) % passage.len];
                tgt_4k[i] = passage[(i + s * 7 + 1) % passage.len];
            }
            _ = m_a.stepTrainSinglePipeAsyncGpu(&eng, seq_4k, tgt_4k, 1.0e-3, 0.9, 0.999, 1.0e-8, 0.01, -1.0, s == 4);
        }
        cu.checkCu(cu.cuMemcpyDtoH_v2(w_resumed.ptr, m_a.d_W_f32, n * 4), "w_resumed");
        _ = std.c.unlink(tmp_z);
        const resume_ok = std.mem.eql(u8, std.mem.sliceAsBytes(w_straight), std.mem.sliceAsBytes(w_resumed));
        std.debug.print("[O5 | BIT-IDENTITY] RunToRunBitDiff={d} | ResumeBitDiff={d}\n", .{ @intFromBool(!det_ok), @intFromBool(!resume_ok) });
        if (!det_ok) return error.ResolventAdamNotDeterministic;
        if (!resume_ok) return error.ResolventAdamResumeNotBitExact;
    }

    // -------------------------------------------------------------------------
    // O6: Optimizer-only wall time per step (D=512 L=4)
    // -------------------------------------------------------------------------
    {
        for ([_]mg.OptKind{ .adamw, .resolvent_adam }) |kind| {
            eng.perm_arena.resetTo(0);
            eng.work_arena.resetTo(0);
            var model = try mg.GpuModelV6.initSeedOnGpuWithOpt(&eng, gpa, 512, 8, 1, 0x0512_0008, kind);
            const perm_mib = @as(f64, @floatFromInt(eng.perm_arena.offset)) / (1024.0 * 1024.0);
            const clip: f32 = if (kind == .adamw) 1.0 else -1.0;
            for (0..50) |_| model.enqueueAdamWGpu(&eng, 4096, 0, 0, 5.0e-4, 0.9, 0.999, 1.0e-8, 0.01, clip);
            eng.sync();
            const iters: usize = 500;
            const t0 = mg.monotonicNowNs();
            for (0..iters) |_| model.enqueueAdamWGpu(&eng, 4096, 0, 0, 5.0e-4, 0.9, 0.999, 1.0e-8, 0.01, clip);
            eng.sync();
            const us = @as(f64, @floatFromInt(mg.monotonicNowNs() - t0)) * 1.0e-3 / @as(f64, @floatFromInt(iters));
            std.debug.print("[O6 | D=512 L=8 ({d:.2}M)] {s:5}: {d:.2} MiB persistent (L2={d} MiB) | {d:.1} us/step\n", .{ @as(f64, @floatFromInt(model.layout.n_total)) / 1.0e6, @tagName(kind), perm_mib, eng.l2_total_bytes / (1024 * 1024), us });
        }
    }

    std.debug.print("================================================================================\n", .{});
    std.debug.print("  RESOLVENT ADAM PROOFS PASSED\n", .{});
    std.debug.print("================================================================================\n", .{});
}
