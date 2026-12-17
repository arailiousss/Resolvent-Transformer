//! Pure-Zig RTX 5090 `sm_120a` Parallel 1,024/2,048-Embryo Evolutionary Arena
//! (`src/gpu_arena_main.zig`).
//!
//! Modes:
//!   --verify : Exact CPU vs GPU BPB parity + 1,024-embryo throughput benchmark on RTX 5090
//!   --evolve [--waves N] [--max-steps S] [--out-dir DIR] :
//!       Self-renewing 64-niche Darwinian Arena (1,024 living embryos = 16/niche):
//!         1. Hatch 1,024 Gen-0 specialists (B=4 phi^-k Golden-Ratio Sleep + Resolvent Muon + Resolvent Adam)
//!         2. Evolve inside 64 ecological niches with u64 lineage-bitmask outbreeding until Top-64 stalls
//!         3. Immigration Pulse (1,024 Veterans + 1,024 Fresh Immigrants -> cross-breed -> select back to 1,024)
//!         4. Harvest 64 Apex Super-Embryos (RTRANCKP v2 .v6ckpt) ready for Polyploid climb to 2048xL64!

const std = @import("std");
const cu = @import("cuda_sys.zig");
const hxh = @import("hxh_engine.zig");
const dev = @import("dev_ops.zig");

const ARENA_CUBIN = @embedFile("arena_cubin");

const N_TOTAL: usize = 39040;
const SCR_STRIDE: usize = 210048;
const N_NICHES: usize = 64;
const PER_NICHE: usize = 16;
const POP_SIZE: usize = N_NICHES * PER_NICHE; // 1,024!
const EVAL_LEN: usize = 2048;

fn checkCu(res: cu.CUresult, label: []const u8) void {
    if (res != 0) {
        std.debug.print("CUDA ERROR {d} at {s}\n", .{ res, label });
        std.process.exit(1);
    }
}

const GpuArena = struct {
    n_pop: usize,
    ctx: cu.CUcontext,
    mod: cu.CUmodule,
    fn_eval: cu.CUfunction,
    fn_bptt: cu.CUfunction,
    fn_opt: cu.CUfunction,
    d_W: cu.CUdeviceptr,
    d_G: cu.CUdeviceptr,
    d_M: cu.CUdeviceptr,
    d_V: cu.CUdeviceptr,
    d_scr: cu.CUdeviceptr,
    d_xscr: cu.CUdeviceptr,
    d_seqs: cu.CUdeviceptr,
    d_eval_seqs: cu.CUdeviceptr,
    d_bpb: cu.CUdeviceptr,
    d_lr: cu.CUdeviceptr,

    fn init(n_pop: usize) GpuArena {
        checkCu(cu.cuInit(0), "cuInit");
        var dev_id: cu.CUdevice = 0;
        checkCu(cu.cuDeviceGet(&dev_id, 0), "cuDeviceGet");
        var ctx: cu.CUcontext = null;
        checkCu(cu.cuDevicePrimaryCtxRetain(&ctx, dev_id), "cuDevicePrimaryCtxRetain");
        checkCu(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

        var mod: cu.CUmodule = null;
        checkCu(cu.cuModuleLoadData(&mod, ARENA_CUBIN.ptr), "cuModuleLoadData");
        var fn_eval: cu.CUfunction = null;
        var fn_bptt: cu.CUfunction = null;
        var fn_opt: cu.CUfunction = null;
        checkCu(cu.cuModuleGetFunction(&fn_eval, mod, "arena_eval_bpb"), "get arena_eval_bpb");
        checkCu(cu.cuModuleGetFunction(&fn_bptt, mod, "arena_bptt_accum"), "get arena_bptt_accum");
        checkCu(cu.cuModuleGetFunction(&fn_opt, mod, "arena_opt_muon_radam"), "get arena_opt_muon_radam");

        var d_W: cu.CUdeviceptr = 0;
        var d_G: cu.CUdeviceptr = 0;
        var d_M: cu.CUdeviceptr = 0;
        var d_V: cu.CUdeviceptr = 0;
        var d_scr: cu.CUdeviceptr = 0;
        var d_xscr: cu.CUdeviceptr = 0;
        var d_seqs: cu.CUdeviceptr = 0;
        var d_eval_seqs: cu.CUdeviceptr = 0;
        var d_bpb: cu.CUdeviceptr = 0;
        var d_lr: cu.CUdeviceptr = 0;

        const w_bytes = n_pop * N_TOTAL * @sizeOf(f32);
        checkCu(cu.cuMemAlloc_v2(&d_W, w_bytes), "alloc W");
        checkCu(cu.cuMemAlloc_v2(&d_G, w_bytes), "alloc G");
        checkCu(cu.cuMemAlloc_v2(&d_M, w_bytes), "alloc M");
        checkCu(cu.cuMemAlloc_v2(&d_V, w_bytes), "alloc V");
        checkCu(cu.cuMemAlloc_v2(&d_scr, n_pop * SCR_STRIDE * @sizeOf(f32)), "alloc scr");
        checkCu(cu.cuMemAlloc_v2(&d_xscr, n_pop * 16384 * @sizeOf(f32)), "alloc xscr");
        checkCu(cu.cuMemAlloc_v2(&d_seqs, n_pop * 129), "alloc seqs");
        checkCu(cu.cuMemAlloc_v2(&d_eval_seqs, n_pop * EVAL_LEN), "alloc eval_seqs");
        checkCu(cu.cuMemAlloc_v2(&d_bpb, n_pop * @sizeOf(f32)), "alloc bpb");
        checkCu(cu.cuMemAlloc_v2(&d_lr, n_pop * @sizeOf(f32)), "alloc lr");

        return .{
            .n_pop = n_pop,
            .ctx = ctx,
            .mod = mod,
            .fn_eval = fn_eval,
            .fn_bptt = fn_bptt,
            .fn_opt = fn_opt,
            .d_W = d_W,
            .d_G = d_G,
            .d_M = d_M,
            .d_V = d_V,
            .d_scr = d_scr,
            .d_xscr = d_xscr,
            .d_seqs = d_seqs,
            .d_eval_seqs = d_eval_seqs,
            .d_bpb = d_bpb,
            .d_lr = d_lr,
        };
    }

    fn deinit(self: *GpuArena) void {
        _ = cu.cuMemFree_v2(self.d_W);
        _ = cu.cuMemFree_v2(self.d_G);
        _ = cu.cuMemFree_v2(self.d_M);
        _ = cu.cuMemFree_v2(self.d_V);
        _ = cu.cuMemFree_v2(self.d_scr);
        _ = cu.cuMemFree_v2(self.d_xscr);
        _ = cu.cuMemFree_v2(self.d_seqs);
        _ = cu.cuMemFree_v2(self.d_eval_seqs);
        _ = cu.cuMemFree_v2(self.d_bpb);
        _ = cu.cuMemFree_v2(self.d_lr);
    }

    fn zeroOptState(self: *GpuArena) void {
        const w_bytes = self.n_pop * N_TOTAL * @sizeOf(f32);
        checkCu(cu.cuMemsetD8Async(self.d_M, 0, w_bytes, null), "zero M");
        checkCu(cu.cuMemsetD8Async(self.d_V, 0, w_bytes, null), "zero V");
        checkCu(cu.cuCtxSynchronize(), "sync zeroOpt");
    }

    fn uploadWeights(self: *GpuArena, h_W: []const f32) void {
        checkCu(cu.cuMemcpyHtoD_v2(self.d_W, h_W.ptr, h_W.len * @sizeOf(f32)), "HtoD W");
    }

    fn downloadWeights(self: *GpuArena, h_W: []f32) void {
        checkCu(cu.cuMemcpyDtoH_v2(h_W.ptr, self.d_W, h_W.len * @sizeOf(f32)), "DtoH W");
    }

    fn evalBatch(self: *GpuArena, h_eval_seqs: []const u8, eval_len: u32, h_out_bpb: []f32) void {
        checkCu(cu.cuMemcpyHtoD_v2(self.d_eval_seqs, h_eval_seqs.ptr, h_eval_seqs.len), "HtoD eval_seqs");
        var p_w = self.d_W;
        var p_s = self.d_eval_seqs;
        var p_str: u32 = EVAL_LEN;
        var p_len: u32 = eval_len;
        var p_o = self.d_bpb;
        var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_s), @ptrCast(&p_str), @ptrCast(&p_len), @ptrCast(&p_o) };
        checkCu(cu.cuLaunchKernel(self.fn_eval, @intCast(self.n_pop), 1, 1, 64, 1, 1, 0, null, &args, null), "launch eval");
        checkCu(cu.cuCtxSynchronize(), "sync eval");
        checkCu(cu.cuMemcpyDtoH_v2(h_out_bpb.ptr, self.d_bpb, self.n_pop * @sizeOf(f32)), "DtoH eval bpb");
    }

    fn bpttAccum(self: *GpuArena, h_seqs: []const u8, scale: f32, zero_grad: u32, h_out_bpb: ?[]f32) void {
        checkCu(cu.cuMemcpyHtoD_v2(self.d_seqs, h_seqs.ptr, h_seqs.len), "HtoD seqs");
        var p_w = self.d_W;
        var p_g = self.d_G;
        var p_scr = self.d_scr;
        var p_s = self.d_seqs;
        var p_sc = scale;
        var p_zg = zero_grad;
        var p_o = self.d_bpb;
        var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_g), @ptrCast(&p_scr), @ptrCast(&p_s), @ptrCast(&p_sc), @ptrCast(&p_zg), @ptrCast(&p_o) };
        checkCu(cu.cuLaunchKernel(self.fn_bptt, @intCast(self.n_pop), 1, 1, 64, 1, 1, 0, null, &args, null), "launch bptt");
        if (h_out_bpb) |out| {
            checkCu(cu.cuCtxSynchronize(), "sync bptt");
            checkCu(cu.cuMemcpyDtoH_v2(out.ptr, self.d_bpb, self.n_pop * @sizeOf(f32)), "DtoH bptt bpb");
        }
    }

    fn optStep(self: *GpuArena, h_lr: []const f32, wd: f32) void {
        checkCu(cu.cuMemcpyHtoD_v2(self.d_lr, h_lr.ptr, self.n_pop * @sizeOf(f32)), "HtoD lr");
        var p_w = self.d_W;
        var p_g = self.d_G;
        var p_m = self.d_M;
        var p_v = self.d_V;
        var p_x = self.d_xscr;
        var p_lr = self.d_lr;
        var p_wd = wd;
        var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_g), @ptrCast(&p_m), @ptrCast(&p_v), @ptrCast(&p_x), @ptrCast(&p_lr), @ptrCast(&p_wd) };
        checkCu(cu.cuLaunchKernel(self.fn_opt, @intCast(self.n_pop), 1, 1, 64, 1, 1, 0, null, &args, null), "launch opt");
    }
};

const SliceEntry = struct {
    niche: usize,
    offset: u64,
    length: usize,
    path: []const u8,
};

const ManifestData = struct {
    n_slots: usize, // 64 (classic) or 1024 (1-project-per-embryo!)
    slots: []std.ArrayList(SliceEntry),
    fn deinit(self: *ManifestData, gpa: std.mem.Allocator) void {
        for (self.slots) |*s| s.deinit(gpa);
        gpa.free(self.slots);
    }
};

fn loadManifest(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !ManifestData {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const buf = try gpa.alloc(u8, @intCast(stat.size));
    var rb: [65536]u8 = undefined;
    var rdr = f.reader(io, &rb);
    try rdr.interface.readSliceAll(buf);

    // Auto-detect 64 vs 1024 niches
    var max_nid: usize = 0;
    {
        var scan = std.mem.splitScalar(u8, buf, '\n');
        _ = scan.next();
        while (scan.next()) |line| {
            if (line.len < 5) continue;
            var cols = std.mem.splitScalar(u8, line, '\t');
            const nid_s = cols.next() orelse continue;
            const nid = std.fmt.parseInt(usize, nid_s, 10) catch continue;
            if (nid > max_nid) max_nid = nid;
        }
    }
    const n_slots: usize = if (max_nid >= N_NICHES) POP_SIZE else N_NICHES;
    const slots = try gpa.alloc(std.ArrayList(SliceEntry), n_slots);
    for (0..n_slots) |i| slots[i] = .empty;

    var lines = std.mem.splitScalar(u8, buf, '\n');
    _ = lines.next(); // header
    while (lines.next()) |line| {
        if (line.len < 5) continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        const nid_s = cols.next() orelse continue;
        _ = cols.next(); // slice_idx
        _ = cols.next(); // domain
        _ = cols.next(); // modality
        const off_s = cols.next() orelse continue;
        const len_s = cols.next() orelse continue;
        const fpath = cols.next() orelse continue;
        const nid = try std.fmt.parseInt(usize, nid_s, 10);
        if (nid >= n_slots) continue;
        try slots[nid].append(gpa, .{
            .niche = nid,
            .offset = try std.fmt.parseInt(u64, off_s, 10),
            .length = try std.fmt.parseInt(usize, len_s, 10),
            .path = fpath,
        });
    }
    std.debug.print("[MANIFEST] Loaded {s} -> {d} distinct bonded chronological niches!\n", .{ path, n_slots });
    return .{ .n_slots = n_slots, .slots = slots };
}

fn readSliceAt(io: std.Io, path: []const u8, offset: u64, dst: []u8) !void {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var rb: [65536]u8 = undefined;
    var rdr = f.reader(io, &rb);
    try rdr.seekTo(offset);
    try rdr.interface.readSliceAll(dst);
}

fn hatchWaveOnGpu(
    arena: *GpuArena,
    gpa: std.mem.Allocator,
    h_W: []f32,
    train_bufs: []const []const u8, // [POP_SIZE][train_len]
    val_seqs: []const u8, // [POP_SIZE * EVAL_LEN]
    lr_base: f32,
    max_steps: usize,
    seed_base: u64,
    out_best_W: []f32,
    out_best_bpb: []f32,
) !void {
    arena.uploadWeights(h_W);
    arena.zeroOptState();

    const batch_seqs = try gpa.alloc(u8, POP_SIZE * 129);
    defer gpa.free(batch_seqs);
    const bpb_cur = try gpa.alloc(f32, POP_SIZE);
    defer gpa.free(bpb_cur);
    const lr_arr = try gpa.alloc(f32, POP_SIZE);
    defer gpa.free(lr_arr);
    const stall_cnt = try gpa.alloc(u8, POP_SIZE);
    defer gpa.free(stall_cnt);
    @memset(stall_cnt, 0);
    @memset(out_best_bpb, 99.0);
    @memcpy(out_best_W, h_W);

    const w_sum = 1.0 + dev.PHI_INV1 + dev.PHI_INV2 + dev.PHI_INV3;
    const lane_w = [4]f32{ 1.0 / w_sum, dev.PHI_INV1 / w_sum, dev.PHI_INV2 / w_sum, dev.PHI_INV3 / w_sum };
    const ring_cap: usize = 256;
    const ring_off = try gpa.alloc(u32, POP_SIZE * ring_cap);
    defer gpa.free(ring_off);
    const ring_bpb = try gpa.alloc(f32, POP_SIZE * ring_cap);
    defer gpa.free(ring_bpb);
    const ring_len = try gpa.alloc(u32, POP_SIZE);
    defer gpa.free(ring_len);
    @memset(ring_len, 0);

    var prng = std.Random.DefaultPrng.init(seed_base);
    const rng = prng.random();
    const t_len = train_bufs[0].len;

    for (0..max_steps) |st| {
        // Lane 0 (Awake): strict chronological cursor
        const pos = (st * 128) % (t_len - 130);
        for (0..POP_SIZE) |e| {
            @memcpy(batch_seqs[e * 129 ..][0..129], train_bufs[e][pos .. pos + 129]);
        }
        arena.bpttAccum(batch_seqs, lane_w[0], 1, bpb_cur);

        // Record awake ripple in each embryo's causal ring
        for (0..POP_SIZE) |e| {
            const rl = ring_len[e];
            const slot = rl % ring_cap;
            ring_off[e * ring_cap + slot] = @intCast(pos);
            ring_bpb[e * ring_cap + slot] = bpb_cur[e];
            ring_len[e] = rl + 1;
        }

        // Lanes 1..3 (Golden-Ratio Short / Mid / Deep Surprise-Ripple Sleep!)
        if (st >= 8) {
            const spans = [3]u32{ 16, 64, 256 };
            for (0..3) |li| {
                for (0..POP_SIZE) |e| {
                    const avail = @min(ring_len[e], @as(u32, ring_cap));
                    const span = @min(spans[li], avail);
                    const newest = (ring_len[e] - 1) % ring_cap;
                    const d1 = rng.uintLessThan(u32, span);
                    const d2 = rng.uintLessThan(u32, span);
                    const s1 = (newest + ring_cap - d1) % ring_cap;
                    const s2 = (newest + ring_cap - d2) % ring_cap;
                    const pick = if (ring_bpb[e * ring_cap + s1] >= ring_bpb[e * ring_cap + s2]) s1 else s2;
                    const roff = ring_off[e * ring_cap + pick];
                    @memcpy(batch_seqs[e * 129 ..][0..129], train_bufs[e][roff .. roff + 129]);
                }
                arena.bpttAccum(batch_seqs, lane_w[li + 1], 0, null);
            }
        }

        const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
        var active: usize = 0;
        for (0..POP_SIZE) |e| {
            if (stall_cnt[e] < 4) {
                lr_arr[e] = lr_base * wf;
                active += 1;
            } else {
                lr_arr[e] = 0.0;
            }
        }
        if (active == 0) break;
        arena.optStep(lr_arr, 0.02);

        if ((st + 1) % 500 == 0 or st + 1 == max_steps) {
            checkCu(cu.cuCtxSynchronize(), "sync before eval");
            arena.evalBatch(val_seqs, EVAL_LEN, bpb_cur);
            arena.downloadWeights(h_W);
            var sum_best: f64 = 0.0;
            var n_imp: usize = 0;
            for (0..POP_SIZE) |e| {
                if (bpb_cur[e] < out_best_bpb[e] - 0.002) {
                    out_best_bpb[e] = bpb_cur[e];
                    @memcpy(out_best_W[e * N_TOTAL ..][0..N_TOTAL], h_W[e * N_TOTAL ..][0..N_TOTAL]);
                    stall_cnt[e] = 0;
                    n_imp += 1;
                } else {
                    stall_cnt[e] += 1;
                }
                sum_best += out_best_bpb[e];
            }
            std.debug.print("    step={d:5}/{d} | active={d:4}/1024 | improved={d:4} | mean_best_BPB={d:.4}\n", .{
                st + 1, max_steps, active, n_imp, sum_best / @as(f64, POP_SIZE),
            });
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var do_verify = false;
    var do_evolve = false;
    var n_waves: usize = 2;
    var max_steps: usize = 2500;
    var out_dir: []const u8 = "eval_data/apex64";
    var manifest_path: []const u8 = "eval_data/niche64_manifest.tsv";
    var seed_apex_dir: []const u8 = "";
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--verify")) do_verify = true;
        if (std.mem.eql(u8, arg, "--evolve")) do_evolve = true;
        if (std.mem.eql(u8, arg, "--waves")) n_waves = try std.fmt.parseInt(usize, args_it.next() orelse "2", 10);
        if (std.mem.eql(u8, arg, "--max-steps")) max_steps = try std.fmt.parseInt(usize, args_it.next() orelse "2500", 10);
        if (std.mem.eql(u8, arg, "--out-dir")) out_dir = args_it.next() orelse "eval_data/apex64";
        if (std.mem.eql(u8, arg, "--manifest")) manifest_path = args_it.next() orelse "eval_data/niche64_manifest.tsv";
        if (std.mem.eql(u8, arg, "--seed-apex")) seed_apex_dir = args_it.next() orelse "";
    }

    if (do_verify) {
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[RTX 5090 MEGA-HATCHERY VERIFY] CPU/GPU Parity + 1,024-Embryo Benchmark\n", .{});
        std.debug.print("========================================================================\n", .{});
        var arena = GpuArena.init(POP_SIZE);
        defer arena.deinit();

        const h_W = try gpa.alloc(f32, POP_SIZE * N_TOTAL);
        defer gpa.free(h_W);
        var m0 = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 42);
        defer m0.deinit(gpa);
        for (0..POP_SIZE) |e| @memcpy(h_W[e * N_TOTAL ..][0..N_TOTAL], m0.W);
        arena.uploadWeights(h_W);
        arena.zeroOptState();

        // Load 2 KB of enwik8 for exact parity check
        const val_buf = try gpa.alloc(u8, EVAL_LEN);
        defer gpa.free(val_buf);
        try readSliceAt(io, "eval_data/enwik8", 0, val_buf);
        const eval_seqs = try gpa.alloc(u8, POP_SIZE * EVAL_LEN);
        defer gpa.free(eval_seqs);
        for (0..POP_SIZE) |e| @memcpy(eval_seqs[e * EVAL_LEN ..][0..EVAL_LEN], val_buf);

        std.debug.print("  [1/3] Running CPU eval + GPU evalBatch...\n", .{});
        const cpu_bpb = try dev.evalValBpb(&m0, gpa, val_buf);
        const gpu_bpbs = try gpa.alloc(f32, POP_SIZE);
        defer gpa.free(gpu_bpbs);
        arena.evalBatch(eval_seqs, EVAL_LEN, gpu_bpbs);
        std.debug.print("  [EVAL PARITY] CPU={d:.6} BPB | GPU[0]={d:.6} BPB | diff={d:.6}\n", .{
            cpu_bpb, gpu_bpbs[0], @abs(cpu_bpb - @as(f64, gpu_bpbs[0])),
        });

        // Benchmark 50 full B=4 BPTT + Resolvent Muon + Resolvent Adam steps across ALL 1,024 embryos!
        std.debug.print("  [2/3] Benchmarking 50 steps x B=4 x 1,024 embryos...\n", .{});
        const seqs129 = try gpa.alloc(u8, POP_SIZE * 129);
        defer gpa.free(seqs129);
        for (0..POP_SIZE) |e| @memcpy(seqs129[e * 129 ..][0..129], val_buf[0..129]);
        const lrs = try gpa.alloc(f32, POP_SIZE);
        defer gpa.free(lrs);
        @memset(lrs, 4.0e-3);

        const t0 = std.Io.Timestamp.now(io, .awake);
        arena.bpttAccum(seqs129, 0.447, 1, null);
        checkCu(cu.cuCtxSynchronize(), "sync 1 bptt");
        const t1 = std.Io.Timestamp.now(io, .awake);
        std.debug.print("  [1x BPTT (1,024 embryos)] {d:.2} ms\n", .{@as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1.0e6});

        arena.optStep(lrs, 0.02);
        checkCu(cu.cuCtxSynchronize(), "sync 1 opt");
        const t2 = std.Io.Timestamp.now(io, .awake);
        std.debug.print("  [1x MUON+RADAM OPT (1,024 embryos)] {d:.2} ms\n", .{@as(f64, @floatFromInt(t1.durationTo(t2).nanoseconds)) / 1.0e6});

        const t3 = std.Io.Timestamp.now(io, .awake);
        for (0..50) |_| {
            arena.bpttAccum(seqs129, 0.447, 1, null);
            arena.bpttAccum(seqs129, 0.276, 0, null);
            arena.bpttAccum(seqs129, 0.171, 0, null);
            arena.bpttAccum(seqs129, 0.106, 0, null);
            arena.optStep(lrs, 0.02);
        }
        checkCu(cu.cuCtxSynchronize(), "sync bench");
        const dt_ns = t3.untilNow(io, .awake).nanoseconds;
        const dt_s = @as(f64, @floatFromInt(dt_ns)) / 1.0e9;
        const tot_bytes = 50.0 * 4.0 * 128.0 * @as(f64, POP_SIZE);
        arena.evalBatch(eval_seqs, EVAL_LEN, gpu_bpbs);
        std.debug.print("  [50 STEPS x B=4 x 1,024 EMBRYOS] {d:.2}s | {d:.1} MB/s aggregate | post-50 BPB={d:.4}\n", .{
            dt_s, (tot_bytes / 1.0e6) / dt_s, gpu_bpbs[0],
        });
        return;
    }

    if (do_evolve) {
        try std.Io.Dir.cwd().createDirPath(io, out_dir);
        var manifest = try loadManifest(gpa, io, manifest_path);
        defer manifest.deinit(gpa);
        const niches = manifest.slots;

        var arena = GpuArena.init(POP_SIZE);
        defer arena.deinit();

        const slice_bytes: usize = 512 * 1024; // 512 KB chronological window per embryo per wave
        const train_raw = try gpa.alloc(u8, POP_SIZE * (slice_bytes + EVAL_LEN));
        defer gpa.free(train_raw);
        var train_bufs: [POP_SIZE][]const u8 = undefined;
        const val_seqs = try gpa.alloc(u8, POP_SIZE * EVAL_LEN);
        defer gpa.free(val_seqs);

        // Shared 64-niche cross-domain validation probes (1 per super-island)
        const niche_probes = try gpa.alloc(u8, N_NICHES * EVAL_LEN);
        defer gpa.free(niche_probes);
        for (0..N_NICHES) |ni| {
            const slot_id = if (manifest.n_slots == POP_SIZE) ni * PER_NICHE else ni;
            const sl = niches[slot_id].items[niches[slot_id].items.len - 1];
            try readSliceAt(io, sl.path, sl.offset, niche_probes[ni * EVAL_LEN ..][0..EVAL_LEN]);
        }

        const vet_W = try gpa.alloc(f32, POP_SIZE * N_TOTAL);
        defer gpa.free(vet_W);
        const vet_bpb = try gpa.alloc(f32, POP_SIZE);
        defer gpa.free(vet_bpb);
        const vet_mask = try gpa.alloc(u64, POP_SIZE);
        defer gpa.free(vet_mask);
        const vet_age = try gpa.alloc(u8, POP_SIZE);
        defer gpa.free(vet_age);

        const imm_W = try gpa.alloc(f32, POP_SIZE * N_TOTAL);
        defer gpa.free(imm_W);
        const imm_best_W = try gpa.alloc(f32, POP_SIZE * N_TOTAL);
        defer gpa.free(imm_best_W);
        const imm_bpb = try gpa.alloc(f32, POP_SIZE);
        defer gpa.free(imm_bpb);

        for (0..n_waves) |wave| {
            std.debug.print("\n========================================================================\n", .{});
            std.debug.print("[WAVE {d}/{d}] HATCHING 1,024 FRESH CHRONOLOGICAL EMBRYOS (64 NICHES x 16)\n", .{ wave + 1, n_waves });
            std.debug.print("========================================================================\n", .{});

            // Load 1,024 fresh unseen chronological slices (1,024 distinct projects OR 64 niches x 16)
            for (0..N_NICHES) |ni| {
                for (0..PER_NICHE) |si| {
                    const e = ni * PER_NICHE + si;
                    const slot_id = if (manifest.n_slots == POP_SIZE) e else ni;
                    const n_avail = niches[slot_id].items.len;
                    const idx = if (manifest.n_slots == POP_SIZE) (wave % n_avail) else ((wave * PER_NICHE + si) % n_avail);
                    const sl = niches[slot_id].items[idx];
                    const dst = train_raw[e * (slice_bytes + EVAL_LEN) ..][0 .. slice_bytes + EVAL_LEN];
                    try readSliceAt(io, sl.path, sl.offset, dst);
                    train_bufs[e] = dst[0..slice_bytes];
                    @memcpy(val_seqs[e * EVAL_LEN ..][0..EVAL_LEN], dst[slice_bytes .. slice_bytes + EVAL_LEN]);
                    if (wave == 0 and si == 0 and seed_apex_dir.len > 0) {
                        var pbuf: [512]u8 = undefined;
                        const ck_p = try std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>2}.v6ckpt", .{ seed_apex_dir, ni });
                        var m_seed = try hxh.HxhModel.loadCkpt(gpa, io, ck_p, true);
                        @memcpy(imm_W[e * N_TOTAL ..][0..N_TOTAL], m_seed.W);
                        m_seed.deinit(gpa);
                    } else {
                        var m_tmp = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, @intCast(10000 * (wave + 1) + e));
                        @memcpy(imm_W[e * N_TOTAL ..][0..N_TOTAL], m_tmp.W);
                        m_tmp.deinit(gpa);
                    }
                }
            }

            try hatchWaveOnGpu(&arena, gpa, imm_W, &train_bufs, val_seqs, 4.0e-3, max_steps, 5000 + wave, imm_best_W, imm_bpb);

            if (wave == 0) {
                @memcpy(vet_W, imm_best_W);
                @memcpy(vet_bpb, imm_bpb);
                for (0..N_NICHES) |ni| {
                    for (0..PER_NICHE) |si| {
                        vet_mask[ni * PER_NICHE + si] = @as(u64, 1) << @intCast(ni);
                        vet_age[ni * PER_NICHE + si] = 0;
                    }
                }
            } else {
                // IMMIGRATION PULSE: 1,024 Veterans + 1,024 Fresh Immigrants -> 32/niche -> select Top-16/niche!
                std.debug.print("  [IMMIGRATION PULSE] Merging 1,024 Veterans + 1,024 Fresh Immigrants -> Top 1,024\n", .{});
                // Re-eval veterans on the NEW wave's val_seqs for fair apples-to-apples competition!
                arena.uploadWeights(vet_W);
                const vet_new_bpb = try gpa.alloc(f32, POP_SIZE);
                defer gpa.free(vet_new_bpb);
                arena.evalBatch(val_seqs, EVAL_LEN, vet_new_bpb);

                var n_imm_won: usize = 0;
                for (0..N_NICHES) |ni| {
                    const Cand = struct { is_imm: bool, idx: usize, bpb: f32 };
                    var cands: [2 * PER_NICHE]Cand = undefined;
                    for (0..PER_NICHE) |si| {
                        const e = ni * PER_NICHE + si;
                        cands[si] = .{ .is_imm = false, .idx = e, .bpb = vet_new_bpb[e] };
                        cands[PER_NICHE + si] = .{ .is_imm = true, .idx = e, .bpb = imm_bpb[e] };
                    }
                    std.mem.sort(Cand, &cands, {}, struct {
                        fn lt(_: void, a: Cand, b: Cand) bool {
                            return a.bpb < b.bpb;
                        }
                    }.lt);
                    // Pure meritocracy on unseen wave slices: Top-16 overall survive (zero arbitrary quota!)
                    const next_W = try gpa.alloc(f32, PER_NICHE * N_TOTAL);
                    defer gpa.free(next_W);
                    var next_m: [PER_NICHE]u64 = undefined;
                    var next_a: [PER_NICHE]u8 = undefined;
                    for (0..PER_NICHE) |si| {
                        const c = cands[si];
                        if (c.is_imm) {
                            @memcpy(next_W[si * N_TOTAL ..][0..N_TOTAL], imm_best_W[c.idx * N_TOTAL ..][0..N_TOTAL]);
                            next_m[si] = @as(u64, 1) << @intCast(ni);
                            next_a[si] = 0;
                            n_imm_won += 1;
                        } else {
                            @memcpy(next_W[si * N_TOTAL ..][0..N_TOTAL], vet_W[c.idx * N_TOTAL ..][0..N_TOTAL]);
                            next_m[si] = vet_mask[c.idx];
                            next_a[si] = vet_age[c.idx];
                        }
                        vet_bpb[ni * PER_NICHE + si] = c.bpb;
                    }
                    @memcpy(vet_W[ni * PER_NICHE * N_TOTAL ..][0 .. PER_NICHE * N_TOTAL], next_W);
                    for (0..PER_NICHE) |si| {
                        vet_mask[ni * PER_NICHE + si] = next_m[si];
                        vet_age[ni * PER_NICHE + si] = next_a[si];
                    }
                }
                std.debug.print("  >>> Immigration survivors: {d}/1024 fresh immigrants entered the veteran gene pool!\n", .{n_imm_won});
            }

            // DARWINIAN SEXUAL HAPLOID ARENA LOOP (runs until Top-64 elite mean BPB stalls!)
            std.debug.print("  [DARWINIAN ARENA] 64-Niche Island Speciation + u64 Outbreeding (auto-stall)...\n", .{});
            var prev_top64: f64 = 99.0;
            var arena_stall: usize = 0;
            var gen: usize = 0;
            var ma = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 1);
            defer ma.deinit(gpa);
            var mb = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 2);
            defer mb.deinit(gpa);
            var mc = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 3);
            defer mc.deinit(gpa);

            while (arena_stall < 2 and gen < 6) : (gen += 1) {
                // Sort inside each niche by vet_bpb: Top 8 survive, Bottom 8 replaced by outbred Haploid offspring!
                var niche_best_idx: [N_NICHES]usize = undefined;
                var top64_sum: f64 = 0.0;
                for (0..N_NICHES) |ni| {
                    var best_e = ni * PER_NICHE;
                    for (1..PER_NICHE) |si| {
                        const e = ni * PER_NICHE + si;
                        if (vet_bpb[e] < vet_bpb[best_e]) best_e = e;
                    }
                    niche_best_idx[ni] = best_e;
                    top64_sum += vet_bpb[best_e];
                }
                const top64_mean = top64_sum / @as(f64, N_NICHES);
                std.debug.print("    Arena Gen {d}: Top-64 Niche-Apex Mean BPB = {d:.4} (prev={d:.4})\n", .{ gen, top64_mean, prev_top64 });
                if (top64_mean < prev_top64 - 0.003) {
                    prev_top64 = top64_mean;
                    arena_stall = 0;
                } else {
                    arena_stall += 1;
                    if (arena_stall >= 2) break;
                }

                // Breed 8 outbred Haploid children per niche (Parent A = niche elite, Parent B = min-overlap foreign elite!)
                for (0..N_NICHES) |ni| {
                    const RankE = struct { e: usize, bpb: f32 };
                    var rks: [PER_NICHE]RankE = undefined;
                    for (0..PER_NICHE) |si| rks[si] = .{ .e = ni * PER_NICHE + si, .bpb = vet_bpb[ni * PER_NICHE + si] };
                    std.mem.sort(RankE, &rks, {}, struct {
                        fn lt(_: void, a: RankE, b: RankE) bool {
                            return a.bpb < b.bpb;
                        }
                    }.lt);
                    var used_foreign: [N_NICHES]bool = @splat(false);
                    used_foreign[ni] = true;
                    for (0..PER_NICHE / 2) |ci| {
                        const pa_e = rks[ci].e;
                        const dst_e = rks[PER_NICHE / 2 + ci].e;
                        const mask_a = vet_mask[pa_e];
                        // Strict zero-inbreeding mate selection:
                        //   1. Must be an UNUSED foreign niche j != ni (all 8 children get 8 distinct foreign mates!)
                        //   2. Minimize shared ancestry @popCount(mask_a & mask_b)
                        //   3. Tie-break by maximizing new union diversity @popCount(mask_a | mask_b)
                        //   4. Rotated scan start prevents global bias toward low niche IDs!
                        var best_j: usize = (ni + 1 + ci * 7 + gen * 13) % N_NICHES;
                        var best_ov: u32 = 999;
                        var best_union: u32 = 0;
                        for (0..N_NICHES) |step_j| {
                            const j = (ni + 1 + ci * 7 + gen * 13 + step_j) % N_NICHES;
                            if (used_foreign[j]) continue;
                            const pb_e = niche_best_idx[j];
                            const mask_b = vet_mask[pb_e];
                            const ov: u32 = @popCount(mask_a & mask_b);
                            const un: u32 = @popCount(mask_a | mask_b);
                            if (ov < best_ov or (ov == best_ov and un > best_union)) {
                                best_ov = ov;
                                best_union = un;
                                best_j = j;
                            }
                        }
                        used_foreign[best_j] = true;
                        const pb_e = niche_best_idx[best_j];
                        @memcpy(ma.W, vet_W[pa_e * N_TOTAL ..][0..N_TOTAL]);
                        @memcpy(mb.W, vet_W[pb_e * N_TOTAL ..][0..N_TOTAL]);
                        try dev.meiosisSplice(&ma, &mb, &mc, gpa);
                        @memcpy(vet_W[dst_e * N_TOTAL ..][0..N_TOTAL], mc.W);
                        vet_mask[dst_e] = mask_a | vet_mask[pb_e];
                        vet_age[dst_e] = @min(vet_age[pa_e] + 1, 3);
                    }
                }
                // Short maturation on GPU (600 steps with Resolvent Muon + phi^-1 aging)
                try hatchWaveOnGpu(&arena, gpa, vet_W, &train_bufs, val_seqs, 4.0e-3 * dev.PHI_INV1, 600, 9000 + wave * 100 + gen, imm_best_W, vet_bpb);
                @memcpy(vet_W, imm_best_W);
            }
        }

        // HARVEST: Save the 64 Apex Super-Embryos (best embryo from each of the 64 ecological niches!)
        std.debug.print("\n========================================================================\n", .{});
        std.debug.print("[HARVEST] SAVING 64 APEX SUPER-EMBRYOS -> {s}/niche_00..63.v6ckpt\n", .{out_dir});
        std.debug.print("========================================================================\n", .{});
        var m_save = try hxh.HxhModel.initRandom(gpa, 64, 2, 8, 1);
        defer m_save.deinit(gpa);
        var apex_sum: f64 = 0.0;
        var path_buf: [256]u8 = undefined;
        for (0..N_NICHES) |ni| {
            var best_e = ni * PER_NICHE;
            for (1..PER_NICHE) |si| {
                const e = ni * PER_NICHE + si;
                if (vet_bpb[e] < vet_bpb[best_e]) best_e = e;
            }
            @memcpy(m_save.W, vet_W[best_e * N_TOTAL ..][0..N_TOTAL]);
            const out_p = try std.fmt.bufPrint(&path_buf, "{s}/niche_{d:0>2}.v6ckpt", .{ out_dir, ni });
            try m_save.saveCkpt(io, out_p);
            apex_sum += vet_bpb[best_e];
        }
        std.debug.print("  >>> 64 APEX SUPER-EMBRYOS SAVED! Mean Niche-Apex BPB = {d:.4} BPB\n", .{apex_sum / @as(f64, N_NICHES)});
    }
}
