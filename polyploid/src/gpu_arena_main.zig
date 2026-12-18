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

const ARENA64_CUBIN = @embedFile("arena_cubin");
const ARENA256_CUBIN = @embedFile("arena256_cubin");

const PER_NICHE: usize = 16;
const MAX_NICHES: usize = 128; // up to 2,048 embryos!
const EVAL_LEN: usize = 2048;

var g_stop_requested = std.atomic.Value(bool).init(false);
fn handleStopSignal(_: std.posix.SIG) callconv(.c) void {
    g_stop_requested.store(true, .seq_cst);
}

const ArenaStateHeader = extern struct {
    magic: [8]u8,
    d: u64,
    m: u64,
    n_total: u64,
    pop_size: u64,
    completed_waves: u64,
};

fn saveArenaState(
    io: std.Io,
    path: []const u8,
    d: usize,
    m: usize,
    n_total: usize,
    pop_size: usize,
    completed_waves: usize,
    vet_W: []const f32,
    vet_bpb: []const f32,
    vet_mask: []const u128,
    vet_age: []const u8,
) !void {
    var tmp_buf: [512]u8 = undefined;
    const tmp_p = try std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{path});
    const f = try std.Io.Dir.cwd().createFile(io, tmp_p, .{});
    defer f.close(io);
    var w = f.writer(io, &.{});
    const hdr = ArenaStateHeader{
        .magic = "ARENAST2".*,
        .d = d,
        .m = m,
        .n_total = n_total,
        .pop_size = pop_size,
        .completed_waves = completed_waves,
    };
    try w.interface.writeAll(std.mem.asBytes(&hdr));
    try w.interface.writeAll(std.mem.sliceAsBytes(vet_W));
    try w.interface.writeAll(std.mem.sliceAsBytes(vet_bpb));
    try w.interface.writeAll(std.mem.sliceAsBytes(vet_mask));
    try w.interface.writeAll(vet_age);
    try std.Io.Dir.cwd().rename(tmp_p, std.Io.Dir.cwd(), path, io);
}

fn loadArenaState(
    io: std.Io,
    gpa: std.mem.Allocator,
    path: []const u8,
    d: usize,
    m: usize,
    n_total: usize,
    pop_size: usize,
    vet_W: []f32,
    vet_bpb: []f32,
    vet_mask: []u128,
    vet_age: []u8,
) !?usize {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    var r = f.reader(io, &.{});
    var hdr: ArenaStateHeader = undefined;
    try r.interface.readSliceAll(std.mem.asBytes(&hdr));
    const is_v1 = std.mem.eql(u8, &hdr.magic, "ARENAST1");
    const is_v2 = std.mem.eql(u8, &hdr.magic, "ARENAST2");
    if (!is_v1 and !is_v2) return error.BadArenaState;
    if (hdr.d != d or hdr.m != m or hdr.n_total != n_total or hdr.pop_size != pop_size) return error.ArenaStateDimMismatch;
    try r.interface.readSliceAll(std.mem.sliceAsBytes(vet_W));
    try r.interface.readSliceAll(std.mem.sliceAsBytes(vet_bpb));
    if (is_v2) {
        try r.interface.readSliceAll(std.mem.sliceAsBytes(vet_mask));
    } else {
        const tmp_m = try gpa.alloc(u64, pop_size);
        defer gpa.free(tmp_m);
        try r.interface.readSliceAll(std.mem.sliceAsBytes(tmp_m));
        for (0..pop_size) |i| vet_mask[i] = tmp_m[i];
    }
    try r.interface.readSliceAll(vet_age);
    return @intCast(hdr.completed_waves);
}

fn loadSeedState(
    io: std.Io,
    gpa: std.mem.Allocator,
    path: []const u8,
    d: usize,
    m: usize,
    n_total: usize,
    dst_W: []f32,
    dst_mask: []u128,
    dst_age: []u8,
) !usize {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var r = f.reader(io, &.{});
    var hdr: ArenaStateHeader = undefined;
    try r.interface.readSliceAll(std.mem.asBytes(&hdr));
    const is_v1 = std.mem.eql(u8, &hdr.magic, "ARENAST1");
    const is_v2 = std.mem.eql(u8, &hdr.magic, "ARENAST2");
    if (!is_v1 and !is_v2) return error.BadArenaState;
    if (hdr.d != d or hdr.m != m or hdr.n_total != n_total) return error.ArenaStateDimMismatch;
    const src_pop: usize = @intCast(hdr.pop_size);
    if (src_pop > dst_age.len) return error.ArenaStateDimMismatch;
    try r.interface.readSliceAll(std.mem.sliceAsBytes(dst_W[0 .. src_pop * n_total]));
    const tmp_bpb = try gpa.alloc(f32, src_pop);
    defer gpa.free(tmp_bpb);
    try r.interface.readSliceAll(std.mem.sliceAsBytes(tmp_bpb));
    if (is_v2) {
        try r.interface.readSliceAll(std.mem.sliceAsBytes(dst_mask[0..src_pop]));
    } else {
        const tmp_m = try gpa.alloc(u64, src_pop);
        defer gpa.free(tmp_m);
        try r.interface.readSliceAll(std.mem.sliceAsBytes(tmp_m));
        for (0..src_pop) |i| dst_mask[i] = tmp_m[i];
    }
    try r.interface.readSliceAll(dst_age[0..src_pop]);
    return src_pop;
}

fn checkCu(res: cu.CUresult, label: []const u8) void {
    if (res != 0) {
        std.debug.print("CUDA ERROR {d} at {s}\n", .{ res, label });
        std.process.exit(1);
    }
}

const GpuArena = struct {
    n_pop: usize,
    D: usize,
    M: usize,
    chunk_c: usize,
    n_total: usize,
    scr_stride: usize,
    opt_scr_stride: usize,
    ctx: cu.CUcontext,
    mod: cu.CUmodule,
    fn_eval: cu.CUfunction,
    fn_bptt: cu.CUfunction,
    fn_opt: cu.CUfunction,
    fn_opt_radam: cu.CUfunction,
    fn_opt_prep: cu.CUfunction,
    fn_opt_axpby: cu.CUfunction,
    fn_opt_apply: cu.CUfunction,
    blas: cu.cublasHandle_t,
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
    d_clip: cu.CUdeviceptr,
    d_uoro: cu.CUdeviceptr,
    uoro_stride: usize,

    fn init(n_pop: usize, d_dim: usize) GpuArena {
        const is256 = (d_dim == 256);
        const D_val: usize = if (is256) 256 else 64;
        const M_val: usize = if (is256) 32 else 8;
        const C_val: usize = if (is256) 32 else 128;
        const n_tot: usize = if (is256) 414208 else 39040;
        const scr_str: usize = if (is256) 390048 else 210048;
        const opt_str: usize = if (is256) 393216 else 16384;
        const uoro_str: usize = if (is256) 17424 else 1;
        const cubin_ptr = if (is256) ARENA256_CUBIN.ptr else ARENA64_CUBIN.ptr;

        checkCu(cu.cuInit(0), "cuInit");
        var dev_id: cu.CUdevice = 0;
        checkCu(cu.cuDeviceGet(&dev_id, 0), "cuDeviceGet");
        var ctx: cu.CUcontext = null;
        checkCu(cu.cuDevicePrimaryCtxRetain(&ctx, dev_id), "cuDevicePrimaryCtxRetain");
        checkCu(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

        var mod: cu.CUmodule = null;
        checkCu(cu.cuModuleLoadData(&mod, cubin_ptr), "cuModuleLoadData");
        var fn_eval: cu.CUfunction = null;
        var fn_bptt: cu.CUfunction = null;
        var fn_opt: cu.CUfunction = null;
        var fn_opt_radam: cu.CUfunction = null;
        var fn_opt_prep: cu.CUfunction = null;
        var fn_opt_axpby: cu.CUfunction = null;
        var fn_opt_apply: cu.CUfunction = null;
        var blas: cu.cublasHandle_t = null;
        checkCu(cu.cuModuleGetFunction(&fn_eval, mod, "arena_eval_bpb"), "get arena_eval_bpb");
        checkCu(cu.cuModuleGetFunction(&fn_bptt, mod, "arena_bptt_accum"), "get arena_bptt_accum");
        checkCu(cu.cuModuleGetFunction(&fn_opt, mod, "arena_opt_muon_radam"), "get arena_opt_muon_radam");
        if (is256) {
            checkCu(cu.cuModuleGetFunction(&fn_opt_radam, mod, "arena_opt_radam_clip"), "get opt_radam");
            checkCu(cu.cuModuleGetFunction(&fn_opt_prep, mod, "arena_opt_mat_prep"), "get opt_prep");
            checkCu(cu.cuModuleGetFunction(&fn_opt_axpby, mod, "arena_opt_axpby"), "get opt_axpby");
            checkCu(cu.cuModuleGetFunction(&fn_opt_apply, mod, "arena_opt_mat_apply"), "get opt_apply");
            checkCu(cu.cublasCreate_v2(&blas), "cublasCreate");
        }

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
        var d_clip: cu.CUdeviceptr = 0;
        var d_uoro: cu.CUdeviceptr = 0;

        const w_bytes = n_pop * n_tot * @sizeOf(f32);
        checkCu(cu.cuMemAlloc_v2(&d_W, w_bytes), "alloc W");
        checkCu(cu.cuMemAlloc_v2(&d_G, w_bytes), "alloc G");
        checkCu(cu.cuMemAlloc_v2(&d_M, w_bytes), "alloc M");
        checkCu(cu.cuMemAlloc_v2(&d_V, w_bytes), "alloc V");
        checkCu(cu.cuMemAlloc_v2(&d_scr, n_pop * scr_str * @sizeOf(f32)), "alloc scr");
        checkCu(cu.cuMemAlloc_v2(&d_xscr, n_pop * opt_str * @sizeOf(f32)), "alloc xscr");
        checkCu(cu.cuMemAlloc_v2(&d_seqs, n_pop * (C_val + 1)), "alloc seqs");
        checkCu(cu.cuMemAlloc_v2(&d_eval_seqs, n_pop * EVAL_LEN), "alloc eval_seqs");
        checkCu(cu.cuMemAlloc_v2(&d_bpb, n_pop * @sizeOf(f32)), "alloc bpb");
        checkCu(cu.cuMemAlloc_v2(&d_lr, n_pop * @sizeOf(f32)), "alloc lr");
        checkCu(cu.cuMemAlloc_v2(&d_clip, n_pop * @sizeOf(f32)), "alloc clip");
        checkCu(cu.cuMemAlloc_v2(&d_uoro, n_pop * uoro_str * @sizeOf(f32)), "alloc uoro");

        return .{
            .n_pop = n_pop,
            .D = D_val,
            .M = M_val,
            .chunk_c = C_val,
            .n_total = n_tot,
            .scr_stride = scr_str,
            .opt_scr_stride = opt_str,
            .ctx = ctx,
            .mod = mod,
            .fn_eval = fn_eval,
            .fn_bptt = fn_bptt,
            .fn_opt = fn_opt,
            .fn_opt_radam = fn_opt_radam,
            .fn_opt_prep = fn_opt_prep,
            .fn_opt_axpby = fn_opt_axpby,
            .fn_opt_apply = fn_opt_apply,
            .blas = blas,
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
            .d_clip = d_clip,
            .d_uoro = d_uoro,
            .uoro_stride = uoro_str,
        };
    }

    fn deinit(self: *GpuArena) void {
        if (self.blas != null) _ = cu.cublasDestroy_v2(self.blas);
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
        _ = cu.cuMemFree_v2(self.d_clip);
        _ = cu.cuMemFree_v2(self.d_uoro);
    }

    fn zeroOptState(self: *GpuArena) void {
        const w_bytes = self.n_pop * self.n_total * @sizeOf(f32);
        checkCu(cu.cuMemsetD8Async(self.d_M, 0, w_bytes, null), "zero M");
        checkCu(cu.cuMemsetD8Async(self.d_V, 0, w_bytes, null), "zero V");
        checkCu(cu.cuMemsetD8Async(self.d_uoro, 0, self.n_pop * self.uoro_stride * @sizeOf(f32), null), "zero uoro");
        checkCu(cu.cuCtxSynchronize(), "sync zeroOpt");
    }

    fn zeroUoroState(self: *GpuArena) void {
        checkCu(cu.cuMemsetD8Async(self.d_uoro, 0, self.n_pop * self.uoro_stride * @sizeOf(f32), null), "zero uoro");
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
        checkCu(cu.cuLaunchKernel(self.fn_eval, @intCast(self.n_pop), 1, 1, @intCast(self.D), 1, 1, 0, null, &args, null), "launch eval");
        checkCu(cu.cuCtxSynchronize(), "sync eval");
        checkCu(cu.cuMemcpyDtoH_v2(h_out_bpb.ptr, self.d_bpb, self.n_pop * @sizeOf(f32)), "DtoH eval bpb");
    }

    fn bpttAccum(self: *GpuArena, h_seqs: []const u8, scale: f32, zero_grad: u32, flags: u32, uoro_seed: u32, h_out_bpb: ?[]f32) void {
        checkCu(cu.cuMemcpyHtoD_v2(self.d_seqs, h_seqs.ptr, h_seqs.len), "HtoD seqs");
        var p_w = self.d_W;
        var p_g = self.d_G;
        var p_scr = self.d_scr;
        var p_uoro = self.d_uoro;
        var p_s = self.d_seqs;
        var p_sc = scale;
        var p_zg = zero_grad;
        var p_fl = flags;
        var p_sd = uoro_seed;
        var p_o = self.d_bpb;
        if (self.D == 256) {
            var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_g), @ptrCast(&p_scr), @ptrCast(&p_uoro), @ptrCast(&p_s), @ptrCast(&p_sc), @ptrCast(&p_zg), @ptrCast(&p_fl), @ptrCast(&p_sd), @ptrCast(&p_o) };
            checkCu(cu.cuLaunchKernel(self.fn_bptt, @intCast(self.n_pop), 1, 1, @intCast(self.D), 1, 1, 0, null, &args, null), "launch bptt");
        } else {
            var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_g), @ptrCast(&p_scr), @ptrCast(&p_s), @ptrCast(&p_sc), @ptrCast(&p_zg), @ptrCast(&p_o) };
            checkCu(cu.cuLaunchKernel(self.fn_bptt, @intCast(self.n_pop), 1, 1, @intCast(self.D), 1, 1, 0, null, &args, null), "launch bptt");
        }
        if (h_out_bpb) |out| {
            checkCu(cu.cuCtxSynchronize(), "sync bptt");
            checkCu(cu.cuMemcpyDtoH_v2(out.ptr, self.d_bpb, self.n_pop * @sizeOf(f32)), "DtoH bptt bpb");
        }
    }

    fn optStep(self: *GpuArena, h_lr: []const f32, wd: f32) void {
        checkCu(cu.cuMemcpyHtoD_v2(self.d_lr, h_lr.ptr, self.n_pop * @sizeOf(f32)), "HtoD lr");
        if (self.D != 256) {
            var p_w = self.d_W;
            var p_g = self.d_G;
            var p_m = self.d_M;
            var p_v = self.d_V;
            var p_x = self.d_xscr;
            var p_lr = self.d_lr;
            var p_wd = wd;
            var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_g), @ptrCast(&p_m), @ptrCast(&p_v), @ptrCast(&p_x), @ptrCast(&p_lr), @ptrCast(&p_wd) };
            checkCu(cu.cuLaunchKernel(self.fn_opt, @intCast(self.n_pop), 1, 1, @intCast(self.D), 1, 1, 0, null, &args, null), "launch opt");
            return;
        }
        // D=256 Tensor-Core Batched Muon (exact 5-iter Newton-Schulz via cublasGemmStridedBatchedEx BF16 Tensor Cores!)
        const n_pop_u32: u32 = @intCast(self.n_pop);
        {
            var p_w = self.d_W;
            var p_g = self.d_G;
            var p_m = self.d_M;
            var p_v = self.d_V;
            var p_lr = self.d_lr;
            var p_cl = self.d_clip;
            var p_wd = wd;
            var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_g), @ptrCast(&p_m), @ptrCast(&p_v), @ptrCast(&p_lr), @ptrCast(&p_cl), @ptrCast(&p_wd) };
            checkCu(cu.cuLaunchKernel(self.fn_opt_radam, n_pop_u32, 1, 1, 256, 1, 1, 0, null, &args, null), "opt_radam");
        }
        const offs = [4]u32{ 65536, 196608, 282624, 348160 };
        const rows = [4]u32{ 512, 324, 256, 256 };
        // Exact Spectral uP (matching mslot_model.zig): lr_muon = lr * sqrt(R / D) / sqrt(L) (L=2 -> /sqrt(2))
        const lr_scales = [4]f32{ 1.0, 0.79549513, 0.70710678, 0.70710678 };
        const stride_f: c_longlong = @intCast(self.opt_scr_stride);
        const off_xb: u32 = 131072;
        const off_a: u32 = 262144;
        const off_b: u32 = 327680;
        const ptr_x = self.d_xscr;
        const ptr_xb = self.d_xscr + @as(usize, off_xb) * 4;
        const ptr_a = self.d_xscr + @as(usize, off_a) * 4;
        const ptr_b = self.d_xscr + @as(usize, off_b) * 4;
        var one: f32 = 1.0;
        var zero: f32 = 0.0;
        const ct = cu.CUBLAS_COMPUTE_32F_FAST_16BF;
        const algo = cu.CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        const batch_i: c_int = @intCast(self.n_pop);

        for (0..4) |mi| {
            var p_off = offs[mi];
            var p_r = rows[mi];
            {
                var p_g = self.d_G;
                var p_m = self.d_M;
                var p_x = self.d_xscr;
                var p_cl = self.d_clip;
                var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_m), @ptrCast(&p_x), @ptrCast(&p_cl), @ptrCast(&p_off), @ptrCast(&p_r) };
                checkCu(cu.cuLaunchKernel(self.fn_opt_prep, n_pop_u32, 1, 1, 256, 1, 1, 0, null, &args, null), "opt_prep");
            }
            const R_i: c_int = @intCast(rows[mi]);
            var n_mat: u32 = rows[mi] * 256;
            var n_ab: u32 = 65536;
            var p_xscr = self.d_xscr;
            var d_zero: u32 = 0;
            var d_xb: u32 = off_xb;
            var d_a: u32 = off_a;
            var d_b: u32 = off_b;
            var c_a2: f32 = 2.0315;
            var c_a1: f32 = -4.7750;
            var c_x1: f32 = 3.4445;
            var c_xb: f32 = 1.0;
            for (0..5) |_| {
                // 1. A_cm = X_cm * X_cm^T  (256 x 256, k = R)
                checkCu(cu.cublasGemmStridedBatchedEx(
                    self.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 256, 256, R_i,
                    &one, ptr_x, cu.CUDA_R_32F, 256, stride_f,
                    ptr_x, cu.CUDA_R_32F, 256, stride_f,
                    &zero, ptr_a, cu.CUDA_R_32F, 256, stride_f,
                    batch_i, ct, algo,
                ), "ns A=XtX");
                // 2. B_cm = A_cm * A_cm  (256 x 256), then B = 2.0315*B - 4.7750*A
                checkCu(cu.cublasGemmStridedBatchedEx(
                    self.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 256, 256, 256,
                    &one, ptr_a, cu.CUDA_R_32F, 256, stride_f,
                    ptr_a, cu.CUDA_R_32F, 256, stride_f,
                    &zero, ptr_b, cu.CUDA_R_32F, 256, stride_f,
                    batch_i, ct, algo,
                ), "ns B=A2");
                var args_b = [_]*anyopaque{ @ptrCast(&p_xscr), @ptrCast(&d_b), @ptrCast(&d_a), @ptrCast(&c_a2), @ptrCast(&c_a1), @ptrCast(&n_ab) };
                checkCu(cu.cuLaunchKernel(self.fn_opt_axpby, n_pop_u32, 1, 1, 256, 1, 1, 0, null, &args_b, null), "opt_b_comb");
                // 3. XB_cm = B_cm * X_cm  (256 x R, k = 256, since B is symmetric!), then X = 3.4445*X + XB
                checkCu(cu.cublasGemmStridedBatchedEx(
                    self.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 256, R_i, 256,
                    &one, ptr_b, cu.CUDA_R_32F, 256, stride_f,
                    ptr_x, cu.CUDA_R_32F, 256, stride_f,
                    &zero, ptr_xb, cu.CUDA_R_32F, 256, stride_f,
                    batch_i, ct, algo,
                ), "ns XB");
                var args_x = [_]*anyopaque{ @ptrCast(&p_xscr), @ptrCast(&d_zero), @ptrCast(&d_xb), @ptrCast(&c_x1), @ptrCast(&c_xb), @ptrCast(&n_mat) };
                checkCu(cu.cuLaunchKernel(self.fn_opt_axpby, n_pop_u32, 1, 1, 256, 1, 1, 0, null, &args_x, null), "opt_x_comb");
            }
            {
                var p_w = self.d_W;
                var p_x = self.d_xscr;
                var p_lr = self.d_lr;
                var p_ls = lr_scales[mi];
                var p_wd = wd;
                var args = [_]*anyopaque{ @ptrCast(&p_w), @ptrCast(&p_x), @ptrCast(&p_lr), @ptrCast(&p_off), @ptrCast(&p_r), @ptrCast(&p_ls), @ptrCast(&p_wd) };
                checkCu(cu.cuLaunchKernel(self.fn_opt_apply, n_pop_u32, 1, 1, 256, 1, 1, 0, null, &args, null), "opt_apply");
            }
        }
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
    const n_slots: usize = max_nid + 1;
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
    use_uoro: bool,
    out_best_W: []f32,
    out_best_bpb: []f32,
) !void {
    arena.uploadWeights(h_W);
    arena.zeroOptState();

    const pop_size = arena.n_pop;
    const c_len = arena.chunk_c;
    const seq_str = c_len + 1;
    const batch_seqs = try gpa.alloc(u8, pop_size * seq_str);
    defer gpa.free(batch_seqs);
    const bpb_cur = try gpa.alloc(f32, pop_size);
    defer gpa.free(bpb_cur);
    const lr_arr = try gpa.alloc(f32, pop_size);
    defer gpa.free(lr_arr);
    const stall_cnt = try gpa.alloc(u8, pop_size);
    defer gpa.free(stall_cnt);
    @memset(stall_cnt, 0);
    @memset(out_best_bpb, 99.0);
    @memcpy(out_best_W, h_W);

    const w_sum = 1.0 + dev.PHI_INV1 + dev.PHI_INV2 + dev.PHI_INV3;
    const lane_w = [4]f32{ 1.0 / w_sum, dev.PHI_INV1 / w_sum, dev.PHI_INV2 / w_sum, dev.PHI_INV3 / w_sum };
    const ring_cap: usize = 256;
    const ring_off = try gpa.alloc(u32, pop_size * ring_cap);
    defer gpa.free(ring_off);
    const ring_bpb = try gpa.alloc(f32, pop_size * ring_cap);
    defer gpa.free(ring_bpb);
    const ring_len = try gpa.alloc(u32, pop_size);
    defer gpa.free(ring_len);
    @memset(ring_len, 0);

    var prng = std.Random.DefaultPrng.init(seed_base);
    const rng = prng.random();
    const t_len = train_bufs[0].len;

    const lane0_flags: u32 = if (use_uoro) 3 else 1; // bit0=persistent (h0,H1) carry, bit1=q1d+q2d Unitary-UORO
    var prev_pos: usize = 0;
    for (0..max_steps) |st| {
        // Lane 0 (Awake): strict chronological cursor with persistent state carry + Unitary-UORO!
        const pos = (st * c_len) % (t_len - seq_str - 1);
        if (st > 0 and pos < prev_pos) arena.zeroUoroState();
        prev_pos = pos;
        for (0..pop_size) |e| {
            @memcpy(batch_seqs[e * seq_str ..][0..seq_str], train_bufs[e][pos .. pos + seq_str]);
        }
        const u_seed: u32 = @truncate((seed_base *% 2654435761) +% (@as(u64, st) *% 1013904223) +% 1);
        arena.bpttAccum(batch_seqs, lane_w[0], 1, lane0_flags, u_seed, bpb_cur);

        // Record awake ripple in each embryo's causal ring
        for (0..pop_size) |e| {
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
                for (0..pop_size) |e| {
                    const avail = @min(ring_len[e], @as(u32, ring_cap));
                    const span = @min(spans[li], avail);
                    const newest = (ring_len[e] - 1) % ring_cap;
                    const d1 = rng.uintLessThan(u32, span);
                    const d2 = rng.uintLessThan(u32, span);
                    const s1 = (newest + ring_cap - d1) % ring_cap;
                    const s2 = (newest + ring_cap - d2) % ring_cap;
                    const pick = if (ring_bpb[e * ring_cap + s1] >= ring_bpb[e * ring_cap + s2]) s1 else s2;
                    const roff = ring_off[e * ring_cap + pick];
                    @memcpy(batch_seqs[e * seq_str ..][0..seq_str], train_bufs[e][roff .. roff + seq_str]);
                }
                arena.bpttAccum(batch_seqs, lane_w[li + 1], 0, 0, 0, null);
            }
        }

        const wf: f32 = if (st < 100) @as(f32, @floatFromInt(st + 1)) / 100.0 else 1.0;
        var active: usize = 0;
        for (0..pop_size) |e| {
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
            const n_tot = arena.n_total;
            for (0..pop_size) |e| {
                if (bpb_cur[e] < out_best_bpb[e] - 0.002) {
                    out_best_bpb[e] = bpb_cur[e];
                    @memcpy(out_best_W[e * n_tot ..][0..n_tot], h_W[e * n_tot ..][0..n_tot]);
                    stall_cnt[e] = 0;
                    n_imp += 1;
                } else {
                    stall_cnt[e] += 1;
                }
                sum_best += out_best_bpb[e];
            }
            std.debug.print("    step={d:5}/{d} | active={d:4}/{d} | improved={d:4} | mean_best_BPB={d:.4}\n", .{
                st + 1, max_steps, active, pop_size, n_imp, sum_best / @as(f64, @floatFromInt(pop_size)),
            });
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var do_verify = false;
    var do_evolve = false;
    var do_resume = false;
    var use_uoro = true;
    var d_dim: usize = 64;
    var pop_size: usize = 1024;
    var lr_override: f32 = 0.0;
    var n_waves: usize = 2;
    var max_steps: usize = 2500;
    var out_dir: []const u8 = "eval_data/apex64";
    var manifest_path: []const u8 = "eval_data/niche64_manifest.tsv";
    var seed_apex_dir: []const u8 = "";
    var seed_state_path: []const u8 = "";
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--verify")) do_verify = true;
        if (std.mem.eql(u8, arg, "--evolve")) do_evolve = true;
        if (std.mem.eql(u8, arg, "--resume")) do_resume = true;
        if (std.mem.eql(u8, arg, "--uoro")) use_uoro = true;
        if (std.mem.eql(u8, arg, "--no-uoro")) use_uoro = false;
        if (std.mem.eql(u8, arg, "--d")) d_dim = try std.fmt.parseInt(usize, args_it.next() orelse "64", 10);
        if (std.mem.eql(u8, arg, "--pop")) pop_size = try std.fmt.parseInt(usize, args_it.next() orelse "1024", 10);
        if (std.mem.eql(u8, arg, "--lr")) lr_override = try std.fmt.parseFloat(f32, args_it.next() orelse "0");
        if (std.mem.eql(u8, arg, "--waves")) n_waves = try std.fmt.parseInt(usize, args_it.next() orelse "2", 10);
        if (std.mem.eql(u8, arg, "--max-steps")) max_steps = try std.fmt.parseInt(usize, args_it.next() orelse "2500", 10);
        if (std.mem.eql(u8, arg, "--out-dir")) out_dir = args_it.next() orelse "eval_data/apex64";
        if (std.mem.eql(u8, arg, "--manifest")) manifest_path = args_it.next() orelse "eval_data/niche64_manifest.tsv";
        if (std.mem.eql(u8, arg, "--seed-apex")) seed_apex_dir = args_it.next() orelse "";
        if (std.mem.eql(u8, arg, "--seed-state")) seed_state_path = args_it.next() orelse "";
    }
    const n_niches: usize = pop_size / PER_NICHE;
    if (n_niches == 0 or n_niches > MAX_NICHES or n_niches * PER_NICHE != pop_size) return error.InvalidPopSize;

    // Install graceful SIGINT/SIGTERM handler for bit-identical stop & resume!
    const sa = std.posix.Sigaction{
        .handler = .{ .handler = handleStopSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.INT, &sa, null);
    std.posix.sigaction(std.posix.SIG.TERM, &sa, null);

    if (do_verify) {
        std.debug.print("========================================================================\n", .{});
        std.debug.print("[RTX 5090 MEGA-HATCHERY VERIFY] D={d} L=2 CPU/GPU Parity + 1,024-Embryo Benchmark\n", .{d_dim});
        std.debug.print("========================================================================\n", .{});
        var arena = GpuArena.init(pop_size, d_dim);
        defer arena.deinit();
        const n_tot = arena.n_total;

        const h_W = try gpa.alloc(f32, pop_size * n_tot);
        defer gpa.free(h_W);
        var m0 = try hxh.HxhModel.initRandom(gpa, arena.D, 2, arena.M, 42);
        defer m0.deinit(gpa);
        for (0..pop_size) |e| @memcpy(h_W[e * n_tot ..][0..n_tot], m0.W);
        arena.uploadWeights(h_W);
        arena.zeroOptState();

        // Load 2 KB of enwik8 for exact parity check
        const val_buf = try gpa.alloc(u8, EVAL_LEN);
        defer gpa.free(val_buf);
        try readSliceAt(io, "eval_data/enwik8", 0, val_buf);
        const eval_seqs = try gpa.alloc(u8, pop_size * EVAL_LEN);
        defer gpa.free(eval_seqs);
        for (0..pop_size) |e| @memcpy(eval_seqs[e * EVAL_LEN ..][0..EVAL_LEN], val_buf);

        std.debug.print("  [1/3] Running CPU eval + GPU evalBatch...\n", .{});
        const cpu_bpb = try dev.evalValBpb(&m0, gpa, val_buf);
        const gpu_bpbs = try gpa.alloc(f32, pop_size);
        defer gpa.free(gpu_bpbs);
        arena.evalBatch(eval_seqs, EVAL_LEN, gpu_bpbs);
        std.debug.print("  [EVAL PARITY] CPU={d:.6} BPB | GPU[0]={d:.6} BPB | diff={d:.6}\n", .{
            cpu_bpb, gpu_bpbs[0], @abs(cpu_bpb - @as(f64, gpu_bpbs[0])),
        });

        // Benchmark 50 full B=4 BPTT + Resolvent Muon + Resolvent Adam steps across ALL pop_size embryos!
        std.debug.print("  [2/3] Benchmarking 50 steps x B=4 x {d} embryos...\n", .{pop_size});
        const v_str = arena.chunk_c + 1;
        const seqs_b = try gpa.alloc(u8, pop_size * v_str);
        defer gpa.free(seqs_b);
        for (0..pop_size) |e| @memcpy(seqs_b[e * v_str ..][0..v_str], val_buf[0..v_str]);
        const lrs = try gpa.alloc(f32, pop_size);
        defer gpa.free(lrs);
        const v_lr: f32 = if (arena.D == 256) 1.0e-3 else 4.0e-3;
        @memset(lrs, v_lr);

        const v_flags: u32 = if (use_uoro) 3 else 1;
        const t0 = std.Io.Timestamp.now(io, .awake);
        arena.bpttAccum(seqs_b, 0.447, 1, v_flags, 1, null);
        checkCu(cu.cuCtxSynchronize(), "sync 1 bptt");
        const t1 = std.Io.Timestamp.now(io, .awake);
        std.debug.print("  [1x BPTT+UORO (1,024 embryos, C={d}, uoro={})] {d:.2} ms\n", .{ arena.chunk_c, use_uoro, @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1.0e6 });

        arena.optStep(lrs, 0.02);
        checkCu(cu.cuCtxSynchronize(), "sync 1 opt");
        const t2 = std.Io.Timestamp.now(io, .awake);
        std.debug.print("  [1x MUON+RADAM OPT (1,024 embryos)] {d:.2} ms\n", .{@as(f64, @floatFromInt(t1.durationTo(t2).nanoseconds)) / 1.0e6});

        const t3 = std.Io.Timestamp.now(io, .awake);
        for (0..50) |si| {
            arena.bpttAccum(seqs_b, 0.447, 1, v_flags, @intCast(si + 1), null);
            arena.bpttAccum(seqs_b, 0.276, 0, 0, 0, null);
            arena.bpttAccum(seqs_b, 0.171, 0, 0, 0, null);
            arena.bpttAccum(seqs_b, 0.106, 0, 0, 0, null);
            arena.optStep(lrs, 0.02);
        }
        checkCu(cu.cuCtxSynchronize(), "sync bench");
        const dt_ns = t3.untilNow(io, .awake).nanoseconds;
        const dt_s = @as(f64, @floatFromInt(dt_ns)) / 1.0e9;
        const tot_bytes = 50.0 * 4.0 * @as(f64, @floatFromInt(arena.chunk_c)) * @as(f64, @floatFromInt(pop_size));
        arena.evalBatch(eval_seqs, EVAL_LEN, gpu_bpbs);
        std.debug.print("  [50 STEPS x B=4 x {d} EMBRYOS] {d:.2}s | {d:.1} MB/s aggregate | post-50 BPB={d:.4}\n", .{
            pop_size, dt_s, (tot_bytes / 1.0e6) / dt_s, gpu_bpbs[0],
        });
        return;
    }

    if (do_evolve) {
        try std.Io.Dir.cwd().createDirPath(io, out_dir);
        var manifest = try loadManifest(gpa, io, manifest_path);
        defer manifest.deinit(gpa);
        const niches = manifest.slots;

        var arena = GpuArena.init(pop_size, d_dim);
        defer arena.deinit();
        const n_tot = arena.n_total;
        const lr_up: f32 = if (arena.D == 256) 1.0e-3 else 4.0e-3; // Exact Spectral uP (mslot_model.zig): lr=1.0e-3 -> E_in=lr/sqrt(D), bg=lr/sqrt(L), Muon=lr*sqrt(R/D)/sqrt(L)
        const lr_wave: f32 = if (lr_override > 0.0) lr_override else lr_up;
        if (lr_override > 0.0) {
            std.debug.print("[WARNING] --lr {e:.2} overrides canonical Spectral uP default ({e:.2})!\n", .{ lr_override, lr_up });
        }
        if (use_uoro and arena.D == 256) {
            std.debug.print("[UORO] All-layer q1d+q2d Unitary-UORO + persistent (h0, H1) state carry ENABLED (default ON; pop={d}, islands={d}, C={d})\n", .{ pop_size, n_niches, arena.chunk_c });
        } else if (!use_uoro) {
            std.debug.print("[WARNING] --no-uoro disabled online RTRL cross-chunk credit assignment! Long-horizon credit past C={d} is truncated.\n", .{arena.chunk_c});
        }

        const slice_bytes: usize = 512 * 1024; // 512 KB chronological window per embryo per wave
        const train_raw = try gpa.alloc(u8, pop_size * (slice_bytes + EVAL_LEN));
        defer gpa.free(train_raw);
        const train_bufs = try gpa.alloc([]const u8, pop_size);
        defer gpa.free(train_bufs);
        const val_seqs = try gpa.alloc(u8, pop_size * EVAL_LEN);
        defer gpa.free(val_seqs);

        const niche_probes = try gpa.alloc(u8, n_niches * EVAL_LEN);
        defer gpa.free(niche_probes);
        for (0..n_niches) |ni| {
            const slot_id = if (manifest.n_slots >= pop_size) ni * PER_NICHE else ni;
            const sl = niches[slot_id].items[niches[slot_id].items.len - 1];
            try readSliceAt(io, sl.path, sl.offset, niche_probes[ni * EVAL_LEN ..][0..EVAL_LEN]);
        }

        const vet_W = try gpa.alloc(f32, pop_size * n_tot);
        defer gpa.free(vet_W);
        const vet_bpb = try gpa.alloc(f32, pop_size);
        defer gpa.free(vet_bpb);
        const vet_mask = try gpa.alloc(u128, pop_size);
        defer gpa.free(vet_mask);
        const vet_age = try gpa.alloc(u8, pop_size);
        defer gpa.free(vet_age);

        const imm_W = try gpa.alloc(f32, pop_size * n_tot);
        defer gpa.free(imm_W);
        const imm_best_W = try gpa.alloc(f32, pop_size * n_tot);
        defer gpa.free(imm_best_W);
        const imm_bpb = try gpa.alloc(f32, pop_size);
        defer gpa.free(imm_bpb);

        var st_path_buf: [512]u8 = undefined;
        const state_path = try std.fmt.bufPrint(&st_path_buf, "{s}/arena_state.bin", .{out_dir});
        var start_wave: usize = 0;
        var seeded_pop: usize = 0;
        if (do_resume) {
            if (try loadArenaState(io, gpa, state_path, arena.D, arena.M, n_tot, pop_size, vet_W, vet_bpb, vet_mask, vet_age)) |cw| {
                start_wave = cw;
                std.debug.print("[RESUME] Loaded bit-identical Arena state from {s} (D={d} L=2 M={d} pop={d}, resuming at Wave {d}/{d})\n", .{
                    state_path, arena.D, arena.M, pop_size, start_wave + 1, n_waves,
                });
            }
        }
        if (start_wave == 0 and seed_state_path.len > 0) {
            seeded_pop = try loadSeedState(io, gpa, seed_state_path, arena.D, arena.M, n_tot, vet_W, vet_mask, vet_age);
            std.debug.print("[SEED-STATE] Seeded slots 0..{d} from {s} into {d}-embryo unified playground!\n", .{ seeded_pop - 1, seed_state_path, pop_size });
        }

        for (start_wave..n_waves) |wave| {
            std.debug.print("\n========================================================================\n", .{});
            std.debug.print("[WAVE {d}/{d}] HATCHING {d} D={d}xL2xM{d} CHRONOLOGICAL EMBRYOS ({d} ISLANDS)\n", .{ wave + 1, n_waves, pop_size, arena.D, arena.M, n_niches });
            std.debug.print("========================================================================\n", .{});

            // Load pop_size fresh unseen chronological slices
            for (0..n_niches) |ni| {
                for (0..PER_NICHE) |si| {
                    const e = ni * PER_NICHE + si;
                    const slot_id = if (manifest.n_slots >= pop_size) e else ni;
                    const n_avail = niches[slot_id].items.len;
                    const idx = if (manifest.n_slots >= pop_size) (wave % n_avail) else ((wave * PER_NICHE + si) % n_avail);
                    const sl = niches[slot_id].items[idx];
                    const dst = train_raw[e * (slice_bytes + EVAL_LEN) ..][0 .. slice_bytes + EVAL_LEN];
                    try readSliceAt(io, sl.path, sl.offset, dst);
                    train_bufs[e] = dst[0..slice_bytes];
                    @memcpy(val_seqs[e * EVAL_LEN ..][0..EVAL_LEN], dst[slice_bytes .. slice_bytes + EVAL_LEN]);
                    if (wave == 0 and e < seeded_pop) {
                        @memcpy(imm_W[e * n_tot ..][0..n_tot], vet_W[e * n_tot ..][0..n_tot]);
                    } else if (wave == 0 and si == 0 and seed_apex_dir.len > 0) {
                        var pbuf: [512]u8 = undefined;
                        const ck_p = try std.fmt.bufPrint(&pbuf, "{s}/niche_{d:0>2}.v6ckpt", .{ seed_apex_dir, ni });
                        var m_seed = try hxh.HxhModel.loadCkpt(gpa, io, ck_p, true);
                        @memcpy(imm_W[e * n_tot ..][0..n_tot], m_seed.W);
                        m_seed.deinit(gpa);
                    } else {
                        var m_tmp = try hxh.HxhModel.initRandom(gpa, arena.D, 2, arena.M, @intCast(10000 * (wave + 1) + e));
                        @memcpy(imm_W[e * n_tot ..][0..n_tot], m_tmp.W);
                        m_tmp.deinit(gpa);
                    }
                }
            }

            try hatchWaveOnGpu(&arena, gpa, imm_W, train_bufs, val_seqs, lr_wave, max_steps, 5000 + wave, use_uoro, imm_best_W, imm_bpb);

            if (wave == 0) {
                @memcpy(vet_W, imm_best_W);
                @memcpy(vet_bpb, imm_bpb);
                for (0..n_niches) |ni| {
                    for (0..PER_NICHE) |si| {
                        const e = ni * PER_NICHE + si;
                        if (e >= seeded_pop) {
                            vet_mask[e] = @as(u128, 1) << @intCast(ni);
                            vet_age[e] = 0;
                        }
                    }
                }
            } else {
                // IMMIGRATION PULSE: pop_size Veterans + pop_size Fresh Immigrants -> 32/niche -> select Top-16/niche!
                std.debug.print("  [IMMIGRATION PULSE] Merging {d} Veterans + {d} Fresh Immigrants -> Top {d}\n", .{ pop_size, pop_size, pop_size });
                arena.uploadWeights(vet_W);
                const vet_new_bpb = try gpa.alloc(f32, pop_size);
                defer gpa.free(vet_new_bpb);
                arena.evalBatch(val_seqs, EVAL_LEN, vet_new_bpb);

                var n_imm_won: usize = 0;
                for (0..n_niches) |ni| {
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
                    const next_W = try gpa.alloc(f32, PER_NICHE * n_tot);
                    defer gpa.free(next_W);
                    var next_m: [PER_NICHE]u128 = undefined;
                    var next_a: [PER_NICHE]u8 = undefined;
                    for (0..PER_NICHE) |si| {
                        const c = cands[si];
                        if (c.is_imm) {
                            @memcpy(next_W[si * n_tot ..][0..n_tot], imm_best_W[c.idx * n_tot ..][0..n_tot]);
                            next_m[si] = @as(u128, 1) << @intCast(ni);
                            next_a[si] = 0;
                            n_imm_won += 1;
                        } else {
                            @memcpy(next_W[si * n_tot ..][0..n_tot], vet_W[c.idx * n_tot ..][0..n_tot]);
                            next_m[si] = vet_mask[c.idx];
                            next_a[si] = vet_age[c.idx];
                        }
                        vet_bpb[ni * PER_NICHE + si] = c.bpb;
                    }
                    @memcpy(vet_W[ni * PER_NICHE * n_tot ..][0 .. PER_NICHE * n_tot], next_W);
                    for (0..PER_NICHE) |si| {
                        vet_mask[ni * PER_NICHE + si] = next_m[si];
                        vet_age[ni * PER_NICHE + si] = next_a[si];
                    }
                }
                std.debug.print("  >>> Immigration survivors: {d}/{d} fresh immigrants entered the veteran gene pool!\n", .{ n_imm_won, pop_size });
            }

            // DARWINIAN SEXUAL HAPLOID ARENA LOOP (runs until Top-N elite mean BPB stalls!)
            std.debug.print("  [DARWINIAN ARENA] {d}-Niche Island Speciation + u128 Outbreeding (auto-stall)...\n", .{n_niches});
            var prev_top64: f64 = 99.0;
            var arena_stall: usize = 0;
            var gen: usize = 0;
            var ma = try hxh.HxhModel.initRandom(gpa, arena.D, 2, arena.M, 1);
            defer ma.deinit(gpa);
            var mb = try hxh.HxhModel.initRandom(gpa, arena.D, 2, arena.M, 2);
            defer mb.deinit(gpa);
            var mc = try hxh.HxhModel.initRandom(gpa, arena.D, 2, arena.M, 3);
            defer mc.deinit(gpa);

            while (arena_stall < 2 and gen < 6) : (gen += 1) {
                var niche_best_idx: [MAX_NICHES]usize = undefined;
                var top64_sum: f64 = 0.0;
                for (0..n_niches) |ni| {
                    var best_e = ni * PER_NICHE;
                    for (1..PER_NICHE) |si| {
                        const e = ni * PER_NICHE + si;
                        if (vet_bpb[e] < vet_bpb[best_e]) best_e = e;
                    }
                    niche_best_idx[ni] = best_e;
                    top64_sum += vet_bpb[best_e];
                }
                const top64_mean = top64_sum / @as(f64, @floatFromInt(n_niches));
                std.debug.print("    Arena Gen {d}: Top-{d} Niche-Apex Mean BPB = {d:.4} (prev={d:.4})\n", .{ gen, n_niches, top64_mean, prev_top64 });
                if (top64_mean < prev_top64 - 0.003) {
                    prev_top64 = top64_mean;
                    arena_stall = 0;
                } else {
                    arena_stall += 1;
                    if (arena_stall >= 2) break;
                }

                // Breed 8 outbred Haploid children per niche (Parent A = niche elite, Parent B = min-overlap foreign elite!)
                for (0..n_niches) |ni| {
                    const RankE = struct { e: usize, bpb: f32 };
                    var rks: [PER_NICHE]RankE = undefined;
                    for (0..PER_NICHE) |si| rks[si] = .{ .e = ni * PER_NICHE + si, .bpb = vet_bpb[ni * PER_NICHE + si] };
                    std.mem.sort(RankE, &rks, {}, struct {
                        fn lt(_: void, a: RankE, b: RankE) bool {
                            return a.bpb < b.bpb;
                        }
                    }.lt);
                    var used_foreign: [MAX_NICHES]bool = @splat(false);
                    used_foreign[ni] = true;
                    for (0..PER_NICHE / 2) |ci| {
                        const pa_e = rks[ci].e;
                        const dst_e = rks[PER_NICHE / 2 + ci].e;
                        const mask_a = vet_mask[pa_e];
                        var best_j: usize = (ni + 1 + ci * 7 + gen * 13) % n_niches;
                        var best_ov: u32 = 999;
                        var best_union: u32 = 0;
                        for (0..n_niches) |step_j| {
                            const j = (ni + 1 + ci * 7 + gen * 13 + step_j) % n_niches;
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
                        @memcpy(ma.W, vet_W[pa_e * n_tot ..][0..n_tot]);
                        @memcpy(mb.W, vet_W[pb_e * n_tot ..][0..n_tot]);
                        try dev.meiosisSplice(&ma, &mb, &mc, gpa);
                        @memcpy(vet_W[dst_e * n_tot ..][0..n_tot], mc.W);
                        vet_mask[dst_e] = mask_a | vet_mask[pb_e];
                        vet_age[dst_e] = @min(vet_age[pa_e] + 1, 3);
                    }
                }
                const gen_steps = @min(@max(@as(usize, 600), max_steps / 4), max_steps);
                try hatchWaveOnGpu(&arena, gpa, vet_W, train_bufs, val_seqs, lr_wave * dev.PHI_INV1, gen_steps, 9000 + wave * 100 + gen, use_uoro, imm_best_W, vet_bpb);
                @memcpy(vet_W, imm_best_W);
            }

            // Dump live BPB telemetry + atomic bit-identical arena_state.bin after every wave!
            {
                var lpbuf: [256]u8 = undefined;
                const live_p = try std.fmt.bufPrint(&lpbuf, "{s}/live_arena_{d}.tsv", .{ out_dir, pop_size });
                var out_b: std.ArrayList(u8) = .empty;
                defer out_b.deinit(gpa);
                try out_b.appendSlice(gpa, "embryo_id\twave\tbpb\tpath\n");
                var lbuf: [512]u8 = undefined;
                for (0..pop_size) |e| {
                    const slot_id = if (manifest.n_slots >= pop_size) e else (e / PER_NICHE);
                    const pth = niches[slot_id].items[0].path;
                    const ln = try std.fmt.bufPrint(&lbuf, "{d}\t{d}\t{d:.4}\t{s}\n", .{ e, wave + 1, vet_bpb[e], pth });
                    try out_b.appendSlice(gpa, ln);
                }
                const lf = try std.Io.Dir.cwd().createFile(io, live_p, .{});
                defer lf.close(io);
                var lw = lf.writer(io, &.{});
                try lw.interface.writeAll(out_b.items);
            }
            try saveArenaState(io, state_path, arena.D, arena.M, n_tot, pop_size, wave + 1, vet_W, vet_bpb, vet_mask, vet_age);
            std.debug.print("  [CHECKPOINT] Saved bit-identical state -> {s} (completed_waves={d}/{d})\n", .{ state_path, wave + 1, n_waves });
            if (g_stop_requested.load(.seq_cst)) {
                std.debug.print("  [STOP] Graceful stop after Wave {d}/{d}. Resume bit-identically with --resume!\n", .{ wave + 1, n_waves });
                break;
            }
        }

        // HARVEST: Save all super-island apexes + all bonded niche apexes!
        std.debug.print("\n========================================================================\n", .{});
        std.debug.print("[HARVEST] SAVING APEX SUPER-EMBRYOS -> {s}/\n", .{out_dir});
        std.debug.print("========================================================================\n", .{});
        var m_save = try hxh.HxhModel.initRandom(gpa, arena.D, 2, arena.M, 1);
        defer m_save.deinit(gpa);
        var apex_sum: f64 = 0.0;
        var path_buf: [256]u8 = undefined;
        for (0..n_niches) |ni| {
            var best_e = ni * PER_NICHE;
            for (1..PER_NICHE) |si| {
                const e = ni * PER_NICHE + si;
                if (vet_bpb[e] < vet_bpb[best_e]) best_e = e;
            }
            @memcpy(m_save.W, vet_W[best_e * n_tot ..][0..n_tot]);
            const out_p = try std.fmt.bufPrint(&path_buf, "{s}/niche_{d:0>3}.v6ckpt", .{ out_dir, ni });
            try m_save.saveCkpt(io, out_p);
            apex_sum += vet_bpb[best_e];
        }
        if (manifest.n_slots >= pop_size) {
            for (0..pop_size) |e| {
                @memcpy(m_save.W, vet_W[e * n_tot ..][0..n_tot]);
                const out_p = try std.fmt.bufPrint(&path_buf, "{s}/niche_{d:0>4}.v6ckpt", .{ out_dir, e });
                try m_save.saveCkpt(io, out_p);
            }
            std.debug.print("  >>> ALL {d} BONDED NICHE APEXES SAVED (niche_0000..{d:0>4}.v6ckpt)!\n", .{ pop_size, pop_size - 1 });
        }
        std.debug.print("  >>> {d} SUPER-ISLAND APEXES SAVED! Mean Niche-Apex BPB = {d:.4} BPB\n", .{ n_niches, apex_sum / @as(f64, @floatFromInt(n_niches)) });
    }
}
