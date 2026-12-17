//! Bare-Metal NVIDIA CUDA Driver (`libcuda.so.1`) & `cuBLAS` (`libcublas.so.13`) `BF16` Tensor-Core
//! Bindings + Blackwell `96 MiB` L2 Persistence + `VramArena` (`src/cuda_sys.zig`).
//!
//! 100% Pure Zig — Zero Python, Zero PyTorch, Zero `nvcc`, Zero `cuSPARSELt`/`cuSOLVER` bloat.

const std = @import("std");

pub const CUresult = c_int;
pub const CUdevice = c_int;
pub const CUcontext = ?*anyopaque;
pub const CUmodule = ?*anyopaque;
pub const CUfunction = ?*anyopaque;
pub const CUstream = ?*anyopaque;
pub const CUevent = ?*anyopaque;
pub const CUdeviceptr = u64;

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 0x06;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;

pub const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

pub const CUaccessPolicyWindow = extern struct {
    base_ptr: ?*anyopaque = null,
    num_bytes: usize = 0,
    hitRatio: f32 = 1.0,
    hitProp: c_int = CU_ACCESS_PROPERTY_PERSISTING,
    missProp: c_int = CU_ACCESS_PROPERTY_STREAMING,
};

pub const CUstreamAttrValue = extern union {
    accessPolicyWindow: CUaccessPolicyWindow,
    pad: [64]u8,
};

pub extern "c" fn cuInit(flags: c_uint) CUresult;
pub extern "c" fn cuDeviceGet(device: *CUdevice, ordinal: c_int) CUresult;
pub extern "c" fn cuDeviceGetName(name: [*]u8, len: c_int, dev: CUdevice) CUresult;
pub extern "c" fn cuDeviceGetAttribute(pi: *c_int, attrib: c_int, dev: CUdevice) CUresult;
pub extern "c" fn cuDevicePrimaryCtxRetain(pctx: *CUcontext, dev: CUdevice) CUresult;
pub extern "c" fn cuCtxSetCurrent(ctx: CUcontext) CUresult;
pub extern "c" fn cuCtxSetLimit(limit: c_int, value: usize) CUresult;
pub extern "c" fn cuCtxSynchronize() CUresult;

pub extern "c" fn cuMemAlloc_v2(dptr: *CUdeviceptr, bytesize: usize) CUresult;
pub extern "c" fn cuMemFree_v2(dptr: CUdeviceptr) CUresult;
pub extern "c" fn cuMemAllocHost_v2(pp: *?*anyopaque, bytesize: usize) CUresult;
pub extern "c" fn cuMemFreeHost(p: ?*anyopaque) CUresult;

pub extern "c" fn cuMemcpyHtoD_v2(dstDevice: CUdeviceptr, srcHost: *const anyopaque, ByteCount: usize) CUresult;
pub extern "c" fn cuMemcpyDtoH_v2(dstHost: *anyopaque, srcDevice: CUdeviceptr, ByteCount: usize) CUresult;
pub extern "c" fn cuMemcpyDtoD_v2(dstDevice: CUdeviceptr, srcDevice: CUdeviceptr, ByteCount: usize) CUresult;
pub extern "c" fn cuMemcpyHtoDAsync_v2(dstDevice: CUdeviceptr, srcHost: *const anyopaque, ByteCount: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemcpyDtoHAsync_v2(dstHost: *anyopaque, srcDevice: CUdeviceptr, ByteCount: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemcpyDtoDAsync_v2(dstDevice: CUdeviceptr, srcDevice: CUdeviceptr, ByteCount: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemsetD8Async(dstDevice: CUdeviceptr, uc: u8, N: usize, hStream: CUstream) CUresult;
pub extern "c" fn cuMemsetD32Async(dstDevice: CUdeviceptr, ui: u32, N: usize, hStream: CUstream) CUresult;

pub extern "c" fn cuModuleLoadData(module: *CUmodule, image: *const anyopaque) CUresult;
pub extern "c" fn cuModuleGetFunction(hfunc: *CUfunction, hmod: CUmodule, name: [*:0]const u8) CUresult;
pub extern "c" fn cuLaunchKernel(
    f: CUfunction,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    hStream: CUstream,
    kernelParams: ?[*]*anyopaque,
    extra: ?[*]*anyopaque,
) CUresult;

pub extern "c" fn cuStreamCreate(phStream: *CUstream, Flags: c_uint) CUresult;
pub extern "c" fn cuStreamDestroy_v2(hStream: CUstream) CUresult;
pub extern "c" fn cuStreamSynchronize(hStream: CUstream) CUresult;
pub extern "c" fn cuStreamWaitEvent(hStream: CUstream, hEvent: CUevent, Flags: c_uint) CUresult;
pub extern "c" fn cuStreamSetAttribute(hStream: CUstream, attr: c_int, value: *const CUstreamAttrValue) CUresult;

pub extern "c" fn cuEventCreate(phEvent: *CUevent, Flags: c_uint) CUresult;
pub extern "c" fn cuEventDestroy_v2(hEvent: CUevent) CUresult;
pub extern "c" fn cuEventRecord(hEvent: CUevent, hStream: CUstream) CUresult;
pub extern "c" fn cuEventSynchronize(hEvent: CUevent) CUresult;
pub extern "c" fn cuEventElapsedTime(pMilliseconds: *f32, hStart: CUevent, hEnd: CUevent) CUresult;

pub const CUgraph = ?*anyopaque;
pub const CUgraphExec = ?*anyopaque;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub extern "c" fn cuStreamBeginCapture_v2(hStream: CUstream, mode: c_int) CUresult;
pub extern "c" fn cuStreamEndCapture(hStream: CUstream, phGraph: *CUgraph) CUresult;
pub extern "c" fn cuGraphInstantiateWithFlags(phGraphExec: *CUgraphExec, hGraph: CUgraph, flags: u64) CUresult;
pub extern "c" fn cuGraphLaunch(hGraphExec: CUgraphExec, hStream: CUstream) CUresult;
pub extern "c" fn cuGraphDestroy(hGraph: CUgraph) CUresult;
pub extern "c" fn cuGraphExecDestroy(hGraphExec: CUgraphExec) CUresult;

// `cuBLAS` (`libcublas.so.13`) & `cuBLASLt` (`libcublasLt.so.13`) — Native `BF16` & Blackwell `FP8 (E4M3)` Tensor-Core GEMMs
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUDA_R_8F_E4M3: c_int = 28;
pub const CUDA_R_8F_E5M2: c_int = 29;
pub const CUDA_R_4F_E2M1: c_int = 33;

pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_COMPUTE_32F_FAST_16BF: c_int = 75;
pub const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
pub const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: c_int = 1;
pub const CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0: c_int = 2;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

pub const cublasHandle_t = ?*anyopaque;
pub const cublasStatus_t = c_int;
pub const cublasLtHandle_t = ?*anyopaque;
pub const cublasLtMatmulDesc_t = ?*anyopaque;
pub const cublasLtMatrixLayout_t = ?*anyopaque;
pub const cublasLtMatmulPreference_t = ?*anyopaque;

pub const cublasLtMatmulAlgo_t = extern struct {
    data: [8]u64 = @splat(0),
};

pub const cublasLtMatmulHeuristicResult_t = extern struct {
    algo: cublasLtMatmulAlgo_t = .{},
    workspaceSize: usize = 0,
    state: cublasStatus_t = 0,
    wavesCount: f32 = 0.0,
    reserved: [4]c_int = @splat(0),
};

pub extern "c" fn cublasLtCreate(lightHandle: *cublasLtHandle_t) cublasStatus_t;
pub extern "c" fn cublasLtDestroy(lightHandle: cublasLtHandle_t) cublasStatus_t;
pub extern "c" fn cublasLtMatmulDescCreate(matmulDesc: *cublasLtMatmulDesc_t, computeType: c_int, scaleType: c_int) cublasStatus_t;
pub extern "c" fn cublasLtMatmulDescDestroy(matmulDesc: cublasLtMatmulDesc_t) cublasStatus_t;
pub extern "c" fn cublasLtMatmulDescSetAttribute(matmulDesc: cublasLtMatmulDesc_t, attr: c_int, buf: *const anyopaque, sizeInBytes: usize) cublasStatus_t;
pub extern "c" fn cublasLtMatrixLayoutCreate(matLayout: *cublasLtMatrixLayout_t, dataType: c_int, rows: u64, cols: u64, ld: i64) cublasStatus_t;
pub extern "c" fn cublasLtMatrixLayoutDestroy(matLayout: cublasLtMatrixLayout_t) cublasStatus_t;
pub extern "c" fn cublasLtMatmulPreferenceCreate(pref: *cublasLtMatmulPreference_t) cublasStatus_t;
pub extern "c" fn cublasLtMatmulPreferenceDestroy(pref: cublasLtMatmulPreference_t) cublasStatus_t;
pub extern "c" fn cublasLtMatmulPreferenceSetAttribute(pref: cublasLtMatmulPreference_t, attr: c_int, buf: *const anyopaque, sizeInBytes: usize) cublasStatus_t;
pub extern "c" fn cublasLtMatmulAlgoGetHeuristic(
    lightHandle: cublasLtHandle_t,
    operationDesc: cublasLtMatmulDesc_t,
    Adesc: cublasLtMatrixLayout_t,
    Bdesc: cublasLtMatrixLayout_t,
    Cdesc: cublasLtMatrixLayout_t,
    Ddesc: cublasLtMatrixLayout_t,
    preference: cublasLtMatmulPreference_t,
    requestedAlgoCount: c_int,
    heuristicResultsArray: [*]cublasLtMatmulHeuristicResult_t,
    returnAlgoCount: *c_int,
) cublasStatus_t;
pub extern "c" fn cublasLtMatmul(
    lightHandle: cublasLtHandle_t,
    computeDesc: cublasLtMatmulDesc_t,
    alpha: *const anyopaque,
    A: ?*const anyopaque,
    Adesc: cublasLtMatrixLayout_t,
    B: ?*const anyopaque,
    Bdesc: cublasLtMatrixLayout_t,
    beta: *const anyopaque,
    C: ?*const anyopaque,
    Cdesc: cublasLtMatrixLayout_t,
    D: ?*anyopaque,
    Ddesc: cublasLtMatrixLayout_t,
    algo: *const cublasLtMatmulAlgo_t,
    workspace: ?*anyopaque,
    workspaceSizeInBytes: usize,
    stream: CUstream,
) cublasStatus_t;

pub extern "c" fn cublasCreate_v2(handle: *cublasHandle_t) cublasStatus_t;
pub extern "c" fn cublasDestroy_v2(handle: cublasHandle_t) cublasStatus_t;
pub extern "c" fn cublasSetStream_v2(handle: cublasHandle_t, streamId: CUstream) cublasStatus_t;

pub extern "c" fn cublasGemmEx(
    handle: cublasHandle_t,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const anyopaque,
    A: CUdeviceptr,
    Atype: c_int,
    lda: c_int,
    B: CUdeviceptr,
    Btype: c_int,
    ldb: c_int,
    beta: *const anyopaque,
    C: CUdeviceptr,
    Ctype: c_int,
    ldc: c_int,
    computeType: c_int,
    algo: c_int,
) cublasStatus_t;

pub extern "c" fn cublasGemmStridedBatchedEx(
    handle: cublasHandle_t,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const anyopaque,
    A: CUdeviceptr,
    Atype: c_int,
    lda: c_int,
    strideA: c_longlong,
    B: CUdeviceptr,
    Btype: c_int,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const anyopaque,
    C: CUdeviceptr,
    Ctype: c_int,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
    computeType: c_int,
    algo: c_int,
) cublasStatus_t;

pub inline fn gemmStridedBatchedRowMajor(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    typeA: c_int,
    strideA: usize,
    d_B: CUdeviceptr,
    typeB: c_int,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    typeC: c_int,
    strideC: usize,
    batch_count: u32,
) void {
    var al = alpha;
    var be = beta;
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmStridedBatchedEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        @ptrCast(&al),
        d_B,
        typeB,
        ldb,
        @intCast(strideB),
        d_A,
        typeA,
        lda,
        @intCast(strideA),
        @ptrCast(&be),
        d_C,
        typeC,
        ldc,
        @intCast(strideC),
        @intCast(batch_count),
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    checkCu(rc, "cublasGemmStridedBatchedEx");
}

pub inline fn gemmStridedBatchedRowMajorTF32(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    strideA: usize,
    d_B: CUdeviceptr,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    strideC: usize,
    batch_count: u32,
) void {
    var al = alpha;
    var be = beta;
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmStridedBatchedEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        @ptrCast(&al),
        d_B,
        CUDA_R_32F,
        ldb,
        @intCast(strideB),
        d_A,
        CUDA_R_32F,
        lda,
        @intCast(strideA),
        @ptrCast(&be),
        d_C,
        CUDA_R_32F,
        ldc,
        @intCast(strideC),
        @intCast(batch_count),
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    checkCu(rc, "cublasGemmStridedBatchedEx(TF32)");
}

pub inline fn gemmStridedBatchedRowMajorBF16Fast(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    strideA: usize,
    d_B: CUdeviceptr,
    strideB: usize,
    beta: f32,
    d_C: CUdeviceptr,
    strideC: usize,
    batch_count: u32,
) void {
    var al = alpha;
    var be = beta;
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmStridedBatchedEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        @ptrCast(&al),
        d_B,
        CUDA_R_32F,
        ldb,
        @intCast(strideB),
        d_A,
        CUDA_R_32F,
        lda,
        @intCast(strideA),
        @ptrCast(&be),
        d_C,
        CUDA_R_32F,
        ldc,
        @intCast(strideC),
        @intCast(batch_count),
        CUBLAS_COMPUTE_32F_FAST_16BF,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    checkCu(rc, "cublasGemmStridedBatchedEx(FAST_16BF)");
}

pub inline fn checkCu(rc: c_int, comptime label: []const u8) void {
    if (rc != 0) std.debug.panic("CUDA/cuBLAS error in {s}: rc={d}", .{ label, rc });
}

/// Row-major `C [M, N] = alpha * opA(A) * opB(B) + beta * C` via column-major identity `C^T = opB(B)^T * opA(A)^T`.
/// When `typeA = typeB = CUDA_R_16BF`, `typeC = CUDA_R_32F`, `computeType = CUBLAS_COMPUTE_32F`,
/// `cuBLAS` executes on native Blackwell `BF16` Tensor Cores (`838 TFLOPS` on RTX 5090) with `FP32` accumulation.
pub inline fn gemmRowMajor(
    blas: cublasHandle_t,
    opA_row: c_int,
    opB_row: c_int,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    d_A: CUdeviceptr,
    typeA: c_int,
    d_B: CUdeviceptr,
    typeB: c_int,
    beta: f32,
    d_C: CUdeviceptr,
    typeC: c_int,
) void {
    var al = alpha;
    var be = beta;
    const lda: c_int = @intCast(if (opA_row == CUBLAS_OP_N) k else m);
    const ldb: c_int = @intCast(if (opB_row == CUBLAS_OP_N) n else k);
    const ldc: c_int = @intCast(n);
    const rc = cublasGemmEx(
        blas,
        opB_row,
        opA_row,
        @intCast(n),
        @intCast(m),
        @intCast(k),
        &al,
        d_B,
        typeB,
        ldb,
        d_A,
        typeA,
        lda,
        &be,
        d_C,
        typeC,
        ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    );
    if (rc != 0) std.debug.panic("cublasGemmEx failed: rc={d} (M={d}, N={d}, K={d})", .{ rc, m, n, k });
}

pub fn pinRegionInL2Sram(dev: CUdevice, stream: CUstream, d_base: CUdeviceptr, num_bytes: usize) usize {
    var max_persist_i32: c_int = 0;
    if (cuDeviceGetAttribute(&max_persist_i32, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev) != 0 or max_persist_i32 <= 0) {
        return 0;
    }
    const max_persist: usize = @intCast(max_persist_i32);
    const pin_bytes = @min(num_bytes, max_persist);
    if (pin_bytes == 0) return 0;
    _ = cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, pin_bytes);
    var attr = CUstreamAttrValue{
        .accessPolicyWindow = .{
            .base_ptr = @ptrFromInt(d_base),
            .num_bytes = pin_bytes,
            .hitRatio = 1.0,
            .hitProp = CU_ACCESS_PROPERTY_PERSISTING,
            .missProp = CU_ACCESS_PROPERTY_STREAMING,
        },
    };
    if (cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr) != 0) return 0;
    return pin_bytes;
}

pub const VramArena = struct {
    base: CUdeviceptr = 0,
    capacity: usize = 0,
    offset: usize = 0,

    pub fn init(cap_bytes: usize) VramArena {
        const aligned_cap = (cap_bytes + 255) & ~@as(usize, 255);
        var ptr: CUdeviceptr = 0;
        checkCu(cuMemAlloc_v2(&ptr, aligned_cap), "VramArena.init");
        return .{ .base = ptr, .capacity = aligned_cap, .offset = 0 };
    }

    pub fn deinit(self: *VramArena) void {
        if (self.base != 0) {
            _ = cuMemFree_v2(self.base);
            self.base = 0;
        }
    }

    pub inline fn mark(self: *const VramArena) usize {
        return self.offset;
    }

    pub inline fn resetTo(self: *VramArena, m: usize) void {
        self.offset = m;
    }

    pub inline fn alloc(self: *VramArena, bytes: usize) CUdeviceptr {
        const aligned = (bytes + 255) & ~@as(usize, 255);
        if (self.offset + aligned > self.capacity) {
            std.debug.panic("VramArena OOM: requested {d} B, used {d}/{d} B", .{ aligned, self.offset, self.capacity });
        }
        const out = self.base + self.offset;
        self.offset += aligned;
        return out;
    }
};

pub const Fp8PlanKey = struct {
    m: u32,
    n: u32,
    k: u32,
    type_a: c_int,
    type_b: c_int,
    type_c: c_int,
    scale_a: CUdeviceptr,
    scale_b: CUdeviceptr,
};

pub const Fp8Plan = struct {
    key: Fp8PlanKey,
    desc: cublasLtMatmulDesc_t,
    lay_a: cublasLtMatrixLayout_t,
    lay_b: cublasLtMatrixLayout_t,
    lay_c: cublasLtMatrixLayout_t,
    algo: cublasLtMatmulAlgo_t,
};

/// Cached Blackwell `FP8 (E4M3 x E4M3 -> FP32/BF16)` `cuBLASLt` runner.
/// All descriptors & heuristics are cached on first shape hit (before CUDA Graph capture),
/// so graph-captured training steps execute zero host setup and a single `cublasLtMatmul` node.
pub const Fp8GemmRunner = struct {
    lt: cublasLtHandle_t = null,
    d_ws: CUdeviceptr = 0,
    ws_cap: usize = 32 * 1024 * 1024,
    plans: [32]Fp8Plan = undefined,
    n_plans: usize = 0,

    pub fn init() Fp8GemmRunner {
        var self = Fp8GemmRunner{};
        checkCu(cublasLtCreate(&self.lt), "cublasLtCreate");
        checkCu(cuMemAlloc_v2(&self.d_ws, self.ws_cap), "Fp8GemmRunner workspace");
        return self;
    }

    pub fn deinit(self: *Fp8GemmRunner) void {
        for (self.plans[0..self.n_plans]) |p| {
            if (p.lay_a != null) _ = cublasLtMatrixLayoutDestroy(p.lay_a);
            if (p.lay_b != null) _ = cublasLtMatrixLayoutDestroy(p.lay_b);
            if (p.lay_c != null) _ = cublasLtMatrixLayoutDestroy(p.lay_c);
            if (p.desc != null) _ = cublasLtMatmulDescDestroy(p.desc);
        }
        self.n_plans = 0;
        if (self.d_ws != 0) {
            _ = cuMemFree_v2(self.d_ws);
            self.d_ws = 0;
        }
        if (self.lt != null) {
            _ = cublasLtDestroy(self.lt);
            self.lt = null;
        }
    }

    fn getOrCreatePlan(self: *Fp8GemmRunner, key: Fp8PlanKey) *const Fp8Plan {
        for (self.plans[0..self.n_plans]) |*p| {
            if (p.key.m == key.m and p.key.n == key.n and p.key.k == key.k and
                p.key.type_a == key.type_a and p.key.type_b == key.type_b and
                p.key.type_c == key.type_c and p.key.scale_a == key.scale_a and p.key.scale_b == key.scale_b)
            {
                return p;
            }
        }
        if (self.n_plans >= self.plans.len) {
            std.debug.panic("Fp8GemmRunner plan cache overflow (max {d})", .{self.plans.len});
        }
        var desc: cublasLtMatmulDesc_t = null;
        checkCu(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "ltDescCreate");
        var op_t: c_int = CUBLAS_OP_T;
        var op_n: c_int = CUBLAS_OP_N;
        checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, @sizeOf(c_int)), "ltSetTransA");
        checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, @sizeOf(c_int)), "ltSetTransB");
        var ptr_sa: CUdeviceptr = key.scale_a;
        var ptr_sb: CUdeviceptr = key.scale_b;
        checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, @ptrCast(&ptr_sa), @sizeOf(CUdeviceptr)), "ltSetScaleA");
        checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, @ptrCast(&ptr_sb), @sizeOf(CUdeviceptr)), "ltSetScaleB");
        var smode: c_int = if (key.type_a == CUDA_R_4F_E2M1)
            CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
        else
            CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, @sizeOf(c_int)), "ltSetScaleModeA");
        checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, @sizeOf(c_int)), "ltSetScaleModeB");

        var lay_a: cublasLtMatrixLayout_t = null;
        var lay_b: cublasLtMatrixLayout_t = null;
        var lay_c: cublasLtMatrixLayout_t = null;
        // Col-major TN: A_col is [k, n] (W_row [n, k]), B_col is [k, m] (X_row [m, k]), C_col is [n, m] (C_row [m, n])
        checkCu(cublasLtMatrixLayoutCreate(&lay_a, key.type_a, key.k, key.n, @intCast(key.k)), "ltLayA");
        checkCu(cublasLtMatrixLayoutCreate(&lay_b, key.type_b, key.k, key.m, @intCast(key.k)), "ltLayB");
        checkCu(cublasLtMatrixLayoutCreate(&lay_c, key.type_c, key.n, key.m, @intCast(key.n)), "ltLayC");

        var pref: cublasLtMatmulPreference_t = null;
        checkCu(cublasLtMatmulPreferenceCreate(&pref), "ltPrefCreate");
        var ws_max: usize = self.ws_cap;
        checkCu(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_max, @sizeOf(usize)), "ltPrefWs");

        var res: [1]cublasLtMatmulHeuristicResult_t = .{.{}};
        var returned: c_int = 0;
        const hrc = cublasLtMatmulAlgoGetHeuristic(self.lt, desc, lay_a, lay_b, lay_c, lay_c, pref, 1, &res, &returned);
        _ = cublasLtMatmulPreferenceDestroy(pref);
        if (hrc != 0 or returned == 0 or res[0].state != 0) {
            std.debug.panic("cublasLtMatmulAlgoGetHeuristic(FP8) failed: rc={d} ret={d} state={d} (M={d}, N={d}, K={d})", .{ hrc, returned, res[0].state, key.m, key.n, key.k });
        }

        const idx = self.n_plans;
        self.plans[idx] = .{
            .key = key,
            .desc = desc,
            .lay_a = lay_a,
            .lay_b = lay_b,
            .lay_c = lay_c,
            .algo = res[0].algo,
        };
        self.n_plans += 1;
        return &self.plans[idx];
    }

    /// Row-major `C[m, n] = alpha * (X_fp8[m, k] * *d_scale_X) @ (W_fp8[n, k] * *d_scale_W)^T + beta * C[m, n]`.
    pub fn gemmRowMajorNT(
        self: *Fp8GemmRunner,
        stream: CUstream,
        m: u32,
        n: u32,
        k: u32,
        alpha: f32,
        d_X: CUdeviceptr,
        type_X: c_int,
        d_scale_X: CUdeviceptr,
        d_W: CUdeviceptr,
        type_W: c_int,
        d_scale_W: CUdeviceptr,
        beta: f32,
        d_C: CUdeviceptr,
        type_c: c_int,
    ) void {
        const plan = self.getOrCreatePlan(.{
            .m = m,
            .n = n,
            .k = k,
            .type_a = type_W,
            .type_b = type_X,
            .type_c = type_c,
            .scale_a = d_scale_W,
            .scale_b = d_scale_X,
        });
        var al = alpha;
        var be = beta;
        const rc = cublasLtMatmul(
            self.lt,
            plan.desc,
            &al,
            @ptrFromInt(d_W),
            plan.lay_a,
            @ptrFromInt(d_X),
            plan.lay_b,
            &be,
            @ptrFromInt(d_C),
            plan.lay_c,
            @ptrFromInt(d_C),
            plan.lay_c,
            &plan.algo,
            @ptrFromInt(self.d_ws),
            self.ws_cap,
            stream,
        );
        if (rc != 0) std.debug.panic("cublasLtMatmul(FP8) failed: rc={d} (M={d}, N={d}, K={d})", .{ rc, m, n, k });
    }
};
