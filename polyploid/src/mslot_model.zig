//! Alternating (`M = 1 -> M = 64`) Householder Resolvent GPU Model (`src/mslot_model.zig`).
//!
//! Drop-in `B = 1` continuous-streaming & zero-leakage-eval runtime matching `GpuModelV6`:
//! - Even layers (`0, 2, ...`): `M = 1` (`1D` Householder Resolvent `h += (2g^2/(1+g^2))(u - h)`)
//! - Odd layers  (`1, 3, ...`): `M = alt_m` (`2D` Householder Resolvent `H += (2g^2/(1+g^2)) a (u - a^T H)^T`, `y = q^T H`)
//! - Zero `conv1d`, zero `MLP`, zero `exp`, zero `n_heads`, `O(1)` persistent living state!

const std = @import("std");
const mg = @import("model_gpu.zig");
const cu = mg.cu;

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fflush(stream: *std.c.FILE) c_int;
extern "c" fn fclose(stream: *std.c.FILE) c_int;
extern "c" fn fileno(stream: *std.c.FILE) c_int;
extern "c" fn fsync(fd: c_int) c_int;

pub const mslot_cubin = @embedFile("mslot_sm120a_cubin");
pub const pk_cubin = @embedFile("pk_sm120a_cubin");
const C_CHUNK: u32 = 32;

pub const MslotKernels = struct {
    cmod: cu.CUmodule = null,
    pk_cmod: cu.CUmodule = null,
    prep_fwd: cu.CUfunction = null,
    build_T_inv_and_QA: cu.CUfunction = null,
    scale_sub_f32: cu.CUfunction = null,
    bwd_chunk_mats: cu.CUfunction = null,
    prep_bwd: cu.CUfunction = null,
    sum_add_scalar: cu.CUfunction = null,
    chunk_scan_64: cu.CUfunction = null,
    pk_prep_fwd: cu.CUfunction = null,
    pk_sparse_fwd: cu.CUfunction = null,
    pk_sparse_bwd: cu.CUfunction = null,
    pk_sparse_reapply: cu.CUfunction = null,
    pk_prep_bwd: cu.CUfunction = null,
    c1d_fwd_p1: cu.CUfunction = null,
    c1d_fwd_ic: cu.CUfunction = null,
    c1d_fwd_em: cu.CUfunction = null,
    c1d_bwd_p1: cu.CUfunction = null,
    c1d_bwd_ic: cu.CUfunction = null,
    c1d_bwd_em: cu.CUfunction = null,
    c1d_red_dbg: cu.CUfunction = null,
    c2d_prep_fwd: cu.CUfunction = null,
    c2d_fwd: cu.CUfunction = null,
    c2d_bwd: cu.CUfunction = null,
    c2d_reapply: cu.CUfunction = null,
    c2d_prep_bwd: cu.CUfunction = null,
    q1d_fwd_p1: cu.CUfunction = null,
    q1d_fwd_ic: cu.CUfunction = null,
    q1d_fwd_em: cu.CUfunction = null,
    q1d_bwd_p1: cu.CUfunction = null,
    q1d_bwd_ic: cu.CUfunction = null,
    q1d_bwd_em: cu.CUfunction = null,
    q2d_prep_fwd: cu.CUfunction = null,
    q2d_fwd: cu.CUfunction = null,
    q2d_bwd: cu.CUfunction = null,
    q2d_reapply: cu.CUfunction = null,
    q2d_prep_bwd: cu.CUfunction = null,
    q2d_prep_fwd_wy: cu.CUfunction = null,
    q2d_build_T_inv_L_and_QA: cu.CUfunction = null,
    q2d_expand_M_to_A256: cu.CUfunction = null,
    q2d_elem_op: cu.CUfunction = null,
    q2d_planar_interleave: cu.CUfunction = null,
    q2d_mask_dQA_dAA: cu.CUfunction = null,
    q2d_chunk_prep_bwd: cu.CUfunction = null,
    dendritic_1d_fwd: cu.CUfunction = null,
    dendritic_1d_bwd_dy: cu.CUfunction = null,
    dendritic_1d_add_du_bf16: cu.CUfunction = null,
    muon_nesterov_sq: cu.CUfunction = null,
    muon_norm_to_bf16: cu.CUfunction = null,
    muon_ns_combine: cu.CUfunction = null,
    muon_ns_step_bf16: cu.CUfunction = null,
    muon_apply_update: cu.CUfunction = null,
    muon_radam_emb_bias: cu.CUfunction = null,
    mxfp8_quant_bf16: cu.CUfunction = null,
    mxfp8_quant_transpose_bf16: cu.CUfunction = null,
    nvfp4_quant_bf16: cu.CUfunction = null,
    uoro_q1d_advance: cu.CUfunction = null,
    uoro_q1d_dot: cu.CUfunction = null,
    uoro_q2d_b_advance: cu.CUfunction = null,
    uoro_q2d_advance_reg: cu.CUfunction = null,
    uoro_q2d_dot: cu.CUfunction = null,

    pub fn init() MslotKernels {
        var self = MslotKernels{};
        cu.checkCu(cu.cuModuleLoadData(&self.cmod, mslot_cubin.ptr), "load mslot cubin");
        cu.checkCu(cu.cuModuleGetFunction(&self.prep_fwd, self.cmod, "mslot_prep_fwd"), "get prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.build_T_inv_and_QA, self.cmod, "mslot_build_T_inv_and_QA"), "get build_T_inv_and_QA");
        cu.checkCu(cu.cuModuleGetFunction(&self.scale_sub_f32, self.cmod, "mslot_scale_sub_f32"), "get scale_sub_f32");
        cu.checkCu(cu.cuModuleGetFunction(&self.bwd_chunk_mats, self.cmod, "mslot_bwd_chunk_mats"), "get bwd_chunk_mats");
        cu.checkCu(cu.cuModuleGetFunction(&self.prep_bwd, self.cmod, "mslot_prep_bwd"), "get prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.sum_add_scalar, self.cmod, "mslot_sum_add_scalar"), "get sum_add_scalar");
        cu.checkCu(cu.cuModuleGetFunction(&self.chunk_scan_64, self.cmod, "mslot_chunk_scan_64"), "get chunk_scan_64");
        cu.checkCu(cu.cuModuleLoadData(&self.pk_cmod, pk_cubin.ptr), "load pk cubin");
        cu.checkCu(cu.cuModuleGetFunction(&self.pk_prep_fwd, self.pk_cmod, "pk_prep_fwd"), "get pk_prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.pk_sparse_fwd, self.pk_cmod, "pk_sparse_householder_fwd"), "get pk_sparse_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.pk_sparse_bwd, self.pk_cmod, "pk_sparse_householder_bwd"), "get pk_sparse_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.pk_sparse_reapply, self.pk_cmod, "pk_sparse_reapply_fwd"), "get pk_sparse_reapply");
        cu.checkCu(cu.cuModuleGetFunction(&self.pk_prep_bwd, self.pk_cmod, "pk_prep_bwd"), "get pk_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_fwd_p1, self.pk_cmod, "complex_1d_fwd_pass1"), "get c1d_fwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_fwd_ic, self.pk_cmod, "complex_1d_fwd_interchunk"), "get c1d_fwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_fwd_em, self.pk_cmod, "complex_1d_fwd_emit"), "get c1d_fwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_bwd_p1, self.pk_cmod, "complex_1d_bwd_pass1"), "get c1d_bwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_bwd_ic, self.pk_cmod, "complex_1d_bwd_interchunk"), "get c1d_bwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_bwd_em, self.pk_cmod, "complex_1d_bwd_emit"), "get c1d_bwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.c1d_red_dbg, self.pk_cmod, "complex_1d_reduce_dbg"), "get c1d_red_dbg");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_prep_fwd, self.pk_cmod, "c2d_prep_fwd"), "get c2d_prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_fwd, self.pk_cmod, "c2d_fwd"), "get c2d_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_bwd, self.pk_cmod, "c2d_bwd"), "get c2d_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_reapply, self.pk_cmod, "c2d_reapply"), "get c2d_reapply");
        cu.checkCu(cu.cuModuleGetFunction(&self.c2d_prep_bwd, self.pk_cmod, "c2d_prep_bwd"), "get c2d_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_fwd_p1, self.pk_cmod, "quat_1d_fwd_pass1"), "get q1d_fwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_fwd_ic, self.pk_cmod, "quat_1d_fwd_interchunk"), "get q1d_fwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_fwd_em, self.pk_cmod, "quat_1d_fwd_emit"), "get q1d_fwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_bwd_p1, self.pk_cmod, "quat_1d_bwd_pass1"), "get q1d_bwd_p1");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_bwd_ic, self.pk_cmod, "quat_1d_bwd_interchunk"), "get q1d_bwd_ic");
        cu.checkCu(cu.cuModuleGetFunction(&self.q1d_bwd_em, self.pk_cmod, "quat_1d_bwd_emit"), "get q1d_bwd_em");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_prep_fwd, self.pk_cmod, "q2d_prep_fwd"), "get q2d_prep_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_fwd, self.pk_cmod, "q2d_fwd"), "get q2d_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_bwd, self.pk_cmod, "q2d_bwd"), "get q2d_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_reapply, self.pk_cmod, "q2d_reapply"), "get q2d_reapply");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_prep_bwd, self.pk_cmod, "q2d_prep_bwd"), "get q2d_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_prep_fwd_wy, self.pk_cmod, "q2d_prep_fwd_wy"), "get q2d_prep_fwd_wy");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_build_T_inv_L_and_QA, self.pk_cmod, "q2d_build_T_inv_L_and_QA"), "get q2d_build_T_inv_L_and_QA");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_expand_M_to_A256, self.pk_cmod, "q2d_expand_M_to_A256"), "get q2d_expand_M_to_A256");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_elem_op, self.pk_cmod, "q2d_elem_op"), "get q2d_elem_op");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_planar_interleave, self.pk_cmod, "q2d_planar_interleave"), "get q2d_planar_interleave");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_mask_dQA_dAA, self.pk_cmod, "q2d_mask_dQA_dAA"), "get q2d_mask_dQA_dAA");
        cu.checkCu(cu.cuModuleGetFunction(&self.q2d_chunk_prep_bwd, self.pk_cmod, "q2d_chunk_prep_bwd"), "get q2d_chunk_prep_bwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.dendritic_1d_fwd, self.pk_cmod, "dendritic_1d_fwd"), "get dendritic_1d_fwd");
        cu.checkCu(cu.cuModuleGetFunction(&self.dendritic_1d_bwd_dy, self.pk_cmod, "dendritic_1d_bwd_dy"), "get dendritic_1d_bwd_dy");
        cu.checkCu(cu.cuModuleGetFunction(&self.dendritic_1d_add_du_bf16, self.pk_cmod, "dendritic_1d_add_du_bf16"), "get dendritic_1d_add_du_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.muon_nesterov_sq, self.pk_cmod, "muon_nesterov_sq"), "get muon_nest");
        cu.checkCu(cu.cuModuleGetFunction(&self.muon_norm_to_bf16, self.pk_cmod, "muon_norm_to_bf16"), "get muon_norm");
        cu.checkCu(cu.cuModuleGetFunction(&self.muon_ns_combine, self.pk_cmod, "muon_ns_combine"), "get muon_comb");
        cu.checkCu(cu.cuModuleGetFunction(&self.muon_ns_step_bf16, self.pk_cmod, "muon_ns_step_bf16"), "get muon_step");
        cu.checkCu(cu.cuModuleGetFunction(&self.muon_apply_update, self.pk_cmod, "muon_apply_update"), "get muon_apply");
        cu.checkCu(cu.cuModuleGetFunction(&self.muon_radam_emb_bias, self.pk_cmod, "muon_radam_emb_bias"), "get muon_emb");
        cu.checkCu(cu.cuModuleGetFunction(&self.mxfp8_quant_bf16, self.pk_cmod, "mxfp8_quant_bf16"), "get mxfp8_quant");
        cu.checkCu(cu.cuModuleGetFunction(&self.mxfp8_quant_transpose_bf16, self.pk_cmod, "mxfp8_quant_transpose_bf16"), "get mxfp8_qtr");
        cu.checkCu(cu.cuModuleGetFunction(&self.nvfp4_quant_bf16, self.pk_cmod, "nvfp4_quant_bf16"), "get nvfp4_quant");
        cu.checkCu(cu.cuModuleGetFunction(&self.uoro_q1d_advance, self.pk_cmod, "uoro_q1d_advance"), "get uoro_q1d_adv");
        cu.checkCu(cu.cuModuleGetFunction(&self.uoro_q1d_dot, self.pk_cmod, "uoro_q1d_dot"), "get uoro_q1d_dot");
        cu.checkCu(cu.cuModuleGetFunction(&self.uoro_q2d_b_advance, self.pk_cmod, "uoro_q2d_b_advance"), "get uoro_q2d_badv");
        cu.checkCu(cu.cuModuleGetFunction(&self.uoro_q2d_advance_reg, self.pk_cmod, "uoro_q2d_advance_reg"), "get uoro_q2d_areg");
        cu.checkCu(cu.cuModuleGetFunction(&self.uoro_q2d_dot, self.pk_cmod, "uoro_q2d_dot"), "get uoro_q2d_dot");
        return self;
    }
};

/// Work-Efficient Blelloch Tensor-Core Tree Scan (`6.1x` fewer GEMMs than Kogge-Stone,
/// `0` intermediate memcpys, Blackwell TF32 Tensor Cores!) for Quaternion `2D` (`M = 64`).
/// `d_A_tree` has capacity `2 * B * n_ch * 65536 * 4` bytes; `n_ch` must be a power of 2.
pub fn q2dKoggeStoneScan(
    blas: cu.cublasHandle_t,
    stream: cu.CUstream,
    fn_expand: cu.CUfunction,
    d_Mm: cu.CUdeviceptr,
    d_Q: cu.CUdeviceptr,
    _: cu.CUdeviceptr,
    d_A_tree: cu.CUdeviceptr,
    _: cu.CUdeviceptr,
    d_H: cu.CUdeviceptr,
    d_H_hist: cu.CUdeviceptr,
    B: u32,
    n_ch: u32,
    D: u32,
    is_bwd: u32,
) void {
    const NC: u32 = B * n_ch;
    const qd: u32 = D >> 2;
    const st_a: usize = 65536;
    const a_bytes: usize = st_a * @sizeOf(f32);
    const st_q: usize = 256 * @as(usize, qd);
    const q_bytes: usize = st_q * @sizeOf(f32);

    // Expand level 0 ONLY in forward; backward reuses forward's exact A_tree via CUBLAS_OP_T!
    if (is_bwd == 0) {
        var pm = d_Mm;
        var pa = d_A_tree;
        var pnc = NC;
        var pbwd: u32 = 0;
        var args = [_]*anyopaque{ @ptrCast(&pm), @ptrCast(&pa), @ptrCast(&pnc), @ptrCast(&pbwd) };
        cu.checkCu(cu.cuLaunchKernel(fn_expand, NC * 16, 1, 1, 256, 1, 1, 0, stream, &args, null), "q2d_expand_A256");
    }

    const K: u32 = @ctz(n_ch);
    // Compute per-level base offsets in `d_A_tree` (for each batch `b`, level `lvl` has `n_ch >> lvl` nodes;
    // across all `B` batches, level `lvl` has `NC >> lvl` contiguous nodes!)
    var lvl_off: [16]usize = undefined;
    var cur_off: usize = 0;
    for (0..K + 1) |l| {
        lvl_off[l] = cur_off;
        cur_off += (@as(usize, NC) >> @intCast(l)) * a_bytes;
    }

    // 1. Up-sweep (`lvl = 0 .. K-1`, `0` memcpys, `100%` batched across all `B` streams at once!)
    for (0..K) |l| {
        const s: u32 = @as(u32, 1) << @intCast(l);
        const step: u32 = s << 1;
        const cnt_all: u32 = NC >> @intCast(l + 1);
        const a_cur = d_A_tree + lvl_off[l];
        const a_nxt = d_A_tree + lvl_off[l + 1];
        const st_q_step = @as(usize, step) * st_q;
        if (is_bwd == 0) {
            // Q[step*i + step - 1] += A[l][2i+1] @ Q[step*i + s - 1]
            cu.gemmStridedBatchedRowMajorTF32(
                blas,
                cu.CUBLAS_OP_N,
                cu.CUBLAS_OP_N,
                256,
                qd,
                256,
                1.0,
                a_cur + a_bytes,
                2 * st_a,
                d_Q + @as(usize, s - 1) * q_bytes,
                st_q_step,
                1.0,
                d_Q + @as(usize, step - 1) * q_bytes,
                st_q_step,
                cnt_all,
            );
            // A[l+1][i] = A[l][2i+1] @ A[l][2i]
            cu.gemmStridedBatchedRowMajorTF32(
                blas,
                cu.CUBLAS_OP_N,
                cu.CUBLAS_OP_N,
                256,
                256,
                256,
                1.0,
                a_cur + a_bytes,
                2 * st_a,
                a_cur,
                2 * st_a,
                0.0,
                a_nxt,
                st_a,
                cnt_all,
            );
        } else {
            // Q[step*i] += A_fwd[l][2i]^T @ Q[step*i + s] (0 A@A GEMMs in backward!)
            cu.gemmStridedBatchedRowMajorTF32(
                blas,
                cu.CUBLAS_OP_T,
                cu.CUBLAS_OP_N,
                256,
                qd,
                256,
                1.0,
                a_cur,
                2 * st_a,
                d_Q + @as(usize, s) * q_bytes,
                st_q_step,
                1.0,
                d_Q,
                st_q_step,
                cnt_all,
            );
        }
    }

    // 2. Root & pre-populate `d_H_hist`
    for (0..B) |b| {
        const b_q = b * @as(usize, n_ch) * q_bytes;
        const b_h = b * q_bytes;
        if (is_bwd == 0) {
            // H_hist[b, 0] = H_init[b], H_hist[b, 1..n_ch-1] = Q[b, 0..n_ch-2]
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_hist + b_q, d_H + b_h, q_bytes, stream), "bl_h0");
            if (n_ch > 1) {
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_hist + b_q + q_bytes, d_Q + b_q, @as(usize, n_ch - 1) * q_bytes, stream), "bl_pre");
            }
            // H_final[b] = Q[b, n_ch - 1] + A[K][b] @ H_init[b]
            cu.gemmStridedBatchedRowMajorTF32(
                blas,
                cu.CUBLAS_OP_N,
                cu.CUBLAS_OP_N,
                256,
                qd,
                256,
                1.0,
                d_A_tree + lvl_off[K] + b * a_bytes,
                st_a,
                d_H + b_h,
                st_q,
                1.0,
                d_Q + b_q + @as(usize, n_ch - 1) * q_bytes,
                st_q,
                1,
            );
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H + b_h, d_Q + b_q + @as(usize, n_ch - 1) * q_bytes, q_bytes, stream), "bl_hf");
        } else {
            if (n_ch > 1) {
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_H_hist + b_q, d_Q + b_q + q_bytes, @as(usize, n_ch - 1) * q_bytes, stream), "bl_dpre");
            }
            cu.checkCu(cu.cuMemsetD8Async(d_H_hist + b_q + @as(usize, n_ch - 1) * q_bytes, 0, q_bytes, stream), "bl_dh0");
        }
    }

    // 3. Down-sweep (`0` A@A GEMMs, `0` memcpys, `100%` batched across all `B` streams!)
    if (K > 0) {
        var l_rev: u32 = if (is_bwd == 0) K else (K - 1);
        while (l_rev > 0) {
            l_rev -= 1;
            const s: u32 = @as(u32, 1) << @intCast(l_rev);
            const step: u32 = s << 1;
            const cnt_all: u32 = NC >> @intCast(l_rev + 1);
            const a_cur = d_A_tree + lvl_off[l_rev];
            const st_q_step = @as(usize, step) * st_q;
            if (is_bwd == 0) {
                // H_hist[step*i + s] += A[l][2i] @ H_hist[step*i]
                cu.gemmStridedBatchedRowMajorTF32(
                    blas,
                    cu.CUBLAS_OP_N,
                    cu.CUBLAS_OP_N,
                    256,
                    qd,
                    256,
                    1.0,
                    a_cur,
                    2 * st_a,
                    d_H_hist,
                    st_q_step,
                    1.0,
                    d_H_hist + @as(usize, s) * q_bytes,
                    st_q_step,
                    cnt_all,
                );
            } else {
                // dH_hist[step*i + s - 1] += A_fwd[l][2i+1]^T @ dH_hist[step*i + step - 1]
                cu.gemmStridedBatchedRowMajorTF32(
                    blas,
                    cu.CUBLAS_OP_T,
                    cu.CUBLAS_OP_N,
                    256,
                    qd,
                    256,
                    1.0,
                    a_cur + a_bytes,
                    2 * st_a,
                    d_H_hist + @as(usize, step - 1) * q_bytes,
                    st_q_step,
                    1.0,
                    d_H_hist + @as(usize, s - 1) * q_bytes,
                    st_q_step,
                    cnt_all,
                );
            }
        }
    }
}

pub const MslotLayout = struct {
    D: u32,
    L: u32,
    M: u32,
    P: u32, // max(2*D, ceil_D(D + 2*M + 8))
    pk_layer: ?u32 = null, // optional single M=D^2 Product-Key sparse Householder layer
    len_E: usize,
    len_W_in: usize,
    len_W_out: usize,
    len_b_g: usize,
    base_W_in: usize,
    base_W_out: usize,
    n_decay: usize,
    n_total: usize,

    pub fn compute(D: u32, L: u32, M: u32) MslotLayout {
        return computeWithPk(D, L, M, null);
    }

    pub fn computeWithPk(D: u32, L: u32, M: u32, pk_layer: ?u32) MslotLayout {
        return computeFull(D, L, M, pk_layer, false);
    }

    pub fn computeFull(D: u32, L: u32, M: u32, pk_layer: ?u32, tight_2d: bool) MslotLayout {
        const d: usize = D;
        const l: usize = L;
        const P: u32 = if (tight_2d)
            D + ((2 * M + 4 + 15) / 16) * 16
        else
            @max(2 * D, ((D + 2 * M + 8 + D - 1) / D) * D);
        const len_E = 256 * d;
        const len_W_in = @as(usize, P) * d;
        const len_W_out = d * d;
        const len_b_g = d;
        const base_W_in = len_E;
        var sum_win: usize = 0;
        for (0..l) |li| {
            const is_pk = pk_layer != null and pk_layer.? == li;
            const is_1d = !is_pk and (li & 1) == 0;
            const rows: usize = if (is_pk) 6 * d else if (is_1d) 2 * d else P;
            sum_win += rows * d;
        }
        const base_W_out = base_W_in + sum_win;
        const n_decay = base_W_out + l * len_W_out;
        const n_total = n_decay + l * len_b_g;
        return .{
            .D = D,
            .L = L,
            .M = M,
            .P = P,
            .pk_layer = pk_layer,
            .len_E = len_E,
            .len_W_in = len_W_in,
            .len_W_out = len_W_out,
            .len_b_g = len_b_g,
            .base_W_in = base_W_in,
            .base_W_out = base_W_out,
            .n_decay = n_decay,
            .n_total = n_total,
        };
    }

    pub inline fn isPk(self: MslotLayout, layer: usize) bool {
        return self.pk_layer != null and self.pk_layer.? == layer;
    }
    pub inline fn is1d(self: MslotLayout, layer: usize) bool {
        return !self.isPk(layer) and (layer & 1) == 0;
    }
    pub inline fn layerWInRows(self: MslotLayout, layer: usize) u32 {
        return if (self.isPk(layer)) 6 * self.D else if (self.is1d(layer)) 2 * self.D else self.P;
    }
    pub inline fn offE(_: MslotLayout) usize {
        return 0;
    }
    pub inline fn offWIn(self: MslotLayout, layer: usize) usize {
        var off = self.base_W_in;
        for (0..layer) |i| off += @as(usize, self.layerWInRows(i)) * @as(usize, self.D);
        return off;
    }
    pub inline fn offWOut(self: MslotLayout, layer: usize) usize {
        return self.base_W_out + layer * self.len_W_out;
    }
    pub inline fn offBG(self: MslotLayout, layer: usize) usize {
        return self.n_decay + layer * self.len_b_g;
    }

    pub fn resolventAdamState(self: MslotLayout) mg.ParamLayout.ResolventAdamState {
        const d: usize = self.D;
        const l: usize = self.L;
        var win_rows: usize = 0;
        for (0..l) |i| win_rows += self.layerWInRows(i);
        const n_rows = 256 + win_rows + l * d;
        std.debug.assert(n_rows * d == self.n_decay);
        const n_mat = 1 + (n_rows - 256 + d - 1) / d;
        const off_r: usize = 0;
        const off_c = off_r + n_rows;
        const off_im = off_c + n_mat * d;
        const off_vb = off_im + ((n_mat + 3) / 4) * 4;
        const n_floats = off_vb + l * d;
        std.debug.assert(n_floats <= self.n_total);
        return .{ .n_rows = n_rows, .n_mat = n_mat, .off_r = off_r, .off_c = off_c, .off_im = off_im, .off_vb = off_vb, .n_floats = n_floats };
    }
};

pub const MslotModel = struct {
    layout: MslotLayout,
    mk: MslotKernels,
    opt_kind: mg.OptKind,
    complex_1d: bool = false,
    quat_1d: bool = false,
    complex_2d: bool = false,
    quat_2d: bool = false,
    dendritic: bool = false,
    use_fp8: bool = false,
    use_nvfp4: bool = false,
    use_uoro: bool = false,
    uoro_b_cap: u32 = 0,
    d_uoro_a1d: cu.CUdeviceptr = 0, // [L, B, D]
    d_uoro_b1d: cu.CUdeviceptr = 0, // [L, B, D]
    d_uoro_a2d: cu.CUdeviceptr = 0, // [L/2, B, M, D]
    d_uoro_b2d: cu.CUdeviceptr = 0, // [L, B, D]
    d_uoro_na2d: cu.CUdeviceptr = 0, // [L/2, B]
    d_uoro_nb2d: cu.CUdeviceptr = 0, // [L/2, B]
    d_fp8_sa: cu.CUdeviceptr = 0,
    d_fp8_sb: cu.CUdeviceptr = 0,
    out_scores_capture: cu.CUdeviceptr = 0,
    v_len: usize,
    d_W_f32: cu.CUdeviceptr,
    d_W_bf16: cu.CUdeviceptr,
    d_grad_f32: cu.CUdeviceptr,
    d_m_f32: cu.CUdeviceptr,
    d_v_f32: cu.CUdeviceptr,
    d_live_state_f32: cu.CUdeviceptr, // [L, M, D] (even layers use row 0 `[D]`, odd layers use `[M, D]`)
    d_partial_sq: cu.CUdeviceptr,
    d_scale_norm: cu.CUdeviceptr,
    d_muon_sq_offs: cu.CUdeviceptr = 0,
    d_muon_sq_mults: cu.CUdeviceptr = 0,
    n_muon_sq: u32 = 0,
    d_muon_rc_offs: cu.CUdeviceptr = 0,
    d_muon_rc_mults: cu.CUdeviceptr = 0,
    n_muon_rc: u32 = 0,
    d_layer_mults: cu.CUdeviceptr = 0,
    emb_lr_mult: f32 = 1.0,
    opt_step: u64 = 0,
    graph_exec: cu.CUgraphExec = null,
    graph_c: u32 = 0,
    graph_lr: f32 = -1.0,
    graph_wd: f32 = -1.0,
    graph_clip: f32 = -1.0,

    pub fn init(eng: *mg.GpuEngineV6, gpa: std.mem.Allocator, D: u32, L: u32, M: u32, seed: u64) !MslotModel {
        return initWithOptAndPk(eng, gpa, D, L, M, seed, .adamw, null);
    }

    pub fn initWithOpt(eng: *mg.GpuEngineV6, gpa: std.mem.Allocator, D: u32, L: u32, M: u32, seed: u64, opt_kind: mg.OptKind) !MslotModel {
        return initWithOptAndPk(eng, gpa, D, L, M, seed, opt_kind, null);
    }

    pub fn initWithOptAndPk(eng: *mg.GpuEngineV6, gpa: std.mem.Allocator, D: u32, L: u32, M: u32, seed: u64, opt_kind: mg.OptKind, pk_layer: ?u32) !MslotModel {
        const lay = MslotLayout.computeFull(D, L, M, pk_layer, opt_kind == .muon);
        const mk = MslotKernels.init();
        const v_len: usize = if (opt_kind == .resolvent_adam or opt_kind == .muon) lay.resolventAdamState().n_floats else lay.n_total;

        const d_W_bf16 = eng.perm_arena.alloc(lay.n_decay * @sizeOf(u16));
        const pk_state_elems: usize = if (pk_layer != null) @as(usize, D) * @as(usize, D) * @as(usize, D) else 0;
        const state_elems: usize = @as(usize, L) * @as(usize, M) * @as(usize, D) + pk_state_elems;
        const d_live_state_f32 = eng.perm_arena.alloc(state_elems * @sizeOf(f32));
        const d_W_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32));
        const d_grad_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32));
        const d_m_f32 = eng.perm_arena.alloc(lay.n_total * @sizeOf(f32));
        const d_v_f32 = eng.perm_arena.alloc(v_len * @sizeOf(f32));
        const d_partial_sq = eng.perm_arena.alloc(256 * @sizeOf(f32));
        const d_scale_norm = eng.perm_arena.alloc(8 * @sizeOf(f32));
        // Precompute GPU offset tables for 100%-batched Muon Newton-Schulz (1 square batch + 1 rect batch)
        var sq_offs_host: [256]u64 = undefined;
        var rc_offs_host: [64]u64 = undefined;
        var n_sq: u32 = 0;
        var n_rc: u32 = 0;
        const dd_u: usize = @as(usize, D) * @as(usize, D);
        for (0..L) |li| {
            sq_offs_host[n_sq] = @intCast(lay.offWOut(li));
            n_sq += 1;
            const w_off = lay.offWIn(li);
            if (lay.isPk(li)) {
                for (0..6) |k| {
                    sq_offs_host[n_sq] = @intCast(w_off + k * dd_u);
                    n_sq += 1;
                }
            } else if (lay.is1d(li)) {
                sq_offs_host[n_sq] = @intCast(w_off);
                n_sq += 1;
                sq_offs_host[n_sq] = @intCast(w_off + dd_u);
                n_sq += 1;
            } else {
                sq_offs_host[n_sq] = @intCast(w_off);
                n_sq += 1;
                rc_offs_host[n_rc] = @intCast(w_off + dd_u);
                n_rc += 1;
            }
        }
        const d_muon_sq_offs = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_sq)) * @sizeOf(u64));
        const d_muon_sq_mults = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_sq)) * @sizeOf(f32));
        const d_muon_rc_offs = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_rc)) * @sizeOf(u64));
        const d_muon_rc_mults = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, n_rc)) * @sizeOf(f32));
        const d_layer_mults = eng.perm_arena.alloc(@max(@as(usize, 1), @as(usize, L)) * @sizeOf(f32));
        var ones_sq: [256]f32 = @splat(1.0);
        var ones_rc: [64]f32 = @splat(1.0);
        var ones_l: [128]f32 = @splat(1.0);
        if (n_sq > 0) {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_muon_sq_offs, &sq_offs_host[0], @as(usize, n_sq) * @sizeOf(u64), eng.stream), "up sq_offs");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_muon_sq_mults, &ones_sq[0], @as(usize, n_sq) * @sizeOf(f32), eng.stream), "up sq_mults");
        }
        if (n_rc > 0) {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_muon_rc_offs, &rc_offs_host[0], @as(usize, n_rc) * @sizeOf(u64), eng.stream), "up rc_offs");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_muon_rc_mults, &ones_rc[0], @as(usize, n_rc) * @sizeOf(f32), eng.stream), "up rc_mults");
        }
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_layer_mults, &ones_l[0], @as(usize, L) * @sizeOf(f32), eng.stream), "up l_mults");

        const host_w = try gpa.alloc(f32, lay.n_total);
        defer gpa.free(host_w);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const d_f: f64 = @floatFromInt(D);
        const l_f: f64 = @floatFromInt(L);
        const std_e = 1.0 / @sqrt(d_f);
        const std_u = 1.0 / @sqrt(d_f);
        const std_out = 1.0 / @sqrt(2.0 * l_f * d_f);
        const d_usz: usize = D;
        const denom_d: f64 = @floatFromInt(@max(@as(usize, 1), d_usz - 1));

        for (host_w[lay.offE()..][0..lay.len_E]) |*p| p.* = @floatCast(rng.floatNorm(f64) * std_e);
        for (0..L) |l| {
            const win_len = @as(usize, lay.layerWInRows(l)) * d_usz;
            const win = host_w[lay.offWIn(l)..][0..win_len];
            @memset(win, 0.0);
            const bg = host_w[lay.offBG(l)..][0..lay.len_b_g];
            @memset(bg, 0.0);
            if (lay.isPk(l)) {
                const rows_active: usize = 5 * d_usz + 1;
                for (0..rows_active * d_usz) |i| win[i] = @floatCast(rng.floatNorm(f64) * std_u);
                bg[0] = 1.0;
            } else if (lay.is1d(l)) {
                for (0..d_usz) |d| {
                    const frac = @as(f64, @floatFromInt(d)) / denom_d;
                    bg[d] = @floatCast(0.02 * std.math.pow(f64, 100.0, frac));
                }
                for (0..d_usz) |row| {
                    for (0..d_usz) |col| win[row * d_usz + col] = @floatCast(rng.floatNorm(f64) * std_u);
                }
                for (0..d_usz) |row| {
                    const std_g = 0.25 * @as(f64, bg[row]) * std_u;
                    for (0..d_usz) |col| win[(d_usz + row) * d_usz + col] = @floatCast(rng.floatNorm(f64) * std_g);
                }
            } else {
                const rows_active: usize = D + 2 * M + 1;
                for (0..rows_active * d_usz) |i| win[i] = @floatCast(rng.floatNorm(f64) * std_u);
                bg[0] = 1.0;
            }
            const wout = host_w[lay.offWOut(l)..][0..lay.len_W_out];
            for (wout) |*p| p.* = @floatCast(rng.floatNorm(f64) * std_out);
        }

        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_W_f32, host_w.ptr, lay.n_total * @sizeOf(f32), eng.stream), "up W");
        cu.checkCu(cu.cuMemsetD32Async(d_grad_f32, 0, lay.n_total, eng.stream), "z g");
        cu.checkCu(cu.cuMemsetD32Async(d_m_f32, 0, lay.n_total, eng.stream), "z m");
        cu.checkCu(cu.cuMemsetD32Async(d_v_f32, 0, v_len, eng.stream), "z v");
        cu.checkCu(cu.cuMemsetD32Async(d_live_state_f32, 0, state_elems, eng.stream), "z st");
        cu.checkCu(cu.cuMemsetD32Async(d_scale_norm, 0, 8, eng.stream), "z sn");

        var src = d_W_f32;
        var dst = d_W_bf16;
        var n_u32: u32 = @intCast(lay.n_decay);
        var args = [_]*anyopaque{ @ptrCast(&src), @ptrCast(&dst), @ptrCast(&n_u32) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (n_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "bf16");
        eng.sync();

        return .{
            .layout = lay,
            .mk = mk,
            .opt_kind = opt_kind,
            .v_len = v_len,
            .d_W_f32 = d_W_f32,
            .d_W_bf16 = d_W_bf16,
            .d_grad_f32 = d_grad_f32,
            .d_m_f32 = d_m_f32,
            .d_v_f32 = d_v_f32,
            .d_live_state_f32 = d_live_state_f32,
            .d_partial_sq = d_partial_sq,
            .d_scale_norm = d_scale_norm,
            .d_muon_sq_offs = d_muon_sq_offs,
            .d_muon_sq_mults = d_muon_sq_mults,
            .n_muon_sq = n_sq,
            .d_muon_rc_offs = d_muon_rc_offs,
            .d_muon_rc_mults = d_muon_rc_mults,
            .n_muon_rc = n_rc,
            .d_layer_mults = d_layer_mults,
            .emb_lr_mult = 1.0,
        };
    }

    pub fn setGeometricAging(self: *MslotModel, eng: *const mg.GpuEngineV6, emb_mult: f32, layer_mults: []const f32) void {
        self.emb_lr_mult = emb_mult;
        const L = self.layout.L;
        var sq_m: [256]f32 = @splat(1.0);
        var rc_m: [64]f32 = @splat(1.0);
        var n_sq: u32 = 0;
        var n_rc: u32 = 0;
        for (0..L) |li| {
            const lm = layer_mults[li];
            sq_m[n_sq] = lm;
            n_sq += 1;
            if (self.layout.isPk(li)) {
                for (0..6) |_| {
                    sq_m[n_sq] = lm;
                    n_sq += 1;
                }
            } else if (self.layout.is1d(li)) {
                sq_m[n_sq] = lm;
                n_sq += 1;
                sq_m[n_sq] = lm;
                n_sq += 1;
            } else {
                sq_m[n_sq] = lm;
                n_sq += 1;
                rc_m[n_rc] = lm;
                n_rc += 1;
            }
        }
        if (n_sq > 0) cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_muon_sq_mults, &sq_m[0], @as(usize, n_sq) * @sizeOf(f32), eng.stream), "age sq");
        if (n_rc > 0) cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_muon_rc_mults, &rc_m[0], @as(usize, n_rc) * @sizeOf(f32), eng.stream), "age rc");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_layer_mults, layer_mults.ptr, @as(usize, L) * @sizeOf(f32), eng.stream), "age l");
        eng.sync();
    }

    pub fn enableFp8(self: *MslotModel, eng: *mg.GpuEngineV6) void {
        if (!self.use_fp8) {
            if (eng.fp8.lt == null) eng.fp8 = cu.Fp8GemmRunner.init();
            // 4 MiB each for swizzled MXFP8 / NVFP4 scale tensors
            self.d_fp8_sa = eng.perm_arena.alloc(4 * 1024 * 1024);
            self.d_fp8_sb = eng.perm_arena.alloc(4 * 1024 * 1024);
            self.use_fp8 = true;
        }
    }

    pub fn enableNvfp4(self: *MslotModel, eng: *mg.GpuEngineV6) void {
        self.enableFp8(eng);
        self.use_nvfp4 = true;
    }

    pub fn enableUoro(self: *MslotModel, eng: *mg.GpuEngineV6, B: u32) void {
        if (!self.use_uoro) {
            const l_usz: usize = self.layout.L;
            const b_usz: usize = B;
            const d_usz: usize = self.layout.D;
            const m_usz: usize = self.layout.M;
            const n2d: usize = @max(@as(usize, 1), l_usz / 2);
            const sz_1d = l_usz * b_usz * d_usz * @sizeOf(f32);
            const sz_a2d = n2d * b_usz * m_usz * d_usz * @sizeOf(f32);
            const sz_n2d = n2d * b_usz * @sizeOf(f32);
            self.d_uoro_a1d = eng.perm_arena.alloc(sz_1d);
            self.d_uoro_b1d = eng.perm_arena.alloc(sz_1d);
            self.d_uoro_a2d = eng.perm_arena.alloc(sz_a2d);
            self.d_uoro_b2d = eng.perm_arena.alloc(sz_1d);
            self.d_uoro_na2d = eng.perm_arena.alloc(sz_n2d);
            self.d_uoro_nb2d = eng.perm_arena.alloc(sz_n2d);
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a1d, 0, @intCast(sz_1d / 4), eng.stream), "z ua1");
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b1d, 0, @intCast(sz_1d / 4), eng.stream), "z ub1");
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a2d, 0, @intCast(sz_a2d / 4), eng.stream), "z ua2");
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b2d, 0, @intCast(sz_1d / 4), eng.stream), "z ub2");
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_na2d, 0, @intCast(sz_n2d / 4), eng.stream), "z una2");
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_nb2d, 0, @intCast(sz_n2d / 4), eng.stream), "z unb2");
            eng.sync();
            self.uoro_b_cap = B;
            self.use_uoro = true;
        }
    }

    pub fn resetUoroLane(self: *const MslotModel, eng: *const mg.GpuEngineV6, bi: u32) void {
        if (!self.use_uoro) return;
        const B: usize = self.uoro_b_cap;
        const D: usize = self.layout.D;
        const M: usize = self.layout.M;
        const L: usize = self.layout.L;
        for (0..L) |li| {
            const off_d = (li * B + @as(usize, bi)) * D * @sizeOf(f32);
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a1d + off_d, 0, @intCast(D), eng.stream), "z ua1l");
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b1d + off_d, 0, @intCast(D), eng.stream), "z ub1l");
            cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_b2d + off_d, 0, @intCast(D), eng.stream), "z ub2l");
            if ((li & 1) != 0) {
                const off_md = ((li >> 1) * B + @as(usize, bi)) * M * D * @sizeOf(f32);
                const off_nb = ((li >> 1) * B + @as(usize, bi)) * @sizeOf(f32);
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_a2d + off_md, 0, @intCast(M * D), eng.stream), "z ua2l");
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_na2d + off_nb, 0, 1, eng.stream), "z una2l");
                cu.checkCu(cu.cuMemsetD32Async(self.d_uoro_nb2d + off_nb, 0, 1, eng.stream), "z unb2l");
            }
        }
    }

    fn quantNvfp4(
        self: *const MslotModel,
        eng: *const mg.GpuEngineV6,
        d_src: cu.CUdeviceptr,
        d_dst: cu.CUdeviceptr,
        d_scale: cu.CUdeviceptr,
        rows: u32,
        cols: u32,
    ) void {
        var ps = d_src;
        var pd = d_dst;
        var psc = d_scale;
        var pr = rows;
        var pc = cols;
        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&psc), @ptrCast(&pr), @ptrCast(&pc) };
        const n_blks: u32 = rows * (cols >> 4);
        cu.checkCu(cu.cuLaunchKernel(self.mk.nvfp4_quant_bf16, (n_blks + 15) / 16, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "nvfp4_q");
    }

    fn quantMxFp8(
        self: *const MslotModel,
        eng: *const mg.GpuEngineV6,
        d_src: cu.CUdeviceptr,
        d_dst: cu.CUdeviceptr,
        d_scale: cu.CUdeviceptr,
        rows: u32,
        cols: u32,
        e5m2: bool,
    ) void {
        var ps = d_src;
        var pd = d_dst;
        var psc = d_scale;
        var pr = rows;
        var pc = cols;
        var pm: u32 = if (e5m2) 1 else 0;
        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&psc), @ptrCast(&pr), @ptrCast(&pc), @ptrCast(&pm) };
        const n_blks: u32 = rows * (cols >> 5);
        cu.checkCu(cu.cuLaunchKernel(self.mk.mxfp8_quant_bf16, (n_blks + 7) / 8, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "mxfp8_q");
    }

    fn quantTransposeMxFp8(
        self: *const MslotModel,
        eng: *const mg.GpuEngineV6,
        d_src: cu.CUdeviceptr,
        d_dst: cu.CUdeviceptr,
        d_scale: cu.CUdeviceptr,
        rows: u32,
        cols: u32,
        e5m2: bool,
    ) void {
        var ps = d_src;
        var pd = d_dst;
        var psc = d_scale;
        var pr = rows;
        var pc = cols;
        var pm: u32 = if (e5m2) 1 else 0;
        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&psc), @ptrCast(&pr), @ptrCast(&pc), @ptrCast(&pm) };
        cu.checkCu(cu.cuLaunchKernel(self.mk.mxfp8_quant_transpose_bf16, (cols + 31) / 32, rows >> 5, 1, 256, 1, 1, 0, eng.stream, &args, null), "mxfp8_qtr");
    }

    fn linearGemm(
        self: *const MslotModel,
        eng: *mg.GpuEngineV6,
        opA_row: c_int,
        opB_row: c_int,
        m: u32,
        n: u32,
        k: u32,
        d_A_bf16: cu.CUdeviceptr,
        d_B_bf16: cu.CUdeviceptr,
        beta: f32,
        d_C_f32: cu.CUdeviceptr,
        d_fp8_a: cu.CUdeviceptr,
        d_fp8_b: cu.CUdeviceptr,
    ) void {
        if (!self.use_fp8 or (k & 31) != 0) {
            cu.gemmRowMajor(eng.blas, opA_row, opB_row, m, n, k, 1.0, d_A_bf16, cu.CUDA_R_16BF, d_B_bf16, cu.CUDA_R_16BF, beta, d_C_f32, cu.CUDA_R_32F);
            return;
        }
        if (opA_row == cu.CUBLAS_OP_N and opB_row == cu.CUBLAS_OP_T) {
            if (self.use_nvfp4 and (k & 63) == 0 and (m & 15) == 0 and (n & 15) == 0) {
                // Forward: X(NVFP4-E2M1) @ W(NVFP4-E2M1)^T (Blackwell 1.7 PFLOPS!)
                self.quantNvfp4(eng, d_A_bf16, d_fp8_a, self.d_fp8_sa, m, k);
                self.quantNvfp4(eng, d_B_bf16, d_fp8_b, self.d_fp8_sb, n, k);
                eng.fp8.gemmRowMajorNT(eng.stream, m, n, k, 1.0, d_fp8_a, cu.CUDA_R_4F_E2M1, self.d_fp8_sa, d_fp8_b, cu.CUDA_R_4F_E2M1, self.d_fp8_sb, beta, d_C_f32, cu.CUDA_R_32F);
            } else {
                // Forward: X(MXFP8-E4M3) @ W(MXFP8-E4M3)^T
                self.quantMxFp8(eng, d_A_bf16, d_fp8_a, self.d_fp8_sa, m, k, false);
                self.quantMxFp8(eng, d_B_bf16, d_fp8_b, self.d_fp8_sb, n, k, false);
                eng.fp8.gemmRowMajorNT(eng.stream, m, n, k, 1.0, d_fp8_a, cu.CUDA_R_8F_E4M3, self.d_fp8_sa, d_fp8_b, cu.CUDA_R_8F_E4M3, self.d_fp8_sb, beta, d_C_f32, cu.CUDA_R_32F);
            }
        } else if (opA_row == cu.CUBLAS_OP_N and opB_row == cu.CUBLAS_OP_N) {
            // Backward dX: dY(MXFP8-E5M2) @ W(MXFP8-E4M3)
            self.quantMxFp8(eng, d_A_bf16, d_fp8_a, self.d_fp8_sa, m, k, true);
            self.quantTransposeMxFp8(eng, d_B_bf16, d_fp8_b, self.d_fp8_sb, k, n, false);
            eng.fp8.gemmRowMajorNT(eng.stream, m, n, k, 1.0, d_fp8_a, cu.CUDA_R_8F_E5M2, self.d_fp8_sa, d_fp8_b, cu.CUDA_R_8F_E4M3, self.d_fp8_sb, beta, d_C_f32, cu.CUDA_R_32F);
        } else if (opA_row == cu.CUBLAS_OP_T and opB_row == cu.CUBLAS_OP_N) {
            // Backward dW: dY(MXFP8-E5M2)^T @ X(MXFP8-E4M3)
            self.quantTransposeMxFp8(eng, d_A_bf16, d_fp8_a, self.d_fp8_sa, k, m, true);
            self.quantTransposeMxFp8(eng, d_B_bf16, d_fp8_b, self.d_fp8_sb, k, n, false);
            eng.fp8.gemmRowMajorNT(eng.stream, m, n, k, 1.0, d_fp8_a, cu.CUDA_R_8F_E5M2, self.d_fp8_sa, d_fp8_b, cu.CUDA_R_8F_E4M3, self.d_fp8_sb, beta, d_C_f32, cu.CUDA_R_32F);
        } else {
            cu.gemmRowMajor(eng.blas, opA_row, opB_row, m, n, k, 1.0, d_A_bf16, cu.CUDA_R_16BF, d_B_bf16, cu.CUDA_R_16BF, beta, d_C_f32, cu.CUDA_R_32F);
        }
    }

    pub inline fn stateFloatsPerBatch(self: *const MslotModel) usize {
        const base = @as(usize, self.layout.L) * @as(usize, self.layout.M) * @as(usize, self.layout.D);
        const pk_e: usize = if (self.layout.pk_layer != null) @as(usize, self.layout.D) * @as(usize, self.layout.D) * @as(usize, self.layout.D) else 0;
        return base + pk_e;
    }

    pub fn forkLiveStateToEvalBatchGpu(self: *const MslotModel, eng: *const mg.GpuEngineV6, d_eval_h: cu.CUdeviceptr, B: u32) void {
        // Layout of `d_eval_h`: `[L, B, M, D]` followed by optional PK `[B, D^2, D]`.
        const md_bytes = @as(usize, self.layout.M) * @as(usize, self.layout.D) * @sizeOf(f32);
        for (0..self.layout.L) |l| {
            const src = self.d_live_state_f32 + l * md_bytes;
            for (0..B) |b| {
                const dst = d_eval_h + (l * @as(usize, B) + b) * md_bytes;
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(dst, src, md_bytes, eng.stream), "fork mslot state");
            }
        }
        if (self.layout.pk_layer != null) {
            const pk_bytes = @as(usize, self.layout.D) * @as(usize, self.layout.D) * @as(usize, self.layout.D) * @sizeOf(f32);
            const src_pk = self.d_live_state_f32 + @as(usize, self.layout.L) * md_bytes;
            const dst_pk_base = d_eval_h + @as(usize, self.layout.L) * @as(usize, B) * md_bytes;
            for (0..B) |b| {
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(dst_pk_base + b * pk_bytes, src_pk, pk_bytes, eng.stream), "fork pk state");
            }
        }
    }

    inline fn ptrWF32(self: *const MslotModel, off: usize) cu.CUdeviceptr {
        return self.d_W_f32 + off * @sizeOf(f32);
    }
    inline fn ptrWBf16(self: *const MslotModel, off: usize) cu.CUdeviceptr {
        return self.d_W_bf16 + off * @sizeOf(u16);
    }
    inline fn ptrGradF32(self: *const MslotModel, off: usize) cu.CUdeviceptr {
        return self.d_grad_f32 + off * @sizeOf(f32);
    }

    pub fn enqueueForwardBackward(
        self: *const MslotModel,
        eng: *mg.GpuEngineV6,
        seq: []const i16,
        tgt: []const i32,
        d_batch_state: cu.CUdeviceptr, // [L, B, M, D] updated in-place!
        B: u32,
        C: u32,
        do_backward: bool,
        d_loss_out: cu.CUdeviceptr,
    ) void {
        std.debug.assert((C % C_CHUNK) == 0);
        const T: u32 = B * C;
        const t_usz: usize = T;

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_seq = eng.work_arena.alloc(t_usz * @sizeOf(i16));
        const d_tgt = eng.work_arena.alloc(t_usz * @sizeOf(i32));
        if (t_usz <= mg.DMA_MAX_TOKS) {
            const dma = eng.acquireDmaSlot(t_usz);
            @memcpy(dma.seq, seq);
            @memcpy(dma.tgt, tgt);
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, dma.seq.ptr, t_usz * @sizeOf(i16), eng.stream), "dma seq");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, dma.tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "dma tgt");
            eng.recordDmaSlot(dma.slot);
        } else {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, seq.ptr, t_usz * @sizeOf(i16), eng.stream), "up seq");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "up tgt");
        }
        self.enqueueForwardBackwardDevice(eng, d_seq, d_tgt, d_batch_state, B, C, do_backward, d_loss_out);
    }

    pub fn enqueueForwardBackwardDevice(
        self: *const MslotModel,
        eng: *mg.GpuEngineV6,
        d_seq: cu.CUdeviceptr,
        d_tgt: cu.CUdeviceptr,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        do_backward: bool,
        d_loss_out: cu.CUdeviceptr,
    ) void {
        const D = self.layout.D;
        const L = self.layout.L;
        const M = self.layout.M;
        const P = self.layout.P;
        const T: u32 = B * C;
        const n_ch: u32 = C / C_CHUNK;
        const NC: u32 = B * n_ch;
        const t_usz: usize = T;
        const d_usz: usize = D;
        const m_usz: usize = M;
        const p_usz: usize = P;
        const l_usz: usize = L;
        const nc_usz: usize = NC;
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const td_f32 = t_usz * d_usz * @sizeOf(f32);
        const td_bf16 = t_usz * d_usz * @sizeOf(u16);
        const tm_f32 = t_usz * m_usz * @sizeOf(f32);
        const tp_f32 = t_usz * p_usz * @sizeOf(f32);
        const t_f32 = t_usz * @sizeOf(f32);
        const md_bytes = m_usz * d_usz * @sizeOf(f32);
        const bd_bytes = @as(usize, B) * d_usz * @sizeOf(f32);
        const nc_mat = nc_usz * 1024 * @sizeOf(f32);
        const nc_md = nc_usz * md_bytes;
        const nc_mm = nc_usz * m_usz * m_usz * @sizeOf(f32);

        const d_X = eng.work_arena.alloc((l_usz + 1) * td_f32);
        const d_Xn = eng.work_arena.alloc((l_usz + 1) * td_bf16);
        const d_rstd = eng.work_arena.alloc((l_usz + 1) * t_f32);
        const d_P_tmp = eng.work_arena.alloc(tp_f32);
        const d_U = eng.work_arena.alloc(l_usz * td_f32);
        const d_A = eng.work_arena.alloc(l_usz * tm_f32);
        const d_Q = eng.work_arena.alloc(l_usz * tm_f32);
        const d_beta = eng.work_arena.alloc(l_usz * t_f32);
        const d_g = eng.work_arena.alloc(l_usz * t_f32);
        const d_a_rs = eng.work_arena.alloc(l_usz * t_f32);
        const d_q_rs = eng.work_arena.alloc(l_usz * t_f32);
        const d_T_inv_all = eng.work_arena.alloc(l_usz * nc_mat);
        const d_QA_all = eng.work_arena.alloc(l_usz * nc_mat);
        const d_AA_all = eng.work_arena.alloc(l_usz * nc_mat);
        const d_K0_all = eng.work_arena.alloc(l_usz * tm_f32);
        const d_Mmats_all = eng.work_arena.alloc(l_usz * nc_mm);
        const d_H_hist = eng.work_arena.alloc(l_usz * nc_md);
        const d_W_eff = eng.work_arena.alloc(l_usz * td_f32);
        const d_Y_bf16 = eng.work_arena.alloc(l_usz * td_bf16);
        const d_A_sc = eng.work_arena.alloc(tm_f32);
        const d_U_sc = eng.work_arena.alloc(td_f32);
        const d_Q_mats = eng.work_arena.alloc(nc_md);
        const d_Y_f32 = eng.work_arena.alloc(td_f32);
        const d_UG_1d = eng.work_arena.alloc(l_usz * t_usz * 2 * d_usz * @sizeOf(f32));
        const d_H1d_f32 = eng.work_arena.alloc(l_usz * td_f32);
        const d_h1d_init = eng.work_arena.alloc(l_usz * bd_bytes);
        const d_h1d_cur = eng.work_arena.alloc(bd_bytes);

        const chunk_subtiles: u32 = if (C <= 256) 8 else 4;
        const n_tc: u32 = (C + chunk_subtiles * 32 - 1) / (chunk_subtiles * 32);
        const c1d_ntc: u32 = (C + 127) / 128;
        const max_ntc: u32 = @max(n_tc, c1d_ntc);
        const chunk_buf_bytes = @as(usize, B) * @as(usize, max_ntc) * d_usz * @sizeOf(f32);
        const d_cA = if (max_ntc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
        const d_cB = if (max_ntc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;
        const d_cIn = if (max_ntc > 1) eng.work_arena.alloc(chunk_buf_bytes) else 0;

        const d_proj = eng.work_arena.alloc(td_f32);
        const d_scores = eng.work_arena.alloc(t_usz * 256 * @sizeOf(f32));
        const d_dScores = if (do_backward) eng.work_arena.alloc(t_usz * 256 * @sizeOf(u16)) else 0;

        // Optional `M = D^2` Product-Key layer scratch buffers (0 bytes if `pk_layer == null`)
        const has_pk = (self.layout.pk_layer != null);
        const pk_M: u32 = D * D;
        const pk_ctas: u32 = D / 4;
        const d_pk_P = if (has_pk) eng.work_arena.alloc(t_usz * 6 * d_usz * @sizeOf(f32)) else 0;
        const d_pk_a_ir = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(u32)) else 0;
        const d_pk_a_ic = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(u32)) else 0;
        const d_pk_a_vr = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(f32)) else 0;
        const d_pk_a_vc = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(f32)) else 0;
        const d_pk_idx_a = if (has_pk) eng.work_arena.alloc(t_usz * 64 * @sizeOf(u32)) else 0;
        const d_pk_wa = if (has_pk) eng.work_arena.alloc(t_usz * 64 * @sizeOf(f32)) else 0;
        const d_pk_q_ir = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(u32)) else 0;
        const d_pk_q_ic = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(u32)) else 0;
        const d_pk_q_vr = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(f32)) else 0;
        const d_pk_q_vc = if (has_pk) eng.work_arena.alloc(t_usz * 8 * @sizeOf(f32)) else 0;
        const d_pk_idx_q = if (has_pk) eng.work_arena.alloc(t_usz * 64 * @sizeOf(u32)) else 0;
        const d_pk_wq = if (has_pk) eng.work_arena.alloc(t_usz * 64 * @sizeOf(f32)) else 0;
        const d_pk_k_saved = if (has_pk) eng.work_arena.alloc(td_f32) else 0;
        const d_pk_st = if (has_pk) d_batch_state + l_usz * @as(usize, B) * md_bytes else 0;
        const has_c2d = self.complex_2d;
        const has_q2d = self.quat_2d;
        const use_q2d_chunk = has_q2d and (M == 64) and (C >= 32) and ((C % 32) == 0) and ((n_ch & (n_ch - 1)) == 0);
        const c2d_ctas: u32 = D / 8;
        const d_c2d_w = if (has_c2d) eng.work_arena.alloc(l_usz * t_f32) else 0;
        const d_c2d_bi = if (has_c2d) eng.work_arena.alloc(l_usz * t_f32) else 0;
        const d_c2d_ks = if (has_c2d or has_q2d) eng.work_arena.alloc(l_usz * td_f32) else 0;
        const d_q2d_gw = if (has_q2d) eng.work_arena.alloc(l_usz * t_usz * 4 * @sizeOf(f32)) else 0;
        const d_q2d_bt = if (has_q2d) eng.work_arena.alloc(l_usz * t_usz * 4 * @sizeOf(f32)) else 0;
        const d_q2d_TinvL = if (use_q2d_chunk) eng.work_arena.alloc(l_usz * @as(usize, NC) * 16384 * @sizeOf(f32)) else 0;
        const d_q2d_Mm = if (use_q2d_chunk) eng.work_arena.alloc(l_usz * @as(usize, NC) * m_usz * 4 * m_usz * @sizeOf(f32)) else 0;
        const q2d_a0_stride: usize = 2 * @as(usize, NC) * 65536 * @sizeOf(f32);
        const n_a0_layers: usize = if (do_backward) @max(@as(usize, 1), l_usz / 2) else 1;
        const d_q2d_A0 = if (use_q2d_chunk) eng.work_arena.alloc(n_a0_layers * q2d_a0_stride) else 0;
        const d_q2d_A1: cu.CUdeviceptr = 0;
        const d_q2d_Q1: cu.CUdeviceptr = 0;
        const d_q2d_Asc = if (use_q2d_chunk) eng.work_arena.alloc(t_usz * 4 * m_usz * @sizeOf(f32)) else 0;
        const d_q2d_K0 = if (use_q2d_chunk) eng.work_arena.alloc(t_usz * 4 * m_usz * @sizeOf(f32)) else 0;
        const d_q2d_st_p = if (use_q2d_chunk) eng.work_arena.alloc(@as(usize, B) * md_bytes) else 0;
        const fp8_max_p: usize = @max(@max(2 * d_usz, p_usz), if (has_pk) 6 * d_usz else 0);
        const fp8_buf_bytes: usize = @max(t_usz * fp8_max_p, fp8_max_p * d_usz);
        const d_fp8_a = if (self.use_fp8) eng.work_arena.alloc(fp8_buf_bytes) else 0;
        const d_fp8_b = if (self.use_fp8) eng.work_arena.alloc(fp8_buf_bytes) else 0;
        const do_uoro_bwd = self.use_uoro and do_backward and (B == self.uoro_b_cap);
        const d_uoro_dh0 = if (do_uoro_bwd) eng.work_arena.alloc(@as(usize, B) * d_usz * @sizeOf(f32)) else 0;
        const d_uoro_dH0 = if (do_uoro_bwd) eng.work_arena.alloc(@as(usize, B) * m_usz * d_usz * @sizeOf(f32)) else 0;
        const d_uoro_s = if (do_uoro_bwd) eng.work_arena.alloc(@as(usize, B) * d_usz * @sizeOf(f32)) else 0;

        // 1. Embed + RMSNorm(0)
        {
            var p_e = self.ptrWF32(self.layout.offE());
            var p_s = d_seq;
            var p_x = d_X;
            var p_xn = d_Xn;
            var p_rs = d_rstd;
            var p_t = T;
            var p_d = D;
            var args = [_]*anyopaque{ @ptrCast(&p_e), @ptrCast(&p_s), @ptrCast(&p_x), @ptrCast(&p_xn), @ptrCast(&p_rs), @ptrCast(&p_t), @ptrCast(&p_d) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.embed_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "emb_rms");
        }

        for (0..l_usz) |l| {
            const d_X_l = d_X + l * td_f32;
            const d_X_next = d_X + (l + 1) * td_f32;
            const d_Xn_l = d_Xn + l * td_bf16;
            const d_Xn_next = d_Xn + (l + 1) * td_bf16;
            const d_rstd_next = d_rstd + (l + 1) * t_f32;
            const d_Yb_l = d_Y_bf16 + l * td_bf16;
            const d_st_l = d_batch_state + l * @as(usize, B) * md_bytes;

            if (self.layout.isPk(l)) {
                const d_U_l = d_U + l * td_f32;
                const d_beta_l = d_beta + l * t_f32;
                const d_g_l = d_g + l * t_f32;
                const d_ars_l = d_a_rs + l * t_f32;
                const d_qrs_l = d_q_rs + l * t_f32;
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 6 * D, D, d_Xn_l, self.ptrWBf16(self.layout.offWIn(l)), 0.0, d_pk_P, d_fp8_a, d_fp8_b);
                {
                    var pP = d_pk_P;
                    var pbg = self.ptrWF32(self.layout.offBG(l));
                    var pU = d_U_l;
                    var pair = d_pk_a_ir;
                    var paic = d_pk_a_ic;
                    var pavr = d_pk_a_vr;
                    var pavc = d_pk_a_vc;
                    var pia = d_pk_idx_a;
                    var pwa = d_pk_wa;
                    var pars = d_ars_l;
                    var pqir = d_pk_q_ir;
                    var pqic = d_pk_q_ic;
                    var pqvr = d_pk_q_vr;
                    var pqvc = d_pk_q_vc;
                    var piq = d_pk_idx_q;
                    var pwq = d_pk_wq;
                    var pqrs = d_qrs_l;
                    var pbt = d_beta_l;
                    var pg = d_g_l;
                    var pT = T;
                    var pD = D;
                    var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pair), @ptrCast(&paic), @ptrCast(&pavr), @ptrCast(&pavc), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&pars), @ptrCast(&pqir), @ptrCast(&pqic), @ptrCast(&pqvr), @ptrCast(&pqvc), @ptrCast(&piq), @ptrCast(&pwq), @ptrCast(&pqrs), @ptrCast(&pbt), @ptrCast(&pg), @ptrCast(&pT), @ptrCast(&pD) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.pk_prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_prep_fwd");
                }
                {
                    var pU = d_U_l;
                    var pia = d_pk_idx_a;
                    var pwa = d_pk_wa;
                    var piq = d_pk_idx_q;
                    var pwq = d_pk_wq;
                    var pbt = d_beta_l;
                    var pH = d_pk_st;
                    var pk_o = d_pk_k_saved;
                    var pY = d_Y_f32;
                    var pYb = d_Yb_l;
                    var pC = C;
                    var pD = D;
                    var pM = pk_M;
                    var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&piq), @ptrCast(&pwq), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pk_o), @ptrCast(&pY), @ptrCast(&pYb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.pk_sparse_fwd, pk_ctas, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_fwd");
                }
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, d_Yb_l, self.ptrWBf16(self.layout.offWOut(l)), 0.0, d_proj, d_fp8_a, d_fp8_b);
                {
                    var pxp = d_X_l;
                    var ppr = d_proj;
                    var pxn = d_X_next;
                    var pxnb = d_Xn_next;
                    var prsn = d_rstd_next;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_res");
                }
                continue;
            }

            if (self.layout.is1d(l)) {
                const d_UG_l = d_UG_1d + l * t_usz * 2 * d_usz * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + l * td_f32;
                const d_hi_l = d_h1d_init + l * bd_bytes;
                const d_bg_l = self.ptrWF32(self.layout.offBG(l));

                // Pack `[B, D]` from `[B, M, D]` row 0 into contiguous `d_h1d_cur` (and save `d_hi_l`)
                for (0..B) |bi| {
                    cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_h1d_cur + bi * d_usz * @sizeOf(f32), d_st_l + bi * md_bytes, d_usz * @sizeOf(f32), eng.stream), "ld h1d");
                }
                if (do_backward) {
                    cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_hi_l, d_h1d_cur, bd_bytes, eng.stream), "sv h1d");
                }

                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 2 * D, D, d_Xn_l, self.ptrWBf16(self.layout.offWIn(l)), 0.0, d_UG_l, d_fp8_a, d_fp8_b);
                if (self.quat_1d) {
                    const q1d_blks: u32 = ((D >> 2) + 63) / 64;
                    if (c1d_ntc > 1) {
                        {
                            var pug = d_UG_l;
                            var pbg = d_bg_l;
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pc = C;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.q1d_fwd_p1, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fp1");
                        }
                        {
                            var pca = d_cA;
                            var pcb = d_cB;
                            var phs = d_h1d_cur;
                            var pcin = d_cIn;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.q1d_fwd_ic, q1d_blks, B, 1, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fic");
                        }
                    }
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var pcin = d_cIn;
                        var phs = d_h1d_cur;
                        var phf = d_H1_l;
                        var phb = d_Yb_l;
                        var pc = C;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pcin), @ptrCast(&phs), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q1d_fwd_em, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_fem");
                    }
                } else if (self.complex_1d) {
                    const c1d_blks: u32 = ((D >> 1) + 63) / 64;
                    if (c1d_ntc > 1) {
                        {
                            var pug = d_UG_l;
                            var pbg = d_bg_l;
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pc = C;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_fwd_p1, c1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_fp1");
                        }
                        {
                            var pca = d_cA;
                            var pcb = d_cB;
                            var phs = d_h1d_cur;
                            var pcin = d_cIn;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_fwd_ic, c1d_blks, B, 1, 64, 1, 1, 0, eng.stream, &args, null), "c1d_fic");
                        }
                    }
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var pcin = d_cIn;
                        var phs = d_h1d_cur;
                        var phf = d_H1_l;
                        var phb = d_Yb_l;
                        var pc = C;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pcin), @ptrCast(&phs), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_fwd_em, c1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_fem");
                    }
                } else {
                    const n_dtiles: u32 = D / 32;
                    if (n_tc > 1) {
                        {
                            var pug = d_UG_l;
                            var pbg = d_bg_l;
                            var ps = d_seq;
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pb = B;
                            var pc = C;
                            var pd = D;
                            var pcs = chunk_subtiles;
                            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&ps), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs) };
                            cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_fp1");
                        }
                        {
                            var pca = d_cA;
                            var pcb = d_cB;
                            var phs = d_h1d_cur;
                            var pcin = d_cIn;
                            var pb = B;
                            var pd = D;
                            var pntc = n_tc;
                            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&pb), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_fic");
                        }
                    }
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var ps = d_seq;
                        var phs = d_h1d_cur;
                        var pcin = d_cIn;
                        var phf = d_H1_l;
                        var phb = d_Yb_l;
                        var pb = B;
                        var pc = C;
                        var pd = D;
                        var pcs = chunk_subtiles;
                        var puse: u32 = if (n_tc > 1) 1 else 0;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&ps), @ptrCast(&phs), @ptrCast(&pcin), @ptrCast(&phf), @ptrCast(&phb), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs), @ptrCast(&puse) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_fwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_fem");
                    }
                }
                // Write updated `d_h1d_cur` back into `d_st_l` row 0
                for (0..B) |bi| {
                    cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_st_l + bi * md_bytes, d_h1d_cur + bi * d_usz * @sizeOf(f32), d_usz * @sizeOf(f32), eng.stream), "st h1d");
                }
                if (self.dendritic) {
                    var ph = d_H1_l;
                    var pug = d_UG_l;
                    var pyb = d_Yb_l;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&ph), @ptrCast(&pug), @ptrCast(&pyb), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.dendritic_1d_fwd, (T * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dend_fwd");
                }
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, d_Yb_l, self.ptrWBf16(self.layout.offWOut(l)), 0.0, d_proj, d_fp8_a, d_fp8_b);
                {
                    var pxp = d_X_l;
                    var ppr = d_proj;
                    var pxn = d_X_next;
                    var pxnb = d_Xn_next;
                    var prsn = d_rstd_next;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_res");
                }
                continue;
            }

            // Odd layer: 128-Chunk Associative WY Forward (or Complex Unitary 2D Householder)
            const d_U_l = d_U + l * td_f32;
            const d_A_l = d_A + l * tm_f32;
            const d_Q_l = d_Q + l * tm_f32;
            const d_beta_l = d_beta + l * t_f32;
            const d_g_l = d_g + l * t_f32;
            const d_ars_l = d_a_rs + l * t_f32;
            const d_qrs_l = d_q_rs + l * t_f32;
            if (has_q2d) {
                const d_gw_l = d_q2d_gw + l * t_usz * 4 * @sizeOf(f32);
                const d_bt_l = d_q2d_bt + l * t_usz * 4 * @sizeOf(f32);
                const d_ks_l = d_c2d_ks + l * td_f32;
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P, D, d_Xn_l, self.ptrWBf16(self.layout.offWIn(l)), 0.0, d_P_tmp, d_fp8_a, d_fp8_b);
                if (use_q2d_chunk) {
                    const qd: u32 = D >> 2;
                    const d_TiL_l = d_q2d_TinvL + l * @as(usize, NC) * 16384 * @sizeOf(f32);
                    const d_Mm_l = d_q2d_Mm + l * @as(usize, NC) * m_usz * 4 * m_usz * @sizeOf(f32);
                    const d_QA_l = d_QA_all + l * nc_mat;
                    const d_AA_l = d_AA_all + l * nc_mat;
                    const d_Hh_l = d_H_hist + l * nc_md;
                    const d_W_l = d_W_eff + l * td_f32;
                    const st_32d: usize = 32 * d_usz;
                    const st_32m: usize = 32 * m_usz;
                    const st_32_4m: usize = 32 * 4 * m_usz;
                    const st_md: usize = m_usz * d_usz;
                    const st_mm4: usize = m_usz * 4 * m_usz;
                    const st_3232: usize = 1024;
                    const st_128_128: usize = 16384;
                    {
                        var pP = d_P_tmp;
                        var pbg = self.ptrWF32(self.layout.offBG(l));
                        var pU = d_U_l;
                        var pA = d_A_l;
                        var pQ = d_Q_l;
                        var pars = d_ars_l;
                        var pqrs = d_qrs_l;
                        var pgw = d_gw_l;
                        var pbt = d_bt_l;
                        var pasc = d_q2d_Asc;
                        var pusc = d_U_sc;
                        var pT = T;
                        var pD = D;
                        var pM = M;
                        var pPs = P;
                        var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pbt), @ptrCast(&pasc), @ptrCast(&pusc), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_prep_fwd_wy, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_prep_fwd_wy");
                    }
                    {
                        var pA = d_A_l;
                        var pQ = d_Q_l;
                        var pbt = d_bt_l;
                        var pTi = d_TiL_l;
                        var pQA = d_QA_l;
                        var pAA = d_AA_l;
                        var pNC = NC;
                        var pM = M;
                        var args = [_]*anyopaque{ @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pTi), @ptrCast(&pQA), @ptrCast(&pAA), @ptrCast(&pNC), @ptrCast(&pM) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_build_T_inv_L_and_QA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_build_T_inv_L");
                    }
                    // K_0 = Tinv_L @ A_sc, B_0 = Tinv_L @ U_sc, M_c = -A^T @ K_0, Q_c = A^T @ B_0 (FAST_16BF 419 TFLOPS, FP32 acc)
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, M, 128, 1.0, d_TiL_l, st_128_128, d_q2d_Asc, st_32_4m, 0.0, d_q2d_K0, st_32_4m, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128_128, d_U_sc, st_32d, 0.0, d_W_l, st_32d, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, 4 * M, 32, -1.0, d_A_l, st_32m, d_q2d_K0, st_32_4m, 0.0, d_Mm_l, st_mm4, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_A_l, st_32m, d_W_l, st_32d, 0.0, d_Q_mats, st_md, NC);
                    // Convert canonical interleaved state d_st_l [B*M, 4*qd] -> planar [B*M, 4, qd], scan, then convert back
                    {
                        const bm_u32: u32 = B * M;
                        var ps = d_st_l;
                        var pdf = d_q2d_st_p;
                        var pdb: cu.CUdeviceptr = 0;
                        var pT = bm_u32;
                        var pD = D;
                        var pti: u32 = 0;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_planar_interleave, (bm_u32 * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_st_to_p");
                    }
                    const d_A0_l = d_q2d_A0 + (if (do_backward) (l >> 1) else 0) * q2d_a0_stride;
                    q2dKoggeStoneScan(eng.blas, eng.stream, self.mk.q2d_expand_M_to_A256, d_Mm_l, d_Q_mats, d_q2d_Q1, d_A0_l, d_q2d_A1, d_q2d_st_p, d_Hh_l, B, n_ch, D, 0);
                    {
                        const bm_u32: u32 = B * M;
                        var ps = d_q2d_st_p;
                        var pdf = d_st_l;
                        var pdb: cu.CUdeviceptr = 0;
                        var pT = bm_u32;
                        var pD = D;
                        var pti: u32 = 2;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_planar_interleave, (bm_u32 * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_st_to_i");
                    }
                    // AH0 = A @ H_hist (saved in d_ks_l for bwd!), B = beta * (U - AH0), W = Tinv_L @ B
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_l, st_32m, d_Hh_l, st_md, 0.0, d_ks_l, st_32d, NC);
                    {
                        var pa = d_U_l;
                        var pb = d_ks_l;
                        var pc = d_ks_l;
                        var pbt = d_bt_l;
                        var po = d_U_sc;
                        var pT = T;
                        var pD = D;
                        var pmode: u32 = 0;
                        var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_B_fwd");
                    }
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128_128, d_U_sc, st_32d, 0.0, d_W_l, st_32d, NC);
                    // Y_q = Q @ H_hist + QA_tril @ W (in d_U_sc) -> interleaved Y_f32 + Y_bf16
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_Q_l, st_32m, d_Hh_l, st_md, 0.0, d_U_sc, st_32d, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_l, st_3232, d_W_l, st_32d, 1.0, d_U_sc, st_32d, NC);
                    {
                        var ps = d_U_sc;
                        var pdf = d_Y_f32;
                        var pdb = d_Yb_l;
                        var pT = T;
                        var pD = D;
                        var pti: u32 = 1;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_planar_interleave, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_Y_out");
                    }
                } else {
                    {
                        var pP = d_P_tmp;
                        var pbg = self.ptrWF32(self.layout.offBG(l));
                        var pU = d_U_l;
                        var pA = d_A_l;
                        var pQ = d_Q_l;
                        var pars = d_ars_l;
                        var pqrs = d_qrs_l;
                        var pgw = d_gw_l;
                        var pbt = d_bt_l;
                        var pT = T;
                        var pD = D;
                        var pM = M;
                        var pPs = P;
                        var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pbt), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_prep_fwd");
                    }
                    {
                        var pU = d_U_l;
                        var pA = d_A_l;
                        var pQ = d_Q_l;
                        var pbt = d_bt_l;
                        var pH = d_st_l;
                        var pks = d_ks_l;
                        var pY = d_Y_f32;
                        var pYb = d_Yb_l;
                        var pC = C;
                        var pD = D;
                        var pM = M;
                        var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pks), @ptrCast(&pY), @ptrCast(&pYb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_fwd, c2d_ctas, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_fwd");
                    }
                }
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, d_Yb_l, self.ptrWBf16(self.layout.offWOut(l)), 0.0, d_proj, d_fp8_a, d_fp8_b);
                {
                    var pxp = d_X_l;
                    var ppr = d_proj;
                    var pxn = d_X_next;
                    var pxnb = d_Xn_next;
                    var prsn = d_rstd_next;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_res");
                }
                continue;
            }
            if (has_c2d) {
                const d_w_l = d_c2d_w + l * t_f32;
                const d_bi_l = d_c2d_bi + l * t_f32;
                const d_ks_l = d_c2d_ks + l * td_f32;
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P, D, d_Xn_l, self.ptrWBf16(self.layout.offWIn(l)), 0.0, d_P_tmp, d_fp8_a, d_fp8_b);
                {
                    var pP = d_P_tmp;
                    var pbg = self.ptrWF32(self.layout.offBG(l));
                    var pU = d_U_l;
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pars = d_ars_l;
                    var pqrs = d_qrs_l;
                    var pg = d_g_l;
                    var pw = d_w_l;
                    var pbr = d_beta_l;
                    var pbi = d_bi_l;
                    var pT = T;
                    var pD = D;
                    var pM = M;
                    var pPs = P;
                    var args = [_]*anyopaque{ @ptrCast(&pP), @ptrCast(&pbg), @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pg), @ptrCast(&pw), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.c2d_prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "c2d_prep_fwd");
                }
                {
                    var pU = d_U_l;
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pbr = d_beta_l;
                    var pbi = d_bi_l;
                    var pH = d_st_l;
                    var pks = d_ks_l;
                    var pY = d_Y_f32;
                    var pYb = d_Yb_l;
                    var pC = C;
                    var pD = D;
                    var pM = M;
                    var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pH), @ptrCast(&pks), @ptrCast(&pY), @ptrCast(&pYb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.c2d_fwd, c2d_ctas, B, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_fwd");
                }
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, d_Yb_l, self.ptrWBf16(self.layout.offWOut(l)), 0.0, d_proj, d_fp8_a, d_fp8_b);
                {
                    var pxp = d_X_l;
                    var ppr = d_proj;
                    var pxn = d_X_next;
                    var pxnb = d_Xn_next;
                    var prsn = d_rstd_next;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "c2d_res");
                }
                continue;
            }
            const d_Ti_l = d_T_inv_all + l * nc_mat;
            const d_QA_l = d_QA_all + l * nc_mat;
            const d_AA_l = d_AA_all + l * nc_mat;
            const d_K0_l = d_K0_all + l * tm_f32;
            const d_Mm_l = d_Mmats_all + l * nc_mm;
            const d_Hh_l = d_H_hist + l * nc_md;
            const d_W_l = d_W_eff + l * td_f32;

            self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, P, D, d_Xn_l, self.ptrWBf16(self.layout.offWIn(l)), 0.0, d_P_tmp, d_fp8_a, d_fp8_b);
            {
                var p_p = d_P_tmp;
                var p_bg = self.ptrWF32(self.layout.offBG(l));
                var p_u = d_U_l;
                var p_a = d_A_l;
                var p_q = d_Q_l;
                var p_b = d_beta_l;
                var p_g = d_g_l;
                var p_ar = d_ars_l;
                var p_qr = d_qrs_l;
                var p_asc = d_A_sc;
                var p_usc = d_U_sc;
                var p_t = T;
                var p_d = D;
                var p_m = M;
                var p_P = P;
                var p_es: u32 = 1;
                var args = [_]*anyopaque{ @ptrCast(&p_p), @ptrCast(&p_bg), @ptrCast(&p_u), @ptrCast(&p_a), @ptrCast(&p_q), @ptrCast(&p_b), @ptrCast(&p_g), @ptrCast(&p_ar), @ptrCast(&p_qr), @ptrCast(&p_asc), @ptrCast(&p_usc), @ptrCast(&p_t), @ptrCast(&p_d), @ptrCast(&p_m), @ptrCast(&p_P), @ptrCast(&p_es) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.prep_fwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "prep_fwd");
            }
            {
                var pa = d_A_l;
                var pq = d_Q_l;
                var pb = d_beta_l;
                var pti = d_Ti_l;
                var pqa = d_QA_l;
                var paa = d_AA_l;
                var pnc = NC;
                var pm = M;
                var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pq), @ptrCast(&pb), @ptrCast(&pti), @ptrCast(&pqa), @ptrCast(&paa), @ptrCast(&pnc), @ptrCast(&pm) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.build_T_inv_and_QA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "build_T_inv");
            }
            const st_32d: usize = 32 * d_usz;
            const st_32m: usize = 32 * m_usz;
            const st_md: usize = m_usz * d_usz;
            const st_mm: usize = m_usz * m_usz;
            const st_3232: usize = 1024;
            // `K_0 = T_inv * A_sc` ([32, M]), `W_l = B_0 = T_inv * U_sc` ([32, D])
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_Ti_l, cu.CUDA_R_32F, st_3232, d_A_sc, cu.CUDA_R_32F, st_32m, 0.0, d_K0_l, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_Ti_l, cu.CUDA_R_32F, st_3232, d_U_sc, cu.CUDA_R_32F, st_32d, 0.0, d_W_l, cu.CUDA_R_32F, st_32d, NC);
            // `M_mats = -A^T * K_0` ([M, M]), `Q_mats = A^T * B_0` ([M, D])
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, M, 32, -1.0, d_A_l, cu.CUDA_R_32F, st_32m, d_K0_l, cu.CUDA_R_32F, st_32m, 0.0, d_Mm_l, cu.CUDA_R_32F, st_mm, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_A_l, cu.CUDA_R_32F, st_32m, d_W_l, cu.CUDA_R_32F, st_32d, 0.0, d_Q_mats, cu.CUDA_R_32F, st_md, NC);
            // 128-chunk scan: `H_hist[c] = H`, `H = H + M_c * H + Q_c`
            {
                var pm = d_Mm_l;
                var pq = d_Q_mats;
                var ph = d_st_l;
                var phh = d_Hh_l;
                var pB = B;
                var pnch = n_ch;
                var pD = D;
                var pM = M;
                var pbwd: u32 = 0;
                var args = [_]*anyopaque{ @ptrCast(&pm), @ptrCast(&pq), @ptrCast(&ph), @ptrCast(&phh), @ptrCast(&pB), @ptrCast(&pnch), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pbwd) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.chunk_scan_64, D / 8, B, 1, 256, 1, 1, 0, eng.stream, &args, null), "chunk_scan_fwd");
            }
            // `W = B_0 - K_0 * H_hist`, `Y = Q * H_hist + QA_tril * W`
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, -1.0, d_K0_l, cu.CUDA_R_32F, st_32m, d_Hh_l, cu.CUDA_R_32F, st_md, 1.0, d_W_l, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_Q_l, cu.CUDA_R_32F, st_32m, d_Hh_l, cu.CUDA_R_32F, st_md, 0.0, d_Y_f32, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_l, cu.CUDA_R_32F, st_3232, d_W_l, cu.CUDA_R_32F, st_32d, 1.0, d_Y_f32, cu.CUDA_R_32F, st_32d, NC);
            {
                var ps = d_Y_f32;
                var pd = d_Yb_l;
                var pn: u32 = T * D;
                var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pn) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (pn + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "Y bf16");
            }
            self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, D, D, d_Yb_l, self.ptrWBf16(self.layout.offWOut(l)), 0.0, d_proj, d_fp8_a, d_fp8_b);
            {
                var pxp = d_X_l;
                var ppr = d_proj;
                var pxn = d_X_next;
                var pxnb = d_Xn_next;
                var prsn = d_rstd_next;
                var pt = T;
                var pd = D;
                var args = [_]*anyopaque{ @ptrCast(&pxp), @ptrCast(&ppr), @ptrCast(&pxn), @ptrCast(&pxnb), @ptrCast(&prsn), @ptrCast(&pt), @ptrCast(&pd) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.residual_add_rms_norm_fwd_bf16, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "res_rms");
            }
        }

        // 3. Logits + Softmax CE
        const d_X_L = d_X + l_usz * td_f32;
        const d_Xn_L = d_Xn + l_usz * td_bf16;
        const d_rstd_L = d_rstd + l_usz * t_f32;
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 256, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offE()), cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        if (self.out_scores_capture != 0) {
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(self.out_scores_capture, d_scores, t_usz * 256 * @sizeOf(f32), eng.stream), "cap sc");
        }
        {
            var psc = d_scores;
            var ptg = d_tgt;
            var pls = d_loss_out;
            var pds = d_dScores;
            var pt = T;
            var pcg: u32 = if (do_backward) 1 else 0;
            var args = [_]*anyopaque{ @ptrCast(&psc), @ptrCast(&ptg), @ptrCast(&pls), @ptrCast(&pds), @ptrCast(&pt), @ptrCast(&pcg) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.softmax_ce_fwd_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "ce");
        }

        if (!do_backward) return;

        // 4. Backward Pass
        const d_dX = eng.work_arena.alloc(td_f32);
        const d_dX_bf16 = eng.work_arena.alloc(td_bf16);
        const d_dXn = eng.work_arena.alloc(td_f32);
        const d_dY = eng.work_arena.alloc(td_f32);
        const d_AH0 = eng.work_arena.alloc(td_f32);
        const d_dW = eng.work_arena.alloc(td_f32);
        const d_dB = eng.work_arena.alloc(td_f32);
        const d_dU = eng.work_arena.alloc(td_f32);
        const d_dA = eng.work_arena.alloc(tm_f32);
        const d_dQ = eng.work_arena.alloc(tm_f32);
        const d_dH_hist = eng.work_arena.alloc(nc_md);
        const d_dT_sc = eng.work_arena.alloc(nc_mat);
        const d_dQA = eng.work_arena.alloc(nc_mat);
        const d_dbeta = eng.work_arena.alloc(t_f32);
        const d_dg = eng.work_arena.alloc(t_f32);
        const d_dP_bf16 = eng.work_arena.alloc(t_usz * @max(p_usz, 2 * d_usz) * @sizeOf(u16));
        const d_db_part_1d = eng.work_arena.alloc(chunk_buf_bytes);
        const e_chunk: u32 = 128;
        const n_ech: u32 = (T + e_chunk - 1) / e_chunk;
        const d_de_part = eng.work_arena.alloc(@as(usize, n_ech) * 256 * d_usz * @sizeOf(f32));
        const d_pk_dH = if (has_pk) eng.work_arena.alloc(@as(usize, B) * @as(usize, pk_M) * d_usz * @sizeOf(f32)) else 0;
        const d_pk_pdwq = if (has_pk) eng.work_arena.alloc(t_usz * @as(usize, pk_ctas) * 64 * @sizeOf(f32)) else 0;
        const d_pk_pdwa = if (has_pk) eng.work_arena.alloc(t_usz * @as(usize, pk_ctas) * 64 * @sizeOf(f32)) else 0;
        const d_pk_pdb = if (has_pk) eng.work_arena.alloc(t_usz * @as(usize, pk_ctas) * @sizeOf(f32)) else 0;
        const d_pk_dP_bf16 = if (has_pk) eng.work_arena.alloc(t_usz * 6 * d_usz * @sizeOf(u16)) else 0;
        const d_c2d_pdQ = if (has_c2d or (has_q2d and !use_q2d_chunk)) eng.work_arena.alloc(t_usz * @as(usize, c2d_ctas) * m_usz * @sizeOf(f32)) else 0;
        const d_c2d_pdA = if (has_c2d or (has_q2d and !use_q2d_chunk)) eng.work_arena.alloc(t_usz * @as(usize, c2d_ctas) * m_usz * @sizeOf(f32)) else 0;
        const d_c2d_pdbr = if (has_c2d) eng.work_arena.alloc(t_usz * @as(usize, c2d_ctas) * @sizeOf(f32)) else 0;
        const d_c2d_pdbi = if (has_c2d) eng.work_arena.alloc(t_usz * @as(usize, c2d_ctas) * @sizeOf(f32)) else 0;
        const d_c2d_dw = if (has_c2d) eng.work_arena.alloc(t_f32) else 0;
        const d_q2d_pdbt = if (has_q2d and !use_q2d_chunk) eng.work_arena.alloc(t_usz * @as(usize, c2d_ctas) * 4 * @sizeOf(f32)) else 0;
        const d_q2d_dgw = if (has_q2d) eng.work_arena.alloc(t_usz * 4 * @sizeOf(f32)) else 0;

        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 256, D, T, 1.0, d_dScores, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 1.0, self.ptrGradF32(self.layout.offE()), cu.CUDA_R_32F);
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 256, 1.0, d_dScores, cu.CUDA_R_16BF, self.ptrWBf16(self.layout.offE()), cu.CUDA_R_16BF, 0.0, d_dXn, cu.CUDA_R_32F);
        {
            var pdxn = d_dXn;
            var px = d_X_L;
            var prs = d_rstd_L;
            var pdx = d_dX;
            var pdxb = d_dX_bf16;
            var pt = T;
            var pd = D;
            var padd: u32 = 0;
            var pebf: u32 = 1;
            var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd_top");
        }

        var l_rev: usize = l_usz;
        while (l_rev > 0) {
            l_rev -= 1;
            const d_X_l = d_X + l_rev * td_f32;
            const d_Xn_l = d_Xn + l_rev * td_bf16;
            const d_rstd_l = d_rstd + l_rev * t_f32;
            const d_Yb_l = d_Y_bf16 + l_rev * td_bf16;

            self.linearGemm(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, T, d_dX_bf16, d_Yb_l, 1.0, self.ptrGradF32(self.layout.offWOut(l_rev)), d_fp8_a, d_fp8_b);
            self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, D, d_dX_bf16, self.ptrWBf16(self.layout.offWOut(l_rev)), 0.0, d_dY, d_fp8_a, d_fp8_b);

            if (self.layout.isPk(l_rev)) {
                const d_U_l = d_U + l_rev * td_f32;
                const d_beta_l = d_beta + l_rev * t_f32;
                const d_g_l = d_g + l_rev * t_f32;
                const d_ars_l = d_a_rs + l_rev * t_f32;
                const d_qrs_l = d_q_rs + l_rev * t_f32;
                cu.checkCu(cu.cuMemsetD32Async(d_pk_dH, 0, @as(usize, B) * @as(usize, pk_M) * d_usz, eng.stream), "z pk_dH");
                {
                    var pU = d_U_l;
                    var pks = d_pk_k_saved;
                    var pia = d_pk_idx_a;
                    var pwa = d_pk_wa;
                    var piq = d_pk_idx_q;
                    var pwq = d_pk_wq;
                    var pbt = d_beta_l;
                    var pdY = d_dY;
                    var pH = d_pk_st;
                    var pdH = d_pk_dH;
                    var pdU = d_dU;
                    var ppq = d_pk_pdwq;
                    var ppa = d_pk_pdwa;
                    var ppb = d_pk_pdb;
                    var pC = C;
                    var pD = D;
                    var pM = pk_M;
                    var pTtot = T;
                    var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&piq), @ptrCast(&pwq), @ptrCast(&pbt), @ptrCast(&pdY), @ptrCast(&pH), @ptrCast(&pdH), @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppb), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pTtot) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.pk_sparse_bwd, pk_ctas, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_bwd");
                }
                {
                    var pU = d_U_l;
                    var pks = d_pk_k_saved;
                    var pia = d_pk_idx_a;
                    var pwa = d_pk_wa;
                    var pbt = d_beta_l;
                    var pH = d_pk_st;
                    var pC = C;
                    var pD = D;
                    var pM = pk_M;
                    var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pia), @ptrCast(&pwa), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.pk_sparse_reapply, pk_ctas, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_reapply");
                }
                {
                    var pdU = d_dU;
                    var ppq = d_pk_pdwq;
                    var ppa = d_pk_pdwa;
                    var ppb = d_pk_pdb;
                    var pair = d_pk_a_ir;
                    var paic = d_pk_a_ic;
                    var pavr = d_pk_a_vr;
                    var pavc = d_pk_a_vc;
                    var pwa = d_pk_wa;
                    var pars = d_ars_l;
                    var pqir = d_pk_q_ir;
                    var pqic = d_pk_q_ic;
                    var pqvr = d_pk_q_vr;
                    var pqvc = d_pk_q_vc;
                    var pwq = d_pk_wq;
                    var pqrs = d_qrs_l;
                    var pg = d_g_l;
                    var pdPb = d_pk_dP_bf16;
                    var pdg = d_dg;
                    var pT = T;
                    var pD = D;
                    var pnc = pk_ctas;
                    var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppb), @ptrCast(&pair), @ptrCast(&paic), @ptrCast(&pavr), @ptrCast(&pavc), @ptrCast(&pwa), @ptrCast(&pars), @ptrCast(&pqir), @ptrCast(&pqic), @ptrCast(&pqvr), @ptrCast(&pqvc), @ptrCast(&pwq), @ptrCast(&pqrs), @ptrCast(&pg), @ptrCast(&pdPb), @ptrCast(&pdg), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pnc) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.pk_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_prep_bwd");
                }
                {
                    var ps = d_dg;
                    var pd = self.ptrGradF32(self.layout.offBG(l_rev));
                    var pt = T;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pt) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.sum_add_scalar, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "pk_sum_db_g");
                }
                self.linearGemm(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 6 * D, D, T, d_pk_dP_bf16, d_Xn_l, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), d_fp8_a, d_fp8_b);
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 6 * D, d_pk_dP_bf16, self.ptrWBf16(self.layout.offWIn(l_rev)), 0.0, d_dXn, d_fp8_a, d_fp8_b);
                {
                    var pdxn = d_dXn;
                    var px = d_X_l;
                    var prs = d_rstd_l;
                    var pdx = d_dX;
                    var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                    var pt = T;
                    var pd = D;
                    var padd: u32 = 1;
                    var pebf: u32 = if (l_rev > 0) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "pk_rms_bwd");
                }
                continue;
            }

            if (self.layout.is1d(l_rev)) {
                const d_UG_l = d_UG_1d + l_rev * t_usz * 2 * d_usz * @sizeOf(f32);
                const d_H1_l = d_H1d_f32 + l_rev * td_f32;
                const d_hi_l = d_h1d_init + l_rev * bd_bytes;
                const d_bg_l = self.ptrWF32(self.layout.offBG(l_rev));
                if (self.dendritic) {
                    var pdy = d_dY;
                    var ph = d_H1_l;
                    var pug = d_UG_l;
                    var pdu = d_AH0;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&pdy), @ptrCast(&ph), @ptrCast(&pug), @ptrCast(&pdu), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.dendritic_1d_bwd_dy, (T * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dend_bwd_dy");
                }
                if (self.quat_1d) {
                    const q1d_blks: u32 = ((D >> 2) + 63) / 64;
                    if (c1d_ntc > 1) {
                        {
                            var pug = d_UG_l;
                            var pbg = d_bg_l;
                            var pdy = d_dY;
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pc = C;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pdy), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.q1d_bwd_p1, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bp1");
                        }
                        {
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pcin = d_cIn;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.q1d_bwd_ic, q1d_blks, B, 1, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bic");
                        }
                    }
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var phf = d_H1_l;
                        var phi = d_hi_l;
                        var pdy = d_dY;
                        var pcin = d_cIn;
                        var pdug = d_dP_bf16;
                        var pdbp = d_db_part_1d;
                        var pdh0 = d_uoro_dh0;
                        var pc = C;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&phf), @ptrCast(&phi), @ptrCast(&pdy), @ptrCast(&pcin), @ptrCast(&pdug), @ptrCast(&pdbp), @ptrCast(&pdh0), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q1d_bwd_em, q1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "q1d_bem");
                    }
                    if (do_uoro_bwd) {
                        const bd_bytes_u = @as(usize, B) * d_usz * @sizeOf(f32);
                        const d_a1_l = self.d_uoro_a1d + l_rev * bd_bytes_u;
                        const d_b1_l = self.d_uoro_b1d + l_rev * bd_bytes_u;
                        {
                            var pdh0 = d_uoro_dh0;
                            var pa1 = d_a1_l;
                            var ps = d_uoro_s;
                            var pB = B;
                            var pD = D;
                            var args = [_]*anyopaque{ @ptrCast(&pdh0), @ptrCast(&pa1), @ptrCast(&ps), @ptrCast(&pB), @ptrCast(&pD) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.uoro_q1d_dot, (B * (D >> 2) + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q1d_dot");
                        }
                        // Accumulate C=inf q1d UORO gradient into W_u[l_rev]: dW_u += s[B,D]^T @ b1[B,D]
                        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, B, 1.0, d_uoro_s, cu.CUDA_R_32F, d_b1_l, cu.CUDA_R_32F, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), cu.CUDA_R_32F);
                        {
                            var pxn = d_Xn_l;
                            var pug = d_UG_l;
                            var pbg = d_bg_l;
                            var pa1 = d_a1_l;
                            var pb1 = d_b1_l;
                            var pC = C;
                            var pD = D;
                            var pseed: u32 = @truncate(self.opt_step *% 2654435761 +% @as(u64, l_rev) *% 1013904223 +% 1);
                            var args = [_]*anyopaque{ @ptrCast(&pxn), @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pa1), @ptrCast(&pb1), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pseed) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.uoro_q1d_advance, B, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q1d_adv");
                        }
                    }
                    {
                        var pp = d_db_part_1d;
                        var pdst = self.ptrGradF32(self.layout.offBG(l_rev));
                        var pd = D;
                        var ptot: u32 = B * c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pd), @ptrCast(&ptot) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_red_dbg, (D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q1d_rdb");
                    }
                } else if (self.complex_1d) {
                    const c1d_blks: u32 = ((D >> 1) + 63) / 64;
                    if (c1d_ntc > 1) {
                        {
                            var pug = d_UG_l;
                            var pbg = d_bg_l;
                            var pdy = d_dY;
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pc = C;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pdy), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_bwd_p1, c1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_bp1");
                        }
                        {
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pcin = d_cIn;
                            var pd = D;
                            var pntc = c1d_ntc;
                            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pcin), @ptrCast(&pd), @ptrCast(&pntc) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_bwd_ic, c1d_blks, B, 1, 64, 1, 1, 0, eng.stream, &args, null), "c1d_bic");
                        }
                    }
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var phf = d_H1_l;
                        var phi = d_hi_l;
                        var pdy = d_dY;
                        var pcin = d_cIn;
                        var pdug = d_dP_bf16;
                        var pdbp = d_db_part_1d;
                        var pc = C;
                        var pd = D;
                        var pntc = c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&phf), @ptrCast(&phi), @ptrCast(&pdy), @ptrCast(&pcin), @ptrCast(&pdug), @ptrCast(&pdbp), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pntc) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_bwd_em, c1d_blks, B, c1d_ntc, 64, 1, 1, 0, eng.stream, &args, null), "c1d_bem");
                    }
                    {
                        var pp = d_db_part_1d;
                        var pdst = self.ptrGradF32(self.layout.offBG(l_rev));
                        var pd = D;
                        var ptot: u32 = B * c1d_ntc;
                        var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pd), @ptrCast(&ptot) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.c1d_red_dbg, (D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "c1d_rdb");
                    }
                } else {
                    const n_dtiles: u32 = D / 32;
                    if (n_tc > 1) {
                        {
                            var pug = d_UG_l;
                            var pbg = d_bg_l;
                            var pdh = d_dY;
                            var ps = d_seq;
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pb = B;
                            var pc = C;
                            var pd = D;
                            var pcs = chunk_subtiles;
                            var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&pdh), @ptrCast(&ps), @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs) };
                            cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_pass1, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_bp1");
                        }
                        {
                            var pca = d_cA;
                            var pcb = d_cB;
                            var pcin = d_cIn;
                            var pdh0: cu.CUdeviceptr = 0;
                            var pb = B;
                            var pd = D;
                            var pntc = n_tc;
                            var pwdh: u32 = 0;
                            var args = [_]*anyopaque{ @ptrCast(&pca), @ptrCast(&pcb), @ptrCast(&pcin), @ptrCast(&pdh0), @ptrCast(&pb), @ptrCast(&pd), @ptrCast(&pntc), @ptrCast(&pwdh) };
                            cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_interchunk, (D + 3) / 4, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_bic");
                        }
                    }
                    {
                        var pug = d_UG_l;
                        var pbg = d_bg_l;
                        var phf = d_H1_l;
                        var phi = d_hi_l;
                        var pdh = d_dY;
                        var ps = d_seq;
                        var pcin = d_cIn;
                        var pdug = d_dP_bf16;
                        var pdbp = d_db_part_1d;
                        var pdh0: cu.CUdeviceptr = 0;
                        var pb = B;
                        var pc = C;
                        var pd = D;
                        var pcs = chunk_subtiles;
                        var puse: u32 = if (n_tc > 1) 1 else 0;
                        var pwdh: u32 = 0;
                        var args = [_]*anyopaque{ @ptrCast(&pug), @ptrCast(&pbg), @ptrCast(&phf), @ptrCast(&phi), @ptrCast(&pdh), @ptrCast(&ps), @ptrCast(&pcin), @ptrCast(&pdug), @ptrCast(&pdbp), @ptrCast(&pdh0), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pd), @ptrCast(&pcs), @ptrCast(&puse), @ptrCast(&pwdh) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.resolvent_bwd_emit, n_dtiles, B, n_tc, 256, 1, 1, 0, eng.stream, &args, null), "1d_bem");
                    }
                    {
                        var pp = d_db_part_1d;
                        var pdst = self.ptrGradF32(self.layout.offBG(l_rev));
                        var pr: u32 = B * n_tc;
                        var pc = D;
                        var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pr), @ptrCast(&pc) };
                        cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (D + 127) / 128, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_rdb");
                    }
                }
                if (self.dendritic) {
                    var pdu = d_AH0;
                    var pdug = d_dP_bf16;
                    var pt = T;
                    var pd = D;
                    var args = [_]*anyopaque{ @ptrCast(&pdu), @ptrCast(&pdug), @ptrCast(&pt), @ptrCast(&pd) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.dendritic_1d_add_du_bf16, (T * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dend_add_du");
                }
                self.linearGemm(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 2 * D, D, T, d_dP_bf16, d_Xn_l, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), d_fp8_a, d_fp8_b);
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 2 * D, d_dP_bf16, self.ptrWBf16(self.layout.offWIn(l_rev)), 0.0, d_dXn, d_fp8_a, d_fp8_b);
                {
                    var pdxn = d_dXn;
                    var px = d_X_l;
                    var prs = d_rstd_l;
                    var pdx = d_dX;
                    var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                    var pt = T;
                    var pd = D;
                    var padd: u32 = 1;
                    var pebf: u32 = if (l_rev > 0) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "1d_rmsb");
                }
                continue;
            }

            // Odd layer backward: 128-Chunk Associative WY Backward (or Complex Unitary 2D Householder)
            const d_U_l = d_U + l_rev * td_f32;
            const d_A_l = d_A + l_rev * tm_f32;
            const d_Q_l = d_Q + l_rev * tm_f32;
            const d_beta_l = d_beta + l_rev * t_f32;
            const d_g_l = d_g + l_rev * t_f32;
            const d_ars_l = d_a_rs + l_rev * t_f32;
            const d_qrs_l = d_q_rs + l_rev * t_f32;
            if (has_q2d) {
                const d_gw_l = d_q2d_gw + l_rev * t_usz * 4 * @sizeOf(f32);
                const d_bt_l = d_q2d_bt + l_rev * t_usz * 4 * @sizeOf(f32);
                const d_ks_l = d_c2d_ks + l_rev * td_f32;
                const d_st_l = d_batch_state + l_rev * @as(usize, B) * md_bytes;
                if (use_q2d_chunk) {
                    const qd: u32 = D >> 2;
                    const d_TiL_l = d_q2d_TinvL + l_rev * @as(usize, NC) * 16384 * @sizeOf(f32);
                    const d_Mm_l = d_q2d_Mm + l_rev * @as(usize, NC) * m_usz * 4 * m_usz * @sizeOf(f32);
                    const d_QA_l = d_QA_all + l_rev * nc_mat;
                    const d_AA_l = d_AA_all + l_rev * nc_mat;
                    const d_Hh_l = d_H_hist + l_rev * nc_md;
                    const d_W_l = d_W_eff + l_rev * td_f32;
                    const st_32d: usize = 32 * d_usz;
                    const st_32m: usize = 32 * m_usz;
                    const st_md: usize = m_usz * d_usz;
                    const st_3232: usize = 1024;
                    const st_128_128: usize = 16384;
                    // 1. Interleaved dY -> planar dY_q (in d_U_sc)
                    {
                        var ps = d_dY;
                        var pdf = d_U_sc;
                        var pdb: cu.CUdeviceptr = 0;
                        var pT = T;
                        var pD = D;
                        var pti: u32 = 0;
                        var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pdf), @ptrCast(&pdb), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pti) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_planar_interleave, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dY_in");
                    }
                    // 2. dW_base = QA^T @ dY_q, dB_base = Tinv_L^T @ dW_base, dU_base = conj(beta) * dB_base
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_l, st_3232, d_U_sc, st_32d, 0.0, d_dW, st_32d, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128_128, d_dW, st_32d, 0.0, d_dB, st_32d, NC);
                    {
                        var pa = d_dB;
                        var pb = d_dB;
                        var pc = d_dB;
                        var pbt = d_bt_l;
                        var po = d_dU;
                        var pT = T;
                        var pD = D;
                        var pmode: u32 = 1;
                        var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dU_base");
                    }
                    // 3. dR = Q^T @ dY_q - A^T @ dU_base -> reverse Blelloch Tensor-Core scan (TF32 A_tree)
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_Q_l, st_32m, d_U_sc, st_32d, 0.0, d_Q_mats, st_md, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, -1.0, d_A_l, st_32m, d_dU, st_32d, 1.0, d_Q_mats, st_md, NC);
                    const d_A0_l = d_q2d_A0 + (l_rev >> 1) * q2d_a0_stride;
                    q2dKoggeStoneScan(eng.blas, eng.stream, self.mk.q2d_expand_M_to_A256, d_Mm_l, d_Q_mats, d_q2d_Q1, d_A0_l, d_q2d_A1, 0, d_dH_hist, B, n_ch, D, 1);
                    // 4. dW += A @ dH_hist, dB = Tinv_L^T @ dW, dU = conj(beta) * dB
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_l, st_32m, d_dH_hist, st_md, 1.0, d_dW, st_32d, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 128, qd, 128, 1.0, d_TiL_l, st_128_128, d_dW, st_32d, 0.0, d_dB, st_32d, NC);
                    {
                        var pa = d_dB;
                        var pb = d_dB;
                        var pc = d_dB;
                        var pbt = d_bt_l;
                        var po = d_dU;
                        var pT = T;
                        var pD = D;
                        var pmode: u32 = 1;
                        var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pc), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pmode) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_elem_op, (T * qd + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_dU_full");
                    }
                    // 5. Pure real cuBLAS BF16 Tensor Core batched GEMMs for dQA, dAA, dQ, dA, and diff
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, 1.0, d_U_sc, st_32d, d_W_l, st_32d, 0.0, d_dQA, st_3232, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, -1.0, d_dU, st_32d, d_W_l, st_32d, 0.0, d_dT_sc, st_3232, NC);
                    {
                        var pdqa = d_dQA;
                        var pdaa = d_dT_sc;
                        var pNC = NC;
                        var args = [_]*anyopaque{ @ptrCast(&pdqa), @ptrCast(&pdaa), @ptrCast(&pNC) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_mask_dQA_dAA, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "q2d_mask_dQA_dAA");
                    }
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_U_sc, st_32d, d_Hh_l, st_md, 0.0, d_dQ, st_32m, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, st_3232, d_A_l, st_32m, 1.0, d_dQ, st_32m, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_W_l, st_32d, d_dH_hist, st_md, 0.0, d_dA, st_32m, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, -1.0, d_dU, st_32d, d_Hh_l, st_md, 1.0, d_dA, st_32m, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, st_3232, d_Q_l, st_32m, 1.0, d_dA, st_32m, NC);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dT_sc, st_3232, d_A_l, st_32m, 1.0, d_dA, st_32m, NC);
                    // Fused diff = U - saved_AH0 - AA_strict @ W inside q2d_chunk_prep_bwd!
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_AA_l, st_3232, d_W_l, st_32d, 0.0, d_AH0, st_32d, NC);
                    {
                        var pdU = d_dU;
                        var pdA = d_dA;
                        var pdQ = d_dQ;
                        var pdB = d_dB;
                        var pU = d_U_l;
                        var pah0 = d_ks_l;
                        var paaw = d_AH0;
                        var pA = d_A_l;
                        var pQ = d_Q_l;
                        var pars = d_ars_l;
                        var pqrs = d_qrs_l;
                        var pgw = d_gw_l;
                        var pdP = d_dP_bf16;
                        var pdgw = d_q2d_dgw;
                        var pT = T;
                        var pD = D;
                        var pM = M;
                        var pPs = P;
                        var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&pdA), @ptrCast(&pdQ), @ptrCast(&pdB), @ptrCast(&pU), @ptrCast(&pah0), @ptrCast(&paaw), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pdP), @ptrCast(&pdgw), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_chunk_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_chunk_prep_bwd");
                    }
                } else {
                    {
                        var pU = d_U_l;
                        var pks = d_ks_l;
                        var pA = d_A_l;
                        var pQ = d_Q_l;
                        var pbt = d_bt_l;
                        var pdY = d_dY;
                        var pH = d_st_l;
                        var pdU = d_dU;
                        var ppq = d_c2d_pdQ;
                        var ppa = d_c2d_pdA;
                        var ppbt = d_q2d_pdbt;
                        var pdH0 = d_uoro_dH0;
                        var pC = C;
                        var pD = D;
                        var pM = M;
                        var pTtot = T;
                        var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbt), @ptrCast(&pdY), @ptrCast(&pH), @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbt), @ptrCast(&pdH0), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pTtot) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_bwd, c2d_ctas, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_bwd");
                    }
                    if (do_uoro_bwd) {
                        const bd_bytes_u = @as(usize, B) * d_usz * @sizeOf(f32);
                        const bmd_bytes_u = @as(usize, B) * m_usz * d_usz * @sizeOf(f32);
                        const d_a2_l = self.d_uoro_a2d + (l_rev >> 1) * bmd_bytes_u;
                        const d_b2_l = self.d_uoro_b2d + l_rev * bd_bytes_u;
                        {
                            var pdH0 = d_uoro_dH0;
                            var pa2 = d_a2_l;
                            var ps = d_uoro_s;
                            var pB = B;
                            var pD = D;
                            var pM = M;
                            var args = [_]*anyopaque{ @ptrCast(&pdH0), @ptrCast(&pa2), @ptrCast(&ps), @ptrCast(&pB), @ptrCast(&pD), @ptrCast(&pM) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.uoro_q2d_dot, (B * (D >> 2) + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q2d_dot");
                        }
                        // Accumulate C=inf q2d UORO gradient into W_u[l_rev]: dW_u += s[B,D]^T @ b2[B,D]
                        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, D, D, B, 1.0, d_uoro_s, cu.CUDA_R_32F, d_b2_l, cu.CUDA_R_32F, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), cu.CUDA_R_32F);
                        const b_bytes_u = @as(usize, B) * @sizeOf(f32);
                        const d_na2_l = self.d_uoro_na2d + (l_rev >> 1) * b_bytes_u;
                        const d_nb2_l = self.d_uoro_nb2d + (l_rev >> 1) * b_bytes_u;
                        const d_rho0_tmp = d_uoro_dh0; // reuse [B] floats of [B, D] scratch
                        const u2_seed: u32 = @truncate(self.opt_step *% 2654435761 +% @as(u64, l_rev) *% 1013904223 +% 7);
                        {
                            var pxn = d_Xn_l;
                            var pbt = d_bt_l;
                            var pb2 = d_b2_l;
                            var pna = d_na2_l;
                            var pnb = d_nb2_l;
                            var prho = d_rho0_tmp;
                            var pC = C;
                            var pD = D;
                            var pseed = u2_seed;
                            var args = [_]*anyopaque{ @ptrCast(&pxn), @ptrCast(&pbt), @ptrCast(&pb2), @ptrCast(&pna), @ptrCast(&pnb), @ptrCast(&prho), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pseed) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.uoro_q2d_b_advance, B, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "uoro_q2d_badv");
                        }
                        {
                            var pA = d_A_l;
                            var pbt = d_bt_l;
                            var pa2 = d_a2_l;
                            var prho = d_rho0_tmp;
                            var pna = d_na2_l;
                            var pC = C;
                            var pD = D;
                            var pM = M;
                            var pseed = u2_seed;
                            var args = [_]*anyopaque{ @ptrCast(&pA), @ptrCast(&pbt), @ptrCast(&pa2), @ptrCast(&prho), @ptrCast(&pna), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pseed) };
                            cu.checkCu(cu.cuLaunchKernel(self.mk.uoro_q2d_advance_reg, c2d_ctas, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "uoro_q2d_areg");
                        }
                    }
                    {
                        var pU = d_U_l;
                        var pks = d_ks_l;
                        var pA = d_A_l;
                        var pbt = d_bt_l;
                        var pH = d_st_l;
                        var pC = C;
                        var pD = D;
                        var pM = M;
                        var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pbt), @ptrCast(&pH), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_reapply, c2d_ctas, B, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_reapply");
                    }
                    {
                        var pdU = d_dU;
                        var ppq = d_c2d_pdQ;
                        var ppa = d_c2d_pdA;
                        var ppbt = d_q2d_pdbt;
                        var pA = d_A_l;
                        var pQ = d_Q_l;
                        var pars = d_ars_l;
                        var pqrs = d_qrs_l;
                        var pgw = d_gw_l;
                        var pdP = d_dP_bf16;
                        var pdgw = d_q2d_dgw;
                        var pT = T;
                        var pD = D;
                        var pM = M;
                        var pPs = P;
                        var pnc = c2d_ctas;
                        var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbt), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pgw), @ptrCast(&pdP), @ptrCast(&pdgw), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs), @ptrCast(&pnc) };
                        cu.checkCu(cu.cuLaunchKernel(self.mk.q2d_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_prep_bwd");
                    }
                }
                {
                    var pp = d_q2d_dgw;
                    var pdst = self.ptrGradF32(self.layout.offBG(l_rev));
                    var pr = T;
                    var pc: u32 = 4;
                    var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pdst), @ptrCast(&pr), @ptrCast(&pc) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, 1, 1, 1, 32, 1, 1, 0, eng.stream, &args, null), "q2d_red_bg");
                }
                self.linearGemm(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P, D, T, d_dP_bf16, d_Xn_l, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), d_fp8_a, d_fp8_b);
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P, d_dP_bf16, self.ptrWBf16(self.layout.offWIn(l_rev)), 0.0, d_dXn, d_fp8_a, d_fp8_b);
                {
                    var pdxn = d_dXn;
                    var px = d_X_l;
                    var prs = d_rstd_l;
                    var pdx = d_dX;
                    var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                    var pt = T;
                    var pd = D;
                    var padd: u32 = 1;
                    var pebf: u32 = if (l_rev > 0) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "q2d_rmsb");
                }
                continue;
            }
            if (has_c2d) {
                const d_w_l = d_c2d_w + l_rev * t_f32;
                const d_bi_l = d_c2d_bi + l_rev * t_f32;
                const d_ks_l = d_c2d_ks + l_rev * td_f32;
                const d_st_l = d_batch_state + l_rev * @as(usize, B) * md_bytes;
                {
                    var pU = d_U_l;
                    var pks = d_ks_l;
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pbr = d_beta_l;
                    var pbi = d_bi_l;
                    var pdY = d_dY;
                    var pH = d_st_l;
                    var pdU = d_dU;
                    var ppq = d_c2d_pdQ;
                    var ppa = d_c2d_pdA;
                    var ppbr = d_c2d_pdbr;
                    var ppbi = d_c2d_pdbi;
                    var pC = C;
                    var pD = D;
                    var pM = M;
                    var pTtot = T;
                    var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pdY), @ptrCast(&pH), @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbr), @ptrCast(&ppbi), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pTtot) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.c2d_bwd, c2d_ctas, B, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_bwd");
                }
                {
                    var pU = d_U_l;
                    var pks = d_ks_l;
                    var pA = d_A_l;
                    var pbr = d_beta_l;
                    var pbi = d_bi_l;
                    var pH = d_st_l;
                    var pC = C;
                    var pD = D;
                    var pM = M;
                    var args = [_]*anyopaque{ @ptrCast(&pU), @ptrCast(&pks), @ptrCast(&pA), @ptrCast(&pbr), @ptrCast(&pbi), @ptrCast(&pH), @ptrCast(&pC), @ptrCast(&pD), @ptrCast(&pM) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.c2d_reapply, c2d_ctas, B, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_reapply");
                }
                {
                    var pdU = d_dU;
                    var ppq = d_c2d_pdQ;
                    var ppa = d_c2d_pdA;
                    var ppbr = d_c2d_pdbr;
                    var ppbi = d_c2d_pdbi;
                    var pA = d_A_l;
                    var pQ = d_Q_l;
                    var pars = d_ars_l;
                    var pqrs = d_qrs_l;
                    var pg = d_g_l;
                    var pw = d_w_l;
                    var pdP = d_dP_bf16;
                    var pdg = d_dg;
                    var pdw = d_c2d_dw;
                    var pT = T;
                    var pD = D;
                    var pM = M;
                    var pPs = P;
                    var pnc = c2d_ctas;
                    var args = [_]*anyopaque{ @ptrCast(&pdU), @ptrCast(&ppq), @ptrCast(&ppa), @ptrCast(&ppbr), @ptrCast(&ppbi), @ptrCast(&pA), @ptrCast(&pQ), @ptrCast(&pars), @ptrCast(&pqrs), @ptrCast(&pg), @ptrCast(&pw), @ptrCast(&pdP), @ptrCast(&pdg), @ptrCast(&pdw), @ptrCast(&pT), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pPs), @ptrCast(&pnc) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.c2d_prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "c2d_prep_bwd");
                }
                {
                    var ps = d_dg;
                    var pd = self.ptrGradF32(self.layout.offBG(l_rev));
                    var pt = T;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pt) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.sum_add_scalar, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_sum_dg");
                }
                {
                    var ps = d_c2d_dw;
                    var pd = self.ptrGradF32(self.layout.offBG(l_rev) + 1);
                    var pt = T;
                    var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pt) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.sum_add_scalar, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "c2d_sum_dw");
                }
                self.linearGemm(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P, D, T, d_dP_bf16, d_Xn_l, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), d_fp8_a, d_fp8_b);
                self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P, d_dP_bf16, self.ptrWBf16(self.layout.offWIn(l_rev)), 0.0, d_dXn, d_fp8_a, d_fp8_b);
                {
                    var pdxn = d_dXn;
                    var px = d_X_l;
                    var prs = d_rstd_l;
                    var pdx = d_dX;
                    var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                    var pt = T;
                    var pd = D;
                    var padd: u32 = 1;
                    var pebf: u32 = if (l_rev > 0) 1 else 0;
                    var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "c2d_rmsb");
                }
                continue;
            }
            const d_Ti_l = d_T_inv_all + l_rev * nc_mat;
            const d_QA_l = d_QA_all + l_rev * nc_mat;
            const d_AA_l = d_AA_all + l_rev * nc_mat;
            const d_K0_l = d_K0_all + l_rev * tm_f32;
            const d_Mm_l = d_Mmats_all + l_rev * nc_mm;
            const d_Hh_l = d_H_hist + l_rev * nc_md;
            const d_W_l = d_W_eff + l_rev * td_f32;

            const st_32d: usize = 32 * d_usz;
            const st_32m: usize = 32 * m_usz;
            const st_md: usize = m_usz * d_usz;
            const st_3232: usize = 1024;

            // 1. `dW_base = QA_tril^T * dY`, `dR = Q^T * dY - K_0^T * dW_base`
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_QA_l, cu.CUDA_R_32F, st_3232, d_dY, cu.CUDA_R_32F, st_32d, 0.0, d_dW, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, 1.0, d_Q_l, cu.CUDA_R_32F, st_32m, d_dY, cu.CUDA_R_32F, st_32d, 0.0, d_Q_mats, cu.CUDA_R_32F, st_md, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, M, D, 32, -1.0, d_K0_l, cu.CUDA_R_32F, st_32m, d_dW, cu.CUDA_R_32F, st_32d, 1.0, d_Q_mats, cu.CUDA_R_32F, st_md, NC);

            // 2. 128-chunk reverse scan: `dH_hist[c] = dH`, `dH = dH + M_c^T * dH + dR_c`
            {
                var pm = d_Mm_l;
                var pq = d_Q_mats;
                var ph: cu.CUdeviceptr = 0;
                var pdhh = d_dH_hist;
                var pB = B;
                var pnch = n_ch;
                var pD = D;
                var pM = M;
                var pbwd: u32 = 1;
                var args = [_]*anyopaque{ @ptrCast(&pm), @ptrCast(&pq), @ptrCast(&ph), @ptrCast(&pdhh), @ptrCast(&pB), @ptrCast(&pnch), @ptrCast(&pD), @ptrCast(&pM), @ptrCast(&pbwd) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.chunk_scan_64, D / 8, B, 1, 256, 1, 1, 0, eng.stream, &args, null), "chunk_scan_bwd");
            }

            // 3. `AH0 = A * H_hist`, `dW += A * dH_hist`, `dB = T_inv^T * dW`
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_l, cu.CUDA_R_32F, st_32m, d_Hh_l, cu.CUDA_R_32F, st_md, 0.0, d_AH0, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, D, M, 1.0, d_A_l, cu.CUDA_R_32F, st_32m, d_dH_hist, cu.CUDA_R_32F, st_md, 1.0, d_dW, cu.CUDA_R_32F, st_32d, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, D, 32, 1.0, d_Ti_l, cu.CUDA_R_32F, st_3232, d_dW, cu.CUDA_R_32F, st_32d, 0.0, d_dB, cu.CUDA_R_32F, st_32d, NC);
            // `dU = diag(beta) * dB`
            {
                var pa = d_dB;
                var pb = d_dB;
                var pbt = d_beta_l;
                var po = d_dU;
                var pt = T;
                var pd = D;
                var psub: u32 = 0;
                var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&pbt), @ptrCast(&po), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&psub) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.scale_sub_f32, (T * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "dU");
            }
            // `dA = W * dH_hist^T - dU * H_hist^T`, `dQ = dY * H_hist^T`
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_W_l, cu.CUDA_R_32F, st_32d, d_dH_hist, cu.CUDA_R_32F, st_md, 0.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, -1.0, d_dU, cu.CUDA_R_32F, st_32d, d_Hh_l, cu.CUDA_R_32F, st_md, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, M, D, 1.0, d_dY, cu.CUDA_R_32F, st_32d, d_Hh_l, cu.CUDA_R_32F, st_md, 0.0, d_dQ, cu.CUDA_R_32F, st_32m, NC);
            // `dT_sc = -dB @ W^T`, `dQA = dY @ W^T` via cuBLAS strided-batched GEMMs, then mask + `dbeta`
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, -1.0, d_dB, cu.CUDA_R_32F, st_32d, d_W_l, cu.CUDA_R_32F, st_32d, 0.0, d_dT_sc, cu.CUDA_R_32F, st_3232, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, D, 1.0, d_dY, cu.CUDA_R_32F, st_32d, d_W_l, cu.CUDA_R_32F, st_32d, 0.0, d_dQA, cu.CUDA_R_32F, st_3232, NC);
            {
                var pdb = d_dB;
                var pu = d_U_l;
                var pah = d_AH0;
                var paa = d_AA_l;
                var pbt = d_beta_l;
                var pdt = d_dT_sc;
                var pdqa = d_dQA;
                var pdbt = d_dbeta;
                var pnc = NC;
                var pd = D;
                var args = [_]*anyopaque{ @ptrCast(&pdb), @ptrCast(&pu), @ptrCast(&pah), @ptrCast(&paa), @ptrCast(&pbt), @ptrCast(&pdt), @ptrCast(&pdqa), @ptrCast(&pdbt), @ptrCast(&pnc), @ptrCast(&pd) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.bwd_chunk_mats, NC, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "bwd_chunk_mats");
            }
            // Intra-chunk `dQ += dQA * A`, `dA += dQA^T * Q + dT_sc * A + dT_sc^T * A`
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, cu.CUDA_R_32F, st_3232, d_A_l, cu.CUDA_R_32F, st_32m, 1.0, d_dQ, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dQA, cu.CUDA_R_32F, st_3232, d_Q_l, cu.CUDA_R_32F, st_32m, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dT_sc, cu.CUDA_R_32F, st_3232, d_A_l, cu.CUDA_R_32F, st_32m, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);
            cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, M, 32, 1.0, d_dT_sc, cu.CUDA_R_32F, st_3232, d_A_l, cu.CUDA_R_32F, st_32m, 1.0, d_dA, cu.CUDA_R_32F, st_32m, NC);

            {
                var pdu = d_dU;
                var pda = d_dA;
                var pdq = d_dQ;
                var pdbt = d_dbeta;
                var pa = d_A_l;
                var pq = d_Q_l;
                var pg = d_g_l;
                var par = d_ars_l;
                var pqr = d_qrs_l;
                var pdp = d_dP_bf16;
                var pdg = d_dg;
                var pt = T;
                var pd = D;
                var pm = M;
                var pP = P;
                var args = [_]*anyopaque{ @ptrCast(&pdu), @ptrCast(&pda), @ptrCast(&pdq), @ptrCast(&pdbt), @ptrCast(&pa), @ptrCast(&pq), @ptrCast(&pg), @ptrCast(&par), @ptrCast(&pqr), @ptrCast(&pdp), @ptrCast(&pdg), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&pm), @ptrCast(&pP) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.prep_bwd, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "prep_bwd");
            }
            {
                var ps = d_dg;
                var pd = self.ptrGradF32(self.layout.offBG(l_rev));
                var pt = T;
                var args = [_]*anyopaque{ @ptrCast(&ps), @ptrCast(&pd), @ptrCast(&pt) };
                cu.checkCu(cu.cuLaunchKernel(self.mk.sum_add_scalar, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "sum_db_g");
            }
            self.linearGemm(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, P, D, T, d_dP_bf16, d_Xn_l, 1.0, self.ptrGradF32(self.layout.offWIn(l_rev)), d_fp8_a, d_fp8_b);
            self.linearGemm(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, P, d_dP_bf16, self.ptrWBf16(self.layout.offWIn(l_rev)), 0.0, d_dXn, d_fp8_a, d_fp8_b);
            {
                var pdxn = d_dXn;
                var px = d_X_l;
                var prs = d_rstd_l;
                var pdx = d_dX;
                var pdxb = if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0);
                var pt = T;
                var pd = D;
                var padd: u32 = 1;
                var pebf: u32 = if (l_rev > 0) 1 else 0;
                var args = [_]*anyopaque{ @ptrCast(&pdxn), @ptrCast(&px), @ptrCast(&prs), @ptrCast(&pdx), @ptrCast(&pdxb), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&padd), @ptrCast(&pebf) };
                cu.checkCu(cu.cuLaunchKernel(eng.k.rms_norm_bwd_add_f32, (T + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "rms_bwd");
            }
        }

        // 5. Embedding backward
        {
            var pdx0 = d_dX;
            var ps = d_seq;
            var pp = d_de_part;
            var pt = T;
            var pd = D;
            var pct = e_chunk;
            var args = [_]*anyopaque{ @ptrCast(&pdx0), @ptrCast(&ps), @ptrCast(&pp), @ptrCast(&pt), @ptrCast(&pd), @ptrCast(&pct) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.embed_grad_tile_f32, (D + 255) / 256, n_ech, 8, 256, 1, 1, 0, eng.stream, &args, null), "emb_bwd");
        }
        {
            var pp = d_de_part;
            var pde = self.ptrGradF32(self.layout.offE());
            var pr = n_ech;
            var pc: u32 = 256 * D;
            var args = [_]*anyopaque{ @ptrCast(&pp), @ptrCast(&pde), @ptrCast(&pr), @ptrCast(&pc) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.reduce_rows_add_f32, (256 * D + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "red_dE");
        }
    }

    pub fn forwardBackwardBatchGpu(
        self: *const MslotModel,
        eng: *mg.GpuEngineV6,
        seq: []const i16,
        tgt: []const i32,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        do_backward: bool,
        host_loss_out: []f32,
        _: ?cu.CUdeviceptr,
    ) void {
        const t_usz: usize = @as(usize, B) * @as(usize, C);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));
        self.enqueueForwardBackward(eng, seq, tgt, d_batch_state, B, C, do_backward, d_loss);
        cu.checkCu(cu.cuMemcpyDtoHAsync_v2(host_loss_out.ptr, d_loss, t_usz * @sizeOf(f32), eng.stream), "dl loss");
        eng.sync();
    }

    pub fn stepBatchAdamW(self: *MslotModel, eng: *mg.GpuEngineV6, n_valid: usize, lr: f32, wd: f32, max_grad_norm: f32) void {
        self.opt_step += 1;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(@max(@as(usize, 1), n_valid)));
        const n_tot: u32 = @intCast(self.layout.n_total);
        const n_dec: u32 = @intCast(self.layout.n_decay);
        const n_blk: u32 = @min(@as(u32, 256), (n_tot + 255) / 256);
        {
            var pg = self.d_grad_f32;
            var psq = self.d_partial_sq;
            var pnt = n_tot;
            var pinv = inv_toks;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&psq), @ptrCast(&pnt), @ptrCast(&pinv) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.grad_norm_partial_sq, n_blk, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gnorm");
        }
        {
            var psq = self.d_partial_sq;
            var pls: cu.CUdeviceptr = 0;
            var psn = self.d_scale_norm;
            var pnb = n_blk;
            var plt: u32 = 0;
            var pinv = inv_toks;
            var pmgn = max_grad_norm;
            var args = [_]*anyopaque{ @ptrCast(&psq), @ptrCast(&pls), @ptrCast(&psn), @ptrCast(&pnb), @ptrCast(&plt), @ptrCast(&pinv), @ptrCast(&pmgn) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.finalize_grad_clip, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gclip");
        }
        const sf: f64 = @floatFromInt(self.opt_step);
        const b1: f32 = 0.9;
        const b2: f32 = 0.999;
        const ibc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, b1, sf)));
        const ibc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, b2, sf)));
        var pwf = self.d_W_f32;
        var pwb = self.d_W_bf16;
        var pg = self.d_grad_f32;
        var pm = self.d_m_f32;
        var pv = self.d_v_f32;
        var psn = self.d_scale_norm;
        var pnt = n_tot;
        var pnd = n_dec;
        var plr = lr;
        var pb1 = b1;
        var pb2 = b2;
        var peps: f32 = 1.0e-8;
        var pwd = wd;
        var pi1 = ibc1;
        var pi2 = ibc2;
        var args = [_]*anyopaque{ @ptrCast(&pwf), @ptrCast(&pwb), @ptrCast(&pg), @ptrCast(&pm), @ptrCast(&pv), @ptrCast(&psn), @ptrCast(&pnd), @ptrCast(&pnt), @ptrCast(&plr), @ptrCast(&pb1), @ptrCast(&pb2), @ptrCast(&pi1), @ptrCast(&pi2), @ptrCast(&peps), @ptrCast(&pwd) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.adamw_step_unified, (n_tot + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "adamw_b");
    }

    pub const TrainStepTelem = struct { step_bpb: f64, ema_bpb: f64, grad_norm: f32 };

    pub fn stepTrainSinglePipeAsyncGpu(
        self: *MslotModel,
        eng: *mg.GpuEngineV6,
        seq: []const i16,
        tgt: []const i32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
        sync_telemetry: bool,
    ) TrainStepTelem {
        return self.stepTrainBatchPipeAsyncGpu(
            eng,
            seq,
            tgt,
            self.d_live_state_f32,
            1,
            @intCast(seq.len),
            lr,
            beta1,
            beta2,
            eps,
            wd,
            max_grad_norm,
            sync_telemetry,
        );
    }

    fn enqueueTrainStepBody(
        self: *MslotModel,
        eng: *mg.GpuEngineV6,
        d_seq: cu.CUdeviceptr,
        d_tgt: cu.CUdeviceptr,
        d_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        d_loss: cu.CUdeviceptr,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
    ) void {
        const t_u32: u32 = B * C;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(t_u32));
        const n_tot: u32 = @intCast(self.layout.n_total);
        const n_blk: u32 = @min(@as(u32, 256), (n_tot + 255) / 256);

        cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, self.layout.n_total, eng.stream), "z g");
        self.enqueueForwardBackwardDevice(eng, d_seq, d_tgt, d_state, B, C, true, d_loss);
        {
            var pg = self.d_grad_f32;
            var psq = self.d_partial_sq;
            var pnt = n_tot;
            var pinv = inv_toks;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&psq), @ptrCast(&pnt), @ptrCast(&pinv) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.grad_norm_partial_sq, n_blk, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gnorm");
        }
        {
            var psq = self.d_partial_sq;
            var pls = d_loss;
            var psn = self.d_scale_norm;
            var pnb = n_blk;
            var plt = t_u32;
            var pinv = inv_toks;
            var pmgn = max_grad_norm;
            var args = [_]*anyopaque{ @ptrCast(&psq), @ptrCast(&pls), @ptrCast(&psn), @ptrCast(&pnb), @ptrCast(&plt), @ptrCast(&pinv), @ptrCast(&pmgn) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.finalize_grad_clip, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "gclip");
        }
        if (self.opt_kind == .muon) {
            self.enqueueResolventMuonUpdate(eng, lr, beta1, beta2, eps, wd);
        } else if (self.opt_kind == .resolvent_adam) {
            self.enqueueResolventAdamUpdate(eng, lr, beta1, beta2, eps, wd);
        } else {
            const n_dec: u32 = @intCast(self.layout.n_decay);
            const sf: f64 = @floatFromInt(self.opt_step);
            const ibc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, beta1), sf)));
            const ibc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, beta2), sf)));
            var pwf = self.d_W_f32;
            var pwb = self.d_W_bf16;
            var pg = self.d_grad_f32;
            var pm = self.d_m_f32;
            var pv = self.d_v_f32;
            var psn = self.d_scale_norm;
            var pnd = n_dec;
            var pnt = n_tot;
            var plr = lr;
            var pb1 = beta1;
            var pb2 = beta2;
            var pib1 = ibc1;
            var pib2 = ibc2;
            var peps = eps;
            var pwd = wd;
            var args = [_]*anyopaque{ @ptrCast(&pwf), @ptrCast(&pwb), @ptrCast(&pg), @ptrCast(&pm), @ptrCast(&pv), @ptrCast(&psn), @ptrCast(&pnd), @ptrCast(&pnt), @ptrCast(&plr), @ptrCast(&pb1), @ptrCast(&pb2), @ptrCast(&pib1), @ptrCast(&pib2), @ptrCast(&peps), @ptrCast(&pwd) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.adamw_step_unified, (n_tot + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "adamw");
        }
    }

    /// Unified (`B >= 1`) CUDA-graph-captured training step with pinned async DMA.
    pub fn stepTrainBatchPipeAsyncGpu(
        self: *MslotModel,
        eng: *mg.GpuEngineV6,
        seq: []const i16,
        tgt: []const i32,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
        sync_telemetry: bool,
    ) TrainStepTelem {
        const t_usz: usize = @as(usize, B) * @as(usize, C);
        std.debug.assert(seq.len == t_usz and tgt.len == t_usz);
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);

        const d_loss = eng.work_arena.alloc(t_usz * @sizeOf(f32));
        const d_seq = eng.work_arena.alloc(t_usz * @sizeOf(i16));
        const d_tgt = eng.work_arena.alloc(t_usz * @sizeOf(i32));
        if (t_usz <= mg.DMA_MAX_TOKS) {
            const dma = eng.acquireDmaSlot(t_usz);
            @memcpy(dma.seq, seq);
            @memcpy(dma.tgt, tgt);
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, dma.seq.ptr, t_usz * @sizeOf(i16), eng.stream), "dma seq");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, dma.tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "dma tgt");
            eng.recordDmaSlot(dma.slot);
        } else {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_seq, seq.ptr, t_usz * @sizeOf(i16), eng.stream), "up seq");
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(d_tgt, tgt.ptr, t_usz * @sizeOf(i32), eng.stream), "up tgt");
        }

        self.opt_step += 1;
        const can_graph = (self.opt_kind == .resolvent_adam or self.opt_kind == .muon) and (self.opt_step >= 2) and (C >= C_CHUNK) and ((C % C_CHUNK) == 0);
        const key_c: u32 = (B << 16) | C;
        if (can_graph) {
            if (self.graph_exec == null or self.graph_c != key_c or self.graph_lr != lr or self.graph_wd != wd or self.graph_clip != max_grad_norm) {
                if (self.graph_exec != null) {
                    _ = cu.cuGraphExecDestroy(self.graph_exec);
                    self.graph_exec = null;
                }
                cu.checkCu(cu.cuStreamBeginCapture_v2(eng.stream, cu.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "graph_cap_beg");
                self.enqueueTrainStepBody(eng, d_seq, d_tgt, d_batch_state, B, C, d_loss, lr, beta1, beta2, eps, wd, max_grad_norm);
                var g: cu.CUgraph = null;
                cu.checkCu(cu.cuStreamEndCapture(eng.stream, &g), "graph_cap_end");
                cu.checkCu(cu.cuGraphInstantiateWithFlags(&self.graph_exec, g, 0), "graph_inst");
                _ = cu.cuGraphDestroy(g);
                self.graph_c = key_c;
                self.graph_lr = lr;
                self.graph_wd = wd;
                self.graph_clip = max_grad_norm;
            }
            cu.checkCu(cu.cuGraphLaunch(self.graph_exec, eng.stream), "graph_launch");
        } else {
            self.enqueueTrainStepBody(eng, d_seq, d_tgt, d_batch_state, B, C, d_loss, lr, beta1, beta2, eps, wd, max_grad_norm);
        }

        if (sync_telemetry) {
            const telem: *[8]f32 = @ptrCast(@alignCast(eng.pinned_telem_raw.?));
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&telem[0], self.d_scale_norm, 5 * @sizeOf(f32), eng.stream), "DtoH telem");
            eng.sync();
            return .{ .step_bpb = telem[2], .ema_bpb = telem[3], .grad_norm = telem[1] };
        }
        return .{ .step_bpb = 0.0, .ema_bpb = 0.0, .grad_norm = 0.0 };
    }

    fn enqueueResolventMuonUpdate(self: *MslotModel, eng: *mg.GpuEngineV6, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32) void {
        const st = self.layout.resolventAdamState();
        const D: u32 = self.layout.D;
        const d_usz: usize = D;
        const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D));
        const sigma0_sq: f32 = eps * eps;
        const n_emb: u32 = 256 * D;
        const n_dec: u32 = @intCast(self.layout.n_decay);
        const n_bias: u32 = @intCast(self.layout.n_total - self.layout.n_decay);
        const fsz: u64 = @sizeOf(f32);
        const d_r = self.d_v_f32 + @as(u64, st.off_r) * fsz;
        const d_c = self.d_v_f32 + @as(u64, st.off_c) * fsz;
        const d_im = self.d_v_f32 + @as(u64, st.off_im) * fsz;
        const d_vb = self.d_v_f32 + @as(u64, st.off_vb) * fsz;

        // 1. Resolvent Adam on Embedding E[256, D] and biases b_g[L, D]
        {
            var p_g = self.d_grad_f32;
            var p_sn = self.d_scale_norm;
            var p_r = d_r;
            var p_nr: u32 = 256;
            var p_d = D;
            var p_id = inv_D;
            var p_b2 = beta2;
            var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_sn), @ptrCast(&p_r), @ptrCast(&p_nr), @ptrCast(&p_d), @ptrCast(&p_id), @ptrCast(&p_b2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_row_stats, 64, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "muon_emb_r");
        }
        {
            var p_g = self.d_grad_f32;
            var p_sn = self.d_scale_norm;
            var p_c = d_c;
            var p_d = D;
            var p_id = inv_D;
            var p_b2 = beta2;
            var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_sn), @ptrCast(&p_c), @ptrCast(&p_d), @ptrCast(&p_id), @ptrCast(&p_b2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_col_stats, 1, D / 32, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_emb_c");
        }
        {
            var p_c = d_c;
            var p_im = d_im;
            var p_d = D;
            var p_id = inv_D;
            var p_s0 = sigma0_sq;
            var args = [_]*anyopaque{ @ptrCast(&p_c), @ptrCast(&p_im), @ptrCast(&p_d), @ptrCast(&p_id), @ptrCast(&p_s0) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_col_mean, 1, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_emb_cm");
        }
        {
            var p_wf = self.d_W_f32;
            var p_wb = self.d_W_bf16;
            var p_g = self.d_grad_f32;
            var p_m = self.d_m_f32;
            var p_r = d_r;
            var p_c = d_c;
            var p_im = d_im;
            var p_vb = d_vb;
            var p_sn = self.d_scale_norm;
            var p_ne = n_emb;
            var p_nd = n_dec;
            var p_nb = n_bias;
            var p_l2d: u32 = @ctz(D);
            // Exact Spectral uP for 1D Resolvent Adam:
            //   E  (std = 1/sqrt(D)):        lr_e = lr / sqrt(D)
            //   b_g (O(1) Cayley, = W_g x):  lr_b = lr / sqrt(L)
            var p_lr_e: f32 = lr / @sqrt(@as(f32, @floatFromInt(D)));
            var p_lr_b: f32 = lr / @sqrt(@as(f32, @floatFromInt(self.layout.L)));
            var p_b1 = beta1;
            var p_b2 = beta2;
            var p_s0 = sigma0_sq;
            var p_wd = wd;
            var p_em = self.emb_lr_mult;
            var p_lm = self.d_layer_mults;
            var args = [_]*anyopaque{
                @ptrCast(&p_wf), @ptrCast(&p_wb), @ptrCast(&p_g), @ptrCast(&p_m),
                @ptrCast(&p_r), @ptrCast(&p_c), @ptrCast(&p_im), @ptrCast(&p_vb), @ptrCast(&p_sn),
                @ptrCast(&p_ne), @ptrCast(&p_nd), @ptrCast(&p_nb), @ptrCast(&p_l2d),
                @ptrCast(&p_lr_e), @ptrCast(&p_lr_b), @ptrCast(&p_b1), @ptrCast(&p_b2), @ptrCast(&p_s0), @ptrCast(&p_wd),
                @ptrCast(&p_em), @ptrCast(&p_lm),
            };
            cu.checkCu(cu.cuLaunchKernel(self.mk.muon_radam_emb_bias, (n_emb + n_bias + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_emb_upd");
        }

        // 2. Muon (chunked batches of up to 16 matrices -> 10x less workspace VRAM at 100% Tensor Core util!)
        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const max_chunk: u32 = 64;
        const max_sq_batch: usize = @min(@max(@as(usize, self.n_muon_sq), @as(usize, 1)), @as(usize, max_chunk));
        const max_elems: usize = max_sq_batch * d_usz * d_usz;
        const d_X_f32 = eng.work_arena.alloc(max_elems * @sizeOf(f32));
        const d_A_f32 = eng.work_arena.alloc(max_elems * @sizeOf(f32));
        const d_A2_f32 = eng.work_arena.alloc(max_elems * @sizeOf(f32));
        const d_X_bf16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_A_bf16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_B_bf16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_psq = eng.work_arena.alloc(max_sq_batch * 16 * @sizeOf(f32));

        // 2a. ALL square [D, D] matrices in chunks of 16
        var sq_i: u32 = 0;
        while (sq_i < self.n_muon_sq) : (sq_i += max_chunk) {
            const cnt = @min(max_chunk, self.n_muon_sq - sq_i);
            const offs_ptr = self.d_muon_sq_offs + @as(u64, sq_i) * @sizeOf(u64);
            const mults_ptr = self.d_muon_sq_mults + @as(u64, sq_i) * @sizeOf(f32);
            self.runMuonRectBatch(eng, offs_ptr, mults_ptr, cnt, D, D, lr, wd, d_X_f32, d_A_f32, d_A2_f32, d_X_bf16, d_A_bf16, d_B_bf16, d_psq);
        }
        // 2b. ALL 2D rectangular W_aqb ([P-D, D]) matrices in chunks of 16
        const r_aqb: u32 = self.layout.P - D;
        var rc_i: u32 = 0;
        while (rc_i < self.n_muon_rc) : (rc_i += max_chunk) {
            const cnt = @min(max_chunk, self.n_muon_rc - rc_i);
            const offs_ptr = self.d_muon_rc_offs + @as(u64, rc_i) * @sizeOf(u64);
            const mults_ptr = self.d_muon_rc_mults + @as(u64, rc_i) * @sizeOf(f32);
            self.runMuonRectBatch(eng, offs_ptr, mults_ptr, cnt, r_aqb, D, lr, wd, d_X_f32, d_A_f32, d_A2_f32, d_X_bf16, d_A_bf16, d_B_bf16, d_psq);
        }
    }

    fn runMuonRectBatch(
        self: *const MslotModel,
        eng: *const mg.GpuEngineV6,
        d_mat_offs: cu.CUdeviceptr,
        d_mat_mults: cu.CUdeviceptr,
        n_mat: u32,
        R: u32,
        C: u32,
        lr: f32,
        wd: f32,
        d_X_f32: cu.CUdeviceptr,
        d_A_f32: cu.CUdeviceptr,
        d_A2_f32: cu.CUdeviceptr,
        d_X_bf16: cu.CUdeviceptr,
        d_A_bf16: cu.CUdeviceptr,
        d_B_bf16: cu.CUdeviceptr,
        d_psq: cu.CUdeviceptr,
    ) void {
        const mat_elems: u32 = R * C;
        const tot_mat_elems: u32 = n_mat * mat_elems;
        const mu_beta: f32 = 0.95;
        {
            var pg = self.d_grad_f32;
            var pm = self.d_m_f32;
            var psn = self.d_scale_norm;
            var poffs = d_mat_offs;
            var px = d_X_f32;
            var ppsq = d_psq;
            var pme = mat_elems;
            var pb = mu_beta;
            var args = [_]*anyopaque{ @ptrCast(&pg), @ptrCast(&pm), @ptrCast(&psn), @ptrCast(&poffs), @ptrCast(&px), @ptrCast(&ppsq), @ptrCast(&pme), @ptrCast(&pb) };
            cu.checkCu(cu.cuLaunchKernel(self.mk.muon_nesterov_sq, n_mat, 16, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_nest");
        }
        {
            var px = d_X_f32;
            var ppsq = d_psq;
            var pxb = d_X_bf16;
            var pme = mat_elems;
            var args = [_]*anyopaque{ @ptrCast(&px), @ptrCast(&ppsq), @ptrCast(&pxb), @ptrCast(&pme) };
            cu.checkCu(cu.cuLaunchKernel(self.mk.muon_norm_to_bf16, n_mat, 16, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_norm");
        }

        const st_x: usize = @as(usize, R) * @as(usize, C);
        const blks_x: u32 = (tot_mat_elems + 255) / 256;
        if (R >= C) {
            // Tall/square [R, C]: A = X^T @ X [C, C], X <- a X + X B
            const st_a: usize = @as(usize, C) * @as(usize, C);
            const tot_a: u32 = n_mat * C * C;
            const blks_a: u32 = (tot_a + 255) / 256;
            for (0..5) |_| {
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, C, C, R, 1.0, d_X_bf16, cu.CUDA_R_16BF, st_x, d_X_bf16, cu.CUDA_R_16BF, st_x, 0.0, d_A_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var psrc = d_A_f32;
                    var pdst = d_A_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&psrc), @ptrCast(&pdst), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_a2bf16");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, C, C, C, 1.0, d_A_bf16, cu.CUDA_R_16BF, st_a, d_A_bf16, cu.CUDA_R_16BF, st_a, 0.0, d_A2_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var pa = d_A_f32;
                    var pa2 = d_A2_f32;
                    var pb = d_B_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pa2), @ptrCast(&pb), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.muon_ns_combine, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_comb");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, R, C, C, 1.0, d_X_bf16, cu.CUDA_R_16BF, st_x, d_B_bf16, cu.CUDA_R_16BF, st_a, 0.0, d_X_f32, cu.CUDA_R_32F, st_x, n_mat);
                {
                    var px = d_X_bf16;
                    var pxb = d_X_f32;
                    var pn = tot_mat_elems;
                    var args = [_]*anyopaque{ @ptrCast(&px), @ptrCast(&pxb), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.muon_ns_step_bf16, blks_x, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_step");
                }
            }
        } else {
            // Wide [R, C] (R < C, e.g. 144 x 1024): A = X @ X^T [R, R] (50x smaller!), X <- a X + B X
            const st_a: usize = @as(usize, R) * @as(usize, R);
            const tot_a: u32 = n_mat * R * R;
            const blks_a: u32 = (tot_a + 255) / 256;
            for (0..5) |_| {
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, R, R, C, 1.0, d_X_bf16, cu.CUDA_R_16BF, st_x, d_X_bf16, cu.CUDA_R_16BF, st_x, 0.0, d_A_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var psrc = d_A_f32;
                    var pdst = d_A_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&psrc), @ptrCast(&pdst), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_a2bf16_w");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, R, R, R, 1.0, d_A_bf16, cu.CUDA_R_16BF, st_a, d_A_bf16, cu.CUDA_R_16BF, st_a, 0.0, d_A2_f32, cu.CUDA_R_32F, st_a, n_mat);
                {
                    var pa = d_A_f32;
                    var pa2 = d_A2_f32;
                    var pb = d_B_bf16;
                    var pn = tot_a;
                    var args = [_]*anyopaque{ @ptrCast(&pa), @ptrCast(&pa2), @ptrCast(&pb), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.muon_ns_combine, blks_a, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_comb_w");
                }
                cu.gemmStridedBatchedRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, R, C, R, 1.0, d_B_bf16, cu.CUDA_R_16BF, st_a, d_X_bf16, cu.CUDA_R_16BF, st_x, 0.0, d_X_f32, cu.CUDA_R_32F, st_x, n_mat);
                {
                    var px = d_X_bf16;
                    var pxb = d_X_f32;
                    var pn = tot_mat_elems;
                    var args = [_]*anyopaque{ @ptrCast(&px), @ptrCast(&pxb), @ptrCast(&pn) };
                    cu.checkCu(cu.cuLaunchKernel(self.mk.muon_ns_step_bf16, blks_x, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_step_w");
                }
            }
        }
        // Exact Zero-Magic-Number Spectral uP + 1:1 Locked Decoupled Weight Decay:
        // Newton-Schulz outputs X with ||X||_op = 1 (RMS = 1/sqrt(max(R, C))).
        // Across L residual layers: lr_muon = lr * sqrt(R / C) / sqrt(L), lr_wd = lr_muon * wd.
        // Equilibrium spectral norm ||W||_op,eq = 1 / wd is strictly invariant to D, L, lr, and phi^(-age_l)!
        const lr_muon: f32 = lr * @sqrt(@as(f32, @floatFromInt(R)) / @as(f32, @floatFromInt(C))) / @sqrt(@as(f32, @floatFromInt(self.layout.L)));
        const lr_wd: f32 = lr_muon * wd;
        {
            var pwf = self.d_W_f32;
            var pwb = self.d_W_bf16;
            var poffs = d_mat_offs;
            var pmults = d_mat_mults;
            var px = d_X_bf16;
            var pme = mat_elems;
            var plrm = lr_muon;
            var plrw = lr_wd;
            var args = [_]*anyopaque{ @ptrCast(&pwf), @ptrCast(&pwb), @ptrCast(&poffs), @ptrCast(&pmults), @ptrCast(&px), @ptrCast(&pme), @ptrCast(&plrm), @ptrCast(&plrw) };
            cu.checkCu(cu.cuLaunchKernel(self.mk.muon_apply_update, n_mat, 16, 1, 256, 1, 1, 0, eng.stream, &args, null), "muon_apply");
        }
    }

    fn enqueueResolventAdamUpdate(self: *MslotModel, eng: *const mg.GpuEngineV6, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32) void {
        const st = self.layout.resolventAdamState();
        const D: u32 = self.layout.D;
        const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D));
        const sigma0_sq: f32 = eps * eps;
        const n_rows_u32: u32 = @intCast(st.n_rows);
        const n_mat_u32: u32 = @intCast(st.n_mat);
        const fsz: u64 = @sizeOf(f32);
        const d_r = self.d_v_f32 + @as(u64, st.off_r) * fsz;
        const d_c = self.d_v_f32 + @as(u64, st.off_c) * fsz;
        const d_im = self.d_v_f32 + @as(u64, st.off_im) * fsz;
        const d_vb = self.d_v_f32 + @as(u64, st.off_vb) * fsz;
        {
            var p_g = self.d_grad_f32;
            var p_sn = self.d_scale_norm;
            var p_r = d_r;
            var p_nr = n_rows_u32;
            var p_d = D;
            var p_id = inv_D;
            var p_b2 = beta2;
            var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_sn), @ptrCast(&p_r), @ptrCast(&p_nr), @ptrCast(&p_d), @ptrCast(&p_id), @ptrCast(&p_b2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_row_stats, (n_rows_u32 + 3) / 4, 1, 1, 128, 1, 1, 0, eng.stream, &args, null), "radam_row_stats");
        }
        {
            var p_g = self.d_grad_f32;
            var p_sn = self.d_scale_norm;
            var p_c = d_c;
            var p_d = D;
            var p_id = inv_D;
            var p_b2 = beta2;
            var args = [_]*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_sn), @ptrCast(&p_c), @ptrCast(&p_d), @ptrCast(&p_id), @ptrCast(&p_b2) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_col_stats, n_mat_u32, D / 32, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_col_stats");
        }
        {
            var p_c = d_c;
            var p_im = d_im;
            var p_d = D;
            var p_id = inv_D;
            var args = [_]*anyopaque{ @ptrCast(&p_c), @ptrCast(&p_im), @ptrCast(&p_d), @ptrCast(&p_id) };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_col_mean, n_mat_u32, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_col_mean");
        }
        {
            std.debug.assert(@popCount(D) == 1);
            const log2_D: u32 = @ctz(D);
            const n_total_u32: u32 = @intCast(self.layout.n_total);
            var p_wf = self.d_W_f32;
            var p_wb = self.d_W_bf16;
            var p_g = self.d_grad_f32;
            var p_m = self.d_m_f32;
            var p_r = d_r;
            var p_c = d_c;
            var p_im = d_im;
            var p_vb = d_vb;
            var p_sn = self.d_scale_norm;
            var p_nd: u32 = @intCast(self.layout.n_decay);
            var p_nt = n_total_u32;
            var p_l2d = log2_D;
            var p_lr = lr;
            var p_b1 = beta1;
            var p_b2 = beta2;
            var p_s0 = sigma0_sq;
            var p_wd = wd;
            var args = [_]*anyopaque{
                @ptrCast(&p_wf), @ptrCast(&p_wb), @ptrCast(&p_g),  @ptrCast(&p_m),  @ptrCast(&p_r),  @ptrCast(&p_c),
                @ptrCast(&p_im), @ptrCast(&p_vb), @ptrCast(&p_sn), @ptrCast(&p_nd), @ptrCast(&p_nt), @ptrCast(&p_l2d),
                @ptrCast(&p_lr), @ptrCast(&p_b1), @ptrCast(&p_b2), @ptrCast(&p_s0), @ptrCast(&p_wd),
            };
            cu.checkCu(cu.cuLaunchKernel(eng.k.radam_update, (n_total_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "radam_update");
        }
    }

    pub const CkptHeader = extern struct {
        magic: [8]u8 = "RTRANCKP".*,
        version: u32 = 2,
        D: u32,
        L: u32,
        M: u32, // stored in same slot as `n_channels`
        opt_step: u64,
        n_total: u64,
    };

    pub fn saveCheckpoint(self: *const MslotModel, gpa: std.mem.Allocator, path_z: [*:0]const u8, eng: *const mg.GpuEngineV6) !void {
        eng.sync();
        const n_tot = self.layout.n_total;
        const n_st = self.stateFloatsPerBatch();
        const host_buf = try gpa.alloc(f32, @max(n_tot, n_st));
        defer gpa.free(host_buf);

        const fp = fopen(path_z, "wb") orelse return error.CkptOpenFailed;
        errdefer _ = fclose(fp);

        const hdr = CkptHeader{
            .D = self.layout.D,
            .L = self.layout.L,
            .M = self.layout.M,
            .opt_step = self.opt_step,
            .n_total = n_tot,
        };
        if (fwrite(@ptrCast(&hdr), 1, @sizeOf(CkptHeader), fp) != @sizeOf(CkptHeader)) return error.CkptWriteFailed;

        const ptrs = [_]struct { d: cu.CUdeviceptr, len: usize }{
            .{ .d = self.d_W_f32, .len = n_tot },
            .{ .d = self.d_m_f32, .len = n_tot },
            .{ .d = self.d_v_f32, .len = self.v_len },
            .{ .d = self.d_live_state_f32, .len = n_st },
        };
        for (ptrs) |item| {
            const bytes = item.len * @sizeOf(f32);
            cu.checkCu(cu.cuMemcpyDtoH_v2(host_buf.ptr, item.d, bytes), "mslot ckpt DtoH");
            if (fwrite(@ptrCast(host_buf.ptr), 1, bytes, fp) != bytes) return error.CkptWriteFailed;
        }
        _ = fflush(fp);
        _ = fsync(fileno(fp));
        if (fclose(fp) != 0) return error.CkptCloseFailed;
    }

    pub fn loadCheckpoint(self: *MslotModel, gpa: std.mem.Allocator, path_z: [*:0]const u8, eng: *const mg.GpuEngineV6) !void {
        const fp = fopen(path_z, "rb") orelse return error.CkptOpenFailed;
        defer _ = fclose(fp);

        var hdr: CkptHeader = undefined;
        if (fread(@ptrCast(&hdr), 1, @sizeOf(CkptHeader), fp) != @sizeOf(CkptHeader)) return error.CkptReadFailed;
        if (!std.mem.eql(u8, &hdr.magic, "RTRANCKP") or hdr.version != 2) return error.BadCkptMagic;
        if (hdr.D != self.layout.D or hdr.L != self.layout.L or hdr.M != self.layout.M or hdr.n_total != self.layout.n_total) {
            return error.CkptShapeMismatch;
        }

        const n_tot = self.layout.n_total;
        const n_st = self.stateFloatsPerBatch();
        const host_buf = try gpa.alloc(f32, @max(n_tot, n_st));
        defer gpa.free(host_buf);

        const ptrs = [_]struct { d: cu.CUdeviceptr, len: usize }{
            .{ .d = self.d_W_f32, .len = n_tot },
            .{ .d = self.d_m_f32, .len = n_tot },
            .{ .d = self.d_v_f32, .len = self.v_len },
            .{ .d = self.d_live_state_f32, .len = n_st },
        };
        for (ptrs) |item| {
            const bytes = item.len * @sizeOf(f32);
            if (fread(@ptrCast(host_buf.ptr), 1, bytes, fp) != bytes) return error.CkptReadFailed;
            cu.checkCu(cu.cuMemcpyHtoD_v2(item.d, host_buf.ptr, bytes), "mslot ckpt HtoD");
        }
        var extra: [1]u8 = undefined;
        if (fread(&extra, 1, 1, fp) != 0) return error.CkptOptimizerMismatch;

        self.opt_step = hdr.opt_step;
        cu.checkCu(cu.cuMemsetD32Async(self.d_scale_norm, 0, 8, eng.stream), "zero scale_norm on load");
        cu.checkCu(cu.cuMemsetD32Async(self.d_grad_f32, 0, n_tot, eng.stream), "zero grad on load");
        var src = self.d_W_f32;
        var dst = self.d_W_bf16;
        var n_u32: u32 = @intCast(self.layout.n_decay);
        var args = [_]*anyopaque{ @ptrCast(&src), @ptrCast(&dst), @ptrCast(&n_u32) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (n_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "refresh bf16");
        eng.sync();
    }
};
