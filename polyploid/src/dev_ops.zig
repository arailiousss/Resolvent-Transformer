//! Canonical Developmental Scaling Primitives (`src/dev_ops.zig`, Pure CPU, 0 GPU).
//!
//! Single source of truth for:
//!   - Golden-ratio constants (`phi^-1`, `phi^-2`, `phi^-3`)
//!   - 32-domain chronological corpus registry (`NAMES_32`, `DATA_PATHS_32`)
//!   - Fixed-size Haploid Meiosis (`meiosisSplice`: Top-1/2 A (+) Top-1/2 B -> D)
//!   - Lossless Polyploid Mitosis (`polyploidFuse`: 2D x 2L x 2M, native 1/sqrt(2LD))
//!   - SIMD 5-step Newton-Schulz Resolvent Muon (`muonStepMatrix`)
//!   - Pure-CPU byte-level BPB evaluation (`evalValBpb`)

const std = @import("std");
const hxh = @import("hxh_engine.zig");

pub const PHI_INV1: f32 = 0.6180339887;
pub const PHI_INV2: f32 = 0.3819660113;
pub const PHI_INV3: f32 = 0.2360679775;

pub const STREAM_ROOT = "/linuxstorage/arailious/projects/neumann-love-resolvent/data/causal_streams/";

pub const NAMES_32 = [32][]const u8{
    // Branch A (0..7)
    "GCC",  "ASM",  "UNIX", "RUST", "PY",   "SQL",  "MATH", "BOOK",
    // Branch B (8..15)
    "WIKI", "LISP", "LLVM", "PLN9", "CRYP", "NUMR", "IETF", "VLOG",
    // Branch C (16..23)
    "USNT", "GO",   "GPU",  "PRML", "RISC", "SEL4", "TEX",  "MESA",
    // Branch D (24..31)
    "QEMU", "LUA",  "BOOT", "ZFS",  "FUZZ", "XORG", "MLTC", "ALTO",
};

pub const DATA_PATHS_32 = [32][]const u8{
    STREAM_ROOT ++ "gcc/gcc_code.bin",
    STREAM_ROOT ++ "binutils_isa/binutils_isa_code.bin",
    STREAM_ROOT ++ "unix_bsd/unix_bsd_code.bin",
    STREAM_ROOT ++ "rust/rust_code.bin",
    STREAM_ROOT ++ "cpython_peps/cpython_peps_code.bin",
    STREAM_ROOT ++ "postgres/postgres_code.bin",
    STREAM_ROOT ++ "formal_proofs_metamath_coq/formal_proofs_metamath_coq_code.bin",
    STREAM_ROOT ++ "foundational_cs_books/foundational_cs_books_code.bin",
    "eval_data/enwik8",
    STREAM_ROOT ++ "lisp_scheme_emacs/lisp_scheme_emacs_code.bin",
    STREAM_ROOT ++ "llvm_clang/llvm_clang_code.bin",
    STREAM_ROOT ++ "plan9/plan9_code.bin",
    STREAM_ROOT ++ "crypto_wireguard/crypto_wireguard_code.bin",
    STREAM_ROOT ++ "numeric_lapack_nadigest/numeric_lapack_nadigest_code.bin",
    STREAM_ROOT ++ "ietf_net/ietf_net_code.bin",
    STREAM_ROOT ++ "verilator_eda/verilator_eda_code.bin",
    STREAM_ROOT ++ "utzoo_full_1981_1991/utzoo_full_1981_1991_ml.bin",
    STREAM_ROOT ++ "golang_proposals/golang_proposals_code.bin",
    STREAM_ROOT ++ "gpu_compute_triton/gpu_compute_triton_code.bin",
    STREAM_ROOT ++ "perl_ocaml/perl_ocaml_code.bin",
    STREAM_ROOT ++ "riscv_silicon/riscv_silicon_code.bin",
    STREAM_ROOT ++ "sel4_verified_kernel/sel4_verified_kernel_code.bin",
    STREAM_ROOT ++ "pdp10_its_sail_tex/pdp10_its_sail_tex_code.bin",
    STREAM_ROOT ++ "mesa_drm/mesa_drm_code.bin",
    STREAM_ROOT ++ "qemu_kvm/qemu_kvm_code.bin",
    STREAM_ROOT ++ "compact_vms_lua_tcc/compact_vms_lua_tcc_code.bin",
    STREAM_ROOT ++ "boot_firmware/boot_firmware_code.bin",
    STREAM_ROOT ++ "illumos_zfs_dtrace/illumos_zfs_dtrace_code.bin",
    STREAM_ROOT ++ "kernel_security_fuzzing/kernel_security_fuzzing_code.bin",
    STREAM_ROOT ++ "xorg_multimedia_alsa/xorg_multimedia_alsa_code.bin",
    STREAM_ROOT ++ "multics_early_arpa/multics_early_arpa_code.bin",
    STREAM_ROOT ++ "xerox_parc_alto/xerox_parc_alto_code.bin",
};

pub fn evalValBpb(mod: *const hxh.HxhModel, gpa: std.mem.Allocator, data: []const u8) !f64 {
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

const ScoreIdx = struct { idx: usize, score: f64 };

pub fn topHalfRotorsL0(mod: *const hxh.HxhModel, gpa: std.mem.Allocator) ![]usize {
    const D = mod.D;
    const qd = D >> 2;
    const arr = try gpa.alloc(ScoreIdx, qd);
    defer gpa.free(arr);
    const W0 = mod.W[mod.base_W_in .. mod.base_W_in + 2 * D * D];
    const Wo0 = mod.W[mod.base_W_out .. mod.base_W_out + D * D];
    for (0..qd) |k| {
        var sq: f64 = 0.0;
        for (1..4) |part| {
            const r = D + part * qd + k;
            for (W0[r * D ..][0..D]) |w| sq += @as(f64, w) * @as(f64, w);
        }
        for (0..4) |c| {
            const col = 4 * k + c;
            for (0..D) |r| {
                const w = Wo0[r * D + col];
                sq += @as(f64, w) * @as(f64, w);
            }
        }
        arr[k] = .{ .idx = k, .score = sq };
    }
    std.mem.sort(ScoreIdx, arr, {}, struct {
        fn lessThan(_: void, a: ScoreIdx, b: ScoreIdx) bool {
            return a.score > b.score;
        }
    }.lessThan);
    const out = try gpa.alloc(usize, qd / 2);
    for (0..qd / 2) |i| out[i] = arr[i].idx;
    return out;
}

pub fn topHalfSlotsL1(mod: *const hxh.HxhModel, gpa: std.mem.Allocator) ![]usize {
    const D = mod.D;
    const M = mod.M;
    const arr = try gpa.alloc(ScoreIdx, M);
    defer gpa.free(arr);
    const w1_off = mod.base_W_in + 2 * D * D;
    for (0..M) |mi| {
        var sq: f64 = 0.0;
        for (mod.W[w1_off + (D + mi) * D ..][0..D]) |w| sq += @as(f64, w) * @as(f64, w);
        for (mod.W[w1_off + (D + M + mi) * D ..][0..D]) |w| sq += @as(f64, w) * @as(f64, w);
        arr[mi] = .{ .idx = mi, .score = sq };
    }
    std.mem.sort(ScoreIdx, arr, {}, struct {
        fn lessThan(_: void, a: ScoreIdx, b: ScoreIdx) bool {
            return a.score > b.score;
        }
    }.lessThan);
    const out = try gpa.alloc(usize, M / 2);
    for (0..M / 2) |i| out[i] = arr[i].idx;
    return out;
}

/// Fixed-size haploid meiosis: Parent A Top-1/2 -> [0..D/2), Parent B Top-1/2 -> [D/2..D).
pub fn meiosisSplice(pa: *const hxh.HxhModel, pb: *const hxh.HxhModel, dst: *hxh.HxhModel, gpa: std.mem.Allocator) !void {
    const D = pa.D;
    const L = pa.L;
    const M = pa.M;
    const qd = D >> 2;
    const hqd = qd / 2;
    const hd = D / 2;
    const hm = M / 2;
    std.debug.assert(pb.D == D and pb.L == L and pb.M == M and dst.D == D and dst.L == L and dst.M == M);

    const ra = try topHalfRotorsL0(pa, gpa);
    defer gpa.free(ra);
    const rb = try topHalfRotorsL0(pb, gpa);
    defer gpa.free(rb);
    const sa = try topHalfSlotsL1(pa, gpa);
    defer gpa.free(sa);
    const sb = try topHalfSlotsL1(pb, gpa);
    defer gpa.free(sb);

    @memset(dst.W, 0.0);
    var map_a = try gpa.alloc(usize, hd);
    defer gpa.free(map_a);
    var map_b = try gpa.alloc(usize, hd);
    defer gpa.free(map_b);
    for (0..hqd) |k| {
        for (0..4) |c| {
            map_a[4 * k + c] = 4 * ra[k] + c;
            map_b[4 * k + c] = 4 * rb[k] + c;
        }
    }
    for (0..256) |v| {
        for (0..hd) |i| {
            dst.W[v * D + i] = pa.W[v * D + map_a[i]];
            dst.W[v * D + hd + i] = pb.W[v * D + map_b[i]];
        }
    }

    var a_win = pa.base_W_in;
    var b_win = pb.base_W_in;
    var d_win = dst.base_W_in;
    for (0..L) |l| {
        const is_1d = (l & 1) == 0;
        const rows: usize = if (is_1d) 2 * D else pa.P;
        const a_wo = pa.base_W_out + l * D * D;
        const b_wo = pb.base_W_out + l * D * D;
        const d_wo = dst.base_W_out + l * D * D;
        const a_bg = pa.n_decay + l * D;
        const b_bg = pb.n_decay + l * D;
        const d_bg = dst.n_decay + l * D;

        if (is_1d) {
            for (0..hd) |r| {
                for (0..hd) |c| {
                    dst.W[d_win + r * D + c] = pa.W[a_win + map_a[r] * D + map_a[c]];
                    dst.W[d_win + (hd + r) * D + (hd + c)] = pb.W[b_win + map_b[r] * D + map_b[c]];
                }
            }
            for (0..4) |part| {
                for (0..hqd) |k| {
                    const dr_a = D + part * qd + k;
                    const dr_b = D + part * qd + hqd + k;
                    const sr_a = D + part * qd + ra[k];
                    const sr_b = D + part * qd + rb[k];
                    for (0..hd) |c| {
                        dst.W[d_win + dr_a * D + c] = pa.W[a_win + sr_a * D + map_a[c]];
                        dst.W[d_win + dr_b * D + (hd + c)] = pb.W[b_win + sr_b * D + map_b[c]];
                    }
                    const v_a = pa.W[a_bg + part * qd + ra[k]];
                    const v_b = pb.W[b_bg + part * qd + rb[k]];
                    dst.W[d_bg + part * qd + k] = if (part == 0) @abs(v_a) else v_a;
                    dst.W[d_bg + part * qd + hqd + k] = if (part == 0) @abs(v_b) else v_b;
                }
            }
        } else {
            for (0..hd) |r| {
                for (0..hd) |c| {
                    dst.W[d_win + r * D + c] = pa.W[a_win + map_a[r] * D + map_a[c]];
                    dst.W[d_win + (hd + r) * D + (hd + c)] = pb.W[b_win + map_b[r] * D + map_b[c]];
                }
            }
            for (0..hm) |mi| {
                for (0..hd) |c| {
                    dst.W[d_win + (D + mi) * D + c] = pa.W[a_win + (D + sa[mi]) * D + map_a[c]];
                    dst.W[d_win + (D + hm + mi) * D + (hd + c)] = pb.W[b_win + (D + sb[mi]) * D + map_b[c]];
                    dst.W[d_win + (D + M + mi) * D + c] = pa.W[a_win + (D + M + sa[mi]) * D + map_a[c]];
                    dst.W[d_win + (D + M + hm + mi) * D + (hd + c)] = pb.W[b_win + (D + M + sb[mi]) * D + map_b[c]];
                }
            }
            for (0..4) |qi| {
                const r = D + 2 * M + qi;
                for (0..hd) |c| {
                    dst.W[d_win + r * D + c] = 0.5 * pa.W[a_win + r * D + map_a[c]];
                    dst.W[d_win + r * D + (hd + c)] = 0.5 * pb.W[b_win + r * D + map_b[c]];
                }
                const v_a = pa.W[a_bg + qi];
                const v_b = pb.W[b_bg + qi];
                dst.W[d_bg + qi] = if (qi == 0) 0.5 * (@abs(v_a) + @abs(v_b)) else 0.5 * (v_a + v_b);
            }
        }
        for (0..hd) |r| {
            for (0..hd) |c| {
                dst.W[d_wo + r * D + c] = pa.W[a_wo + map_a[r] * D + map_a[c]];
                dst.W[d_wo + (hd + r) * D + (hd + c)] = pb.W[b_wo + map_b[r] * D + map_b[c]];
            }
        }
        a_win += rows * D;
        b_win += rows * D;
        d_win += rows * D;
    }
}

/// Lossless Polyploid Mitosis: 100% Parent A + 100% Parent B side-by-side (2D x 2L x 2M).
/// Pass `upper_wout_scale = 1.0` for the canonical zero-magic-number native 1/sqrt(2LD) init.
pub fn polyploidFuse(src_a: *const hxh.HxhModel, src_b: *const hxh.HxhModel, dst: *hxh.HxhModel, upper_wout_scale: f32) void {
    const ds = src_a.D;
    const db = dst.D;
    const ls = src_a.L;
    const lb = dst.L;
    const ms = src_a.M;
    const mb = dst.M;
    std.debug.assert(src_b.D == ds and src_b.L == ls and src_b.M == ms);
    std.debug.assert(db == 2 * ds and mb == 2 * ms and lb >= ls);

    const inv_sqrt2: f32 = 0.7071067811865475;
    for (0..256) |v| {
        for (0..ds) |c| {
            dst.W[v * db + c] = src_a.W[v * ds + c] * inv_sqrt2;
            dst.W[v * db + ds + c] = src_b.W[v * ds + c] * inv_sqrt2;
        }
    }
    var a_win = src_a.base_W_in;
    var b_win = src_b.base_W_in;
    var d_win = dst.base_W_in;
    for (0..lb) |l| {
        const is_1d = (l & 1) == 0;
        const d_rows: usize = if (is_1d) 2 * db else dst.P;
        const d_wout = dst.base_W_out + l * db * db;
        if (l < ls) {
            const s_rows: usize = if (is_1d) 2 * ds else src_a.P;
            const a_wout = src_a.base_W_out + l * ds * ds;
            const b_wout = src_b.base_W_out + l * ds * ds;
            @memset(dst.W[d_win .. d_win + d_rows * db], 0.0);
            if (is_1d) {
                const qds = ds >> 2;
                const qdb = db >> 2;
                for (0..ds) |r| {
                    for (0..ds) |c| {
                        dst.W[d_win + r * db + c] = src_a.W[a_win + r * ds + c];
                        dst.W[d_win + (ds + r) * db + (ds + c)] = src_b.W[b_win + r * ds + c];
                    }
                }
                for (0..4) |part| {
                    for (0..qds) |k| {
                        const sr = ds + part * qds + k;
                        const dr_a = db + part * qdb + k;
                        const dr_b = db + part * qdb + qds + k;
                        for (0..ds) |c| {
                            dst.W[d_win + dr_a * db + c] = src_a.W[a_win + sr * ds + c];
                            dst.W[d_win + dr_b * db + (ds + c)] = src_b.W[b_win + sr * ds + c];
                        }
                        const v_a = src_a.W[src_a.n_decay + l * ds + part * qds + k];
                        const v_b = src_b.W[src_b.n_decay + l * ds + part * qds + k];
                        dst.W[dst.n_decay + l * db + part * qdb + k] = if (part == 0) @abs(v_a) else v_a;
                        dst.W[dst.n_decay + l * db + part * qdb + qds + k] = if (part == 0) @abs(v_b) else v_b;
                    }
                }
            } else {
                for (0..ds) |r| {
                    for (0..ds) |c| {
                        dst.W[d_win + r * db + c] = src_a.W[a_win + r * ds + c];
                        dst.W[d_win + (ds + r) * db + (ds + c)] = src_b.W[b_win + r * ds + c];
                    }
                }
                for (0..ms) |mi| {
                    for (0..ds) |c| {
                        dst.W[d_win + (db + mi) * db + c] = src_a.W[a_win + (ds + mi) * ds + c];
                        dst.W[d_win + (db + ms + mi) * db + (ds + c)] = src_b.W[b_win + (ds + mi) * ds + c];
                        dst.W[d_win + (db + mb + mi) * db + c] = src_a.W[a_win + (ds + ms + mi) * ds + c];
                        dst.W[d_win + (db + mb + ms + mi) * db + (ds + c)] = src_b.W[b_win + (ds + ms + mi) * ds + c];
                    }
                }
                for (0..4) |qi| {
                    const sr = ds + 2 * ms + qi;
                    const dr = db + 2 * mb + qi;
                    for (0..ds) |c| {
                        dst.W[d_win + dr * db + c] = 0.5 * src_a.W[a_win + sr * ds + c];
                        dst.W[d_win + dr * db + (ds + c)] = 0.5 * src_b.W[b_win + sr * ds + c];
                    }
                    const v_a = src_a.W[src_a.n_decay + l * ds + qi];
                    const v_b = src_b.W[src_b.n_decay + l * ds + qi];
                    dst.W[dst.n_decay + l * db + qi] = if (qi == 0) 0.5 * (@abs(v_a) + @abs(v_b)) else 0.5 * (v_a + v_b);
                }
            }
            @memset(dst.W[d_wout .. d_wout + db * db], 0.0);
            for (0..ds) |r| {
                for (0..ds) |c| {
                    dst.W[d_wout + r * db + c] = src_a.W[a_wout + r * ds + c];
                    dst.W[d_wout + (ds + r) * db + (ds + c)] = src_b.W[b_wout + r * ds + c];
                }
            }
            a_win += s_rows * ds;
            b_win += s_rows * ds;
        } else if (upper_wout_scale != 1.0) {
            for (dst.W[d_wout .. d_wout + db * db]) |*w| w.* *= upper_wout_scale;
        }
        d_win += d_rows * db;
    }
}

/// Vertical + Horizontal Polyploid (H28):
/// Lower half L0..L/2-1 = lo_a (+) lo_b; Upper half L/2..L-1 = hi_a (+) hi_b (25% pre-trained core at birth!).
pub fn polyploidFuseVH(
    lo_a: *const hxh.HxhModel,
    lo_b: *const hxh.HxhModel,
    hi_a: *const hxh.HxhModel,
    hi_b: *const hxh.HxhModel,
    dst: *hxh.HxhModel,
) void {
    polyploidFuse(lo_a, lo_b, dst, 1.0);
    const ds = hi_a.D;
    const db = dst.D;
    const ls = hi_a.L;
    const lb = dst.L;
    const ms = hi_a.M;
    const mb = dst.M;
    std.debug.assert(lb == 2 * ls and hi_b.D == ds and hi_b.L == ls and hi_b.M == ms);

    // Advance d_win past lower half L0..ls-1
    var d_win = dst.base_W_in;
    for (0..ls) |l| {
        const d_rows: usize = if ((l & 1) == 0) 2 * db else dst.P;
        d_win += d_rows * db;
    }
    var a_win = hi_a.base_W_in;
    var b_win = hi_b.base_W_in;
    const inv_sqrt2: f32 = 0.7071067811865475;
    for (0..ls) |sl| {
        const l = ls + sl;
        const is_1d = (sl & 1) == 0;
        const s_rows: usize = if (is_1d) 2 * ds else hi_a.P;
        const d_rows: usize = if (is_1d) 2 * db else dst.P;
        const a_wout = hi_a.base_W_out + sl * ds * ds;
        const b_wout = hi_b.base_W_out + sl * ds * ds;
        const d_wout = dst.base_W_out + l * db * db;
        @memset(dst.W[d_win .. d_win + d_rows * db], 0.0);
        if (is_1d) {
            const qds = ds >> 2;
            const qdb = db >> 2;
            for (0..ds) |r| {
                for (0..ds) |c| {
                    dst.W[d_win + r * db + c] = hi_a.W[a_win + r * ds + c];
                    dst.W[d_win + (ds + r) * db + (ds + c)] = hi_b.W[b_win + r * ds + c];
                }
            }
            for (0..4) |part| {
                for (0..qds) |k| {
                    const sr = ds + part * qds + k;
                    const dr_a = db + part * qdb + k;
                    const dr_b = db + part * qdb + qds + k;
                    for (0..ds) |c| {
                        dst.W[d_win + dr_a * db + c] = hi_a.W[a_win + sr * ds + c];
                        dst.W[d_win + dr_b * db + (ds + c)] = hi_b.W[b_win + sr * ds + c];
                    }
                    const v_a = hi_a.W[hi_a.n_decay + sl * ds + part * qds + k];
                    const v_b = hi_b.W[hi_b.n_decay + sl * ds + part * qds + k];
                    dst.W[dst.n_decay + l * db + part * qdb + k] = if (part == 0) @abs(v_a) else v_a;
                    dst.W[dst.n_decay + l * db + part * qdb + qds + k] = if (part == 0) @abs(v_b) else v_b;
                }
            }
        } else {
            for (0..ds) |r| {
                for (0..ds) |c| {
                    dst.W[d_win + r * db + c] = hi_a.W[a_win + r * ds + c];
                    dst.W[d_win + (ds + r) * db + (ds + c)] = hi_b.W[b_win + r * ds + c];
                }
            }
            for (0..ms) |mi| {
                for (0..ds) |c| {
                    dst.W[d_win + (db + mi) * db + c] = hi_a.W[a_win + (ds + mi) * ds + c];
                    dst.W[d_win + (db + ms + mi) * db + (ds + c)] = hi_b.W[b_win + (ds + mi) * ds + c];
                    dst.W[d_win + (db + mb + mi) * db + c] = hi_a.W[a_win + (ds + ms + mi) * ds + c];
                    dst.W[d_win + (db + mb + ms + mi) * db + (ds + c)] = hi_b.W[b_win + (ds + ms + mi) * ds + c];
                }
            }
            for (0..4) |qi| {
                const sr = ds + 2 * ms + qi;
                const dr = db + 2 * mb + qi;
                for (0..ds) |c| {
                    dst.W[d_win + dr * db + c] = 0.5 * hi_a.W[a_win + sr * ds + c];
                    dst.W[d_win + dr * db + (ds + c)] = 0.5 * hi_b.W[b_win + sr * ds + c];
                }
                const v_a = hi_a.W[hi_a.n_decay + sl * ds + qi];
                const v_b = hi_b.W[hi_b.n_decay + sl * ds + qi];
                dst.W[dst.n_decay + l * db + qi] = if (qi == 0) 0.5 * (@abs(v_a) + @abs(v_b)) else 0.5 * (v_a + v_b);
            }
        }
        @memset(dst.W[d_wout .. d_wout + db * db], 0.0);
        for (0..ds) |r| {
            for (0..ds) |c| {
                dst.W[d_wout + r * db + c] = hi_a.W[a_wout + r * ds + c] * inv_sqrt2;
                dst.W[d_wout + (ds + r) * db + (ds + c)] = hi_b.W[b_wout + r * ds + c] * inv_sqrt2;
            }
        }
        a_win += s_rows * ds;
        b_win += s_rows * ds;
        d_win += d_rows * db;
    }
}

/// Fast SIMD 5-step Newton-Schulz Resolvent Muon update for R x C matrix (R >= C).
pub fn muonStepMatrix(
    W: []f32,
    G: []const f32,
    M: []f32,
    R: usize,
    C: usize,
    clip: f32,
    lr_muon: f32,
    lr_wd: f32,
    X: []f32,
    A: []f32,
    B: []f32,
    XB: []f32,
) void {
    const n = R * C;
    var sq: f64 = 0.0;
    for (0..n) |i| {
        const g = G[i] * clip;
        M[i] = 0.95 * M[i] + g;
        const nes = 0.95 * M[i] + g;
        X[i] = nes;
        sq += @as(f64, nes) * @as(f64, nes);
    }
    const inv_n: f32 = @floatCast(1.0 / (@sqrt(sq) + 1.0e-7));
    for (0..n) |i| X[i] *= inv_n;

    for (0..5) |_| {
        @memset(A[0 .. C * C], 0.0);
        for (0..R) |r| {
            const xr = X[r * C ..][0..C];
            for (0..C) |i| {
                const xi = xr[i];
                const ar = A[i * C ..][0..C];
                var j: usize = 0;
                const vx: @Vector(8, f32) = @splat(xi);
                while (j + 8 <= C) : (j += 8) {
                    const cur: @Vector(8, f32) = ar[j..][0..8].*;
                    const rhs: @Vector(8, f32) = xr[j..][0..8].*;
                    ar[j..][0..8].* = @mulAdd(@Vector(8, f32), vx, rhs, cur);
                }
                while (j < C) : (j += 1) ar[j] += xi * xr[j];
            }
        }
        for (0..C) |i| {
            const ai = A[i * C ..][0..C];
            const bi = B[i * C ..][0..C];
            for (0..C) |j| bi[j] = -4.7750 * ai[j];
            for (0..C) |k| {
                const c_aik = 2.0315 * ai[k];
                const ak = A[k * C ..][0..C];
                const vc: @Vector(8, f32) = @splat(c_aik);
                var j: usize = 0;
                while (j + 8 <= C) : (j += 8) {
                    const cur: @Vector(8, f32) = bi[j..][0..8].*;
                    const rhs: @Vector(8, f32) = ak[j..][0..8].*;
                    bi[j..][0..8].* = @mulAdd(@Vector(8, f32), vc, rhs, cur);
                }
                while (j < C) : (j += 1) bi[j] += c_aik * ak[j];
            }
        }
        @memset(XB[0..n], 0.0);
        for (0..R) |r| {
            const xr = X[r * C ..][0..C];
            const xbr = XB[r * C ..][0..C];
            for (0..C) |k| {
                const xrk = xr[k];
                const bk = B[k * C ..][0..C];
                const vx: @Vector(8, f32) = @splat(xrk);
                var j: usize = 0;
                while (j + 8 <= C) : (j += 8) {
                    const cur: @Vector(8, f32) = xbr[j..][0..8].*;
                    const rhs: @Vector(8, f32) = bk[j..][0..8].*;
                    xbr[j..][0..8].* = @mulAdd(@Vector(8, f32), vx, rhs, cur);
                }
                while (j < C) : (j += 1) xbr[j] += xrk * bk[j];
            }
        }
        for (0..n) |i| X[i] = 3.4445 * X[i] + XB[i];
    }

    for (0..n) |i| {
        W[i] = W[i] * (1.0 - lr_wd) - lr_muon * X[i];
    }
}
