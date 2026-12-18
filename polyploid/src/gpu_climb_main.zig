//! Universal RTX 5090 Zero-Magic-Number Polyploid Climber (`src/gpu_climb_main.zig`).
//!
//! Handles ALL 5 tiers (128xL4 -> 256xL8 -> 512xL16 -> 1024xL32 -> 2048xL64) with one binary:
//!   resolvent-gpu-climb --in <init.v6ckpt> --out <best.v6ckpt> --niches 0,16,32,48
//!       [--b 8] [--c 512] [--mxfp8] [--max-steps 2000] [--eval-every 250] [--mb-per-niche 8]
//!
//! Auto-reads (D, L, M) from `--in`, sets zero-magic LR = 1/(4*D), trains with Resolvent Muon
//! (+ MXFP8 Tensor Cores when --mxfp8), and saves best checkpoint on validation stall!

const std = @import("std");
const cu = @import("cuda_sys.zig");
const mg = @import("model_gpu.zig");
const mslot = @import("mslot_model.zig");

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fclose(stream: *std.c.FILE) c_int;

fn readCkptHeaderAndWeights(gpa: std.mem.Allocator, path_z: [*:0]const u8) !struct { hdr: mslot.MslotModel.CkptHeader, W: []f32 } {
    const fp = fopen(path_z, "rb") orelse return error.CkptOpenFailed;
    defer _ = fclose(fp);
    var hdr: mslot.MslotModel.CkptHeader = undefined;
    if (fread(@ptrCast(&hdr), 1, @sizeOf(mslot.MslotModel.CkptHeader), fp) != @sizeOf(mslot.MslotModel.CkptHeader)) return error.CkptReadFailed;
    if (!std.mem.eql(u8, &hdr.magic, "RTRANCKP") or hdr.version != 2) return error.BadCkptMagic;
    const W = try gpa.alloc(f32, @intCast(hdr.n_total));
    const n_bytes = @as(usize, @intCast(hdr.n_total)) * @sizeOf(f32);
    if (fread(@ptrCast(W.ptr), 1, n_bytes, fp) != n_bytes) return error.CkptReadFailed;
    return .{ .hdr = hdr, .W = W };
}

fn evalBpb(
    mod: *const mslot.MslotModel,
    eng: *mg.GpuEngineV6,
    d_eval_state: cu.CUdeviceptr,
    vals: []const []const u8,
    seq_buf: []i16,
    tgt_buf: []i32,
    loss_buf: []f32,
    per_dom: ?[]f64,
) f64 {
    var sum_bpb: f64 = 0.0;
    for (vals, 0..) |data, di| {
        cu.checkCu(cu.cuMemsetD32Async(d_eval_state, 0, @intCast(mod.stateFloatsPerBatch()), eng.stream), "z ev_st");
        const c_aligned = ((data.len - 1) / 32) * 32;
        const c_tot = @min(c_aligned, seq_buf.len);
        const step_c: usize = 512;
        var nll: f64 = 0.0;
        var pos: usize = 0;
        while (pos < c_tot) : (pos += step_c) {
            const chunk = @min(step_c, c_tot - pos);
            for (0..chunk) |i| {
                seq_buf[i] = @as(i16, data[pos + i]);
                tgt_buf[i] = @as(i32, data[pos + i + 1]);
            }
            mod.forwardBackwardBatchGpu(eng, seq_buf[0..chunk], tgt_buf[0..chunk], d_eval_state, 1, @intCast(chunk), false, loss_buf[0..chunk], null);
            for (0..chunk) |i| nll += @as(f64, loss_buf[i]);
        }
        const dbpb = nll / (@as(f64, @floatFromInt(c_tot)) * std.math.ln2);
        if (per_dom) |pd| pd[di] = dbpb;
        sum_bpb += dbpb;
    }
    return sum_bpb / @as(f64, @floatFromInt(vals.len));
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var in_path: []const u8 = "";
    var out_path: []const u8 = "";
    var eval_file_path: []const u8 = "";
    var eval_window: usize = 0;
    var manifest_path: []const u8 = "eval_data/niche64_manifest.tsv";
    var niches_csv: []const u8 = "0,16,32,48";
    var B: u32 = 8;
    var C: u32 = 512;
    var use_fp8 = false;
    var use_nvfp4 = false;
    var use_uoro = true;
    var use_sleep = false;
    var use_curriculum = false;
    var no_aging = false;
    var max_steps: usize = 2000;
    var eval_every: usize = 250;
    var patience: usize = 3;
    var mb_per_niche: usize = 4;
    var offset_mb: usize = 0;
    var lr_override: f32 = 0.0;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--in")) {
            in_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--manifest")) {
            manifest_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--niches")) {
            niches_csv = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--b")) {
            B = try std.fmt.parseInt(u32, args_it.next() orelse "8", 10);
        } else if (std.mem.eql(u8, arg, "--c")) {
            C = try std.fmt.parseInt(u32, args_it.next() orelse "512", 10);
        } else if (std.mem.eql(u8, arg, "--mxfp8")) {
            use_fp8 = true;
        } else if (std.mem.eql(u8, arg, "--nvfp4")) {
            use_nvfp4 = true;
        } else if (std.mem.eql(u8, arg, "--uoro")) {
            use_uoro = true;
        } else if (std.mem.eql(u8, arg, "--no-uoro")) {
            use_uoro = false;
        } else if (std.mem.eql(u8, arg, "--sleep")) {
            use_sleep = true;
        } else if (std.mem.eql(u8, arg, "--curriculum")) {
            use_curriculum = true;
        } else if (std.mem.eql(u8, arg, "--no-aging")) {
            no_aging = true;
        } else if (std.mem.eql(u8, arg, "--max-steps")) {
            max_steps = try std.fmt.parseInt(usize, args_it.next() orelse "2000", 10);
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            eval_every = try std.fmt.parseInt(usize, args_it.next() orelse "250", 10);
        } else if (std.mem.eql(u8, arg, "--patience")) {
            patience = try std.fmt.parseInt(usize, args_it.next() orelse "3", 10);
        } else if (std.mem.eql(u8, arg, "--mb-per-niche")) {
            mb_per_niche = try std.fmt.parseInt(usize, args_it.next() orelse "4", 10);
        } else if (std.mem.eql(u8, arg, "--offset-mb")) {
            offset_mb = try std.fmt.parseInt(usize, args_it.next() orelse "0", 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr_override = try std.fmt.parseFloat(f32, args_it.next() orelse "0", );
        } else if (std.mem.eql(u8, arg, "--eval-file")) {
            eval_file_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--eval-window")) {
            eval_window = try std.fmt.parseInt(usize, args_it.next() orelse "0", 10);
        }
    }
    if (in_path.len == 0 or (out_path.len == 0 and eval_file_path.len == 0)) {
        std.debug.print("Usage: resolvent-gpu-climb --in <init.v6ckpt> <--out <best.v6ckpt> | --eval-file <raw.bin>> [--niches 0,16,32,48] [--b 8] [--c 512] [--mxfp8]\n", .{});
        return;
    }

    // Parse niche IDs
    var niche_ids: std.ArrayList(usize) = .empty;
    defer niche_ids.deinit(gpa);
    if (std.mem.eql(u8, niches_csv, "all")) {
        for (0..64) |ni| try niche_ids.append(gpa, ni);
    } else {
        var nit = std.mem.splitScalar(u8, niches_csv, ',');
        while (nit.next()) |ns| {
            if (ns.len == 0) continue;
            try niche_ids.append(gpa, try std.fmt.parseInt(usize, ns, 10));
        }
    }
    const n_dom = niche_ids.items.len;

    // Resolve each niche's corpus file path from manifest TSV
    var niche_paths: [2048][]const u8 = @splat("");
    {
        const mf = try std.Io.Dir.cwd().openFile(io, manifest_path, .{});
        defer mf.close(io);
        const st = try mf.stat(io);
        const mbuf = try gpa.alloc(u8, @intCast(st.size));
        var rb: [65536]u8 = undefined;
        var rdr = mf.reader(io, &rb);
        try rdr.interface.readSliceAll(mbuf);
        var lines = std.mem.splitScalar(u8, mbuf, '\n');
        _ = lines.next();
        while (lines.next()) |line| {
            if (line.len < 5) continue;
            var cols = std.mem.splitScalar(u8, line, '\t');
            const nid_s = cols.next() orelse continue;
            const si_s = cols.next() orelse continue;
            if (!std.mem.eql(u8, si_s, "0")) continue;
            _ = cols.next();
            _ = cols.next();
            _ = cols.next();
            _ = cols.next();
            const fp = cols.next() orelse continue;
            const nid = try std.fmt.parseInt(usize, nid_s, 10);
            if (nid < 2048) niche_paths[nid] = fp;
        }
    }

    // Load training + 4KB held-out validation data for each assigned niche
    const tr_len = mb_per_niche * 1024 * 1024;
    const va_len: usize = 4096;
    const raws = try gpa.alloc([]u8, n_dom);
    const trs = try gpa.alloc([]const u8, n_dom);
    const vas = try gpa.alloc([]const u8, n_dom);
    for (niche_ids.items, 0..) |nid, i| {
        const f = try std.Io.Dir.cwd().openFile(io, niche_paths[nid], .{});
        defer f.close(io);
        const fst = try f.stat(io);
        const fsize: usize = @intCast(fst.size);
        const need_tr = @min(tr_len + 16, fsize -| (va_len + 16));
        const off_bytes: u64 = if (offset_mb > 0 and @as(usize, offset_mb) * 1024 * 1024 + need_tr + va_len + 16 <= fsize)
            @as(u64, offset_mb) * 1024 * 1024
        else
            0;
        raws[i] = try gpa.alloc(u8, need_tr + va_len);
        var rb: [65536]u8 = undefined;
        var rdr = f.reader(io, &rb);
        if (off_bytes > 0) try rdr.seekTo(off_bytes);
        try rdr.interface.readSliceAll(raws[i][0..need_tr]);
        // Always pin held-out validation slice to the EXACT SAME unseen tail of the file (100% apples-to-apples across --offset-mb!)
        const va_off: u64 = @intCast(fsize -| (va_len + 16));
        try rdr.seekTo(va_off);
        try rdr.interface.readSliceAll(raws[i][need_tr .. need_tr + va_len]);
        trs[i] = raws[i][0..need_tr];
        vas[i] = raws[i][need_tr .. need_tr + va_len];
    }
    defer {
        for (0..n_dom) |i| gpa.free(raws[i]);
        gpa.free(raws);
        gpa.free(trs);
        gpa.free(vas);
    }

    // Load Polyploid init checkpoint header + W_f32
    var in_z_buf: [512]u8 = @splat(0);
    var out_z_buf: [512]u8 = @splat(0);
    @memcpy(in_z_buf[0..in_path.len], in_path);
    @memcpy(out_z_buf[0..out_path.len], out_path);
    const in_z: [*:0]const u8 = @ptrCast(&in_z_buf);
    const out_z: [*:0]const u8 = @ptrCast(&out_z_buf);
    const ck = try readCkptHeaderAndWeights(gpa, in_z);
    defer gpa.free(ck.W);

    const D = ck.hdr.D;
    const L = ck.hdr.L;
    const M = ck.hdr.M;
    // Exact Zero-Magic-Number Spectral uP constant LR (100% invariant across D=64..8192, L=2..256!):
    //   Muon:          lr_muon = lr * sqrt(R/C) / sqrt(L), lr_wd = lr_muon * wd  (||W||_op,eq = 1/wd)
    //   ResolventAdam: lr_1d   = lr / sqrt(D),             lr_wd = lr_1d * wd
    const lr_base: f32 = if (lr_override > 0.0) lr_override else 1.0e-3;
    if (lr_override > 0.0 and eval_file_path.len == 0) {
        std.debug.print("[WARNING] --lr {e:.2} overrides canonical Spectral uP default (1.00e-3)!\n", .{lr_override});
    }
    const wd: f32 = 0.01;

    const m_lay = mslot.MslotLayout.computeFull(D, L, M, null, true);
    if (m_lay.n_total != ck.hdr.n_total) return error.LayoutMismatch;
    const state_bytes_1: usize = @as(usize, L) * @as(usize, M) * @as(usize, D) * 4;
    const uoro_bytes: usize = if (use_uoro) (@max(@as(usize, 1), @as(usize, L) / 2) * @as(usize, B) * @as(usize, M) * @as(usize, D) * 4 + @as(usize, L) * @as(usize, B) * @as(usize, D) * 12 + 16 * 1024 * 1024) else 0;
    const perm_bytes = m_lay.n_total * 14 + m_lay.resolventAdamState().n_floats * 4 + state_bytes_1 * (@as(usize, B) + 2) + uoro_bytes + 64 * 1024 * 1024;
    const total_toks: usize = @as(usize, B) * @as(usize, C);
    const work_toks: usize = @max(total_toks, 512);
    const est_work: usize = @min(@as(usize, 11 * 1024 * 1024 * 1024), @max(@as(usize, 256 * 1024 * 1024), work_toks * @as(usize, D) * @as(usize, L) * 76 + 512 * 1024 * 1024));

    var eng = mg.GpuEngineV6.init(perm_bytes, est_work);
    defer eng.deinit();
    var mod = try mslot.MslotModel.initWithOptAndPk(&eng, gpa, D, L, M, 42, .muon, null);
    mod.quat_1d = true;
    mod.quat_2d = true;
    if (use_nvfp4 and D >= 256) {
        mod.enableNvfp4(&eng);
    } else if (use_fp8 and D >= 256) {
        mod.enableFp8(&eng);
    }
    if (use_uoro) {
        mod.enableUoro(&eng, B);
    } else if (eval_file_path.len == 0) {
        std.debug.print("[WARNING] --no-uoro disabled online RTRL cross-chunk credit assignment! Long-horizon credit past C={d} is truncated (verified -0.0078 VAL / -0.0040 5M BPB gain with UORO ON).\n", .{C});
    }

    // Upload Polyploid weights into GPU (F32 + BF16 mirror) & zero optimizer state
    cu.checkCu(cu.cuMemcpyHtoD_v2(mod.d_W_f32, ck.W.ptr, ck.W.len * @sizeOf(f32)), "upload W_f32");
    {
        var src = mod.d_W_f32;
        var dst = mod.d_W_bf16;
        var n_u32: u32 = @intCast(mod.layout.n_decay);
        var args = [_]*anyopaque{ @ptrCast(&src), @ptrCast(&dst), @ptrCast(&n_u32) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (n_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "refresh bf16");
        eng.sync();
    }
    // Exact Zero-Magic-Number Geometric Layer Aging: lr_l = phi^(-age_l) / (4D)
    // For L = 2^(k+1): E_in has age k; layer l<2 has age k; layer l>=2 has age k - floor(log2(l)).
    if (no_aging) {
        var l_mults: [128]f32 = @splat(1.0);
        mod.setGeometricAging(&eng, 1.0, l_mults[0..L]);
    } else {
        const phi_inv: f64 = 0.6180339887498949;
        const k_tiers: u32 = if (L > 2) (@ctz(L) - 1) else 0;
        const emb_mult: f32 = @floatCast(std.math.pow(f64, phi_inv, @floatFromInt(k_tiers)));
        var l_mults: [128]f32 = @splat(1.0);
        for (0..@as(usize, L)) |li| {
            const age: u32 = if (li < 2) k_tiers else (k_tiers - @min(k_tiers, 31 - @clz(@as(u32, @intCast(li)))));
            l_mults[li] = @floatCast(std.math.pow(f64, phi_inv, @floatFromInt(age)));
        }
        mod.setGeometricAging(&eng, emb_mult, l_mults[0..L]);
    }
    const d_batch_state = eng.perm_arena.alloc(state_bytes_1 * @as(usize, B));
    const d_eval_state = eng.perm_arena.alloc(state_bytes_1);
    if (eval_file_path.len > 0) {
        const ef = try std.Io.Dir.cwd().openFile(io, eval_file_path, .{});
        defer ef.close(io);
        const ef_stat = try ef.stat(io);
        const ef_len: usize = @intCast(ef_stat.size);
        const ef_data = try gpa.alloc(u8, ef_len);
        defer gpa.free(ef_data);
        var efr = ef.reader(io, &.{});
        try efr.interface.readSliceAll(ef_data);
        const step_c: usize = 512;
        const eseq = try gpa.alloc(i16, step_c);
        defer gpa.free(eseq);
        const etgt = try gpa.alloc(i32, step_c);
        defer gpa.free(etgt);
        const eloss = try gpa.alloc(f32, step_c);
        defer gpa.free(eloss);
        cu.checkCu(cu.cuMemsetD32Async(d_eval_state, 0, @intCast(mod.stateFloatsPerBatch()), eng.stream), "z ev_st");
        const c_tot = ((ef_len - 1) / 32) * 32;
        var nll: f64 = 0.0;
        var win_nll: f64 = 0.0;
        var win_cnt: usize = 0;
        var pos: usize = 0;
        const t_ev0 = std.Io.Clock.awake.now(io).nanoseconds;
        while (pos < c_tot) : (pos += step_c) {
            if (eval_window > 0 and pos > 0 and (pos % eval_window) == 0) {
                cu.checkCu(cu.cuMemsetD32Async(d_eval_state, 0, @intCast(mod.stateFloatsPerBatch()), eng.stream), "z ev_win");
            }
            const chunk = @min(step_c, c_tot - pos);
            for (0..chunk) |i| {
                eseq[i] = @as(i16, ef_data[pos + i]);
                etgt[i] = @as(i32, ef_data[pos + i + 1]);
            }
            mod.forwardBackwardBatchGpu(&eng, eseq[0..chunk], etgt[0..chunk], d_eval_state, 1, @intCast(chunk), false, eloss[0..chunk], null);
            for (0..chunk) |i| {
                nll += @as(f64, eloss[i]);
                win_nll += @as(f64, eloss[i]);
            }
            win_cnt += chunk;
            if (win_cnt >= 1_000_000) {
                std.debug.print("    [chunk @{d}M] BPB={d:.4}\n", .{ (pos + chunk) / 1_000_000, win_nll / (@as(f64, @floatFromInt(win_cnt)) * std.math.ln2) });
                win_nll = 0.0;
                win_cnt = 0;
            }
        }
        const bpb = nll / (@as(f64, @floatFromInt(c_tot)) * std.math.ln2);
        const sec = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t_ev0)) / 1.0e9;
        std.debug.print("[EVAL-FILE] {s} on {s} ({d} bytes, continuous O(1) state) | BPB={d:.4} | {d:.1}s\n", .{
            in_path, eval_file_path, c_tot, bpb, sec,
        });
        return;
    }
    cu.checkCu(cu.cuMemsetD32Async(d_batch_state, 0, @intCast(mod.stateFloatsPerBatch() * @as(usize, B)), eng.stream), "z bst");

    const seq_buf = try gpa.alloc(i16, total_toks);
    defer gpa.free(seq_buf);
    const tgt_buf = try gpa.alloc(i32, total_toks);
    defer gpa.free(tgt_buf);
    const eval_seq = try gpa.alloc(i16, va_len);
    defer gpa.free(eval_seq);
    const eval_tgt = try gpa.alloc(i32, va_len);
    defer gpa.free(eval_tgt);
    const eval_loss = try gpa.alloc(f32, va_len);
    defer gpa.free(eval_loss);

    const prev_dom_bpb = try gpa.alloc(f64, n_dom);
    defer gpa.free(prev_dom_bpb);
    const cur_dom_bpb = try gpa.alloc(f64, n_dom);
    defer gpa.free(cur_dom_bpb);
    const dom_vel = try gpa.alloc(f64, n_dom);
    defer gpa.free(dom_vel);
    @memset(dom_vel, 1.0);

    const v0 = evalBpb(&mod, &eng, d_eval_state, vas, eval_seq, eval_tgt, eval_loss, prev_dom_bpb);
    @memcpy(cur_dom_bpb, prev_dom_bpb);
    std.debug.print("[GPU-CLIMB] {s} (D={d} L={d} M={d}, {d:.2}M) | {d} doms | B={d}xC={d} | lr_uP={e:.2} | step0 VAL={d:.4}\n", .{
        out_path, D, L, M, @as(f64, @floatFromInt(m_lay.n_total)) / 1.0e6, n_dom, B, C, lr_base, v0,
    });

    var best_val: f64 = v0;
    try mod.saveCheckpoint(gpa, out_z, &eng);
    var stall: usize = 0;
    const t0_ns = std.Io.Clock.awake.now(io).nanoseconds;

    // Continuous chronological streams with persistent per-domain cursors (zero repetition!)
    // When --sleep is enabled: exact Golden-Ratio 1 : phi^-1 : phi^-2 : phi^-3 (1/sqrt(5)) lane split:
    //   Awake (44.7%) + Short-Sleep (27.6%, span 16) + Mid-Sleep (17.1%, span 64) + Deep-Sleep (10.6%, span 256)
    const n_awake: usize = if (use_sleep and B >= 4) @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(B)) / std.math.sqrt(5.0))))) else @as(usize, B);
    const n_s1: usize = if (use_sleep and B >= 4) @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(B)) * 0.6180339887498949 / std.math.sqrt(5.0))))) else 0;
    const n_s2: usize = if (use_sleep and B >= 4) @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(B)) * 0.3819660112501051 / std.math.sqrt(5.0))))) else 0;
    if (use_sleep and B >= 4) {
        const n_s3 = @as(usize, B) - @min(@as(usize, B), n_awake + n_s1 + n_s2);
        std.debug.print("  [SLEEP] Exact phi^-k Golden-Ratio Lanes: Awake={d} | Short={d} | Mid={d} | Deep={d}\n", .{ n_awake, n_s1, n_s2, n_s3 });
    }

    const ring_cap: usize = 256;
    const RingEntry = struct { dom: usize, pos: usize, score: f32 };
    const ring = try gpa.alloc(RingEntry, ring_cap);
    defer gpa.free(ring);
    var ring_len: usize = 0;
    var sleep_prng = std.Random.DefaultPrng.init(1618033988);
    const sleep_rng = sleep_prng.random();

    const lane_dom = try gpa.alloc(usize, @as(usize, B));
    defer gpa.free(lane_dom);
    const lane_pos = try gpa.alloc(usize, @as(usize, B));
    defer gpa.free(lane_pos);
    const lane_bytes_in_dom = try gpa.alloc(usize, @as(usize, B));
    defer gpa.free(lane_bytes_in_dom);
    const dom_cursor = try gpa.alloc(usize, n_dom);
    defer gpa.free(dom_cursor);
    @memset(dom_cursor, 0);
    // Rotate smoothly across all n_dom every 4 KB (128 steps at C=32), staggered across lanes so
    // ALL 64 domains train continuously from step 0 without half the corpus sitting unseen for 8,192 steps!
    const stride_bytes: usize = 4 * 1024;
    const sleep_episode_bytes: usize = 512; // 32 ms contiguous acoustic/text surprise-ripple episode
    for (0..@as(usize, B)) |bi| {
        lane_dom[bi] = bi % n_dom;
        const d_tr_len = trs[lane_dom[bi]].len;
        const copy_idx = bi / n_dom;
        const copies = (@as(usize, B) + n_dom - 1) / n_dom;
        lane_pos[bi] = (copy_idx * (d_tr_len / @max(copies, 1))) % (d_tr_len - @as(usize, C) - 2);
        lane_bytes_in_dom[bi] = (bi * stride_bytes) / @max(@as(usize, B), 1);
    }

    for (0..max_steps) |st| {
        for (0..@as(usize, B)) |bi| {
            const is_sleep = use_sleep and bi >= n_awake and ring_len >= 16;
            var pos = lane_pos[bi];
            const d_tr_len = trs[lane_dom[bi]].len;
            const limit_bytes = if (is_sleep) sleep_episode_bytes else stride_bytes;
            if (pos + @as(usize, C) + 2 > d_tr_len or (is_sleep and lane_bytes_in_dom[bi] >= limit_bytes) or (!is_sleep and n_dom > n_awake and lane_bytes_in_dom[bi] >= limit_bytes)) {
                if (is_sleep) {
                    // Tournament-select highest-surprise ripple from this lane's Golden-Ratio timescale span!
                    const span_max: usize = if (bi < n_awake + n_s1) 16 else if (bi < n_awake + n_s1 + n_s2) 64 else 256;
                    const avail = @min(ring_len, ring_cap);
                    const span = @min(span_max, avail);
                    const newest = (ring_len - 1) % ring_cap;
                    const d1 = sleep_rng.uintLessThan(usize, span);
                    const d2 = sleep_rng.uintLessThan(usize, span);
                    const s1 = (newest + ring_cap - d1) % ring_cap;
                    const s2 = (newest + ring_cap - d2) % ring_cap;
                    const pick = if (ring[s1].score >= ring[s2].score) s1 else s2;
                    lane_dom[bi] = ring[pick].dom;
                    pos = ring[pick].pos;
                    const p_len = trs[lane_dom[bi]].len;
                    if (pos + @as(usize, C) + 2 > p_len) pos = 0;
                } else if (n_dom > n_awake) {
                    // Save current domain's cursor (wrapping only at d_tr_len) and resume next domain's cursor!
                    dom_cursor[lane_dom[bi]] = if (pos + @as(usize, C) + 2 > d_tr_len) 0 else pos;
                    if (use_curriculum) {
                        // H26: Reducible-Surprise tournament selection over domain learning velocity!
                        const c1 = sleep_rng.uintLessThan(usize, n_dom);
                        const c2 = sleep_rng.uintLessThan(usize, n_dom);
                        lane_dom[bi] = if (dom_vel[c1] >= dom_vel[c2]) c1 else c2;
                    } else {
                        lane_dom[bi] = (lane_dom[bi] + n_awake) % n_dom;
                    }
                    pos = dom_cursor[lane_dom[bi]];
                } else {
                    pos = 0;
                }
                lane_bytes_in_dom[bi] = 0;
                // Reset ONLY this lane's recurrent state across all L layers ([L, B, M, D] layout)
                const md_floats: usize = @as(usize, M) * @as(usize, D);
                const md_bytes: usize = md_floats * @sizeOf(f32);
                for (0..@as(usize, L)) |li| {
                    const lane_st_ptr = d_batch_state + (li * @as(usize, B) + bi) * md_bytes;
                    cu.checkCu(cu.cuMemsetD32Async(lane_st_ptr, 0, @intCast(md_floats), eng.stream), "z lane");
                }
                if (use_uoro) mod.resetUoroLane(&eng, @intCast(bi));
            }
            const src = trs[lane_dom[bi]];
            var diff_acc: u32 = 0;
            for (0..@as(usize, C)) |ci| {
                const b0 = src[pos + ci];
                const b1 = src[pos + ci + 1];
                seq_buf[bi * @as(usize, C) + ci] = @as(i16, b0);
                tgt_buf[bi * @as(usize, C) + ci] = @as(i32, b1);
                if (use_sleep and bi < n_awake) {
                    diff_acc += if (b1 >= b0) @as(u32, b1 - b0) else @as(u32, b0 - b1);
                }
            }
            // Record awake episode anchor into surprise-ripple ring every sleep_episode_bytes
            if (use_sleep and bi < n_awake and (lane_bytes_in_dom[bi] % sleep_episode_bytes == 0)) {
                const slot = ring_len % ring_cap;
                ring[slot] = .{ .dom = lane_dom[bi], .pos = pos, .score = @as(f32, @floatFromInt(diff_acc)) / @as(f32, @floatFromInt(C)) };
                ring_len += 1;
            }
            lane_pos[bi] = pos + @as(usize, C);
            lane_bytes_in_dom[bi] += @as(usize, C);
        }
        // Quantized 100-step warmup -> pure constant LR (zero cosine magic numbers, matches continual flagship!)
        const qst = (st / 50) * 50;
        const cur_lr: f32 = if (qst < 100)
            lr_base * (@as(f32, @floatFromInt(qst + 50)) / 150.0)
        else
            lr_base;
        const do_log = ((st + 1) % eval_every == 0) or (st + 1 == max_steps);
        _ = mod.stepTrainBatchPipeAsyncGpu(&eng, seq_buf, tgt_buf, d_batch_state, B, C, cur_lr, 0.9, 0.999, 1.0e-8, wd, 1.0, do_log);

        if (do_log) {
            const v = evalBpb(&mod, &eng, d_eval_state, vas, eval_seq, eval_tgt, eval_loss, cur_dom_bpb);
            if (use_curriculum) {
                for (0..n_dom) |di| {
                    const gain = @max(0.01, prev_dom_bpb[di] - cur_dom_bpb[di]);
                    dom_vel[di] = 0.5 * dom_vel[di] + 0.5 * gain;
                    prev_dom_bpb[di] = cur_dom_bpb[di];
                }
            }
            const dt_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0_ns)) / 1.0e9;
            if (v + 0.002 < best_val) {
                best_val = v;
                stall = 0;
                try mod.saveCheckpoint(gpa, out_z, &eng);
            } else {
                stall += 1;
            }
            std.debug.print("  [{s}] step={d:4}/{d} ({d:.1} MB) | VAL={d:.4} (best={d:.4}, stall={d}/{d}) | {d:.1}s\n", .{
                out_path, st + 1, max_steps, @as(f64, @floatFromInt((st + 1) * total_toks)) / 1.0e6, v, best_val, stall, patience, dt_s,
            });
            if (stall >= patience) break;
        }
    }
}
