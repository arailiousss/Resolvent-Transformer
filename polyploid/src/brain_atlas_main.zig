const std = @import("std");
const cu = @import("cuda_sys.zig");
const mg = @import("model_gpu.zig");
const mslot = @import("mslot_model.zig");

const FILE = opaque {};
extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
extern "c" fn fread(ptr: *anyopaque, size: usize, nmemb: usize, stream: *FILE) usize;
extern "c" fn fclose(stream: *FILE) c_int;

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

fn evalSliceBpb(
    mod: *const mslot.MslotModel,
    eng: *mg.GpuEngineV6,
    d_eval_state: cu.CUdeviceptr,
    bytes: []const u8,
    seq_buf: []i16,
    tgt_buf: []i32,
    loss_buf: []f32,
) f64 {
    const inv_ln2: f64 = 1.4426950408889634;
    const n_tok: usize = ((bytes.len - 1) / 32) * 32;
    const chunk_c: usize = 512;
    cu.checkCu(cu.cuMemsetD32Async(d_eval_state, 0, @intCast(mod.stateFloatsPerBatch()), eng.stream), "atlas z st");
    var tot: f64 = 0.0;
    var off: usize = 0;
    while (off < n_tok) : (off += chunk_c) {
        const len = @min(chunk_c, n_tok - off);
        for (0..len) |i| {
            seq_buf[i] = @intCast(bytes[off + i]);
            tgt_buf[i] = @intCast(bytes[off + i + 1]);
        }
        mod.forwardBackwardBatchGpu(eng, seq_buf[0..len], tgt_buf[0..len], d_eval_state, 1, @intCast(len), false, loss_buf[0..len], null);
        for (loss_buf[0..len]) |lv| tot += @as(f64, lv);
    }
    return (tot / @as(f64, @floatFromInt(n_tok))) * inv_ln2;
}

const NicheInfo = struct {
    id: usize,
    domain: []const u8,
    modality: []const u8,
    path: []const u8,
    bpb: f64 = 0.0,
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var ckpt_path: []const u8 = "";
    var offset_mb: usize = 28;
    var va_len: usize = 4096;
    var use_fp8: bool = true;
    var skip_knockout: bool = false;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ckpt")) {
            ckpt_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--offset-mb")) {
            offset_mb = try std.fmt.parseInt(usize, args_it.next() orelse "28", 10);
        } else if (std.mem.eql(u8, arg, "--va-len")) {
            va_len = try std.fmt.parseInt(usize, args_it.next() orelse "4096", 10);
        } else if (std.mem.eql(u8, arg, "--bf16")) {
            use_fp8 = false;
        } else if (std.mem.eql(u8, arg, "--no-knockout")) {
            skip_knockout = true;
        }
    }
    if (ckpt_path.len == 0) {
        std.debug.print("Usage: resolvent-brain-atlas --ckpt <model.v6ckpt> [--offset-mb 28] [--va-len 4096] [--bf16] [--no-knockout]\n", .{});
        return;
    }

    // Load 64 niche manifest entries (slice 0 metadata)
    var niches: [64]NicheInfo = undefined;
    var n_loaded: usize = 0;
    const mf_buf = blk: {
        const mf = try std.Io.Dir.cwd().openFile(io, "eval_data/niche64_manifest.tsv", .{});
        defer mf.close(io);
        const st = try mf.stat(io);
        const buf = try gpa.alloc(u8, @intCast(st.size));
        var rb: [65536]u8 = undefined;
        var rdr = mf.reader(io, &rb);
        try rdr.interface.readSliceAll(buf);
        break :blk buf;
    };
    defer gpa.free(mf_buf);
    {
        var lines = std.mem.splitScalar(u8, mf_buf, '\n');
        _ = lines.next();
        while (lines.next()) |line| {
            if (line.len < 5) continue;
            var cols = std.mem.splitScalar(u8, line, '\t');
            const nid_s = cols.next() orelse continue;
            const si_s = cols.next() orelse continue;
            if (!std.mem.eql(u8, si_s, "0")) continue;
            const dom = cols.next() orelse continue;
            const mod_s = cols.next() orelse continue;
            _ = cols.next();
            _ = cols.next();
            const fp = cols.next() orelse continue;
            const nid = try std.fmt.parseInt(usize, nid_s, 10);
            if (nid < 64) {
                niches[nid] = .{ .id = nid, .domain = dom, .modality = mod_s, .path = fp };
                n_loaded += 1;
            }
        }
    }

    // Read fresh unseen validation slice per niche
    const slices = try gpa.alloc([]u8, 64);
    for (0..64) |nid| {
        const f = try std.Io.Dir.cwd().openFile(io, niches[nid].path, .{});
        defer f.close(io);
        const fst = try f.stat(io);
        const fsize: usize = @intCast(fst.size);
        const need = va_len + 1;
        const off_b: u64 = if (offset_mb > 0 and offset_mb * 1024 * 1024 + need <= fsize)
            @as(u64, offset_mb) * 1024 * 1024
        else
            0;
        slices[nid] = try gpa.alloc(u8, need);
        var rb: [65536]u8 = undefined;
        var rdr = f.reader(io, &rb);
        if (off_b > 0) try rdr.seekTo(off_b);
        try rdr.interface.readSliceAll(slices[nid]);
    }
    defer {
        for (0..64) |nid| gpa.free(slices[nid]);
        gpa.free(slices);
    }

    // Load checkpoint onto GPU (eval-only tight VRAM!)
    var in_z_buf: [512]u8 = @splat(0);
    @memcpy(in_z_buf[0..ckpt_path.len], ckpt_path);
    const ck = try readCkptHeaderAndWeights(gpa, @ptrCast(&in_z_buf));
    defer gpa.free(ck.W);

    const D = ck.hdr.D;
    const L = ck.hdr.L;
    const M = ck.hdr.M;
    const m_lay = mslot.MslotLayout.computeFull(D, L, M, null, true);
    if (m_lay.n_total != ck.hdr.n_total) return error.LayoutMismatch;

    const state_bytes_1: usize = @as(usize, L) * @as(usize, M) * @as(usize, D) * 4;
    const perm_bytes = m_lay.n_total * 14 + m_lay.resolventAdamState().n_floats * 4 + state_bytes_1 * 2 + @as(usize, D) * @as(usize, D) * 2 + 64 * 1024 * 1024;
    const work_bytes: usize = 6 * 1024 * 1024 * 1024;

    var eng = mg.GpuEngineV6.init(perm_bytes, work_bytes);
    defer eng.deinit();
    var mod = try mslot.MslotModel.initWithOptAndPk(&eng, gpa, D, L, M, 42, .muon, null);
    mod.quat_1d = true;
    mod.quat_2d = true;
    if (use_fp8 and D >= 256) mod.enableFp8(&eng);

    cu.checkCu(cu.cuMemcpyHtoD_v2(mod.d_W_f32, ck.W.ptr, ck.W.len * @sizeOf(f32)), "atlas up W");
    {
        var src = mod.d_W_f32;
        var dst = mod.d_W_bf16;
        var n_u32: u32 = @intCast(mod.layout.n_decay);
        var args = [_]*anyopaque{ @ptrCast(&src), @ptrCast(&dst), @ptrCast(&n_u32) };
        cu.checkCu(cu.cuLaunchKernel(eng.k.f32_to_bf16, (n_u32 + 255) / 256, 1, 1, 256, 1, 1, 0, eng.stream, &args, null), "atlas bf16");
        eng.sync();
    }

    const d_eval_state = eng.perm_arena.alloc(state_bytes_1);
    const wout_bf16_bytes: usize = @as(usize, D) * @as(usize, D) * @sizeOf(u16);
    const d_wout_bak = eng.perm_arena.alloc(wout_bf16_bytes);

    const seq_buf = try gpa.alloc(i16, va_len);
    defer gpa.free(seq_buf);
    const tgt_buf = try gpa.alloc(i32, va_len);
    defer gpa.free(tgt_buf);
    const loss_buf = try gpa.alloc(f32, va_len);
    defer gpa.free(loss_buf);

    std.debug.print("==============================================================================\n", .{});
    std.debug.print("RESOLVENT GPU CAUSAL BRAIN ATLAS ({s})\n", .{ckpt_path});
    std.debug.print("Arch: D={d} L={d} M={d} ({d:.2}M) | step={d} | eval=@{d}MB ({d} B/niche)\n", .{
        D, L, M, @as(f64, @floatFromInt(m_lay.n_total)) / 1.0e6, ck.hdr.opt_step, offset_mb, va_len,
    });
    std.debug.print("==============================================================================\n", .{});

    // MAP 1: Full 64-Domain Leaderboard
    var sum_all: f64 = 0.0;
    for (0..64) |nid| {
        niches[nid].bpb = evalSliceBpb(&mod, &eng, d_eval_state, slices[nid], seq_buf, tgt_buf, loss_buf);
        sum_all += niches[nid].bpb;
    }
    const mean_64 = sum_all / 64.0;
    var order: [64]usize = undefined;
    for (0..64) |i| order[i] = i;
    for (0..64) |i| {
        for (i + 1..64) |j| {
            if (niches[order[j]].bpb < niches[order[i]].bpb) {
                const tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
    }
    std.debug.print("\n[MAP 1] FULL 64-DOMAIN LEADERBOARD | 64-Domain Mean = {d:.4} BPB\n", .{mean_64});
    for (0..64) |rank| {
        const n = niches[order[rank]];
        std.debug.print("  #{d:2} | niche {d:2} ({s} / {s}) | BPB = {d:.4}\n", .{ rank + 1, n.id, n.domain, n.modality, n.bpb });
    }

    // Representative 4-family probe set (pick 4 diverse niches by rank quartiles: #0 sharpest code, #21 mid-low, #42 mid-high, #63 hardest prose/math)
    const probes = [4]usize{ order[0], order[21], order[42], order[63] };
    var base_p: [4]f64 = undefined;
    for (0..4) |pi| base_p[pi] = niches[probes[pi]].bpb;

    // MAP 2: Cumulative Depth Prefix Logit Lens (Exact Zero-Shot Early-Exit Profile at L/8..L)
    std.debug.print("\n[MAP 2] DEPTH PREFIX LOGIT LENS (Zero-Shot Frozen-State Early-Exit BPB)\n", .{});
    std.debug.print("  Probes: P0=n{d}({s}) | P1=n{d}({s}) | P2=n{d}({s}) | P3=n{d}({s})\n", .{
        probes[0], niches[probes[0]].domain, probes[1], niches[probes[1]].domain,
        probes[2], niches[probes[2]].domain, probes[3], niches[probes[3]].domain,
    });
    const n_steps_d: usize = @min(@as(usize, 8), @as(usize, L));
    const step_l: usize = @max(@as(usize, 1), @as(usize, L) / n_steps_d);
    const d_all_wout_bak = eng.work_arena.alloc(wout_bf16_bytes * @as(usize, L));
    for (0..@as(usize, L)) |li| {
        const w_ptr = mod.d_W_bf16 + m_lay.offWOut(li) * @sizeOf(u16);
        cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_all_wout_bak + li * wout_bf16_bytes, w_ptr, wout_bf16_bytes, eng.stream), "bak all wout");
    }
    eng.sync();
    var l_cut: usize = step_l;
    while (l_cut <= @as(usize, L)) : (l_cut += step_l) {
        // Restore 0..l_cut-1, zero l_cut..L-1
        for (0..@as(usize, L)) |li| {
            const dst = mod.d_W_bf16 + m_lay.offWOut(li) * @sizeOf(u16);
            if (li < l_cut) {
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(dst, d_all_wout_bak + li * wout_bf16_bytes, wout_bf16_bytes, eng.stream), "res wout");
            } else {
                cu.checkCu(cu.cuMemsetD32Async(dst, 0, @intCast(wout_bf16_bytes / 4), eng.stream), "z wout");
            }
        }
        eng.sync();
        var pb: [4]f64 = undefined;
        for (0..4) |pi| pb[pi] = evalSliceBpb(&mod, &eng, d_eval_state, slices[probes[pi]], seq_buf, tgt_buf, loss_buf);
        const avg_p = (pb[0] + pb[1] + pb[2] + pb[3]) * 0.25;
        std.debug.print("  Depth L0..L{d:2} ({d:3}%): P0={d:.4}  P1={d:.4}  P2={d:.4}  P3={d:.4} | Mean={d:.4}\n", .{
            l_cut - 1, (l_cut * 100) / @as(usize, L), pb[0], pb[1], pb[2], pb[3], avg_p,
        });
    }
    // Restore all W_out
    for (0..@as(usize, L)) |li| {
        const dst = mod.d_W_bf16 + m_lay.offWOut(li) * @sizeOf(u16);
        cu.checkCu(cu.cuMemcpyDtoDAsync_v2(dst, d_all_wout_bak + li * wout_bf16_bytes, wout_bf16_bytes, eng.stream), "res all wout");
    }
    eng.sync();

    // MAP 3: Causal Single-Layer Knockout Atlas (L0..L-1 x 4 Domain Probes)
    if (!skip_knockout) {
        std.debug.print("\n[MAP 3] CAUSAL SINGLE-LAYER KNOCKOUT ATLAS (Delta-BPB when W_out[l] = 0)\n", .{});
        for (0..@as(usize, L)) |li| {
            const dst = mod.d_W_bf16 + m_lay.offWOut(li) * @sizeOf(u16);
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_wout_bak, dst, wout_bf16_bytes, eng.stream), "bak 1");
            cu.checkCu(cu.cuMemsetD32Async(dst, 0, @intCast(wout_bf16_bytes / 4), eng.stream), "ko 1");
            eng.sync();
            var db: [4]f64 = undefined;
            for (0..4) |pi| {
                const v = evalSliceBpb(&mod, &eng, d_eval_state, slices[probes[pi]], seq_buf, tgt_buf, loss_buf);
                db[pi] = v - base_p[pi];
            }
            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(dst, d_wout_bak, wout_bf16_bytes, eng.stream), "res 1");
            eng.sync();
            const mean_d = (db[0] + db[1] + db[2] + db[3]) * 0.25;
            const kind: []const u8 = if ((li & 1) == 0) "q1d" else "q2d";
            std.debug.print("  L{d:2} ({s}): dP0={d:.4}  dP1={d:.4}  dP2={d:.4}  dP3={d:.4} | mean={d:.4}\n", .{
                li, kind, db[0], db[1], db[2], db[3], mean_d,
            });
        }
    }
}
