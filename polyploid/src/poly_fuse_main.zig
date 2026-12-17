//! Universal Zero-Magic-Number Haploid & Polyploid Checkpoint Fuser (`src/poly_fuse_main.zig`).
//!
//! Works at ANY scale (64xL2 -> 128xL4 -> 256xL8 -> 512xL16 -> 1024xL32 -> 2048xL64):
//!   resolvent-poly-fuse --haploid   <parent_a.v6ckpt> <parent_b.v6ckpt> <out.v6ckpt>
//!   resolvent-poly-fuse --polyploid <parent_a.v6ckpt> <parent_b.v6ckpt> <out.v6ckpt> [--seed N]
//!
//! Polyploid uses exact native 1/sqrt(2*L*D) residual init on fresh upper layers (0 magic numbers!).

const std = @import("std");
const hxh = @import("hxh_engine.zig");
const dev = @import("dev_ops.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    const mode = args_it.next() orelse {
        std.debug.print("Usage:\n  resolvent-poly-fuse <--haploid|--polyploid> <parent_a.v6ckpt> <parent_b.v6ckpt> <out.v6ckpt> [--seed N]\n  resolvent-poly-fuse --init-random <D> <L> <M> <out.v6ckpt> [--seed N]\n", .{});
        return;
    };
    if (std.mem.eql(u8, mode, "--init-random")) {
        const d = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        const l = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        const m = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        const path_out = args_it.next() orelse return error.MissingArg;
        var seed: u64 = 42;
        while (args_it.next()) |arg| {
            if (std.mem.eql(u8, arg, "--seed")) {
                seed = try std.fmt.parseInt(u64, args_it.next() orelse "42", 10);
            }
        }
        var dst = try hxh.HxhModel.initRandom(gpa, d, l, m, seed);
        defer dst.deinit(gpa);
        try dst.saveCkpt(io, path_out);
        std.debug.print("[INIT-RANDOM] D={d} L={d} M={d} seed={d} -> {s} ({d} params)\n", .{
            dst.D, dst.L, dst.M, seed, path_out, dst.W.len,
        });
        return;
    }
    const path_a = args_it.next() orelse return error.MissingArg;
    const path_b = args_it.next() orelse return error.MissingArg;
    const path_out = args_it.next() orelse return error.MissingArg;
    var seed: u64 = 1337;
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, args_it.next() orelse "1337", 10);
        }
    }

    var pa = try hxh.HxhModel.loadCkpt(gpa, io, path_a, true);
    defer pa.deinit(gpa);
    var pb = try hxh.HxhModel.loadCkpt(gpa, io, path_b, true);
    defer pb.deinit(gpa);

    if (std.mem.eql(u8, mode, "--haploid")) {
        var dst = try hxh.HxhModel.initRandom(gpa, pa.D, pa.L, pa.M, seed);
        defer dst.deinit(gpa);
        try dev.meiosisSplice(&pa, &pb, &dst, gpa);
        try dst.saveCkpt(io, path_out);
        std.debug.print("[HAPLOID] {s} (+) {s} -> {s} (D={d} L={d} M={d})\n", .{
            path_a, path_b, path_out, dst.D, dst.L, dst.M,
        });
    } else if (std.mem.eql(u8, mode, "--polyploid")) {
        const dst_d = 2 * pa.D;
        const dst_l = 2 * pa.L;
        const dst_m = 2 * pa.M;
        var dst = try hxh.HxhModel.initRandom(gpa, dst_d, dst_l, dst_m, seed);
        defer dst.deinit(gpa);
        // Zero-magic-number native 1/sqrt(2*L*D) on fresh upper layers (scale = 1.0)
        dev.polyploidFuse(&pa, &pb, &dst, 1.0);
        try dst.saveCkpt(io, path_out);
        std.debug.print("[POLYPLOID] {s} (+) {s} -> {s} (D={d} L={d} M={d}, {d} params)\n", .{
            path_a, path_b, path_out, dst.D, dst.L, dst.M, dst.W.len,
        });
    } else {
        std.debug.print("Unknown mode: {s}\n", .{mode});
    }
}
