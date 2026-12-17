//! Zero-dependency `RTRANCKP` v2 checkpoint header & layout reader (`src/ckpt.zig`).
//! Reads `.v6ckpt` files produced by `Resolvent-Transformer` without duplicating training code.

const std = @import("std");

pub const MAGIC = "RTRANCKP";
pub const VERSION: u32 = 2;

pub const Header = extern struct {
    magic: [8]u8,
    version: u32,
    D: u32,
    L: u32,
    M: u32,
    opt_step: u64,
    n_total: u64,
};

pub const Layout = struct {
    D: u32,
    L: u32,
    M: u32,
    P: u32,
    n_total: u64,

    pub fn fromHeader(hdr: Header) !Layout {
        if (!std.mem.eql(u8, &hdr.magic, MAGIC)) return error.BadCheckpointMagic;
        if (hdr.version != VERSION) return error.UnsupportedCheckpointVersion;
        const p_tight: u32 = hdr.D + 2 * hdr.M + 16;
        return .{
            .D = hdr.D,
            .L = hdr.L,
            .M = hdr.M,
            .P = p_tight,
            .n_total = hdr.n_total,
        };
    }

    pub fn stateFloats(self: Layout) usize {
        return @as(usize, self.L) * @as(usize, self.M) * @as(usize, self.D);
    }
};

pub fn readHeader(io: std.Io, path: []const u8) !Header {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var hdr: Header = undefined;
    var r = file.reader(io, &.{});
    try r.interface.readSliceAll(std.mem.asBytes(&hdr));
    if (!std.mem.eql(u8, &hdr.magic, MAGIC)) return error.BadCheckpointMagic;
    if (hdr.version != VERSION) return error.UnsupportedCheckpointVersion;
    return hdr;
}

test "Header is exact 40 bytes" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Header));
}
