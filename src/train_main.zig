//! Pure-Zig `7`-Line Living Resolvent Model + Softmax Cross-Entropy + `AdamW`
//! Exact-Minute `1962 -> 2026` `42`-Stream (`84`-Channel) Chronological Trainer
//! (`src/train_main.zig` -> `zig-out/bin/resolvent-train`).
//!
//! Zero Architectural Epicycles:
//!   - Forward: `7`-line 1D Living Resolvent (`h = (h + g^2 * u) / (1 + g^2)`), tied byte `E [256, D]`, zero-gamma `RMSNorm`.
//!   - Loss   : Standard Softmax Cross-Entropy (`BPB = -log2 P(next_byte)`).
//!   - Opt    : Standard Decoupled `AdamW` (`wd` on `2D` matrices, `0.0` on `1D` `b_g`).
//!   - Memory : `84` dedicated, never-corrupted `1D` living states (`42` streams x `{code, ml}`).
//!   - Eval   : Zero-Leakage `5`-Pillar Held-Out + `60`-Probe Receding-Horizon Future OOD (`1970s..2020s`).

const std = @import("std");
const mg = @import("model_gpu.zig");
const mslot = @import("mslot_model.zig");
const cu = mg.cu;

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fflush(stream: *std.c.FILE) c_int;
extern "c" fn fileno(stream: *std.c.FILE) c_int;
extern "c" fn fsync(fd: c_int) c_int;
extern "c" fn fclose(stream: *std.c.FILE) c_int;
extern "c" fn rename(oldpath: [*:0]const u8, newpath: [*:0]const u8) c_int;
extern "c" fn mkdir(path: [*:0]const u8, mode: u32) c_int;
extern "c" fn signal(sig: c_int, handler: *const fn (c_int) callconv(.c) void) ?*const fn (c_int) callconv(.c) void;

var g_stop_requested: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);

fn handleStopSignal(_: c_int) callconv(.c) void {
    g_stop_requested.store(true, .release);
}

const MAX_STREAMS: usize = 64;
const MAX_CHANNELS: usize = MAX_STREAMS * 2;
const MAX_EVAL_BATCH: usize = 32;
const MAX_LAUNCH_TOKENS: usize = 8192;

// =============================================================================
// 1. Read-Only POSIX `mmap` + Uncompressed `.npz` Minute-Timeline Loader
// =============================================================================

const MmapFile = struct {
    map: []align(4096) const u8,
    file_len: usize,

    fn openReadOnly(gpa: std.mem.Allocator, path: []const u8) !MmapFile {
        const path_z = try gpa.dupeSentinel(u8, path, 0);
        defer gpa.free(path_z);
        const fd = try std.posix.openatZ(std.posix.AT.FDCWD, path_z.ptr, .{ .ACCMODE = .RDONLY }, 0);
        defer _ = std.c.close(fd);
        const sz_i64 = std.c.lseek64(fd, 0, std.c.SEEK.END);
        if (sz_i64 <= 0) return error.EmptyFile;
        const file_len: usize = @intCast(sz_i64);
        const map = try std.posix.mmap(null, file_len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
        return .{ .map = map, .file_len = file_len };
    }

    fn deinit(self: *const MmapFile) void {
        std.posix.munmap(self.map);
    }

    fn slice(self: *const MmapFile) []const u8 {
        return self.map[0..self.file_len];
    }
};

const NpzTimeline = struct {
    u_mins: []i64,
    k_ends: []i64,
    m_ends: []i64,
    n_ticks: usize,

    fn deinit(self: *const NpzTimeline, gpa: std.mem.Allocator) void {
        gpa.free(self.u_mins);
        gpa.free(self.k_ends);
        gpa.free(self.m_ends);
    }

    fn parseNpyI64Alloc(gpa: std.mem.Allocator, raw_npy: []const u8) ![]i64 {
        if (raw_npy.len < 16 or !std.mem.eql(u8, raw_npy[0..6], "\x93NUMPY")) return error.BadNpyMagic;
        const ver_maj = raw_npy[6];
        var hdr_off: usize = 10;
        var hlen: usize = 0;
        if (ver_maj == 1) {
            hlen = std.mem.readInt(u16, raw_npy[8..10], .little);
            hdr_off = 10;
        } else {
            hlen = std.mem.readInt(u32, raw_npy[8..12], .little);
            hdr_off = 12;
        }
        const data_off = hdr_off + hlen;
        if (data_off > raw_npy.len) return error.TruncatedNpy;
        const payload = raw_npy[data_off..];
        if ((payload.len % 8) != 0) return error.UnalignedNpyLen;
        const n_i64 = payload.len / 8;
        const out = try gpa.alloc(i64, n_i64);
        @memcpy(std.mem.sliceAsBytes(out), payload);
        return out;
    }

    fn open(gpa: std.mem.Allocator, npz_path: []const u8) !NpzTimeline {
        const mm = try MmapFile.openReadOnly(gpa, npz_path);
        defer mm.deinit();
        const buf = mm.slice();
        var off: usize = 0;
        var u_opt: ?[]i64 = null;
        var k_opt: ?[]i64 = null;
        var m_opt: ?[]i64 = null;
        errdefer {
            if (u_opt) |s| gpa.free(s);
            if (k_opt) |s| gpa.free(s);
            if (m_opt) |s| gpa.free(s);
        }

        while (off + 30 <= buf.len) {
            const sig = std.mem.readInt(u32, buf[off..][0..4], .little);
            if (sig != 0x04034b50) break;
            const comp_method = std.mem.readInt(u16, buf[off + 8 ..][0..2], .little);
            const csize32 = std.mem.readInt(u32, buf[off + 18 ..][0..4], .little);
            const usize32 = std.mem.readInt(u32, buf[off + 22 ..][0..4], .little);
            const fname_len: usize = std.mem.readInt(u16, buf[off + 26 ..][0..2], .little);
            const extra_len: usize = std.mem.readInt(u16, buf[off + 28 ..][0..2], .little);
            const data_start = off + 30 + fname_len + extra_len;
            if (data_start > buf.len) return error.TruncatedZip;
            if (comp_method != 0) return error.CompressedNpzUnsupported;

            var comp_size: usize = csize32;
            if (csize32 == 0xFFFFFFFF or usize32 == 0xFFFFFFFF) {
                const extra = buf[off + 30 + fname_len .. data_start];
                var eo: usize = 0;
                while (eo + 4 <= extra.len) {
                    const eid = std.mem.readInt(u16, extra[eo..][0..2], .little);
                    const esz: usize = std.mem.readInt(u16, extra[eo + 2 ..][0..2], .little);
                    if (eo + 4 + esz > extra.len) break;
                    if (eid == 0x0001) {
                        var pos = eo + 4;
                        if (usize32 == 0xFFFFFFFF and pos + 8 <= eo + 4 + esz) pos += 8;
                        if (csize32 == 0xFFFFFFFF and pos + 8 <= eo + 4 + esz) {
                            comp_size = @intCast(std.mem.readInt(u64, extra[pos..][0..8], .little));
                        }
                        break;
                    }
                    eo += 4 + esz;
                }
            }
            if (data_start + comp_size > buf.len) return error.TruncatedZip;

            const fname = buf[off + 30 .. off + 30 + fname_len];
            const entry_bytes = buf[data_start .. data_start + comp_size];
            if (std.mem.eql(u8, fname, "unix_min.npy")) {
                u_opt = try parseNpyI64Alloc(gpa, entry_bytes);
            } else if (std.mem.eql(u8, fname, "k_end.npy")) {
                k_opt = try parseNpyI64Alloc(gpa, entry_bytes);
            } else if (std.mem.eql(u8, fname, "m_end.npy")) {
                m_opt = try parseNpyI64Alloc(gpa, entry_bytes);
            }
            off = data_start + comp_size;
        }

        const u_s = u_opt orelse return error.MissingUnixMin;
        const k_s = k_opt orelse return error.MissingKEnd;
        const m_s = m_opt orelse return error.MissingMEnd;
        if (u_s.len != k_s.len or u_s.len != m_s.len) return error.NpzTickMismatch;
        return .{ .u_mins = u_s, .k_ends = k_s, .m_ends = m_s, .n_ticks = u_s.len };
    }
};

fn formatUnixMinuteUtc(u_min: i64, out: *[16]u8) []const u8 {
    const z_days = @divFloor(u_min, 1440) + 719468;
    const min_of_day: u32 = @intCast(@mod(u_min, 1440));
    const hh = min_of_day / 60;
    const mm = min_of_day % 60;

    const era = @divFloor(if (z_days >= 0) z_days else z_days - 146096, 146097);
    const doe: u64 = @intCast(z_days - era * 146097);
    const yoe: u64 = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    var y: i64 = @as(i64, @intCast(yoe)) + era * 400;
    const doy: u64 = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const mp: u64 = (5 * doy + 2) / 153;
    const d: u32 = @intCast(doy - (153 * mp + 2) / 5 + 1);
    const m: u32 = @intCast(if (mp < 10) mp + 3 else mp - 9);
    if (m <= 2) y += 1;
    const yr: u32 = @intCast(@max(@as(i64, 0), y));
    return std.fmt.bufPrint(out, "{d:0>4}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2}", .{ yr, m, d, hh, mm }) catch "1970-01-01 00:00";
}

// =============================================================================
// 2. Exact-Minute `42`-Stream (`84`-Channel) Civilization Clock (`1962 -> 2026`)
// =============================================================================

const StreamChannel = struct {
    label: []u8,
    name_hash: u64,
    k_mm: MmapFile,
    m_mm: MmapFile,
    npz: NpzTimeline,

    t_ptr: usize = 0,
    k_avail: usize = 0,
    m_avail: usize = 0,
    k_cur: usize = 0,
    m_cur: usize = 0,
};

const CursorFileHeader = extern struct {
    magic: [8]u8 = .{ 'R', 'T', 'R', 'A', 'N', 'C', 'U', 'R' },
    version: u32 = 1,
    n_streams: u32,
    D: u32,
    L: u32,
    step: u64,
    u_cur: i64,
    has_u_cur: u32,
    tail_flushing: u32,
    tot_code_bytes: u64,
    tot_ml_bytes: u64,
};

const StreamCursorDisk = extern struct {
    name_hash: u64,
    t_ptr: u64,
    k_avail: u64,
    m_avail: u64,
    k_cur: u64,
    m_cur: u64,
};

const ReadyChan = struct {
    stream_idx: usize,
    is_ml: bool,
    chan_id: i32,
    rem_bytes: usize,
};

const ExactMinuteClock = struct {
    min_chunk: usize,
    streams: []StreamChannel,
    total_corpus_code_bytes: u64,
    total_corpus_ml_bytes: u64,

    u_cur: i64 = 0,
    has_u_cur: bool = false,
    tail_flushing: bool = false,

    step: u64 = 0,
    tot_code_bytes: u64 = 0,
    tot_ml_bytes: u64 = 0,

    fn initFromManifest(gpa: std.mem.Allocator, corpus_root: []const u8, min_chunk: usize) !ExactMinuteClock {
        const man_path = try std.fmt.allocPrint(gpa, "{s}/results/exhaustive_causal_era_v4_split_manifest.json", .{corpus_root});
        defer gpa.free(man_path);
        const man_mm = try MmapFile.openReadOnly(gpa, man_path);
        defer man_mm.deinit();

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, man_mm.slice(), .{});
        defer parsed.deinit();

        const streams_obj = parsed.value.object.get("streams").?.object;
        var list: std.ArrayListUnmanaged(StreamChannel) = .empty;
        errdefer {
            for (list.items) |*s| {
                gpa.free(s.label);
                s.k_mm.deinit();
                s.m_mm.deinit();
                s.npz.deinit(gpa);
            }
            list.deinit(gpa);
        }

        var sum_k: u64 = 0;
        var sum_m: u64 = 0;
        var it = streams_obj.iterator();
        while (it.next()) |entry| {
            const s_name = entry.key_ptr.*;
            const sm = entry.value_ptr.*.object;
            const code_p = sm.get("code_binary").?.string;
            const ml_p = sm.get("ml_binary").?.string;
            const npz_p = sm.get("minute_npz_path").?.string;

            const k_mm = try MmapFile.openReadOnly(gpa, code_p);
            errdefer k_mm.deinit();
            const m_mm = try MmapFile.openReadOnly(gpa, ml_p);
            errdefer m_mm.deinit();
            const npz = try NpzTimeline.open(gpa, npz_p);
            errdefer npz.deinit(gpa);

            sum_k += k_mm.file_len;
            sum_m += m_mm.file_len;
            try list.append(gpa, .{
                .label = try gpa.dupe(u8, s_name),
                .name_hash = std.hash.Wyhash.hash(0, s_name),
                .k_mm = k_mm,
                .m_mm = m_mm,
                .npz = npz,
            });
        }
        if (list.items.len == 0 or list.items.len > MAX_STREAMS) return error.InvalidStreamCount;

        // Sort streams lexicographically so channel IDs `0..2*N-1` are 100% deterministic across runs!
        std.mem.sort(StreamChannel, list.items, {}, struct {
            fn lessThan(_: void, a: StreamChannel, b: StreamChannel) bool {
                return std.mem.order(u8, a.label, b.label) == .lt;
            }
        }.lessThan);

        return .{
            .min_chunk = min_chunk,
            .streams = try list.toOwnedSlice(gpa),
            .total_corpus_code_bytes = sum_k,
            .total_corpus_ml_bytes = sum_m,
        };
    }

    fn deinit(self: *ExactMinuteClock, gpa: std.mem.Allocator) void {
        for (self.streams) |*s| {
            gpa.free(s.label);
            s.k_mm.deinit();
            s.m_mm.deinit();
            s.npz.deinit(gpa);
        }
        gpa.free(self.streams);
    }

    /// Advances `u_cur` ONLY when zero channels have a causal chunk ready at `u_cur`.
    /// Returns up to `max_lanes` ready channels `(stream_idx, is_ml)`.
    fn gatherReadyChannels(self: *ExactMinuteClock, out: []ReadyChan, max_lanes: usize) usize {
        const cap = @min(out.len, max_lanes);
        while (true) {
            var n_ready: usize = 0;
            const min_need: usize = if (self.tail_flushing) 2 else (self.min_chunk + 1);
            for (self.streams, 0..) |*s, idx| {
                if (s.k_avail >= s.k_cur + min_need) {
                    out[n_ready] = .{
                        .stream_idx = idx,
                        .is_ml = false,
                        .chan_id = @intCast(idx * 2),
                        .rem_bytes = s.k_avail - s.k_cur,
                    };
                    n_ready += 1;
                    if (n_ready == cap) return n_ready;
                }
                if (s.m_avail >= s.m_cur + min_need) {
                    out[n_ready] = .{
                        .stream_idx = idx,
                        .is_ml = true,
                        .chan_id = @intCast(idx * 2 + 1),
                        .rem_bytes = s.m_avail - s.m_cur,
                    };
                    n_ready += 1;
                    if (n_ready == cap) return n_ready;
                }
            }
            if (n_ready > 0 or self.tail_flushing) return n_ready;

            // Advance `u_cur` to earliest upcoming UTC minute across all 42 streams:
            const INF_MIN: i64 = @as(i64, 1) << 60;
            var next_u: i64 = INF_MIN;
            for (self.streams) |*s| {
                if (s.t_ptr < s.npz.n_ticks) {
                    const u = s.npz.u_mins[s.t_ptr];
                    if (u < next_u) next_u = u;
                }
            }
            if (next_u == INF_MIN) {
                self.tail_flushing = true;
                for (self.streams) |*s| {
                    s.k_avail = s.k_mm.file_len;
                    s.m_avail = s.m_mm.file_len;
                }
                continue;
            }
            self.u_cur = next_u;
            self.has_u_cur = true;
            for (self.streams) |*s| {
                if (s.t_ptr < s.npz.n_ticks and s.npz.u_mins[s.t_ptr] == next_u) {
                    while (s.t_ptr < s.npz.n_ticks and s.npz.u_mins[s.t_ptr] == next_u) : (s.t_ptr += 1) {}
                    const last_t = s.t_ptr - 1;
                    s.k_avail = @min(s.k_mm.file_len, @as(usize, @intCast(@max(@as(i64, 0), s.npz.k_ends[last_t]))));
                    s.m_avail = @min(s.m_mm.file_len, @as(usize, @intCast(@max(@as(i64, 0), s.npz.m_ends[last_t]))));
                }
            }
        }
    }

    fn saveCursorAtomic(self: *const ExactMinuteClock, D: u32, L: u32, dir_path: []const u8) !void {
        var tmp_buf: [512]u8 = undefined;
        var fin_buf: [512]u8 = undefined;
        const tmp_s = try std.fmt.bufPrint(&tmp_buf, "{s}/latest.cursor.bin.tmp\x00", .{dir_path});
        const fin_s = try std.fmt.bufPrint(&fin_buf, "{s}/latest.cursor.bin\x00", .{dir_path});
        const tmp_z: [*:0]const u8 = @ptrCast(tmp_s.ptr);
        const fin_z: [*:0]const u8 = @ptrCast(fin_s.ptr);

        const fp = fopen(tmp_z, "wb") orelse return error.CursorOpenFailed;
        const hdr = CursorFileHeader{
            .n_streams = @intCast(self.streams.len),
            .D = D,
            .L = L,
            .step = self.step,
            .u_cur = self.u_cur,
            .has_u_cur = if (self.has_u_cur) 1 else 0,
            .tail_flushing = if (self.tail_flushing) 1 else 0,
            .tot_code_bytes = self.tot_code_bytes,
            .tot_ml_bytes = self.tot_ml_bytes,
        };
        if (fwrite(@ptrCast(&hdr), 1, @sizeOf(CursorFileHeader), fp) != @sizeOf(CursorFileHeader)) {
            _ = fclose(fp);
            return error.CursorWriteFailed;
        }
        for (self.streams) |*s| {
            const sc = StreamCursorDisk{
                .name_hash = s.name_hash,
                .t_ptr = s.t_ptr,
                .k_avail = s.k_avail,
                .m_avail = s.m_avail,
                .k_cur = s.k_cur,
                .m_cur = s.m_cur,
            };
            if (fwrite(@ptrCast(&sc), 1, @sizeOf(StreamCursorDisk), fp) != @sizeOf(StreamCursorDisk)) {
                _ = fclose(fp);
                return error.CursorWriteFailed;
            }
        }
        _ = fflush(fp);
        _ = fsync(fileno(fp));
        _ = fclose(fp);
        if (rename(tmp_z, fin_z) != 0) return error.CursorRenameFailed;
    }

    fn loadCursor(self: *ExactMinuteClock, D: u32, L: u32, dir_path: []const u8) !void {
        var fin_buf: [512]u8 = undefined;
        const fin_s = try std.fmt.bufPrint(&fin_buf, "{s}/latest.cursor.bin\x00", .{dir_path});
        const fin_z: [*:0]const u8 = @ptrCast(fin_s.ptr);
        const fp = fopen(fin_z, "rb") orelse return error.CursorOpenFailed;
        defer _ = fclose(fp);

        var hdr: CursorFileHeader = undefined;
        if (fread(@ptrCast(&hdr), 1, @sizeOf(CursorFileHeader), fp) != @sizeOf(CursorFileHeader)) return error.CursorReadFailed;
        if (!std.mem.eql(u8, &hdr.magic, "RTRANCUR")) return error.BadCursorMagic;
        if (hdr.n_streams != self.streams.len or hdr.D != D or hdr.L != L) return error.CursorShapeMismatch;

        self.step = hdr.step;
        self.u_cur = hdr.u_cur;
        self.has_u_cur = hdr.has_u_cur != 0;
        self.tail_flushing = hdr.tail_flushing != 0;
        self.tot_code_bytes = hdr.tot_code_bytes;
        self.tot_ml_bytes = hdr.tot_ml_bytes;

        for (0..self.streams.len) |_| {
            var sc: StreamCursorDisk = undefined;
            if (fread(@ptrCast(&sc), 1, @sizeOf(StreamCursorDisk), fp) != @sizeOf(StreamCursorDisk)) return error.CursorReadFailed;
            var matched = false;
            for (self.streams) |*s| {
                if (s.name_hash == sc.name_hash) {
                    s.t_ptr = @intCast(sc.t_ptr);
                    s.k_avail = @intCast(sc.k_avail);
                    s.m_avail = @intCast(sc.m_avail);
                    s.k_cur = @intCast(sc.k_cur);
                    s.m_cur = @intCast(sc.m_cur);
                    matched = true;
                    break;
                }
            }
            if (!matched) return error.CursorStreamHashMismatch;
        }
    }
};

// =============================================================================
// 3. Zero-Leakage `5`-Pillar Held-Out + `60`-Probe Receding-Horizon Future OOD
// =============================================================================

const FivePillarEval = struct {
    pillars_bpb: [5]f64, // [val_mm, val_classics, ood_zig, ood_sqlite, era_rust]
    core4_bpb: f64,
    eval_ms: f64,
};

fn evaluateFivePillarsZeroLeakageGpu(
    eng: *mg.GpuEngineV6,
    model: anytype,
    eval_5pillar_u8: []const u8,
    C_eval: u32,
    bytes_per_split: usize,
) FivePillarEval {
    const t0 = mg.monotonicNowNs();
    const C: usize = C_eval;
    const use_bytes = @min(@as(usize, 250_000), @max(C + 1, bytes_per_split));
    const B_PIL: u32 = 5;
    std.debug.assert(C == 256);

    var seq_5: [5 * 256]i16 = undefined;
    var tgt_5: [5 * 256]i32 = undefined;
    var loss_5: [5 * 256]f32 = undefined;

    const mark = eng.work_arena.mark();
    defer eng.work_arena.resetTo(mark);

    const n_h = model.stateFloatsPerBatch() * @as(usize, B_PIL);
    const d_eval_h = eng.work_arena.alloc(n_h * @sizeOf(f32));
    model.forkLiveStateToEvalBatchGpu(eng, d_eval_h, B_PIL);

    var sum_nats: [5]f64 = @splat(0.0);
    var pos: usize = 0;
    var n_toks_per_split: usize = 0;

    while (pos + C + 1 <= use_bytes) : (pos += C) {
        for (0..5) |sp| {
            const raw = eval_5pillar_u8[sp * 250_000 .. sp * 250_000 + use_bytes];
            for (0..C) |t| {
                seq_5[sp * C + t] = raw[pos + t];
                tgt_5[sp * C + t] = raw[pos + t + 1];
            }
        }
        model.forwardBackwardBatchGpu(eng, &seq_5, &tgt_5, d_eval_h, B_PIL, C_eval, false, &loss_5, null);
        for (0..5) |sp| {
            var s: f64 = 0.0;
            for (0..C) |t| s += loss_5[sp * C + t];
            sum_nats[sp] += s;
        }
        n_toks_per_split += C;
    }

    var pillars: [5]f64 = @splat(0.0);
    var sum_c4: f64 = 0.0;
    const scale = mg.LOG2_E_F64 / @as(f64, @floatFromInt(@max(@as(usize, 1), n_toks_per_split)));
    for (0..5) |sp| {
        pillars[sp] = sum_nats[sp] * scale;
        if (sp < 4) sum_c4 += pillars[sp];
    }
    return .{
        .pillars_bpb = pillars,
        .core4_bpb = 0.25 * sum_c4,
        .eval_ms = @as(f64, @floatFromInt(mg.monotonicNowNs() - t0)) * 1.0e-6,
    };
}

const NUM_OOD_DECADES: usize = 6;
const DECADE_LABELS = [NUM_OOD_DECADES][]const u8{ "70s", "80s", "90s", "00s", "10s", "20s" };
const SUBBINS_PER_DECADE: usize = 20;
const MAX_CANDS_PER_STREAM_BIN: usize = 3;
const NEAR_5YR_MINS: i64 = 2_629_800;

const DECADE_U_BOUNDS = [NUM_OOD_DECADES + 1]i64{
    0,
    5_258_880,
    10_519_200,
    15_778_080,
    21_038_400,
    26_297_280,
    31_557_600,
};

const FutureOodProbe = struct {
    stream_idx: usize,
    stream_lex_rank: usize,
    is_ml: bool,
    decade_idx: u8,
    birth_u_min: i64,
    byte_off: usize,
};

const RecedingHorizonOodEval = struct {
    total_probes: usize = 0,
    active_probes: usize = 0,
    retired_probes: usize = 0,
    active_code_probes: usize = 0,
    active_ml_probes: usize = 0,
    near_5yr_probes: usize = 0,
    all_future_bpb: f64 = 0.0,
    future_code_bpb: f64 = 0.0,
    future_ml_bpb: f64 = 0.0,
    near_5yr_bpb: f64 = 0.0,
    dec_bpb: [NUM_OOD_DECADES]f64 = @splat(0.0),
    dec_n: [NUM_OOD_DECADES]usize = @splat(0),
    eval_ms: f64 = 0.0,
};

const RecedingHorizonOodRuler = struct {
    probes: []FutureOodProbe,
    chunks_per_probe: usize,
    probe_bytes: usize,
    seq_batch: []i16,
    tgt_batch: []i32,
    loss_batch: []f32,

    fn decadeAndSubbin(u_min: i64) ?struct { dec: usize, sub: usize } {
        if (u_min < DECADE_U_BOUNDS[0] or u_min >= DECADE_U_BOUNDS[NUM_OOD_DECADES]) return null;
        for (0..NUM_OOD_DECADES) |d| {
            const u_lo = DECADE_U_BOUNDS[d];
            const u_hi = DECADE_U_BOUNDS[d + 1];
            if (u_min >= u_lo and u_min < u_hi) {
                const span = u_hi - u_lo;
                const sub: usize = @min(SUBBINS_PER_DECADE - 1, @as(usize, @intCast(@divFloor((u_min - u_lo) * @as(i64, SUBBINS_PER_DECADE), span))));
                return .{ .dec = d, .sub = sub };
            }
        }
        return null;
    }

    fn initFromClock(
        gpa: std.mem.Allocator,
        clock: *const ExactMinuteClock,
        C_eval: u32,
        chunks_per_probe: usize,
        sub_stride: usize,
    ) !RecedingHorizonOodRuler {
        const eff_stride: usize = @max(@as(usize, 1), @min(SUBBINS_PER_DECADE, sub_stride));
        const n_streams = clock.streams.len;
        const probe_bytes = chunks_per_probe * @as(usize, C_eval);
        const TOTAL_BINS = NUM_OOD_DECADES * SUBBINS_PER_DECADE;

        const BinSlot = struct {
            cands: [MAX_CANDS_PER_STREAM_BIN]FutureOodProbe = undefined,
            used: [MAX_CANDS_PER_STREAM_BIN]bool = @splat(false),
            len: usize = 0,
        };

        var probes_list: std.ArrayListUnmanaged(FutureOodProbe) = .empty;
        errdefer probes_list.deinit(gpa);

        const slots = try gpa.alloc(BinSlot, n_streams * TOTAL_BINS);
        defer gpa.free(slots);
        var bin_counts: [TOTAL_BINS]usize = undefined;
        var bin_seen: [TOTAL_BINS]usize = undefined;

        for ([_]bool{ false, true }) |is_ml| {
            @memset(slots, BinSlot{});
            // Note: `clock.streams` is already sorted lexicographically by `label`!
            for (clock.streams, 0..) |*s, lex_rank| {
                const mm_len = if (is_ml) s.m_mm.file_len else s.k_mm.file_len;
                if (mm_len < probe_bytes + 1) continue;
                const ends = if (is_ml) s.npz.m_ends else s.npz.k_ends;

                @memset(&bin_counts, 0);
                var last_end_off: usize = 0;
                for (0..s.npz.n_ticks) |t| {
                    const u = s.npz.u_mins[t];
                    if (t > 0 and s.npz.u_mins[t - 1] == u) continue;
                    const ds = decadeAndSubbin(u) orelse continue;
                    const prev_i64: i64 = if (t == 0) 0 else ends[t - 1];
                    const cur_i64: i64 = ends[t];
                    if (cur_i64 <= prev_i64 or prev_i64 < 0) continue;
                    const byte_off: usize = @intCast(prev_i64);
                    if (byte_off < last_end_off) continue;
                    if (byte_off + probe_bytes + 1 > mm_len) break;
                    last_end_off = byte_off + probe_bytes + 1;
                    bin_counts[ds.dec * SUBBINS_PER_DECADE + ds.sub] += 1;
                }

                @memset(&bin_seen, 0);
                last_end_off = 0;
                for (0..s.npz.n_ticks) |t| {
                    const u = s.npz.u_mins[t];
                    if (t > 0 and s.npz.u_mins[t - 1] == u) continue;
                    const ds = decadeAndSubbin(u) orelse continue;
                    const prev_i64: i64 = if (t == 0) 0 else ends[t - 1];
                    const cur_i64: i64 = ends[t];
                    if (cur_i64 <= prev_i64 or prev_i64 < 0) continue;
                    const byte_off: usize = @intCast(prev_i64);
                    if (byte_off < last_end_off) continue;
                    if (byte_off + probe_bytes + 1 > mm_len) break;
                    last_end_off = byte_off + probe_bytes + 1;

                    const gbin = ds.dec * SUBBINS_PER_DECADE + ds.sub;
                    const tot_in_bin = bin_counts[gbin];
                    const seen_idx = bin_seen[gbin];
                    bin_seen[gbin] += 1;

                    const k_keep = @min(MAX_CANDS_PER_STREAM_BIN, tot_in_bin);
                    const slot = &slots[lex_rank * TOTAL_BINS + gbin];
                    if (slot.len < k_keep) {
                        const target_idx = (slot.len * tot_in_bin) / k_keep;
                        if (seen_idx == target_idx) {
                            slot.cands[slot.len] = .{
                                .stream_idx = lex_rank,
                                .stream_lex_rank = lex_rank,
                                .is_ml = is_ml,
                                .decade_idx = @intCast(ds.dec),
                                .birth_u_min = u,
                                .byte_off = byte_off,
                            };
                            slot.len += 1;
                        }
                    }
                }
            }

            var rem_cands: std.ArrayListUnmanaged(FutureOodProbe) = .empty;
            defer rem_cands.deinit(gpa);

            for (0..NUM_OOD_DECADES) |d| {
                const dec_start = probes_list.items.len;
                var picked_in_dec: usize = 0;
                var stream_rr: usize = (d * 7 + @as(usize, @intFromBool(is_ml)) * 3) % @max(@as(usize, 1), n_streams);

                for (0..SUBBINS_PER_DECADE) |sub| {
                    const gbin = d * SUBBINS_PER_DECADE + sub;
                    var off: usize = 0;
                    while (off < n_streams) : (off += 1) {
                        const lr = (stream_rr + off) % n_streams;
                        const slot = &slots[lr * TOTAL_BINS + gbin];
                        if (slot.len > 0 and !slot.used[0]) {
                            slot.used[0] = true;
                            try probes_list.append(gpa, slot.cands[0]);
                            picked_in_dec += 1;
                            stream_rr = (lr + 1) % n_streams;
                            break;
                        }
                    }
                }

                if (picked_in_dec < SUBBINS_PER_DECADE) {
                    rem_cands.clearRetainingCapacity();
                    for (0..SUBBINS_PER_DECADE) |sub| {
                        const gbin = d * SUBBINS_PER_DECADE + sub;
                        for (0..n_streams) |lr| {
                            const slot = &slots[lr * TOTAL_BINS + gbin];
                            for (0..slot.len) |ci| {
                                if (!slot.used[ci]) try rem_cands.append(gpa, slot.cands[ci]);
                            }
                        }
                    }
                    std.mem.sort(FutureOodProbe, rem_cands.items, {}, struct {
                        fn lessThan(_: void, a: FutureOodProbe, b: FutureOodProbe) bool {
                            if (a.birth_u_min != b.birth_u_min) return a.birth_u_min < b.birth_u_min;
                            if (a.stream_lex_rank != b.stream_lex_rank) return a.stream_lex_rank < b.stream_lex_rank;
                            return a.byte_off < b.byte_off;
                        }
                    }.lessThan);
                    const need = @min(SUBBINS_PER_DECADE - picked_in_dec, rem_cands.items.len);
                    for (0..need) |ki| {
                        try probes_list.append(gpa, rem_cands.items[(ki * rem_cands.items.len) / need]);
                    }
                }

                if (eff_stride > 1 and probes_list.items.len > dec_start) {
                    const dec_slice = probes_list.items[dec_start..];
                    std.mem.sort(FutureOodProbe, dec_slice, {}, struct {
                        fn lessThan(_: void, a: FutureOodProbe, b: FutureOodProbe) bool {
                            if (a.birth_u_min != b.birth_u_min) return a.birth_u_min < b.birth_u_min;
                            if (a.stream_lex_rank != b.stream_lex_rank) return a.stream_lex_rank < b.stream_lex_rank;
                            return a.byte_off < b.byte_off;
                        }
                    }.lessThan);
                    const dec_len = dec_slice.len;
                    const n_keep = @max(@as(usize, 1), dec_len / eff_stride);
                    const pick_off: usize = if (is_ml) (eff_stride / 2) else ((eff_stride - 1) / 2);
                    for (0..n_keep) |ki| {
                        dec_slice[ki] = dec_slice[@min(dec_len - 1, ki * eff_stride + pick_off)];
                    }
                    probes_list.shrinkRetainingCapacity(dec_start + n_keep);
                }
            }
        }

        std.mem.sort(FutureOodProbe, probes_list.items, {}, struct {
            fn lessThan(_: void, a: FutureOodProbe, b: FutureOodProbe) bool {
                if (a.birth_u_min != b.birth_u_min) return a.birth_u_min < b.birth_u_min;
                if (a.stream_lex_rank != b.stream_lex_rank) return a.stream_lex_rank < b.stream_lex_rank;
                if (a.is_ml != b.is_ml) return !a.is_ml;
                return a.byte_off < b.byte_off;
            }
        }.lessThan);

        const max_toks = MAX_EVAL_BATCH * @as(usize, C_eval);
        return .{
            .probes = try probes_list.toOwnedSlice(gpa),
            .chunks_per_probe = chunks_per_probe,
            .probe_bytes = probe_bytes,
            .seq_batch = try gpa.alloc(i16, max_toks),
            .tgt_batch = try gpa.alloc(i32, max_toks),
            .loss_batch = try gpa.alloc(f32, max_toks),
        };
    }

    fn deinit(self: *RecedingHorizonOodRuler, gpa: std.mem.Allocator) void {
        gpa.free(self.probes);
        gpa.free(self.seq_batch);
        gpa.free(self.tgt_batch);
        gpa.free(self.loss_batch);
    }

    inline fn isProbeStrictlyFuture(p: FutureOodProbe, clock: *const ExactMinuteClock) bool {
        if (clock.tail_flushing) return false;
        const s = &clock.streams[p.stream_idx];
        const avail = if (p.is_ml) s.m_avail else s.k_avail;
        if (avail > p.byte_off) return false;
        if (clock.has_u_cur and clock.u_cur >= p.birth_u_min) return false;
        return true;
    }

    fn evaluateZeroLeakageGpu(
        self: *RecedingHorizonOodRuler,
        eng: *mg.GpuEngineV6,
        model: anytype,
        clock: *const ExactMinuteClock,
        C_eval: u32,
    ) RecedingHorizonOodEval {
        const t0 = mg.monotonicNowNs();
        const C: usize = C_eval;

        var active_indices: [512]usize = undefined;
        var n_active: usize = 0;
        for (self.probes, 0..) |p, idx| {
            if (isProbeStrictlyFuture(p, clock)) {
                active_indices[n_active] = idx;
                n_active += 1;
            }
        }

        var out = RecedingHorizonOodEval{
            .total_probes = self.probes.len,
            .active_probes = n_active,
            .retired_probes = self.probes.len - n_active,
        };
        if (n_active == 0) {
            out.eval_ms = @as(f64, @floatFromInt(mg.monotonicNowNs() - t0)) * 1.0e-6;
            return out;
        }

        const near_origin_u: i64 = if (clock.has_u_cur) clock.u_cur else self.probes[active_indices[0]].birth_u_min;
        const near_cutoff_u: i64 = near_origin_u + NEAR_5YR_MINS;

        var sum_all: f64 = 0.0;
        var sum_code: f64 = 0.0;
        var sum_ml: f64 = 0.0;
        var sum_near5: f64 = 0.0;
        var sum_dec: [NUM_OOD_DECADES]f64 = @splat(0.0);

        const eval_batch_cap: usize = if (model.stateFloatsPerBatch() > 4 * 1024 * 1024) 4 else MAX_EVAL_BATCH;
        var base: usize = 0;
        while (base < n_active) : (base += eval_batch_cap) {
            const b_cur: usize = @min(eval_batch_cap, n_active - base);
            const b_u32: u32 = @intCast(b_cur);
            const t_cur = b_cur * C;

            const mark = eng.work_arena.mark();
            defer eng.work_arena.resetTo(mark);

            const n_h = model.stateFloatsPerBatch() * b_cur;
            const d_eval_h = eng.work_arena.alloc(n_h * @sizeOf(f32));
            model.forkLiveStateToEvalBatchGpu(eng, d_eval_h, b_u32);

            var lane_nats: [MAX_EVAL_BATCH]f64 = @splat(0.0);
            for (0..self.chunks_per_probe) |ch| {
                const ch_off = ch * C;
                for (0..b_cur) |b| {
                    const p = self.probes[active_indices[base + b]];
                    const s = &clock.streams[p.stream_idx];
                    const sl = if (p.is_ml) s.m_mm.slice() else s.k_mm.slice();
                    const p0 = p.byte_off + ch_off;
                    for (0..C) |t| {
                        self.seq_batch[b * C + t] = sl[p0 + t];
                        self.tgt_batch[b * C + t] = sl[p0 + t + 1];
                    }
                }
                model.forwardBackwardBatchGpu(
                    eng,
                    self.seq_batch[0..t_cur],
                    self.tgt_batch[0..t_cur],
                    d_eval_h,
                    b_u32,
                    C_eval,
                    false,
                    self.loss_batch[0..t_cur],
                    null,
                );
                for (0..b_cur) |b| {
                    var s_n: f64 = 0.0;
                    for (0..C) |t| s_n += self.loss_batch[b * C + t];
                    lane_nats[b] += s_n;
                }
            }

            const scale_bpb = mg.LOG2_E_F64 / @as(f64, @floatFromInt(self.probe_bytes));
            for (0..b_cur) |b| {
                const p = self.probes[active_indices[base + b]];
                const pbpb = lane_nats[b] * scale_bpb;
                sum_all += pbpb;
                if (p.is_ml) {
                    sum_ml += pbpb;
                    out.active_ml_probes += 1;
                } else {
                    sum_code += pbpb;
                    out.active_code_probes += 1;
                }
                if (p.birth_u_min <= near_cutoff_u) {
                    sum_near5 += pbpb;
                    out.near_5yr_probes += 1;
                }
                sum_dec[p.decade_idx] += pbpb;
                out.dec_n[p.decade_idx] += 1;
            }
        }

        out.all_future_bpb = sum_all / @as(f64, @floatFromInt(n_active));
        if (out.active_code_probes > 0) out.future_code_bpb = sum_code / @as(f64, @floatFromInt(out.active_code_probes));
        if (out.active_ml_probes > 0) out.future_ml_bpb = sum_ml / @as(f64, @floatFromInt(out.active_ml_probes));
        if (out.near_5yr_probes > 0) out.near_5yr_bpb = sum_near5 / @as(f64, @floatFromInt(out.near_5yr_probes));
        for (0..NUM_OOD_DECADES) |d| {
            if (out.dec_n[d] > 0) out.dec_bpb[d] = sum_dec[d] / @as(f64, @floatFromInt(out.dec_n[d]));
        }
        out.eval_ms = @as(f64, @floatFromInt(mg.monotonicNowNs() - t0)) * 1.0e-6;
        return out;
    }
};

fn printRecedingHorizonOodSummary(step: u64, clock: *const ExactMinuteClock, f_ev: RecedingHorizonOodEval) void {
    var dec_bufs: [NUM_OOD_DECADES][28]u8 = undefined;
    var dec_strs: [NUM_OOD_DECADES][]const u8 = undefined;
    for (0..NUM_OOD_DECADES) |d| {
        if (f_ev.dec_n[d] > 0) {
            dec_strs[d] = std.fmt.bufPrint(&dec_bufs[d], "{s}={d:.4}({d})", .{ DECADE_LABELS[d], f_ev.dec_bpb[d], f_ev.dec_n[d] }) catch "err";
        } else {
            dec_strs[d] = std.fmt.bufPrint(&dec_bufs[d], "{s}=done(0)", .{DECADE_LABELS[d]}) catch "done";
        }
    }
    var utc_b: [16]u8 = undefined;
    const utc_s = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &utc_b) else "birth";
    std.debug.print(
        "[FUTURE-OOD step={d}] UTC={s} (u={d}) | AllFuture={d:.4} BPB ({d}/{d} active, {d} retired | Code={d:.4}[{d}] ML={d:.4}[{d}]) | Near5y={d:.4}({d}) | {s} {s} {s} {s} {s} {s} ({d:.1} ms)\n",
        .{
            step,
            utc_s,
            if (clock.has_u_cur) clock.u_cur else @as(i64, -1),
            f_ev.all_future_bpb,
            f_ev.active_probes,
            f_ev.total_probes,
            f_ev.retired_probes,
            f_ev.future_code_bpb,
            f_ev.active_code_probes,
            f_ev.future_ml_bpb,
            f_ev.active_ml_probes,
            f_ev.near_5yr_bpb,
            f_ev.near_5yr_probes,
            dec_strs[0],
            dec_strs[1],
            dec_strs[2],
            dec_strs[3],
            dec_strs[4],
            dec_strs[5],
            f_ev.eval_ms,
        },
    );
}

// =============================================================================
// 4. Atomic Checkpoint & JSONL Telemetry
// =============================================================================

/// Sidecar `optimizer.txt` so a run can never silently resume under a different optimizer.
/// Missing tag on resume means a pre-existing AdamW run.
fn checkOrWriteOptimizerTag(ckpt_dir: []const u8, opt_kind: mg.OptKind, resume_ckpt: bool, eval_only: bool) !void {
    var pbuf: [512]u8 = undefined;
    const ps = try std.fmt.bufPrint(&pbuf, "{s}/optimizer.txt\x00", .{ckpt_dir});
    const pz: [*:0]const u8 = @ptrCast(ps.ptr);
    if (fopen(pz, "rb")) |fp| {
        defer _ = fclose(fp);
        var buf: [32]u8 = undefined;
        const n = fread(&buf, 1, buf.len, fp);
        const tag = std.mem.trim(u8, buf[0..n], " \r\n\t");
        const on_disk = std.meta.stringToEnum(mg.OptKind, tag) orelse return error.BadOptimizerTag;
        if (on_disk != opt_kind) {
            std.debug.print("[OPTIMIZER MISMATCH] {s} was trained with '{s}' but --optimizer is '{s}'\n", .{ ckpt_dir, tag, @tagName(opt_kind) });
            return error.OptimizerMismatch;
        }
        return;
    }
    if (resume_ckpt) {
        if (opt_kind != .adamw) {
            std.debug.print("[OPTIMIZER MISMATCH] {s} has no optimizer.txt (legacy AdamW run) but --optimizer is '{s}'\n", .{ ckpt_dir, @tagName(opt_kind) });
            return error.OptimizerMismatch;
        }
        return;
    }
    if (eval_only) return;
    const fp = fopen(pz, "wb") orelse return error.OptimizerTagWriteFailed;
    defer _ = fclose(fp);
    const name = @tagName(opt_kind);
    _ = fwrite(name.ptr, 1, name.len, fp);
    _ = fwrite("\n", 1, 1, fp);
}

fn ensureDirExists(path: []const u8) !void {
    var buf: [512]u8 = undefined;
    if (path.len + 1 > buf.len) return error.PathTooLong;
    var i: usize = 1;
    while (i <= path.len) : (i += 1) {
        if (i == path.len or path[i] == '/') {
            @memcpy(buf[0..i], path[0..i]);
            buf[i] = 0;
            const pz: [*:0]const u8 = @ptrCast(buf[0..i :0].ptr);
            _ = mkdir(pz, 0o755);
        }
    }
}

fn saveFullCheckpointAtomic(
    gpa: std.mem.Allocator,
    ckpt_dir: []const u8,
    eng: *const mg.GpuEngineV6,
    model: anytype,
    clock: *const ExactMinuteClock,
) !void {
    try ensureDirExists(ckpt_dir);
    var tmp_p: [512]u8 = undefined;
    var fin_p: [512]u8 = undefined;
    const tmp_s = try std.fmt.bufPrint(&tmp_p, "{s}/latest.v6ckpt.tmp\x00", .{ckpt_dir});
    const fin_s = try std.fmt.bufPrint(&fin_p, "{s}/latest.v6ckpt\x00", .{ckpt_dir});
    const tmp_z: [*:0]const u8 = @ptrCast(tmp_s.ptr);
    const fin_z: [*:0]const u8 = @ptrCast(fin_s.ptr);

    try model.saveCheckpoint(gpa, tmp_z, eng);
    if (rename(tmp_z, fin_z) != 0) return error.CkptRenameFailed;
    try clock.saveCursorAtomic(model.layout.D, model.layout.L, ckpt_dir);
}

fn appendJsonlFile(ckpt_dir: []const u8, filename: []const u8, line: []const u8) void {
    var pbuf: [512]u8 = undefined;
    const ps = std.fmt.bufPrint(&pbuf, "{s}/{s}\x00", .{ ckpt_dir, filename }) catch return;
    const pz: [*:0]const u8 = @ptrCast(ps.ptr);
    if (fopen(pz, "ab")) |fp| {
        _ = fwrite(line.ptr, 1, line.len, fp);
        _ = fflush(fp);
        _ = fclose(fp);
    }
}

fn appendEvalJsonlLog(
    ckpt_dir: []const u8,
    clock: *const ExactMinuteClock,
    utc_s: []const u8,
    ev: FivePillarEval,
    f_ev: RecedingHorizonOodEval,
) void {
    var lbuf: [2048]u8 = undefined;
    const tot_mb = @as(f64, @floatFromInt(clock.tot_code_bytes + clock.tot_ml_bytes)) / 1.0e6;
    const line = std.fmt.bufPrint(
        &lbuf,
        "{{\"step\":{d},\"utc\":\"{s}\",\"u_min\":{d},\"tot_mb\":{d:.3},\"core4_bpb\":{d:.4}," ++
            "\"val_mm\":{d:.4},\"val_classics\":{d:.4},\"ood_zig\":{d:.4},\"ood_sqlite\":{d:.4},\"era_rust\":{d:.4}," ++
            "\"future_ood_bpb\":{d:.4},\"future_active\":{d},\"future_retired\":{d}," ++
            "\"future_code_bpb\":{d:.4},\"future_ml_bpb\":{d:.4},\"near_5yr_bpb\":{d:.4}," ++
            "\"dec_70s\":{d:.4},\"dec_80s\":{d:.4},\"dec_90s\":{d:.4},\"dec_00s\":{d:.4},\"dec_10s\":{d:.4},\"dec_20s\":{d:.4}}}\n",
        .{
            clock.step,
            utc_s,
            if (clock.has_u_cur) clock.u_cur else @as(i64, -1),
            tot_mb,
            ev.core4_bpb,
            ev.pillars_bpb[0],
            ev.pillars_bpb[1],
            ev.pillars_bpb[2],
            ev.pillars_bpb[3],
            ev.pillars_bpb[4],
            f_ev.all_future_bpb,
            f_ev.active_probes,
            f_ev.retired_probes,
            f_ev.future_code_bpb,
            f_ev.future_ml_bpb,
            f_ev.near_5yr_bpb,
            f_ev.dec_bpb[0],
            f_ev.dec_bpb[1],
            f_ev.dec_bpb[2],
            f_ev.dec_bpb[3],
            f_ev.dec_bpb[4],
            f_ev.dec_bpb[5],
        },
    ) catch return;
    appendJsonlFile(ckpt_dir, "eval_history.jsonl", line);
}

// =============================================================================
// 5. Main Entry Point
// =============================================================================

pub fn main(init: std.process.Init) !void {
    var gpa_impl: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa_impl.deinit();
    const gpa = gpa_impl.allocator();

    _ = signal(2, handleStopSignal); // SIGINT
    _ = signal(15, handleStopSignal); // SIGTERM

    var D: u32 = 256;
    var L: u32 = 2;
    var min_chunk: usize = 256;
    var max_c: usize = 4096;
    var batch_bytes: usize = 4096;
    var max_lanes: usize = 1;
    var lr: f32 = 1.0e-3;
    var wd: f32 = 0.01;
    var grad_clip: f32 = 1.0;
    var warmup_steps: u64 = 200;
    var opt_kind: mg.OptKind = .adamw;
    var grad_clip_set = false;
    var warmup_set = false;
    var seed: u64 = 0x2026_0256_0002;

    var corpus_root: []const u8 = "data/corpus";
    var eval_bin_path: []const u8 = "data/eval_5pillar_250k.bin";
    var ckpt_dir: []const u8 = "checkpoints/v6_d256_l2_1state_chronicle";
    var resume_ckpt = false;
    var eval_only = false;

    var log_every: u64 = 250;
    var eval_every: u64 = 2500;
    var save_every: u64 = 2500;
    var eval_bytes_per_split: usize = 16_384;
    var ood_chunks_per_probe: usize = 8;
    var ood_sub_stride: usize = 4;
    var max_steps: u64 = 0;
    var max_wall_secs: f64 = 0.0;
    var alt_m: u32 = 0;
    var pk_layer: ?u32 = null;
    var complex_1d = false;
    var quat_1d = false;
    var complex_2d = false;
    var quat_2d = false;
    var dendritic = false;
    var use_fp8 = false;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--d")) {
            D = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--l")) {
            L = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--c")) {
            min_chunk = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--max-c")) {
            max_c = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--batch-bytes")) {
            batch_bytes = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--max-lanes")) {
            max_lanes = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            lr = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            wd = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            grad_clip = try std.fmt.parseFloat(f32, args_it.next() orelse return error.MissingArg);
            grad_clip_set = true;
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            warmup_steps = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 10);
            warmup_set = true;
        } else if (std.mem.eql(u8, arg, "--optimizer")) {
            const name = args_it.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, name, "adamw")) {
                opt_kind = .adamw;
            } else if (std.mem.eql(u8, name, "resolvent-adam") or std.mem.eql(u8, name, "resolvent_adam")) {
                opt_kind = .resolvent_adam;
            } else if (std.mem.eql(u8, name, "muon") or std.mem.eql(u8, name, "resolvent-muon") or std.mem.eql(u8, name, "resolvent_muon")) {
                opt_kind = .muon;
            } else {
                return error.UnknownOptimizer;
            }
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 0);
        } else if (std.mem.eql(u8, arg, "--corpus-root")) {
            corpus_root = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--eval-bin")) {
            eval_bin_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--ckpt-dir")) {
            ckpt_dir = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--resume")) {
            resume_ckpt = true;
        } else if (std.mem.eql(u8, arg, "--eval-only")) {
            eval_only = true;
            resume_ckpt = true;
        } else if (std.mem.eql(u8, arg, "--log-every")) {
            log_every = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            eval_every = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--save-every")) {
            save_every = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--eval-bytes")) {
            eval_bytes_per_split = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--ood-chunks")) {
            ood_chunks_per_probe = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--ood-stride")) {
            ood_sub_stride = try std.fmt.parseInt(usize, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--max-steps")) {
            max_steps = try std.fmt.parseInt(u64, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--max-wall-secs")) {
            max_wall_secs = try std.fmt.parseFloat(f64, args_it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--alt-m")) {
            alt_m = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--pk-layer")) {
            pk_layer = try std.fmt.parseInt(u32, args_it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--complex-1d")) {
            complex_1d = true;
        } else if (std.mem.eql(u8, arg, "--quat-1d")) {
            quat_1d = true;
        } else if (std.mem.eql(u8, arg, "--complex-2d")) {
            complex_2d = true;
        } else if (std.mem.eql(u8, arg, "--quat-2d")) {
            quat_2d = true;
        } else if (std.mem.eql(u8, arg, "--dendritic")) {
            dendritic = true;
        } else if (std.mem.eql(u8, arg, "--fp8")) {
            use_fp8 = true;
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            return error.UnknownArg;
        }
    }

    if (D < 64 or (D % 64) != 0) return error.DimMustBeMultipleOf64;
    // Resolvent Adam is clock-free and threshold-free: no LR warmup, unconditional unit-norm gradient (-1.0) unless overridden.
    if (opt_kind == .resolvent_adam or opt_kind == .muon) {
        if (!warmup_set) warmup_steps = 0;
        if (!grad_clip_set) grad_clip = -1.0;
    }
    max_lanes = @max(@as(usize, 1), @min(MAX_CHANNELS, max_lanes));
    max_c = @max(min_chunk, @min(MAX_LAUNCH_TOKENS, max_c));

    var clock = try ExactMinuteClock.initFromManifest(gpa, corpus_root, min_chunk);
    defer clock.deinit(gpa);
    const eval_mm = try MmapFile.openReadOnly(gpa, eval_bin_path);
    defer eval_mm.deinit();

    if (alt_m > 0) {
        const tight_2d = (opt_kind == .muon);
        const m_lay = mslot.MslotLayout.computeFull(D, L, alt_m, pk_layer, tight_2d);
        const bytes_per_param_m: usize = if (opt_kind == .resolvent_adam or opt_kind == .muon) 14 else 18;
        const pk_st_bytes: usize = if (pk_layer != null) @as(usize, D) * @as(usize, D) * @as(usize, D) * 4 else 0;
        const state_bytes_m: usize = @as(usize, L) * @as(usize, alt_m) * @as(usize, D) * 4 + pk_st_bytes;
        const perm_m = m_lay.n_total * bytes_per_param_m + m_lay.resolventAdamState().n_floats * 4 + state_bytes_m * 2 + 64 * 1024 * 1024;
        const max_t_m: usize = @max(MAX_LAUNCH_TOKENS, @as(usize, 8192));
        const nc_m: usize = (max_t_m + 31) / 32;
        const est_work_m: usize =
            (@as(usize, L) + 2) * max_t_m * @as(usize, D) * 44 +
            @as(usize, L) * nc_m * @as(usize, alt_m) * @as(usize, D) * 8 +
            @as(usize, L) * nc_m * @as(usize, alt_m) * @as(usize, alt_m) * 8 +
            @as(usize, L / 2) * 2 * nc_m * 65536 * 4 +
            pk_st_bytes * 7 +
            512 * 1024 * 1024;
        const work_m: usize = @max(@as(usize, 1536 * 1024 * 1024), est_work_m);
        var eng_m = mg.GpuEngineV6.init(perm_m, work_m);
        defer eng_m.deinit();
        var mod_m = try mslot.MslotModel.initWithOptAndPk(&eng_m, gpa, D, L, alt_m, seed, opt_kind, pk_layer);
        mod_m.complex_1d = complex_1d;
        mod_m.quat_1d = quat_1d;
        mod_m.complex_2d = complex_2d;
        mod_m.quat_2d = quat_2d;
        mod_m.dendritic = dendritic;
        if (use_fp8) mod_m.enableFp8(&eng_m);
        const perm_mib_m = @as(f64, @floatFromInt(eng_m.perm_arena.offset)) / (1024.0 * 1024.0);
        // Pin hot BF16 weights + live state in L2 SRAM (leaves remaining L2 free for Q2D A_tree & activations at D=1024!)
        const hot_l2_bytes = m_lay.n_decay * @sizeOf(u16) + state_bytes_m;
        const pinned_mib_m = @as(f64, @floatFromInt(eng_m.pinPersistentRangeInL2(hot_l2_bytes))) / (1024.0 * 1024.0);

        if (!eval_only) try ensureDirExists(ckpt_dir);
        try checkOrWriteOptimizerTag(ckpt_dir, opt_kind, resume_ckpt, eval_only);
        std.debug.print("[OPTIMIZER] {s} | lr={e:.3} wd={d:.3} warmup={d} grad_clip={d:.2} | gemm={s}\n", .{ @tagName(opt_kind), lr, wd, warmup_steps, grad_clip, if (use_fp8) "MXFP8(VEC32_UE8M0)" else "BF16" });

        if (resume_ckpt) {
            var ckpt_p: [512]u8 = undefined;
            const ckpt_s = try std.fmt.bufPrint(&ckpt_p, "{s}/latest.v6ckpt\x00", .{ckpt_dir});
            const ckpt_z: [*:0]const u8 = @ptrCast(ckpt_s.ptr);
            try mod_m.loadCheckpoint(gpa, ckpt_z, &eng_m);
            try clock.loadCursor(D, L, ckpt_dir);
            var u_rbuf: [16]u8 = undefined;
            const u_rstr = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &u_rbuf) else "birth";
            std.debug.print(
                "[RESUME ALT-M] Alt(M=1 -> M={d}) D={d} L={d} ({d:.2}M params) | step={d} | UTC={s} (u={d}) | code={d:.2} MB, ml={d:.2} MB\n",
                .{
                    alt_m,
                    D,
                    L,
                    @as(f64, @floatFromInt(m_lay.n_total)) / 1.0e6,
                    clock.step,
                    u_rstr,
                    if (clock.has_u_cur) clock.u_cur else @as(i64, -1),
                    @as(f64, @floatFromInt(clock.tot_code_bytes)) / 1.0e6,
                    @as(f64, @floatFromInt(clock.tot_ml_bytes)) / 1.0e6,
                },
            );
        } else {
            std.debug.print(
                "[RESOLVENT ALT-M BORN] {s} | Alt(M=1 -> M={d}) D={d}, L={d} | Params={d} ({d:.2}M) | Batch={d} B | LR={e:.2} WD={d:.3}\n" ++
                    "[SILICON] Persistent={d:.2} MiB (L2 Pinned={d:.2} MiB / {d} MiB) | Chronicle={d} streams ({d:.3} GB read-only mmap)\n",
                .{
                    eng_m.gpuNameSlice(),
                    alt_m,
                    D,
                    L,
                    m_lay.n_total,
                    @as(f64, @floatFromInt(m_lay.n_total)) / 1.0e6,
                    batch_bytes,
                    lr,
                    wd,
                    perm_mib_m,
                    pinned_mib_m,
                    eng_m.l2_total_bytes / (1024 * 1024),
                    clock.streams.len,
                    @as(f64, @floatFromInt(clock.total_corpus_code_bytes + clock.total_corpus_ml_bytes)) / 1.0e9,
                },
            );
        }

        const C_EVAL_M: u32 = 256;
        var ood_m = try RecedingHorizonOodRuler.initFromClock(gpa, &clock, C_EVAL_M, ood_chunks_per_probe, ood_sub_stride);
        defer ood_m.deinit(gpa);
        var ev_m = evaluateFivePillarsZeroLeakageGpu(&eng_m, &mod_m, eval_mm.slice(), C_EVAL_M, eval_bytes_per_split);
        var fev_m = ood_m.evaluateZeroLeakageGpu(&eng_m, &mod_m, &clock, C_EVAL_M);
        std.debug.print("[EVAL step={d}] Core4={d:.4} BPB | mm={d:.4} zig={d:.4} sqlite={d:.4} classics={d:.4} rust={d:.4} ({d:.1} ms)\n", .{ clock.step, ev_m.core4_bpb, ev_m.pillars_bpb[0], ev_m.pillars_bpb[2], ev_m.pillars_bpb[3], ev_m.pillars_bpb[1], ev_m.pillars_bpb[4], ev_m.eval_ms });
        printRecedingHorizonOodSummary(clock.step, &clock, fev_m);
        if (!eval_only) {
            var u_ibuf: [16]u8 = undefined;
            const u_istr = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &u_ibuf) else "birth";
            appendEvalJsonlLog(ckpt_dir, &clock, u_istr, ev_m, fev_m);
        }
        if (eval_only) return;

        const seq_m = try gpa.alloc(i16, MAX_LAUNCH_TOKENS);
        defer gpa.free(seq_m);
        const tgt_m = try gpa.alloc(i32, MAX_LAUNCH_TOKENS);
        defer gpa.free(tgt_m);
        var rch_m: [MAX_CHANNELS]ReadyChan = undefined;
        var t_seg_m = mg.monotonicNowNs();
        var win_ns_m: u64 = 0;
        var win_b_m: usize = 0;

        while (!g_stop_requested.load(.acquire)) {
            if (max_steps > 0 and clock.step >= max_steps) break;
            var sv: usize = 0;
            var lbr: usize = 0;
            var eof_m = false;
            while (sv < batch_bytes) {
                const nr = clock.gatherReadyChannels(&rch_m, MAX_CHANNELS);
                if (nr == 0) {
                    eof_m = true;
                    break;
                }
                lbr = nr;
                for (0..nr) |b| {
                    if (sv >= batch_bytes) break;
                    const rc = rch_m[b];
                    const take = @min(rc.rem_bytes - 1, batch_bytes - sv);
                    if (take == 0) continue;
                    const s = &clock.streams[rc.stream_idx];
                    if (rc.is_ml) {
                        const sl = s.m_mm.slice();
                        for (0..take) |t| {
                            seq_m[sv + t] = sl[s.m_cur + t];
                            tgt_m[sv + t] = sl[s.m_cur + t + 1];
                        }
                        s.m_cur += take;
                        clock.tot_ml_bytes += take;
                    } else {
                        const sl = s.k_mm.slice();
                        for (0..take) |t| {
                            seq_m[sv + t] = sl[s.k_cur + t];
                            tgt_m[sv + t] = sl[s.k_cur + t + 1];
                        }
                        s.k_cur += take;
                        clock.tot_code_bytes += take;
                    }
                    sv += take;
                }
            }
            if (sv == 0) break;
            const ns_m = clock.step + 1;
            const nlog = (log_every > 0 and (ns_m % log_every) == 0) or ns_m == 1 or eof_m;
            const wf: f32 = if (warmup_steps == 0) 1.0 else @min(@as(f32, 1.0), @as(f32, @floatFromInt(mod_m.opt_step + 1)) / @as(f32, @floatFromInt(warmup_steps)));
            const lr_cur_m = lr * wf;
            const tel_m = mod_m.stepTrainSinglePipeAsyncGpu(&eng_m, seq_m[0..sv], tgt_m[0..sv], lr_cur_m, 0.9, 0.999, 1.0e-8, wd, grad_clip, nlog);
            clock.step = ns_m;
            win_b_m += sv;
            if (nlog) {
                const now = mg.monotonicNowNs();
                win_ns_m += (now - t_seg_m);
                const kbs = (@as(f64, @floatFromInt(win_b_m)) / 1000.0) / @max(1.0e-9, @as(f64, @floatFromInt(win_ns_m)) * 1.0e-9);
                win_b_m = 0;
                win_ns_m = 0;
                t_seg_m = mg.monotonicNowNs();
                var ub: [16]u8 = undefined;
                const us = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &ub) else "birth";
                const tot_mb_m = @as(f64, @floatFromInt(clock.tot_code_bytes + clock.tot_ml_bytes)) / 1.0e6;
                std.debug.print("[step={d}] UTC={s} | ingested={d:.2} MB | train_bpb={d:.4} (ema={d:.4}) | gnorm={d:.3} | lr={e:.2} | lanes={d} ({d} B) | {d:.1} KB/s\n", .{ clock.step, us, tot_mb_m, tel_m.step_bpb, tel_m.ema_bpb, tel_m.grad_norm, lr_cur_m, lbr, sv, kbs });
                var jbuf: [512]u8 = undefined;
                if (std.fmt.bufPrint(
                    &jbuf,
                    "{{\"step\":{d},\"utc\":\"{s}\",\"tot_mb\":{d:.3},\"train_bpb\":{d:.4},\"ema_bpb\":{d:.4},\"gnorm\":{d:.4},\"kbs\":{d:.1},\"bytes\":{d}}}\n",
                    .{ clock.step, us, tot_mb_m, tel_m.step_bpb, tel_m.ema_bpb, tel_m.grad_norm, kbs, sv },
                )) |jline| {
                    appendJsonlFile(ckpt_dir, "chronicle_log.jsonl", jline);
                } else |_| {}
            }
            const do_eval_m = (eval_every > 0 and (clock.step % eval_every) == 0);
            const do_save_m = (save_every > 0 and (clock.step % save_every) == 0);
            if (do_eval_m or do_save_m) {
                eng_m.sync();
                win_ns_m += (mg.monotonicNowNs() - t_seg_m);
                if (do_eval_m) {
                    ev_m = evaluateFivePillarsZeroLeakageGpu(&eng_m, &mod_m, eval_mm.slice(), C_EVAL_M, eval_bytes_per_split);
                    fev_m = ood_m.evaluateZeroLeakageGpu(&eng_m, &mod_m, &clock, C_EVAL_M);
                    std.debug.print("[EVAL step={d}] Core4={d:.4} BPB | mm={d:.4} zig={d:.4} sqlite={d:.4} classics={d:.4} rust={d:.4} ({d:.1} ms)\n", .{ clock.step, ev_m.core4_bpb, ev_m.pillars_bpb[0], ev_m.pillars_bpb[2], ev_m.pillars_bpb[3], ev_m.pillars_bpb[1], ev_m.pillars_bpb[4], ev_m.eval_ms });
                    printRecedingHorizonOodSummary(clock.step, &clock, fev_m);
                    var ub: [16]u8 = undefined;
                    const us = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &ub) else "birth";
                    appendEvalJsonlLog(ckpt_dir, &clock, us, ev_m, fev_m);
                }
                if (do_save_m) {
                    try saveFullCheckpointAtomic(gpa, ckpt_dir, &eng_m, &mod_m, &clock);
                }
                eng_m.sync();
                t_seg_m = mg.monotonicNowNs();
            }
            if (eof_m) break;
        }
        try saveFullCheckpointAtomic(gpa, ckpt_dir, &eng_m, &mod_m, &clock);
        var u_fbuf: [16]u8 = undefined;
        const u_fstr = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &u_fbuf) else "birth";
        std.debug.print(
            "[SAVED ATOMIC CHECKPOINT] {s}/latest.v6ckpt at step={d} | UTC={s} | ingested={d:.2} MB\n",
            .{ ckpt_dir, clock.step, u_fstr, @as(f64, @floatFromInt(clock.tot_code_bytes + clock.tot_ml_bytes)) / 1.0e6 },
        );
        return;
    }

    const layout = mg.ParamLayout.compute(D, L);
    // Strictly ONE indivisible, never-resetting living state `L.h` (`[1, L, D]` = `2 KiB` at `D=256, L=2`!):
    const n_channels: u32 = 1;
    batch_bytes = @min(MAX_LAUNCH_TOKENS, @max(min_chunk, batch_bytes));
    const bytes_per_param: usize = if (opt_kind == .resolvent_adam) 14 else 18;
    const perm_need = layout.n_total * bytes_per_param + layout.resolventAdamState().n_floats * 4 + @as(usize, L) * @as(usize, D) * 4 + 16 * 1024 * 1024;
    const work_need = (@as(usize, L) + 2) * MAX_LAUNCH_TOKENS * @as(usize, D) * 28 + 128 * 1024 * 1024;

    const t_abi0 = mg.monotonicNowNs();
    var eng = mg.GpuEngineV6.init(perm_need, work_need);
    defer eng.deinit();
    var model = try mg.GpuModelV6.initSeedOnGpuWithOpt(&eng, gpa, D, L, n_channels, seed, opt_kind);

    const perm_mib = @as(f64, @floatFromInt(eng.perm_arena.offset)) / (1024.0 * 1024.0);
    const pinned_mib = @as(f64, @floatFromInt(eng.pinPersistentInL2())) / (1024.0 * 1024.0);
    const abi_ms = @as(f64, @floatFromInt(mg.monotonicNowNs() - t_abi0)) * 1.0e-6;

    if (!eval_only) try ensureDirExists(ckpt_dir);
    try checkOrWriteOptimizerTag(ckpt_dir, opt_kind, resume_ckpt, eval_only);
    std.debug.print("[OPTIMIZER] {s} | lr={e:.3} wd={d:.3} warmup={d} grad_clip={d:.2}\n", .{ @tagName(opt_kind), lr, wd, warmup_steps, grad_clip });
    if (resume_ckpt) {
        var ckpt_p: [512]u8 = undefined;
        const ckpt_s = try std.fmt.bufPrint(&ckpt_p, "{s}/latest.v6ckpt\x00", .{ckpt_dir});
        const ckpt_z: [*:0]const u8 = @ptrCast(ckpt_s.ptr);
        try model.loadCheckpoint(gpa, ckpt_z, &eng);
        try clock.loadCursor(D, L, ckpt_dir);
        var u_rbuf: [16]u8 = undefined;
        const u_rstr = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &u_rbuf) else "birth";
        std.debug.print(
            "[RESUME v6] D={d} L={d} ({d:.2}M params) | step={d} | UTC={s} (u={d}) | code={d:.2} MB, ml={d:.2} MB\n",
            .{
                D,
                L,
                @as(f64, @floatFromInt(layout.n_total)) / 1.0e6,
                clock.step,
                u_rstr,
                if (clock.has_u_cur) clock.u_cur else @as(i64, -1),
                @as(f64, @floatFromInt(clock.tot_code_bytes)) / 1.0e6,
                @as(f64, @floatFromInt(clock.tot_ml_bytes)) / 1.0e6,
            },
        );
    } else {
        std.debug.print(
            "[RESOLVENT BORN] {s} ({d:.1} ms) | Resolvent Transformer D={d}, L={d} | Params={d} ({d:.2}M) | Channels={d} | Batch={d} B | LR={e:.2} WD={d:.3}\n" ++
                "[SILICON] Persistent={d:.2} MiB (L2 Pinned={d:.2} MiB / {d} MiB) | Chronicle={d} streams ({d:.3} GB read-only mmap)\n",
            .{
                eng.gpuNameSlice(),
                abi_ms,
                D,
                L,
                layout.n_total,
                @as(f64, @floatFromInt(layout.n_total)) / 1.0e6,
                n_channels,
                batch_bytes,
                lr,
                wd,
                perm_mib,
                pinned_mib,
                eng.l2_total_bytes / (1024 * 1024),
                clock.streams.len,
                @as(f64, @floatFromInt(clock.total_corpus_code_bytes + clock.total_corpus_ml_bytes)) / 1.0e9,
            },
        );
    }

    const C_EVAL: u32 = 256;
    var ood_ruler = try RecedingHorizonOodRuler.initFromClock(gpa, &clock, C_EVAL, ood_chunks_per_probe, ood_sub_stride);
    defer ood_ruler.deinit(gpa);

    var last_ev = evaluateFivePillarsZeroLeakageGpu(&eng, &model, eval_mm.slice(), C_EVAL, eval_bytes_per_split);
    std.debug.print(
        "[EVAL step={d}] Core4={d:.4} BPB | mm={d:.4} zig={d:.4} sqlite={d:.4} classics={d:.4} rust={d:.4} ({d:.1} ms)\n",
        .{
            clock.step,
            last_ev.core4_bpb,
            last_ev.pillars_bpb[0],
            last_ev.pillars_bpb[2],
            last_ev.pillars_bpb[3],
            last_ev.pillars_bpb[1],
            last_ev.pillars_bpb[4],
            last_ev.eval_ms,
        },
    );
    var last_fev = ood_ruler.evaluateZeroLeakageGpu(&eng, &model, &clock, C_EVAL);
    printRecedingHorizonOodSummary(clock.step, &clock, last_fev);
    if (eval_only) return;

    if (!resume_ckpt) {
        appendEvalJsonlLog(ckpt_dir, &clock, "birth", last_ev, last_fev);
    }

    const seq_buf = try gpa.alloc(i16, MAX_LAUNCH_TOKENS);
    defer gpa.free(seq_buf);
    const tgt_buf = try gpa.alloc(i32, MAX_LAUNCH_TOKENS);
    defer gpa.free(tgt_buf);

    var ready_chans: [MAX_CHANNELS]ReadyChan = undefined;

    const start_step = clock.step;
    const t_run_start = mg.monotonicNowNs();
    var rolling_kbs: f64 = 0.0;
    var have_rolling_kbs = false;
    eng.sync();
    var t_seg_start = mg.monotonicNowNs();
    var window_train_ns: u64 = 0;
    var window_bytes: usize = 0;

    while (!g_stop_requested.load(.acquire)) {
        if (max_steps > 0 and (clock.step - start_step) >= max_steps) break;
        if (max_wall_secs > 0.0) {
            const elapsed_s = @as(f64, @floatFromInt(mg.monotonicNowNs() - t_run_start)) * 1.0e-9;
            if (elapsed_s >= max_wall_secs) break;
        }

        var step_valid_tokens: usize = 0;
        var last_b_ready: usize = 0;
        var reached_eof = false;

        // Pack all unlocked chronological bytes into ONE continuous `B = 1` pipe (`0%` padding waste,
        // `0` stream-ID tabs, `0` code/ml split) flowing directly through the single indivisible `L.h`:
        while (step_valid_tokens < batch_bytes) {
            const n_ready = clock.gatherReadyChannels(&ready_chans, MAX_CHANNELS);
            if (n_ready == 0) {
                reached_eof = true;
                break;
            }
            last_b_ready = n_ready;

            for (0..n_ready) |b| {
                if (step_valid_tokens >= batch_bytes) break;
                const rc = ready_chans[b];
                const avail_toks = rc.rem_bytes - 1;
                const take = @min(avail_toks, batch_bytes - step_valid_tokens);
                if (take == 0) continue;

                const s = &clock.streams[rc.stream_idx];
                if (rc.is_ml) {
                    const sl = s.m_mm.slice();
                    for (0..take) |t| {
                        seq_buf[step_valid_tokens + t] = sl[s.m_cur + t];
                        tgt_buf[step_valid_tokens + t] = sl[s.m_cur + t + 1];
                    }
                    s.m_cur += take;
                    clock.tot_ml_bytes += take;
                } else {
                    const sl = s.k_mm.slice();
                    for (0..take) |t| {
                        seq_buf[step_valid_tokens + t] = sl[s.k_cur + t];
                        tgt_buf[step_valid_tokens + t] = sl[s.k_cur + t + 1];
                    }
                    s.k_cur += take;
                    clock.tot_code_bytes += take;
                }
                step_valid_tokens += take;
            }
        }

        if (step_valid_tokens == 0) {
            std.debug.print("\n[CHRONICLE COMPLETE] Reached end of all {d} streams at step={d}!\n", .{ clock.streams.len, clock.step });
            break;
        }

        const next_step = clock.step + 1;
        const need_log = (log_every > 0 and (next_step % log_every) == 0) or next_step == 1 or reached_eof;

        const warm_frac: f32 = if (warmup_steps == 0)
            1.0
        else
            @min(@as(f32, 1.0), @as(f32, @floatFromInt(model.opt_step + 1)) / @as(f32, @floatFromInt(warmup_steps)));
        const lr_cur: f32 = lr * warm_frac;

        const tel = model.stepTrainSinglePipeAsyncGpu(
            &eng,
            seq_buf[0..step_valid_tokens],
            tgt_buf[0..step_valid_tokens],
            lr_cur,
            0.9,
            0.999,
            1.0e-8,
            wd,
            grad_clip,
            need_log,
        );
        clock.step = next_step;
        window_bytes += step_valid_tokens;

        if (need_log) {
            const now_ns = mg.monotonicNowNs();
            window_train_ns += (now_ns - t_seg_start);
            const dt_win_s = @max(1.0e-9, @as(f64, @floatFromInt(window_train_ns)) * 1.0e-9);
            const win_kbs = (@as(f64, @floatFromInt(window_bytes)) / 1000.0) / dt_win_s;
            const kbs_out: f64 = if (next_step == 1 and log_every > 1) blk: {
                break :blk win_kbs;
            } else blk: {
                if (!have_rolling_kbs) {
                    rolling_kbs = win_kbs;
                    have_rolling_kbs = true;
                } else {
                    rolling_kbs = 0.75 * rolling_kbs + 0.25 * win_kbs;
                }
                break :blk rolling_kbs;
            };
            window_bytes = 0;
            window_train_ns = 0;
            t_seg_start = mg.monotonicNowNs();

            var u_buf: [16]u8 = undefined;
            const u_str = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &u_buf) else "birth";
            const tot_mb = @as(f64, @floatFromInt(clock.tot_code_bytes + clock.tot_ml_bytes)) / 1.0e6;
            std.debug.print(
                "[step={d}] UTC={s} | ingested={d:.2} MB | train_bpb={d:.4} (ema={d:.4}) | gnorm={d:.3} | lr={e:.2} | lanes={d} ({d} B) | {d:.1} KB/s\n",
                .{ clock.step, u_str, tot_mb, tel.step_bpb, tel.ema_bpb, tel.grad_norm, lr_cur, last_b_ready, step_valid_tokens, kbs_out },
            );
            var jbuf: [512]u8 = undefined;
            if (std.fmt.bufPrint(
                &jbuf,
                "{{\"step\":{d},\"utc\":\"{s}\",\"tot_mb\":{d:.3},\"train_bpb\":{d:.4},\"ema_bpb\":{d:.4},\"gnorm\":{d:.4},\"kbs\":{d:.1},\"bytes\":{d}}}\n",
                .{ clock.step, u_str, tot_mb, tel.step_bpb, tel.ema_bpb, tel.grad_norm, kbs_out, step_valid_tokens },
            )) |jline| {
                appendJsonlFile(ckpt_dir, "chronicle_log.jsonl", jline);
            } else |_| {}
        }

        const do_eval = (eval_every > 0 and (clock.step % eval_every) == 0);
        const do_save = (save_every > 0 and (clock.step % save_every) == 0);
        if (do_eval or do_save) {
            eng.sync();
            window_train_ns += (mg.monotonicNowNs() - t_seg_start);

            if (do_eval) {
                last_ev = evaluateFivePillarsZeroLeakageGpu(&eng, &model, eval_mm.slice(), C_EVAL, eval_bytes_per_split);
                std.debug.print(
                    "[EVAL step={d}] Core4={d:.4} BPB | mm={d:.4} zig={d:.4} sqlite={d:.4} classics={d:.4} rust={d:.4} ({d:.1} ms)\n",
                    .{
                        clock.step,
                        last_ev.core4_bpb,
                        last_ev.pillars_bpb[0],
                        last_ev.pillars_bpb[2],
                        last_ev.pillars_bpb[3],
                        last_ev.pillars_bpb[1],
                        last_ev.pillars_bpb[4],
                        last_ev.eval_ms,
                    },
                );
                last_fev = ood_ruler.evaluateZeroLeakageGpu(&eng, &model, &clock, C_EVAL);
                printRecedingHorizonOodSummary(clock.step, &clock, last_fev);
                var u_buf: [16]u8 = undefined;
                const u_str = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &u_buf) else "birth";
                appendEvalJsonlLog(ckpt_dir, &clock, u_str, last_ev, last_fev);
            }
            if (do_save) {
                try saveFullCheckpointAtomic(gpa, ckpt_dir, &eng, &model, &clock);
            }
            eng.sync();
            t_seg_start = mg.monotonicNowNs();
        }
        if (reached_eof) break;
    }

    try saveFullCheckpointAtomic(gpa, ckpt_dir, &eng, &model, &clock);
    var u_fbuf: [16]u8 = undefined;
    const u_fstr = if (clock.has_u_cur) formatUnixMinuteUtc(clock.u_cur, &u_fbuf) else "birth";
    std.debug.print(
        "[SAVED ATOMIC CHECKPOINT] {s}/latest.v6ckpt at step={d} | UTC={s} | ingested={d:.2} MB\n",
        .{ ckpt_dir, clock.step, u_fstr, @as(f64, @floatFromInt(clock.tot_code_bytes + clock.tot_ml_bytes)) / 1.0e6 },
    );
}
