//! Pure-Zig SIMD Raw-Byte Audio & Text-to-Voice Synthesizer (`src/voice_gen_main.zig`).
//! Zero Python, zero ffmpeg, zero external dependencies — writes 16 kHz 16-bit PCM .wav directly!
//!
//! Usage:
//!   resolvent-voice-gen --ckpt <model.v6ckpt> --out <out.wav>
//!       [--prompt-bin <file.bin> --prompt-off 160000 --prompt-len 16000]
//!       [--prompt-text "Hello there!"]
//!       [--gen 32000] [--temp 0.85] [--seed 7]

const std = @import("std");

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fwrite(ptr: [*]const u8, size: usize, nmemb: usize, stream: *std.c.FILE) usize;
extern "c" fn fseek(stream: *std.c.FILE, offset: c_long, whence: c_int) c_int;
extern "c" fn fclose(stream: *std.c.FILE) c_int;

const CkptHeader = extern struct {
    magic: [8]u8,
    version: u32,
    D: u32,
    L: u32,
    M: u32,
    step: u64,
    n_total: u64,
};

const V8 = @Vector(8, f32);

inline fn dotSimd(a: [*]const f32, b: [*]const f32, n: usize) f32 {
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const va0: V8 = a[i..][0..8].*;
        const vb0: V8 = b[i..][0..8].*;
        const va1: V8 = a[i + 8 ..][0..8].*;
        const vb1: V8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8, va0, vb0, acc0);
        acc1 = @mulAdd(V8, va1, vb1, acc1);
    }
    while (i + 8 <= n) : (i += 8) {
        const va0: V8 = a[i..][0..8].*;
        const vb0: V8 = b[i..][0..8].*;
        acc0 = @mulAdd(V8, va0, vb0, acc0);
    }
    var sum = @reduce(.Add, acc0 + acc1);
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

fn matvec(W: []const f32, x: []const f32, out: []f32, rows: usize, cols: usize) void {
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        out[r] = dotSimd(W.ptr + r * cols, x.ptr, cols);
    }
}

fn matvecAdd(W: []const f32, x: []const f32, out: []f32, rows: usize, cols: usize) void {
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        out[r] += dotSimd(W.ptr + r * cols, x.ptr, cols);
    }
}

inline fn qmul(ar: f32, ax: f32, ay: f32, az: f32, br: f32, bx: f32, by: f32, bz: f32) [4]f32 {
    return .{
        ar * br - ax * bx - ay * by - az * bz,
        ar * bx + ax * br + ay * bz - az * by,
        ar * by - ax * bz + ay * br + az * bx,
        ar * bz + ax * by - ay * bx + az * br,
    };
}

fn ulawToPcm16(u: u8) i16 {
    const mu: f64 = 255.0;
    const payload_min: f64 = 8.0;
    const y = std.math.clamp((@as(f64, @floatFromInt(u)) - payload_min) / 123.5 - 1.0, -1.0, 1.0);
    const sgn: f64 = if (y < 0.0) -1.0 else 1.0;
    const x = sgn * (std.math.expm1(@abs(y) * @log(1.0 + mu)) / mu);
    const v = std.math.clamp(@round(x * 32767.0), -32768.0, 32767.0);
    return @intFromFloat(v);
}

fn writeWav16k(path_z: [*:0]const u8, ulaw_bytes: []const u8, gpa: std.mem.Allocator) !void {
    const pcm = try gpa.alloc(i16, ulaw_bytes.len);
    defer gpa.free(pcm);
    var lut: [256]i16 = undefined;
    for (0..256) |i| lut[i] = ulawToPcm16(@intCast(i));
    for (ulaw_bytes, 0..) |b, i| pcm[i] = lut[b];

    const fp = fopen(path_z, "wb") orelse return error.WavOpenFailed;
    defer _ = fclose(fp);

    const data_bytes: u32 = @intCast(pcm.len * 2);
    const riff_size: u32 = 36 + data_bytes;
    var hdr: [44]u8 = undefined;
    @memcpy(hdr[0..4], "RIFF");
    std.mem.writeInt(u32, hdr[4..8], riff_size, .little);
    @memcpy(hdr[8..12], "WAVE");
    @memcpy(hdr[12..16], "fmt ");
    std.mem.writeInt(u32, hdr[16..20], 16, .little); // PCM fmt chunk size
    std.mem.writeInt(u16, hdr[20..22], 1, .little); // PCM format
    std.mem.writeInt(u16, hdr[22..24], 1, .little); // mono
    std.mem.writeInt(u32, hdr[24..28], 16000, .little); // 16 kHz
    std.mem.writeInt(u32, hdr[28..32], 32000, .little); // byte rate
    std.mem.writeInt(u16, hdr[32..34], 2, .little); // block align
    std.mem.writeInt(u16, hdr[34..36], 16, .little); // bits per sample
    @memcpy(hdr[36..40], "data");
    std.mem.writeInt(u32, hdr[40..44], data_bytes, .little);

    _ = fwrite(&hdr, 1, 44, fp);
    _ = fwrite(@ptrCast(pcm.ptr), 2, pcm.len, fp);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var ckpt_path: []const u8 = "";
    var out_path: []const u8 = "";
    var prompt_bin: []const u8 = "";
    var prompt_text: []const u8 = "";
    var prompt_off: usize = 160000;
    var prompt_len: usize = 16000;
    var n_gen: usize = 32000;
    var temp: f32 = 0.85;
    var seed: u64 = 7;

    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ckpt")) {
            ckpt_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--prompt-bin")) {
            prompt_bin = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--prompt-text")) {
            prompt_text = args_it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--prompt-off")) {
            prompt_off = try std.fmt.parseInt(usize, args_it.next() orelse "160000", 10);
        } else if (std.mem.eql(u8, arg, "--prompt-len")) {
            prompt_len = try std.fmt.parseInt(usize, args_it.next() orelse "16000", 10);
        } else if (std.mem.eql(u8, arg, "--gen")) {
            n_gen = try std.fmt.parseInt(usize, args_it.next() orelse "32000", 10);
        } else if (std.mem.eql(u8, arg, "--temp")) {
            temp = try std.fmt.parseFloat(f32, args_it.next() orelse "0.85");
        } else if (std.mem.eql(u8, arg, "--seed")) {
            seed = try std.fmt.parseInt(u64, args_it.next() orelse "7", 10);
        }
    }
    if (ckpt_path.len == 0 or out_path.len == 0) {
        std.debug.print("Usage: resolvent-voice-gen --ckpt <in.v6ckpt> --out <out.wav> [--prompt-bin <f> --prompt-off 160000 --prompt-len 16000] [--prompt-text <txt>] [--gen 32000] [--temp 0.85]\n", .{});
        return;
    }

    // Load checkpoint
    var ck_z: [512]u8 = @splat(0);
    @memcpy(ck_z[0..ckpt_path.len], ckpt_path);
    const fp = fopen(@ptrCast(&ck_z), "rb") orelse return error.CkptOpenFailed;
    defer _ = fclose(fp);
    var hdr: CkptHeader = undefined;
    if (fread(@ptrCast(&hdr), 1, @sizeOf(CkptHeader), fp) != @sizeOf(CkptHeader)) return error.CkptReadFailed;
    if (!std.mem.eql(u8, &hdr.magic, "RTRANCKP") or hdr.version != 2) return error.BadCkptMagic;
    const W = try gpa.alloc(f32, @intCast(hdr.n_total));
    defer gpa.free(W);
    const n_bytes = @as(usize, @intCast(hdr.n_total)) * @sizeOf(f32);
    if (fread(@ptrCast(W.ptr), 1, n_bytes, fp) != n_bytes) return error.CkptReadFailed;

    const D: usize = hdr.D;
    const L: usize = hdr.L;
    const M: usize = hdr.M;
    const qd: usize = D >> 2;
    const P: usize = D + ((2 * M + 4 + 15) / 16) * 16;

    // Slice weight tables
    const E = W[0 .. 256 * D];
    const W_in = try gpa.alloc([]const f32, L);
    defer gpa.free(W_in);
    const W_out = try gpa.alloc([]const f32, L);
    defer gpa.free(W_out);
    const b_g = try gpa.alloc([]const f32, L);
    defer gpa.free(b_g);

    var off: usize = 256 * D;
    for (0..L) |li| {
        const rows: usize = if ((li & 1) == 0) 2 * D else P;
        W_in[li] = W[off .. off + rows * D];
        off += rows * D;
    }
    for (0..L) |li| {
        W_out[li] = W[off .. off + D * D];
        off += D * D;
    }
    for (0..L) |li| {
        b_g[li] = W[off .. off + D];
        off += D;
    }

    // Allocate recurrent states & scratch buffers
    const n_half = L / 2;
    const h1 = try gpa.alloc(f32, n_half * D);
    defer gpa.free(h1);
    @memset(h1, 0.0);

    const h2 = try gpa.alloc(f32, n_half * M * D);
    defer gpa.free(h2);
    @memset(h2, 0.0);

    const x = try gpa.alloc(f32, D);
    defer gpa.free(x);
    const xn = try gpa.alloc(f32, D);
    defer gpa.free(xn);
    const buf_in = try gpa.alloc(f32, @max(2 * D, P));
    defer gpa.free(buf_in);
    const a_vec = try gpa.alloc(f32, M);
    defer gpa.free(a_vec);
    const q_vec = try gpa.alloc(f32, M);
    defer gpa.free(q_vec);
    const k_vec = try gpa.alloc(f32, D);
    defer gpa.free(k_vec);
    const dlt_vec = try gpa.alloc(f32, D);
    defer gpa.free(dlt_vec);
    const y_vec = try gpa.alloc(f32, D);
    defer gpa.free(y_vec);
    var logits: [256]f32 = undefined;

    const stepFn = struct {
        fn run(
            b_idx: u8,
            D_: usize,
            L_: usize,
            M_: usize,
            qd_: usize,
            P_: usize,
            E_: []const f32,
            W_in_: []const []const f32,
            W_out_: []const []const f32,
            b_g_: []const []const f32,
            h1_: []f32,
            h2_: []f32,
            x_: []f32,
            xn_: []f32,
            buf_in_: []f32,
            a_: []f32,
            q_: []f32,
            k_: []f32,
            dlt_: []f32,
            y_: []f32,
            logits_: *[256]f32,
        ) void {
            const inv_D = 1.0 / @as(f32, @floatFromInt(D_));
            @memcpy(x_, E_[@as(usize, b_idx) * D_ .. (@as(usize, b_idx) + 1) * D_]);
            for (0..L_) |li| {
                const ss = dotSimd(x_.ptr, x_.ptr, D_) * inv_D;
                const inv_rms = 1.0 / @sqrt(ss + 1e-6);
                for (0..D_) |j| xn_[j] = x_[j] * inv_rms;

                if ((li & 1) == 0) {
                    matvec(W_in_[li], xn_, buf_in_[0 .. 2 * D_], 2 * D_, D_);
                    const hs = h1_[(li >> 1) * D_ .. ((li >> 1) + 1) * D_];
                    const bg = b_g_[li];
                    for (0..qd_) |k| {
                        const g = buf_in_[D_ + k] + bg[k];
                        const wx = buf_in_[D_ + qd_ + k] + bg[qd_ + k];
                        const wy = buf_in_[D_ + 2 * qd_ + k] + bg[2 * qd_ + k];
                        const wz = buf_in_[D_ + 3 * qd_ + k] + bg[3 * qd_ + k];
                        const p = 1.0 + g * g;
                        const inv = 1.0 / (p * p + wx * wx + wy * wy + wz * wz);
                        const mr = 2.0 * p * inv - 1.0;
                        const mx = -2.0 * wx * inv;
                        const my = -2.0 * wy * inv;
                        const mz = -2.0 * wz * inv;
                        const b0 = k * 4;
                        const qh = qmul(mr, mx, my, mz, hs[b0], hs[b0 + 1], hs[b0 + 2], hs[b0 + 3]);
                        const qu = qmul(1.0 - mr, -mx, -my, -mz, buf_in_[b0], buf_in_[b0 + 1], buf_in_[b0 + 2], buf_in_[b0 + 3]);
                        hs[b0] = qh[0] + qu[0];
                        hs[b0 + 1] = qh[1] + qu[1];
                        hs[b0 + 2] = qh[2] + qu[2];
                        hs[b0 + 3] = qh[3] + qu[3];
                    }
                    matvecAdd(W_out_[li], hs, x_, D_, D_);
                } else {
                    matvec(W_in_[li], xn_, buf_in_[0..P_], P_, D_);
                    const a_raw = buf_in_[D_ .. D_ + M_];
                    const q_raw = buf_in_[D_ + M_ .. D_ + 2 * M_];
                    const a_norm = 1.0 / @sqrt(dotSimd(a_raw.ptr, a_raw.ptr, M_) + 1e-6);
                    const q_norm = 1.0 / @sqrt(dotSimd(q_raw.ptr, q_raw.ptr, M_) + 1e-6);
                    for (0..M_) |m| {
                        a_[m] = a_raw[m] * a_norm;
                        q_[m] = q_raw[m] * q_norm;
                    }
                    const bg = b_g_[li];
                    const g = buf_in_[D_ + 2 * M_] + bg[0];
                    const wx = buf_in_[D_ + 2 * M_ + 1] + bg[1];
                    const wy = buf_in_[D_ + 2 * M_ + 2] + bg[2];
                    const wz = buf_in_[D_ + 2 * M_ + 3] + bg[3];
                    const p = 1.0 + g * g;
                    const inv = 1.0 / (p * p + wx * wx + wy * wy + wz * wz);
                    const mr = 2.0 * p * inv - 1.0;
                    const br = 1.0 - mr;
                    const bx = 2.0 * wx * inv;
                    const by = 2.0 * wy * inv;
                    const bz = 2.0 * wz * inv;

                    const H = h2_[(li >> 1) * M_ * D_ .. ((li >> 1) + 1) * M_ * D_];
                    @memset(k_, 0.0);
                    for (0..M_) |m| {
                        const av: V8 = @splat(a_[m]);
                        const row = H[m * D_ .. (m + 1) * D_];
                        var j: usize = 0;
                        while (j + 8 <= D_) : (j += 8) {
                            const kv: V8 = k_[j..][0..8].*;
                            const rv: V8 = row[j..][0..8].*;
                            k_[j..][0..8].* = @mulAdd(V8, av, rv, kv);
                        }
                    }
                    for (0..qd_) |k| {
                        const b0 = k * 4;
                        const dq = qmul(br, bx, by, bz, buf_in_[b0] - k_[b0], buf_in_[b0 + 1] - k_[b0 + 1], buf_in_[b0 + 2] - k_[b0 + 2], buf_in_[b0 + 3] - k_[b0 + 3]);
                        dlt_[b0] = dq[0];
                        dlt_[b0 + 1] = dq[1];
                        dlt_[b0 + 2] = dq[2];
                        dlt_[b0 + 3] = dq[3];
                    }
                    @memset(y_, 0.0);
                    for (0..M_) |m| {
                        const av: V8 = @splat(a_[m]);
                        const qv: V8 = @splat(q_[m]);
                        const row = H[m * D_ .. (m + 1) * D_];
                        var j: usize = 0;
                        while (j + 8 <= D_) : (j += 8) {
                            const rv: V8 = row[j..][0..8].*;
                            const dv: V8 = dlt_[j..][0..8].*;
                            const nr = @mulAdd(V8, av, dv, rv);
                            row[j..][0..8].* = nr;
                            const yv: V8 = y_[j..][0..8].*;
                            y_[j..][0..8].* = @mulAdd(V8, qv, nr, yv);
                        }
                    }
                    matvecAdd(W_out_[li], y_, x_, D_, D_);
                }
            }
            const ss = dotSimd(x_.ptr, x_.ptr, D_) * inv_D;
            const inv_rms = 1.0 / @sqrt(ss + 1e-6);
            for (0..D_) |j| xn_[j] = x_[j] * inv_rms;
            matvec(E_, xn_, logits_, 256, D_);
        }
    }.run;

    const t0_ns = std.Io.Clock.awake.now(io).nanoseconds;
    var out_audio: std.ArrayList(u8) = .empty;
    defer out_audio.deinit(gpa);

    // Optional text prompt (0x02 <UTF-8> 0x03)
    if (prompt_text.len > 0) {
        stepFn(0x02, D, L, M, qd, P, E, W_in, W_out, b_g, h1, h2, x, xn, buf_in, a_vec, q_vec, k_vec, dlt_vec, y_vec, &logits);
        for (prompt_text) |ch| {
            stepFn(ch, D, L, M, qd, P, E, W_in, W_out, b_g, h1, h2, x, xn, buf_in, a_vec, q_vec, k_vec, dlt_vec, y_vec, &logits);
        }
        stepFn(0x03, D, L, M, qd, P, E, W_in, W_out, b_g, h1, h2, x, xn, buf_in, a_vec, q_vec, k_vec, dlt_vec, y_vec, &logits);
    }

    // Optional audio prompt
    if (prompt_bin.len > 0 and prompt_len > 0) {
        var pb_z: [512]u8 = @splat(0);
        @memcpy(pb_z[0..prompt_bin.len], prompt_bin);
        const pfp = fopen(@ptrCast(&pb_z), "rb") orelse return error.PromptOpenFailed;
        defer _ = fclose(pfp);
        _ = fseek(pfp, @intCast(prompt_off), 0);
        const pbuf = try gpa.alloc(u8, prompt_len);
        defer gpa.free(pbuf);
        const nread = fread(pbuf.ptr, 1, prompt_len, pfp);
        for (pbuf[0..nread]) |b| {
            try out_audio.append(gpa, b);
            stepFn(b, D, L, M, qd, P, E, W_in, W_out, b_g, h1, h2, x, xn, buf_in, a_vec, q_vec, k_vec, dlt_vec, y_vec, &logits);
        }
    } else if (prompt_text.len == 0) {
        // Cold start from silence byte 0x83
        stepFn(0x83, D, L, M, qd, P, E, W_in, W_out, b_g, h1, h2, x, xn, buf_in, a_vec, q_vec, k_vec, dlt_vec, y_vec, &logits);
    }

    // Autoregressive generation (clamped to audio payload 0x08..0xFF)
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const inv_temp = 1.0 / temp;
    for (0..n_gen) |_| {
        var max_l: f32 = -1e30;
        for (8..256) |i| {
            const v = logits[i] * inv_temp;
            if (v > max_l) max_l = v;
        }
        var probs: [256]f32 = @splat(0.0);
        var sum_p: f32 = 0.0;
        for (8..256) |i| {
            const e = @exp(logits[i] * inv_temp - max_l);
            probs[i] = e;
            sum_p += e;
        }
        const u = rng.float(f32) * sum_p;
        var cdf: f32 = 0.0;
        var nxt: u8 = 0x83;
        for (8..256) |i| {
            cdf += probs[i];
            if (cdf >= u) {
                nxt = @intCast(i);
                break;
            }
        }
        try out_audio.append(gpa, nxt);
        stepFn(nxt, D, L, M, qd, P, E, W_in, W_out, b_g, h1, h2, x, xn, buf_in, a_vec, q_vec, k_vec, dlt_vec, y_vec, &logits);
    }

    var out_z: [512]u8 = @splat(0);
    @memcpy(out_z[0..out_path.len], out_path);
    try writeWav16k(@ptrCast(&out_z), out_audio.items, gpa);

    const dt_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0_ns)) / 1.0e9;
    std.debug.print("[VOICE-GEN] {s} (D={d} L={d} M={d}) -> {s} ({d:.2}s audio in {d:.2}s = {d:.0} B/s)\n", .{
        ckpt_path, D, L, M, out_path,
        @as(f64, @floatFromInt(out_audio.items.len)) / 16000.0,
        dt_s,
        @as(f64, @floatFromInt(out_audio.items.len)) / @max(dt_s, 1e-6),
    });
}
