const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const ood_mod = b.createModule(.{
        .root_source_file = b.path("src/ood_suite_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const ood_exe = b.addExecutable(.{
        .name = "resolvent-ood-suite",
        .root_module = ood_mod,
    });
    const install_ood = b.addInstallArtifact(ood_exe, .{});
    b.getInstallStep().dependOn(&install_ood.step);

    const run_ood = b.addRunArtifact(ood_exe);
    run_ood.step.dependOn(&install_ood.step);
    run_ood.addPassthruArgs();
    const ood_step = b.step("ood-suite", "Run pure-CPU 5-pillar OOD & mechanistic circuit evaluation suite on any .v6ckpt");
    ood_step.dependOn(&run_ood.step);

    const ee_mod = b.createModule(.{
        .root_source_file = b.path("src/early_exit_probe_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const ee_exe = b.addExecutable(.{
        .name = "resolvent-early-exit-probe",
        .root_module = ee_mod,
    });
    const install_ee = b.addInstallArtifact(ee_exe, .{});
    b.getInstallStep().dependOn(&install_ee.step);

    const run_ee = b.addRunArtifact(ee_exe);
    run_ee.step.dependOn(&install_ee.step);
    run_ee.addPassthruArgs();
    const ee_step = b.step("early-exit", "Run pure-CPU per-layer early-exit & byte-surprise probe on any .v6ckpt");
    ee_step.dependOn(&run_ee.step);

    const cc_mod = b.createModule(.{
        .root_source_file = b.path("src/circuit_census_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const cc_exe = b.addExecutable(.{
        .name = "resolvent-circuit-census",
        .root_module = cc_mod,
    });
    const install_cc = b.addInstallArtifact(cc_exe, .{});
    b.getInstallStep().dependOn(&install_cc.step);

    const run_cc = b.addRunArtifact(cc_exe);
    run_cc.step.dependOn(&install_cc.step);
    run_cc.addPassthruArgs();
    const cc_step = b.step("circuit-census", "Run exhaustive white-box circuit census (all L0 rotors + layer knockouts + 12 invariants)");
    cc_step.dependOn(&run_cc.step);

    const toy_mod = b.createModule(.{
        .root_source_file = b.path("src/cpu_toy_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const toy_exe = b.addExecutable(.{
        .name = "resolvent-cpu-toy",
        .root_module = toy_mod,
    });
    const install_toy = b.addInstallArtifact(toy_exe, .{});
    b.getInstallStep().dependOn(&install_toy.step);

    const me_mod = b.createModule(.{
        .root_source_file = b.path("src/mtp_ee_bench_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const me_exe = b.addExecutable(.{
        .name = "resolvent-mtp-ee",
        .root_module = me_mod,
    });
    const install_me = b.addInstallArtifact(me_exe, .{});
    b.getInstallStep().dependOn(&install_me.step);

    const bio_mod = b.createModule(.{
        .root_source_file = b.path("src/bio_bench_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const bio_exe = b.addExecutable(.{
        .name = "resolvent-bio-bench",
        .root_module = bio_mod,
    });
    const install_bio = b.addInstallArtifact(bio_exe, .{});
    b.getInstallStep().dependOn(&install_bio.step);

    const emb_mod = b.createModule(.{
        .root_source_file = b.path("src/embryo_train_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const emb_exe = b.addExecutable(.{
        .name = "resolvent-embryo-train",
        .root_module = emb_mod,
    });
    const install_emb = b.addInstallArtifact(emb_exe, .{});
    b.getInstallStep().dependOn(&install_emb.step);

    const mei_mod = b.createModule(.{
        .root_source_file = b.path("src/meiosis_bench_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const mei_exe = b.addExecutable(.{
        .name = "resolvent-meiosis",
        .root_module = mei_mod,
    });
    const install_mei = b.addInstallArtifact(mei_exe, .{});
    b.getInstallStep().dependOn(&install_mei.step);

    const alt_mod = b.createModule(.{
        .root_source_file = b.path("src/alternation_32_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const alt_exe = b.addExecutable(.{
        .name = "resolvent-alt32",
        .root_module = alt_mod,
    });
    const install_alt = b.addInstallArtifact(alt_exe, .{});
    b.getInstallStep().dependOn(&install_alt.step);

    const aut_mod = b.createModule(.{
        .root_source_file = b.path("src/rotor_autopsy_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const aut_exe = b.addExecutable(.{
        .name = "resolvent-rotor-autopsy",
        .root_module = aut_mod,
    });
    const install_aut = b.addInstallArtifact(aut_exe, .{});
    b.getInstallStep().dependOn(&install_aut.step);

    const abl_mod = b.createModule(.{
        .root_source_file = b.path("src/ablation_laws_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const abl_exe = b.addExecutable(.{
        .name = "resolvent-ablate-laws",
        .root_module = abl_mod,
    });
    const install_abl = b.addInstallArtifact(abl_exe, .{});
    b.getInstallStep().dependOn(&install_abl.step);

    // Pure-Zig sm_120a RTX 5090 Parallel 1,024-Embryo Mega-Hatchery
    const emit_arena_ptx = b.addSystemCommand(&.{
        b.graph.zig_exe,
        "build-obj",
        "-target",
        "nvptx64-cuda",
        "-mcpu",
        "sm_120a",
        "-O",
        "ReleaseFast",
        "-fno-emit-bin",
    });
    emit_arena_ptx.addFileArg(b.path("src/kernels_arena_sm120a.zig"));
    const arena_ptx = emit_arena_ptx.addPrefixedOutputFileArg("-femit-asm=", "arena_sm120a.ptx");

    const cuda_dir = b.option([]const u8, "cuda-dir", "Path to CUDA bin/lib directory containing ptxas & libcublas (default: /usr/local/cuda)") orelse "/usr/local/cuda";
    const ptxas_opt = b.option([]const u8, "ptxas", "Path to ptxas binary") orelse b.fmt("{s}/bin/ptxas", .{cuda_dir});
    const cublas_dir = b.option([]const u8, "cublas-dir", "Directory containing libcublas / libcublasLt") orelse b.fmt("{s}/lib64", .{cuda_dir});
    const cublas_so = b.option([]const u8, "cublas-so", "Optional explicit libcublas filename (e.g. libcublas.so.13)");
    const cublaslt_so = b.option([]const u8, "cublaslt-so", "Optional explicit libcublasLt filename (e.g. libcublasLt.so.13)");
    const gpu_arch = b.option([]const u8, "gpu-arch", "NVIDIA SM architecture for PTX/CUBIN (default: sm_120a)") orelse "sm_120a";

    const assemble_arena_cubin = b.addSystemCommand(&.{
        ptxas_opt,
        b.fmt("-arch={s}", .{gpu_arch}),
        "-O3",
    });
    assemble_arena_cubin.addFileArg(arena_ptx);
    assemble_arena_cubin.addArg("-o");
    const arena_cubin = assemble_arena_cubin.addOutputFileArg("arena_sm120a.cubin");

    const emit_arena256_ptx = b.addSystemCommand(&.{ b.graph.zig_exe, "build-obj", "-target", "nvptx64-cuda", "-mcpu", gpu_arch, "-O", "ReleaseFast", "-fno-emit-bin" });
    emit_arena256_ptx.addFileArg(b.path("src/kernels_arena256_sm120a.zig"));
    const arena256_ptx = emit_arena256_ptx.addPrefixedOutputFileArg("-femit-asm=", "arena256_sm120a.ptx");
    const assemble_arena256_cubin = b.addSystemCommand(&.{ ptxas_opt, b.fmt("-arch={s}", .{gpu_arch}), "-O3" });
    assemble_arena256_cubin.addFileArg(arena256_ptx);
    assemble_arena256_cubin.addArg("-o");
    const arena256_cubin = assemble_arena256_cubin.addOutputFileArg("arena256_sm120a.cubin");

    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("src/gpu_arena_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    gpu_mod.addAnonymousImport("arena_cubin", .{ .root_source_file = arena_cubin });
    gpu_mod.addAnonymousImport("arena256_cubin", .{ .root_source_file = arena256_cubin });
    gpu_mod.addLibraryPath(.{ .cwd_relative = "/usr/lib" });
    gpu_mod.addLibraryPath(.{ .cwd_relative = cublas_dir });
    gpu_mod.addRPath(.{ .cwd_relative = cublas_dir });
    gpu_mod.linkSystemLibrary("cuda", .{});
    if (cublas_so) |so| gpu_mod.addObjectFile(.{ .cwd_relative = b.fmt("{s}/{s}", .{ cublas_dir, so }) }) else gpu_mod.linkSystemLibrary("cublas", .{});
    const gpu_exe = b.addExecutable(.{
        .name = "resolvent-gpu-arena",
        .root_module = gpu_mod,
    });
    const install_gpu = b.addInstallArtifact(gpu_exe, .{});
    b.getInstallStep().dependOn(&install_gpu.step);

    const fuse_mod = b.createModule(.{
        .root_source_file = b.path("src/poly_fuse_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const fuse_exe = b.addExecutable(.{
        .name = "resolvent-poly-fuse",
        .root_module = fuse_mod,
    });
    const install_fuse = b.addInstallArtifact(fuse_exe, .{});
    b.getInstallStep().dependOn(&install_fuse.step);

    // Universal Polyploid Climber (MXFP8 + Resolvent Muon + CUDA Graphs)
    const buildCubin = struct {
        fn run(bld: *std.Build, ptxas_bin: []const u8, arch: []const u8, src: []const u8, ptx_name: []const u8, cubin_name: []const u8) struct { ptx: std.Build.LazyPath, cubin: std.Build.LazyPath } {
            const ep = bld.addSystemCommand(&.{ bld.graph.zig_exe, "build-obj", "-target", "nvptx64-cuda", "-mcpu", arch, "-O", "ReleaseFast", "-fno-emit-bin" });
            ep.addFileArg(bld.path(src));
            const ptx_f = ep.addPrefixedOutputFileArg("-femit-asm=", ptx_name);
            const ac = bld.addSystemCommand(&.{ ptxas_bin, bld.fmt("-arch={s}", .{arch}), "-O3" });
            ac.addFileArg(ptx_f);
            ac.addArg("-o");
            const cub_f = ac.addOutputFileArg(cubin_name);
            return .{ .ptx = ptx_f, .cubin = cub_f };
        }
    }.run;

    const k_res = buildCubin(b, ptxas_opt, gpu_arch, "src/kernels_sm120a.zig", "resolvent_sm120a.ptx", "resolvent_sm120a.cubin");
    const k_msl = buildCubin(b, ptxas_opt, gpu_arch, "src/kernels_mslot_sm120a.zig", "mslot_sm120a.ptx", "mslot_sm120a.cubin");
    const k_pk = buildCubin(b, ptxas_opt, gpu_arch, "src/kernels_pk_sm120a.zig", "pk_sm120a.ptx", "pk_sm120a.cubin");

    const climb_mod = b.createModule(.{
        .root_source_file = b.path("src/gpu_climb_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    climb_mod.addAnonymousImport("resolvent_sm120a_cubin", .{ .root_source_file = k_res.cubin });
    climb_mod.addAnonymousImport("resolvent_sm120a_ptx", .{ .root_source_file = k_res.ptx });
    climb_mod.addAnonymousImport("mslot_sm120a_cubin", .{ .root_source_file = k_msl.cubin });
    climb_mod.addAnonymousImport("pk_sm120a_cubin", .{ .root_source_file = k_pk.cubin });
    climb_mod.addLibraryPath(.{ .cwd_relative = "/usr/lib" });
    climb_mod.addLibraryPath(.{ .cwd_relative = cublas_dir });
    climb_mod.addRPath(.{ .cwd_relative = cublas_dir });
    climb_mod.linkSystemLibrary("cuda", .{});
    if (cublas_so) |so| climb_mod.addObjectFile(.{ .cwd_relative = b.fmt("{s}/{s}", .{ cublas_dir, so }) }) else climb_mod.linkSystemLibrary("cublas", .{});
    if (cublaslt_so) |so| climb_mod.addObjectFile(.{ .cwd_relative = b.fmt("{s}/{s}", .{ cublas_dir, so }) }) else climb_mod.linkSystemLibrary("cublasLt", .{});

    const climb_exe = b.addExecutable(.{
        .name = "resolvent-gpu-climb",
        .root_module = climb_mod,
    });
    const install_climb = b.addInstallArtifact(climb_exe, .{});
    b.getInstallStep().dependOn(&install_climb.step);

    const atlas_mod = b.createModule(.{
        .root_source_file = b.path("src/brain_atlas_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    atlas_mod.addAnonymousImport("resolvent_sm120a_cubin", .{ .root_source_file = k_res.cubin });
    atlas_mod.addAnonymousImport("resolvent_sm120a_ptx", .{ .root_source_file = k_res.ptx });
    atlas_mod.addAnonymousImport("mslot_sm120a_cubin", .{ .root_source_file = k_msl.cubin });
    atlas_mod.addAnonymousImport("pk_sm120a_cubin", .{ .root_source_file = k_pk.cubin });
    atlas_mod.addLibraryPath(.{ .cwd_relative = "/usr/lib" });
    atlas_mod.addLibraryPath(.{ .cwd_relative = cublas_dir });
    atlas_mod.addRPath(.{ .cwd_relative = cublas_dir });
    atlas_mod.linkSystemLibrary("cuda", .{});
    if (cublas_so) |so| atlas_mod.addObjectFile(.{ .cwd_relative = b.fmt("{s}/{s}", .{ cublas_dir, so }) }) else atlas_mod.linkSystemLibrary("cublas", .{});
    if (cublaslt_so) |so| atlas_mod.addObjectFile(.{ .cwd_relative = b.fmt("{s}/{s}", .{ cublas_dir, so }) }) else atlas_mod.linkSystemLibrary("cublasLt", .{});

    const atlas_exe = b.addExecutable(.{
        .name = "resolvent-brain-atlas",
        .root_module = atlas_mod,
    });
    const install_atlas = b.addInstallArtifact(atlas_exe, .{});
    b.getInstallStep().dependOn(&install_atlas.step);

    const vgen_mod = b.createModule(.{
        .root_source_file = b.path("src/voice_gen_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const vgen_exe = b.addExecutable(.{
        .name = "resolvent-voice-gen",
        .root_module = vgen_mod,
    });
    const install_vgen = b.addInstallArtifact(vgen_exe, .{});
    b.getInstallStep().dependOn(&install_vgen.step);
}
