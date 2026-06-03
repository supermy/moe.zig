const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Core engine module
    const engine_mod = b.createModule(.{
        .root_source_file = b.path("src/engine.zig"),
        .target = target,
        .optimize = optimize,
    });

    // CLI executable
    const cli_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_mod.addImport("engine", engine_mod);
    const cli = b.addExecutable(.{
        .name = "moe",
        .root_module = cli_mod,
    });
    b.installArtifact(cli);

    // Server executable
    const server_mod = b.createModule(.{
        .root_source_file = b.path("src/server.zig"),
        .target = target,
        .optimize = optimize,
    });
    server_mod.addImport("engine", engine_mod);
    const server = b.addExecutable(.{
        .name = "moe-server",
        .root_module = server_mod,
    });
    b.installArtifact(server);

    // Run CLI
    const run_cli = b.addRunArtifact(cli);
    run_cli.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cli.addArgs(args);
    }
    const run_step = b.step("run", "Run the CLI");
    run_step.dependOn(&run_cli.step);

    // Tests
    const engine_tests = b.addTest(.{
        .root_module = engine_mod,
    });

    const gguf_test_mod = b.createModule(.{
        .root_source_file = b.path("src/gguf.zig"),
        .target = target,
        .optimize = optimize,
    });
    const gguf_tests = b.addTest(.{
        .root_module = gguf_test_mod,
    });

    const cpu_test_mod = b.createModule(.{
        .root_source_file = b.path("src/cpu_kernels.zig"),
        .target = target,
        .optimize = optimize,
    });
    const cpu_tests = b.addTest(.{
        .root_module = cpu_test_mod,
    });

    const run_engine_tests = b.addRunArtifact(engine_tests);
    const run_gguf_tests = b.addRunArtifact(gguf_tests);
    const run_cpu_tests = b.addRunArtifact(cpu_tests);

    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_engine_tests.step);
    test_step.dependOn(&run_gguf_tests.step);
    test_step.dependOn(&run_cpu_tests.step);
}
