//! OpenAI/Anthropic-compatible HTTP server for moe.zig inference engine.

const std = @import("std");
const engine = @import("engine");

const usage =
    \\Usage: moe-server [options]
    \\
    \\  -m, --model <path>           GGUF model path (default: ./moe.gguf)
    \\  --cpu                        Use CPU backend
    \\  --ctx <size>                 Context size (default: 32768)
    \\  --kv-disk-dir <path>         Disk KV cache directory
    \\  --kv-disk-space-mb <mb>      Disk KV cache space limit
    \\  --port <port>                HTTP port (default: 8000)
    \\  -h, --help                   Show this help
    \\
;

const RequestContext = struct {
    allocator: std.mem.Allocator,
    engine: *engine.Engine,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();

    engine.init();

    var args = init.minimal.args.iterate();

    _ = args.next(); // skip program name

    var model_path: []const u8 = "moe.gguf";
    var backend = engine.Backend.metal;
    var ctx_size: u32 = 32768;
    var port: u16 = 8000;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print("{s}", .{usage});
            return;
        } else if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) {
            model_path = args.next() orelse return error.MissingArgument;
        } else if (std.mem.eql(u8, arg, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, arg, "--ctx")) {
            const val = args.next() orelse return error.MissingArgument;
            ctx_size = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--kv-disk-dir")) {
            _ = args.next();
        } else if (std.mem.eql(u8, arg, "--kv-disk-space-mb")) {
            _ = args.next() orelse return error.MissingArgument;
        } else if (std.mem.eql(u8, arg, "--port")) {
            const val = args.next() orelse return error.MissingArgument;
            port = try std.fmt.parseInt(u16, val, 10);
        }
    }

    const options = engine.EngineOptions{
        .model_path = model_path,
        .backend = backend,
    };

    const e = try engine.engineOpen(allocator, options);
    defer engine.engineClose(e);

    engine.engineSummary(e);

    std.debug.print("Server listening on http://127.0.0.1:{d}/ (ctx={d})\n", .{ port, ctx_size });
    std.debug.print("Note: HTTP server implementation is a placeholder.\n", .{});
}
