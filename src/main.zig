//! CLI entry point for moe.zig inference engine.

const std = @import("std");
const engine = @import("engine");

const usage =
    \\Usage: moe [options]
    \\
    \\  -m, --model <path>    GGUF model path (default: ./moe.gguf)
    \\  -p, --prompt <text>   One-shot prompt
    \\  --cpu                 Use CPU backend
    \\  --ctx <size>          Context size (default: 32768)
    \\  -n <tokens>           Number of tokens to generate (default: 256)
    \\  --nothink             Disable thinking mode
    \\  --think-max           Enable Think Max mode
    \\  -t <n>                Number of threads
    \\  --temperature <t>     Sampling temperature (default: 0.8)
    \\  --top-p <p>           Top-p sampling (default: 0.95)
    \\  --top-k <k>           Top-k sampling (default: 40)
    \\  --seed <s>            Random seed
    \\  -h, --help            Show this help
    \\
;

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();

    engine.init();

    var args = init.minimal.args.iterate();

    _ = args.next(); // skip program name

    var model_path: []const u8 = "moe.gguf";
    var prompt: ?[]const u8 = null;
    var backend = engine.Backend.metal;
    var ctx_size: u32 = 32768;
    var n_predict: u32 = 256;
    var think_mode = engine.ThinkMode.high;
    var n_threads: u32 = 0;
    var temperature: f32 = 0.8;
    var top_p: f32 = 0.95;
    var top_k: i32 = 40;
    var seed: u64 = 0;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            std.debug.print("{s}", .{usage});
            return;
        } else if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) {
            model_path = args.next() orelse return error.MissingArgument;
        } else if (std.mem.eql(u8, arg, "-p") or std.mem.eql(u8, arg, "--prompt")) {
            prompt = args.next() orelse return error.MissingArgument;
        } else if (std.mem.eql(u8, arg, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, arg, "--ctx")) {
            const val = args.next() orelse return error.MissingArgument;
            ctx_size = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "-n")) {
            const val = args.next() orelse return error.MissingArgument;
            n_predict = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--nothink")) {
            think_mode = .none;
        } else if (std.mem.eql(u8, arg, "--think-max")) {
            think_mode = .max;
        } else if (std.mem.eql(u8, arg, "-t")) {
            const val = args.next() orelse return error.MissingArgument;
            n_threads = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--temperature")) {
            const val = args.next() orelse return error.MissingArgument;
            temperature = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, arg, "--top-p")) {
            const val = args.next() orelse return error.MissingArgument;
            top_p = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            const val = args.next() orelse return error.MissingArgument;
            top_k = try std.fmt.parseInt(i32, val, 10);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            const val = args.next() orelse return error.MissingArgument;
            seed = try std.fmt.parseInt(u64, val, 10);
        }
    }

    const options = engine.EngineOptions{
        .model_path = model_path,
        .backend = backend,
        .n_threads = n_threads,
    };

    const e = try engine.engineOpen(allocator, options);
    defer engine.engineClose(e);

    engine.engineSummary(e);

    if (prompt) |p| {
        std.debug.print("Prompt: {s}\n", .{p});
        std.debug.print("Think mode: {s}, ctx={d}, n={d}, temp={d:.2}, top_p={d:.2}, top_k={d}\n", .{
            @tagName(think_mode),
            ctx_size,
            n_predict,
            temperature,
            top_p,
            top_k,
        });

        // Tokenize
        var tokens = engine.Tokens.init(allocator);
        defer tokens.deinit();
        try engine.tokenizeText(e, p, &tokens);
        std.debug.print("Tokens: {d}\n", .{tokens.len()});

        // Create session
        var s = try engine.Session.create(allocator, e, ctx_size);
        defer s.free();

        // Prefill
        try s.sync(&tokens);
        std.debug.print("Prefill done, pos={d}\n", .{s.pos});

        // Generate
        var rng = std.Random.DefaultPrng.init(seed);
        var token_ids = std.array_list.Managed(i32).init(allocator);
        defer token_ids.deinit();

        var i: u32 = 0;
        while (i < n_predict) : (i += 1) {
            const next_token = s.sample(temperature, top_k, top_p, 0.0, &rng);
            if (next_token == 0) break; // EOS
            try s.eval(next_token);
            try token_ids.append(next_token);
        }

        std.debug.print("Generated {d} tokens\n", .{i});

        var output = std.array_list.Managed(u8).init(allocator);
        defer output.deinit();
        try engine.decodeTokens(e, token_ids.items, &output);
        std.debug.print("Output: {s}\n", .{output.items});
    } else {
        std.debug.print("Interactive mode not yet implemented. Use -p <prompt>.\n", .{});
    }
}
