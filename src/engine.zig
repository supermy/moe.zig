//! moe.zig - DeepSeek V4 Flash inference engine (Zig port of ds4.c)
//!
//! This module owns the public engine boundary: model loading, tokenization,
//! session management, and inference entry points.

const std = @import("std");
const gguf = @import("gguf.zig");
const quantize = @import("quantize.zig");
const tensor = @import("tensor.zig");
const model = @import("model.zig");
const session = @import("session.zig");
const tokenizer_mod = @import("tokenizer.zig");
const cpu = @import("cpu_kernels.zig");
const eval = @import("eval.zig");

// Re-export key types for consumers
pub const Engine = model.Engine;
pub const evalOne = eval.evalOne;
pub const Session = session.Session;
pub const Tokens = session.Tokens;
pub const TokenScore = session.TokenScore;
pub const Backend = model.Backend;
pub const ThinkMode = model.ThinkMode;
pub const LogType = model.LogType;
pub const EngineOptions = model.EngineOptions;
pub const ContextMemory = model.ContextMemory;
pub const Tokenizer = tokenizer_mod.Tokenizer;

/// Initialize the global thread pool and quant tables.
pub fn init() void {
    quantize.initTables();
}

/// Open a GGUF model and create an inference engine.
pub fn engineOpen(allocator: std.mem.Allocator, options: EngineOptions) !*Engine {
    var e = try allocator.create(Engine);
    errdefer allocator.destroy(e);

    e.* = .{
        .allocator = allocator,
        .backend = options.backend,
        .model = undefined,
        .n_threads = options.n_threads,
        .quality = options.quality,
        .tokenizer = tokenizer_mod.Tokenizer.init(allocator),
        .weights = .{
            .token_embeddings = null,
            .output_norm = null,
            .output_weight = null,
            .layers = &[_]model.LayerWeights{},
        },
    };

    // Load the GGUF model via mmap
    try gguf.modelOpen(allocator, options.model_path, &e.model, options.backend == .metal);
    errdefer gguf.modelClose(&e.model);

    // Validate tensor layout against DeepSeek V4 Flash fixed shape
    try model.validateTensorLayout(e);

    // Bind tensors to engine weights
    try model.bindWeights(e);

    // Prefetch mapping for CPU path
    if (options.backend == .cpu) {
        gguf.modelPrefetchCpuMapping(&e.model);
    }

    return e;
}

/// Close an engine and release all associated resources.
pub fn engineClose(e: *Engine) void {
    const allocator = e.allocator;
    e.tokenizer.deinit();
    gguf.modelClose(&e.model);
    allocator.destroy(e);
}

/// Print a summary of the loaded model.
pub fn engineSummary(e: *Engine) void {
    model.printSummary(e);
}

/// Convert text into token IDs.
pub fn tokenizeText(e: *Engine, text: []const u8, out: *Tokens) !void {
    var temp = std.array_list.Managed(i32).init(e.allocator);
    defer temp.deinit();
    try e.tokenizer.encode(text, &temp);
    for (temp.items) |id| try out.push(id);
}

/// Convert token IDs into text.
pub fn decodeTokens(e: *Engine, token_ids: []const i32, out: *std.array_list.Managed(u8)) !void {
    try e.tokenizer.decode(token_ids, out);
}

/// Estimate memory required for a given context size.
pub fn contextMemoryEstimate(backend: Backend, ctx_size: u32) ContextMemory {
    return model.estimateMemory(backend, ctx_size);
}

/// Write a colored log message.
pub fn log(fp: std.fs.File, log_type: LogType, comptime fmt: []const u8, args: anytype) void {
    const color_code = switch (log_type) {
        .prefill, .timing => "\x1b[36m",
        .generation, .ok => "\x1b[32m",
        .kvcache => "\x1b[33m",
        .tool => "\x1b[90m",
        .warning => "\x1b[38;5;208m",
        .error_ => "\x1b[31m",
        else => "",
    };
    const tty = std.posix.isatty(fp.handle);
    if (tty and color_code.len > 0) {
        fp.writer().print("{s}" ++ fmt ++ "\x1b[0m", args) catch {};
    } else {
        fp.writer().print(fmt, args) catch {};
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "engine basics" {
    try std.testing.expect(@sizeOf(Engine) > 0);
}
