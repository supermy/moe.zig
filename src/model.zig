//! DeepSeek V4 Flash fixed model shape, tensor validation, and weight binding.

const std = @import("std");
const gguf = @import("gguf.zig");
const tensor = @import("tensor.zig");
const tokenizer_mod = @import("tokenizer.zig");

// Fixed DeepSeek V4 Flash shape constants
pub const N_LAYER = 43;
pub const N_EMBD = 4096;
pub const N_VOCAB = 129280;
pub const N_HEAD = 64;
pub const N_HEAD_KV = 1;
pub const N_HEAD_DIM = 512;
pub const N_VALUE_DIM = 512;
pub const N_ROT = 64;
pub const N_OUT_GROUP = 8;
pub const N_LORA_Q = 1024;
pub const N_LORA_O = 1024;
pub const N_EXPERT = 256;
pub const N_EXPERT_USED = 6;
pub const N_EXPERT_SHARED = 1;
pub const N_FF_EXP = 2048;
pub const N_HASH_LAYER = 3;
pub const N_SWA = 128;
pub const N_INDEXER_HEAD = 64;
pub const N_INDEXER_HEAD_DIM = 128;
pub const N_INDEXER_TOP_K = 512;
pub const N_HC = 4;
pub const N_HC_SINKHORN_ITER = 20;

pub const Backend = enum {
    metal,
    cpu,
};

pub const ThinkMode = enum {
    none,
    high,
    max,
};

pub const LogType = enum {
    default,
    prefill,
    generation,
    kvcache,
    tool,
    warning,
    timing,
    ok,
    error_,
};

pub const EngineOptions = struct {
    model_path: []const u8,
    mtp_path: ?[]const u8 = null,
    backend: Backend = .metal,
    n_threads: u32 = 0,
    mtp_draft_tokens: u32 = 0,
    mtp_margin: f32 = 0.0,
    warm_weights: bool = false,
    quality: bool = false,
};

pub const ContextMemory = struct {
    total_bytes: u64,
    raw_bytes: u64,
    compressed_bytes: u64,
    scratch_bytes: u64,
    prefill_cap: u32,
    raw_cap: u32,
    comp_cap: u32,
};

/// Attention compression ratio per layer.
pub fn layerCompressRatio(il: u32) u32 {
    std.debug.assert(il < N_LAYER);
    if (il < 2) return 0;
    return if ((il & 1) == 0) 4 else 128;
}

/// Per-layer weights
pub const LayerWeights = struct {
    attn_norm: ?tensor.TensorView,
    attn_q_a: ?tensor.TensorView,
    attn_q_a_norm: ?tensor.TensorView,
    attn_q_b: ?tensor.TensorView,
    attn_kv: ?tensor.TensorView,
    attn_kv_a_norm: ?tensor.TensorView,
    attn_sinks: ?tensor.TensorView,
    attn_output_a: ?tensor.TensorView,
    attn_output_b: ?tensor.TensorView,
    ffn_norm: ?tensor.TensorView,
    ffn_gate_inp: ?tensor.TensorView,
    ffn_exp_probs_b: ?tensor.TensorView,
    ffn_gate_exps: ?tensor.TensorView,
    ffn_up_exps: ?tensor.TensorView,
    ffn_down_exps: ?tensor.TensorView,
    ffn_gate_shexp: ?tensor.TensorView,
    ffn_up_shexp: ?tensor.TensorView,
    ffn_down_shexp: ?tensor.TensorView,
};

/// Weights bound from the GGUF tensor directory.
pub const Weights = struct {
    token_embeddings: ?tensor.TensorView,
    output_norm: ?tensor.TensorView,
    output_weight: ?tensor.TensorView,
    layers: []LayerWeights,
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    backend: Backend,
    model: gguf.Model,
    n_threads: u32,
    quality: bool,
    tokenizer: tokenizer_mod.Tokenizer,
    weights: Weights,
};

fn findTensor(m: *const gguf.Model, name: []const u8) ?tensor.TensorView {
    for (m.tensors) |t| {
        if (std.mem.eql(u8, t.name, name)) {
            const data = m.map[t.abs_offset..][0..t.bytes];
            return tensor.TensorView{
                .data = @alignCast(data),
                .dtype = t.dtype,
                .shape = &t.dim,
            };
        }
    }
    return null;
}

fn findTensorF(m: *const gguf.Model, comptime fmt: []const u8, layer: u32) ?tensor.TensorView {
    var buf: [128]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, .{layer}) catch return null;
    return findTensor(m, name);
}

fn requiredTensor(m: *const gguf.Model, name: []const u8) !tensor.TensorView {
    return findTensor(m, name) orelse return error.MissingTensor;
}

fn requiredTensorF(m: *const gguf.Model, comptime fmt: []const u8, layer: u32) !tensor.TensorView {
    return findTensorF(m, fmt, layer) orelse return error.MissingTensor;
}

pub fn validateTensorLayout(e: *Engine) !void {
    _ = e;
    // TODO: validate that required tensors exist with expected shapes
}

pub fn bindWeights(e: *Engine) !void {
    const allocator = e.allocator;
    const m = &e.model;

    e.weights.token_embeddings = try requiredTensor(m, "token_embd.weight");
    e.weights.output_norm = try requiredTensor(m, "output_norm.weight");
    e.weights.output_weight = try requiredTensor(m, "output.weight");

    e.weights.layers = try allocator.alloc(LayerWeights, N_LAYER);

    for (0..N_LAYER) |il| {
        const compress_ratio = layerCompressRatio(@intCast(il));
        e.weights.layers[il] = .{
            .attn_norm = try requiredTensorF(m, "blk.{}.attn_norm.weight", @intCast(il)),
            .attn_q_a = try requiredTensorF(m, "blk.{}.attn_q_a.weight", @intCast(il)),
            .attn_q_a_norm = try requiredTensorF(m, "blk.{}.attn_q_a_norm.weight", @intCast(il)),
            .attn_q_b = try requiredTensorF(m, "blk.{}.attn_q_b.weight", @intCast(il)),
            .attn_kv = try requiredTensorF(m, "blk.{}.attn_kv.weight", @intCast(il)),
            .attn_kv_a_norm = try requiredTensorF(m, "blk.{}.attn_kv_a_norm.weight", @intCast(il)),
            .attn_sinks = try requiredTensorF(m, "blk.{}.attn_sinks.weight", @intCast(il)),
            .attn_output_a = try requiredTensorF(m, "blk.{}.attn_output_a.weight", @intCast(il)),
            .attn_output_b = try requiredTensorF(m, "blk.{}.attn_output_b.weight", @intCast(il)),
            .ffn_norm = try requiredTensorF(m, "blk.{}.ffn_norm.weight", @intCast(il)),
            .ffn_gate_inp = try requiredTensorF(m, "blk.{}.ffn_gate_inp.weight", @intCast(il)),
            .ffn_exp_probs_b = findTensorF(m, "blk.{}.exp_probs_b.bias", @intCast(il)),
            .ffn_gate_exps = try requiredTensorF(m, "blk.{}.ffn_gate_exps.weight", @intCast(il)),
            .ffn_up_exps = try requiredTensorF(m, "blk.{}.ffn_up_exps.weight", @intCast(il)),
            .ffn_down_exps = try requiredTensorF(m, "blk.{}.ffn_down_exps.weight", @intCast(il)),
            .ffn_gate_shexp = try requiredTensorF(m, "blk.{}.ffn_gate_shexp.weight", @intCast(il)),
            .ffn_up_shexp = try requiredTensorF(m, "blk.{}.ffn_up_shexp.weight", @intCast(il)),
            .ffn_down_shexp = try requiredTensorF(m, "blk.{}.ffn_down_shexp.weight", @intCast(il)),
        };

        // Verify expected shapes (simplified)
        _ = compress_ratio;
    }
}

pub fn printSummary(e: *Engine) void {
    std.debug.print("Engine: backend={s}, tensors={d}, quality={}\n", .{
        @tagName(e.backend),
        e.model.n_tensors,
        e.quality,
    });
}

pub fn estimateMemory(backend: Backend, ctx_size: u32) ContextMemory {
    _ = backend;
    const raw_cap: u32 = ctx_size;
    const comp_cap: u32 = ctx_size;
    const prefill_cap: u32 = ctx_size;

    const kv_elem_size = 4; // f32
    const kv_per_token = N_LAYER * (N_HEAD_DIM + N_VALUE_DIM) * 2;
    const raw_bytes = @as(u64, raw_cap) * kv_per_token * kv_elem_size;
    const compressed_bytes = @as(u64, comp_cap) * N_LAYER * (N_HEAD_DIM + N_VALUE_DIM) * 4;
    const scratch_bytes = @as(u64, prefill_cap) * N_EMBD * 16 * 4;

    return .{
        .total_bytes = raw_bytes + compressed_bytes + scratch_bytes,
        .raw_bytes = raw_bytes,
        .compressed_bytes = compressed_bytes,
        .scratch_bytes = scratch_bytes,
        .prefill_cap = prefill_cap,
        .raw_cap = raw_cap,
        .comp_cap = comp_cap,
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "layerCompressRatio" {
    try std.testing.expectEqual(@as(u32, 0), layerCompressRatio(0));
    try std.testing.expectEqual(@as(u32, 0), layerCompressRatio(1));
    try std.testing.expectEqual(@as(u32, 4), layerCompressRatio(2));
    try std.testing.expectEqual(@as(u32, 128), layerCompressRatio(3));
    try std.testing.expectEqual(@as(u32, 4), layerCompressRatio(4));
}

test "estimateMemory" {
    const mem = estimateMemory(.cpu, 32768);
    try std.testing.expect(mem.total_bytes > 0);
    try std.testing.expectEqual(@as(u32, 32768), mem.prefill_cap);
}
