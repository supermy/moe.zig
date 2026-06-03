//! TileLang GPU kernel stubs for moe.zig
//!
//! TileLang is a Python DSL for writing high-performance GPU kernels.
//! This module contains Zig bindings and dispatch logic.

const std = @import("std");

/// Placeholder for dense matrix multiplication GPU kernel.
pub fn denseMatmul(
    allocator: std.mem.Allocator,
    out: []f32,
    a: []const f32,
    b: []const f32,
    m: u32,
    n: u32,
    k: u32,
) !void {
    _ = allocator;
    _ = out;
    _ = a;
    _ = b;
    _ = m;
    _ = n;
    _ = k;
    return error.NotImplemented;
}

/// Placeholder for MoE expert dispatch GPU kernel.
pub fn moeDispatch(
    allocator: std.mem.Allocator,
    out: []f32,
    gate_logits: []const f32,
    expert_weights: []const f8,
    n_expert: u32,
    n_used: u32,
) !void {
    _ = allocator;
    _ = out;
    _ = gate_logits;
    _ = expert_weights;
    _ = n_expert;
    _ = n_used;
    return error.NotImplemented;
}

/// Placeholder for Flash Attention GPU kernel.
pub fn flashAttention(
    allocator: std.mem.Allocator,
    out: []f32,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    n_heads: u32,
    head_dim: u32,
    seq_len: u32,
) !void {
    _ = allocator;
    _ = out;
    _ = q;
    _ = k_cache;
    _ = v_cache;
    _ = n_heads;
    _ = head_dim;
    _ = seq_len;
    return error.NotImplemented;
}
