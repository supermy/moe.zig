//! CPU reference kernels for dense matmul, RMS norm, RoPE, and softmax.

const std = @import("std");
const model = @import("model.zig");
const quantize = @import("quantize.zig");
const gguf = @import("gguf.zig");

// ---------------------------------------------------------------------------
// F16 <-> F32 conversion
// ---------------------------------------------------------------------------

pub inline fn f16ToF32(h: u16) f32 {
    const sign: u32 = @as(u32, h & 0x8000) << 16;
    const exponent: u32 = @as(u32, h & 0x7C00) >> 10;
    const mantissa: u32 = @as(u32, h & 0x03FF);
    if (exponent == 0) {
        if (mantissa == 0) return @bitCast(sign);
        const v = @as(f32, @floatFromInt(mantissa)) * 5.9604645e-8;
        return if (sign != 0) -v else v;
    }
    if (exponent == 31) {
        if (mantissa == 0) return @bitCast(sign | 0x7F800000);
        return @bitCast(sign | 0x7FC00000);
    }
    const e = @as(u32, (exponent + 112)) << 23;
    const m = mantissa << 13;
    return @bitCast(sign | e | m);
}

// ---------------------------------------------------------------------------
// Basic linear algebra
// ---------------------------------------------------------------------------

pub fn vecScale(out: []f32, inp: []const f32, scale: f32) void {
    std.debug.assert(out.len == inp.len);
    for (out, inp) |*o, v| o.* = v * scale;
}

pub fn vecAdd(out: []f32, a: []const f32, b: []const f32) void {
    std.debug.assert(out.len == a.len and a.len == b.len);
    for (out, a, b) |*o, av, bv| o.* = av + bv;
}

pub fn vecMul(out: []f32, a: []const f32, b: []const f32) void {
    std.debug.assert(out.len == a.len and a.len == b.len);
    for (out, a, b) |*o, av, bv| o.* = av * bv;
}

pub fn vecZero(out: []f32) void {
    @memset(out, 0);
}

pub fn vecCopy(dst: []f32, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    @memcpy(dst, src);
}

// ---------------------------------------------------------------------------
// RMS Normalization
// ---------------------------------------------------------------------------

pub fn rmsNorm(out: []f32, inp: []const f32, weight: ?[]const f32, eps: f32) void {
    std.debug.assert(out.len == inp.len);
    var sum: f32 = 0;
    for (inp) |v| sum += v * v;
    const scale = 1.0 / std.math.sqrt(sum / @as(f32, @floatFromInt(inp.len)) + eps);
    if (weight) |w| {
        for (out, inp, w) |*o, v, wi| o.* = v * scale * wi;
    } else {
        for (out, inp) |*o, v| o.* = v * scale;
    }
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

pub fn softmax(out: []f32, inp: []const f32) void {
    std.debug.assert(out.len == inp.len);
    var max_val: f32 = inp[0];
    for (inp[1..]) |v| {
        if (v > max_val) max_val = v;
    }
    var sum: f32 = 0;
    for (out, inp) |*o, v| {
        const e = std.math.exp(v - max_val);
        o.* = e;
        sum += e;
    }
    const inv_sum = 1.0 / sum;
    for (out) |*o| o.* *= inv_sum;
}

// ---------------------------------------------------------------------------
// RoPE (Rotary Positional Embedding)
// ---------------------------------------------------------------------------

pub fn ropeInplace(qk: []f32, n_head: u32, head_dim: u32, n_rot: u32, pos: u32, layer_idx: u32, inverse: bool) void {
    std.debug.assert(qk.len >= n_head * head_dim);
    const base: f32 = 500000.0;
    const factor: f32 = 1.0;
    const hf: f32 = @floatFromInt(head_dim);
    const scale: f32 = factor * std.math.pow(f32, factor, 1.0 / hf);

    var h: u32 = 0;
    while (h < n_head) : (h += 1) {
        var i: u32 = 0;
        while (i < n_rot) : (i += 2) {
            const idx1 = h * head_dim + i;
            const idx2 = idx1 + 1;
            const fi: f32 = @floatFromInt(i);
            const inv_freq = 1.0 / (scale * std.math.pow(f32, base, fi / hf));
            const p: f32 = @floatFromInt(pos);
            const theta = p * inv_freq + @as(f32, @floatFromInt(layer_idx)) * 0.25;
            const cos_t = @cos(theta);
            var sin_t = @sin(theta);
            if (inverse) sin_t = -sin_t;
            const v0 = qk[idx1];
            const v1 = qk[idx2];
            qk[idx1] = v0 * cos_t - v1 * sin_t;
            qk[idx2] = v0 * sin_t + v1 * cos_t;
        }
    }
}

// ---------------------------------------------------------------------------
// SiLU (Swish) activation
// ---------------------------------------------------------------------------

pub inline fn silu(x: f32) f32 {
    return x / (1.0 + std.math.exp(-x));
}

// ---------------------------------------------------------------------------
// Sigmoid
// ---------------------------------------------------------------------------

pub inline fn sigmoid(x: f32) f32 {
    if (x >= 0) {
        const z = std.math.exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        const z = std.math.exp(x);
        return z / (1.0 + z);
    }
}

// ---------------------------------------------------------------------------
// Matmul: generic (naive reference)
// ---------------------------------------------------------------------------

pub fn matmul(out: []f32, a: []const f32, b: []const f32, m: usize, n: usize, k: usize) void {
    // a: m x k, b: k x n, out: m x n
    std.debug.assert(a.len >= m * k);
    std.debug.assert(b.len >= k * n);
    std.debug.assert(out.len >= m * n);
    @memset(out[0 .. m * n], 0);
    const BLOCK: usize = 64;
    var bi: usize = 0;
    while (bi < m) : (bi += BLOCK) {
        var bj: usize = 0;
        while (bj < n) : (bj += BLOCK) {
            var bp: usize = 0;
            while (bp < k) : (bp += BLOCK) {
                const i_max = @min(bi + BLOCK, m);
                const j_max = @min(bj + BLOCK, n);
                const p_max = @min(bp + BLOCK, k);
                for (bi..i_max) |i| {
                    for (bp..p_max) |p| {
                        const av = a[i * k + p];
                        for (bj..j_max) |j| {
                            out[i * n + j] += av * b[p * n + j];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Matvec: matrix-vector multiplication
// ---------------------------------------------------------------------------

pub fn matvec(out: []f32, mat: []const f32, vec: []const f32, rows: usize, cols: usize) void {
    std.debug.assert(mat.len >= rows * cols);
    std.debug.assert(vec.len >= cols);
    std.debug.assert(out.len >= rows);
    for (0..rows) |i| {
        var sum: f32 = 0;
        for (0..cols) |j| {
            sum += mat[i * cols + j] * vec[j];
        }
        out[i] = sum;
    }
}

// ---------------------------------------------------------------------------
// Quantized matvec: Q8_0
// ---------------------------------------------------------------------------

pub fn matvecQ8_0(out: []f32, weight_data: []const u8, vec: []const f32, rows: usize, cols: usize) void {
    const block_size = quantize.QK_K;
    const block_bytes = @sizeOf(quantize.BlockQ8_0);
    const blocks_per_row = (cols + block_size - 1) / block_size;

    for (0..rows) |i| {
        var sum: f32 = 0;
        for (0..blocks_per_row) |jb| {
            const block_offset = (i * blocks_per_row + jb) * block_bytes;
            const block = std.mem.bytesAsValue(quantize.BlockQ8_0, weight_data[block_offset..][0..block_bytes]);
            const d = f16ToF32(block.d);
            const n_ele = @min(block_size, cols - jb * block_size);
            for (0..n_ele) |k| {
                sum += d * @as(f32, @floatFromInt(block.qs[k])) * vec[jb * block_size + k];
            }
        }
        out[i] = sum;
    }
}

// ---------------------------------------------------------------------------
// Quantized matvec: Q8_K
// ---------------------------------------------------------------------------

pub fn matvecQ8_K(out: []f32, weight_data: []const u8, vec: []const f32, rows: usize, cols: usize) void {
    const block_size = quantize.QK_K;
    const block_bytes = @sizeOf(quantize.BlockQ8_K);
    const blocks_per_row = (cols + block_size - 1) / block_size;

    for (0..rows) |i| {
        var sum: f32 = 0;
        for (0..blocks_per_row) |jb| {
            const block_offset = (i * blocks_per_row + jb) * block_bytes;
            const block = std.mem.bytesAsValue(quantize.BlockQ8_K, weight_data[block_offset..][0..block_bytes]);
            const d = block.d;
            const n_ele = @min(block_size, cols - jb * block_size);
            for (0..n_ele) |k| {
                sum += d * @as(f32, @floatFromInt(block.qs[k])) * vec[jb * block_size + k];
            }
        }
        out[i] = sum;
    }
}

// ---------------------------------------------------------------------------
// Dequantize block to f32 slice
// ---------------------------------------------------------------------------

pub fn dequantizeQ8_K(block: *const quantize.BlockQ8_K, out: []f32) void {
    for (0..quantize.QK_K) |i| {
        out[i] = block.d * @as(f32, @floatFromInt(block.qs[i]));
    }
}

pub fn dequantizeQ8_0(block: *const quantize.BlockQ8_0, out: []f32) void {
    const d = f16ToF32(block.d);
    for (0..32) |i| {
        out[i] = d * @as(f32, @floatFromInt(block.qs[i]));
    }
}

// ---------------------------------------------------------------------------
// Hyper-Connection helpers
// ---------------------------------------------------------------------------

pub fn hcWeightedSum(out: []f32, hc_state: []const f32, weights: []const f32, n_embd: u32, n_hc: u32) void {
    std.debug.assert(out.len >= n_embd);
    std.debug.assert(hc_state.len >= n_hc * n_embd);
    std.debug.assert(weights.len >= n_hc);
    @memset(out[0..n_embd], 0);
    for (0..n_hc) |h| {
        const w = weights[h];
        const src = hc_state[h * n_embd ..][0..n_embd];
        for (out[0..n_embd], src) |*o, s| o.* += w * s;
    }
}

pub fn hcPreFromState(
    model_ptr: *const model.Engine,
    fn_tensor: []const u8,
    scale_tensor: []const u8,
    base_tensor: []const u8,
    inp_hc: []f32,
    cur: []f32,
    post: []f32,
    comb: []f32,
    hc_flat: []f32,
) void {
    _ = model_ptr;
    _ = fn_tensor;
    _ = scale_tensor;
    _ = base_tensor;
    _ = inp_hc;
    _ = cur;
    _ = post;
    _ = comb;
    _ = hc_flat;
    // TODO: implement hyper-connection pre-transformation
}

// ---------------------------------------------------------------------------
// KV cache helpers
// ---------------------------------------------------------------------------

pub fn kvCachePushRaw(cache_kv: *std.ArrayList(f32), new_kv: []const f32) !void {
    try cache_kv.appendSlice(new_kv);
}

// ---------------------------------------------------------------------------
// Embedding lookup
// ---------------------------------------------------------------------------

pub fn embedTokenF16(token_id: i32, embd_data: []const u8, n_embd: u32, out: []f32) void {
    std.debug.assert(out.len >= n_embd);
    const offset: usize = @as(usize, @intCast(token_id)) * n_embd * 2;
    for (0..n_embd) |i| {
        const h = std.mem.readInt(u16, embd_data[offset + i * 2 ..][0..2], .little);
        out[i] = f16ToF32(h);
    }
}

// ---------------------------------------------------------------------------
// Top-k sampling helpers
// ---------------------------------------------------------------------------

pub fn sampleArgmax(logits: []const f32) u32 {
    var best: u32 = 0;
    var best_val = logits[0];
    for (logits, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best = @intCast(i);
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "f16 conversion" {
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), f16ToF32(0x3C00), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), f16ToF32(0xC000), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), f16ToF32(0x0000), 1e-6);
}

test "rms norm" {
    var out: [4]f32 = undefined;
    const inp = [_]f32{ 1, 2, 3, 4 };
    rmsNorm(&out, &inp, null, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.365148), out[0], 1e-5);
}

test "softmax" {
    var out: [3]f32 = undefined;
    const inp = [_]f32{ 1, 2, 3 };
    softmax(&out, &inp);
    const sum = out[0] + out[1] + out[2];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
}
