//! Simple tensor types and memory views used by the CPU reference path.

const std = @import("std");
const gguf = @import("gguf.zig");

pub const TensorView = struct {
    data: []align(4) const u8,
    dtype: gguf.TensorType,
    shape: []const u64,

    pub fn f32Slice(self: TensorView) []const f32 {
        std.debug.assert(self.dtype == .f32);
        return std.mem.bytesAsSlice(f32, self.data);
    }

    pub fn f16Slice(self: TensorView) []const u16 {
        std.debug.assert(self.dtype == .f16);
        return std.mem.bytesAsSlice(u16, self.data);
    }

    pub fn byteOffset(self: TensorView, offset: u64) TensorView {
        return .{
            .data = self.data[offset..],
            .dtype = self.dtype,
            .shape = self.shape,
        };
    }
};

pub fn tensorBytes(elements: u64, dtype: gguf.TensorType) !u64 {
    return gguf.tensorNbytes(dtype, elements);
}

pub const Buffer = struct {
    data: []f32,
    allocator: std.mem.Allocator,

    pub fn alloc(allocator: std.mem.Allocator, n: usize) !Buffer {
        const data = try allocator.alloc(f32, n);
        @memset(data, 0);
        return .{ .data = data, .allocator = allocator };
    }

    pub fn free(self: *Buffer) void {
        self.allocator.free(self.data);
        self.data = &[_]f32{};
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "Buffer alloc/free" {
    const allocator = std.testing.allocator;
    var buf = try Buffer.alloc(allocator, 100);
    defer buf.free();
    try std.testing.expectEqual(@as(usize, 100), buf.data.len);
}
