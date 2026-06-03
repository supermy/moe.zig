//! GGUF parser and mmap-based model loader.
//!
//! The loader parses only the header, metadata table, and tensor directory.
//! Tensor data stays in the kernel page cache until inference touches it.

const std = @import("std");

pub const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian
pub const MAX_DIMS = 8;

pub const GgufValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

pub const TensorType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
};

pub const TypeInfo = struct {
    name: []const u8,
    block_elems: u32,
    block_bytes: u32,
};

pub const type_table = std.EnumArray(TensorType, ?TypeInfo).init(.{
    .f32 = .{ .name = "f32", .block_elems = 1, .block_bytes = 4 },
    .f16 = .{ .name = "f16", .block_elems = 1, .block_bytes = 2 },
    .q4_0 = .{ .name = "q4_0", .block_elems = 32, .block_bytes = 18 },
    .q4_1 = .{ .name = "q4_1", .block_elems = 32, .block_bytes = 20 },
    .q5_0 = .{ .name = "q5_0", .block_elems = 32, .block_bytes = 22 },
    .q5_1 = .{ .name = "q5_1", .block_elems = 32, .block_bytes = 24 },
    .q8_0 = .{ .name = "q8_0", .block_elems = 32, .block_bytes = 34 },
    .q8_1 = .{ .name = "q8_1", .block_elems = 32, .block_bytes = 40 },
    .q2_k = .{ .name = "q2_k", .block_elems = 256, .block_bytes = 84 },
    .q3_k = .{ .name = "q3_k", .block_elems = 256, .block_bytes = 110 },
    .q4_k = .{ .name = "q4_k", .block_elems = 256, .block_bytes = 144 },
    .q5_k = .{ .name = "q5_k", .block_elems = 256, .block_bytes = 176 },
    .q6_k = .{ .name = "q6_k", .block_elems = 256, .block_bytes = 210 },
    .q8_k = .{ .name = "q8_k", .block_elems = 256, .block_bytes = 292 },
    .iq2_xxs = .{ .name = "iq2_xxs", .block_elems = 256, .block_bytes = 66 },
    .iq2_xs = .{ .name = "iq2_xs", .block_elems = 256, .block_bytes = 74 },
    .iq3_xxs = .{ .name = "iq3_xxs", .block_elems = 256, .block_bytes = 98 },
    .iq1_s = .{ .name = "iq1_s", .block_elems = 256, .block_bytes = 110 },
    .iq4_nl = .{ .name = "iq4_nl", .block_elems = 256, .block_bytes = 50 },
    .iq3_s = .{ .name = "iq3_s", .block_elems = 256, .block_bytes = 110 },
    .iq2_s = .{ .name = "iq2_s", .block_elems = 256, .block_bytes = 82 },
    .iq4_xs = .{ .name = "iq4_xs", .block_elems = 256, .block_bytes = 136 },
    .i8 = .{ .name = "i8", .block_elems = 1, .block_bytes = 1 },
    .i16 = .{ .name = "i16", .block_elems = 1, .block_bytes = 2 },
    .i32 = .{ .name = "i32", .block_elems = 1, .block_bytes = 4 },
    .i64 = .{ .name = "i64", .block_elems = 1, .block_bytes = 8 },
    .f64 = .{ .name = "f64", .block_elems = 1, .block_bytes = 8 },
    .iq1_m = .{ .name = "iq1_m", .block_elems = 256, .block_bytes = 56 },
    .bf16 = .{ .name = "bf16", .block_elems = 1, .block_bytes = 2 },
});

pub const Kv = struct {
    key: []const u8,
    value_type: GgufValueType,
    value_pos: u64,
};

pub const Tensor = struct {
    name: []const u8,
    ndim: u32,
    dim: [MAX_DIMS]u64,
    dtype: TensorType,
    rel_offset: u64,
    abs_offset: u64,
    elements: u64,
    bytes: u64,
};

pub const Model = struct {
    fd: std.posix.fd_t,
    map: []align(std.heap.page_size_min) const u8,
    size: u64,
    version: u32,
    n_kv: u64,
    n_tensors: u64,
    alignment: u64,
    tensor_data_pos: u64,
    kv: []Kv,
    tensors: []Tensor,

    pub fn findKv(self: *const Model, key: []const u8) ?*const Kv {
        for (self.kv) |*kv| {
            if (std.mem.eql(u8, kv.key, key)) return kv;
        }
        return null;
    }

    pub fn getString(self: *const Model, key: []const u8) ?[]const u8 {
        const kv = self.findKv(key) orelse return null;
        if (kv.value_type != .string) return null;
        var c = Cursor.init(self.map, self.size, kv.value_pos);
        return c.readString() catch null;
    }

    pub fn getU32(self: *const Model, key: []const u8) ?u32 {
        const kv = self.findKv(key) orelse return null;
        if (kv.value_type != .uint32) return null;
        var c = Cursor.init(self.map, self.size, kv.value_pos);
        return c.readU32() catch null;
    }

    pub fn getU64(self: *const Model, key: []const u8) ?u64 {
        const kv = self.findKv(key) orelse return null;
        if (kv.value_type != .uint64) return null;
        var c = Cursor.init(self.map, self.size, kv.value_pos);
        return c.readU64() catch null;
    }

    pub fn getBool(self: *const Model, key: []const u8) ?bool {
        const kv = self.findKv(key) orelse return null;
        if (kv.value_type != .bool_) return null;
        var c = Cursor.init(self.map, self.size, kv.value_pos);
        return c.readBool() catch null;
    }
};

pub const Cursor = struct {
    base: []const u8,
    pos: u64,
    error_msg: [256]u8,

    pub fn init(base: []const u8, size: u64, pos: u64) Cursor {
        _ = size;
        return .{
            .base = base,
            .pos = pos,
            .error_msg = std.mem.zeroes([256]u8),
        };
    }

    fn has(self: *Cursor, n: u64) bool {
        if (n > self.base.len or self.pos > self.base.len - n) {
            @memcpy(self.error_msg[0.."truncated GGUF file".len], "truncated GGUF file");
            return false;
        }
        return true;
    }

    fn read(self: *Cursor, comptime T: type) !T {
        const n = @sizeOf(T);
        if (!self.has(n)) return error.Truncated;
        const val = std.mem.readInt(T, self.base[@intCast(self.pos)..][0..n], .little);
        self.pos += n;
        return val;
    }

    pub fn readU32(self: *Cursor) !u32 {
        return self.read(u32);
    }

    pub fn readU64(self: *Cursor) !u64 {
        return self.read(u64);
    }

    pub fn readBool(self: *Cursor) !bool {
        const v = try self.read(u8);
        return v != 0;
    }

    pub fn readString(self: *Cursor) ![]const u8 {
        const len = try self.readU64();
        if (!self.has(len)) return error.Truncated;
        const start: usize = @intCast(self.pos);
        self.pos += len;
        return self.base[start..@as(usize, @intCast(self.pos))];
    }

    pub fn skipValue(self: *Cursor, value_type: GgufValueType, depth: u32) !void {
        if (depth > 8) return error.TooDeep;
        switch (value_type) {
            .uint8, .int8, .bool_ => self.pos += 1,
            .uint16, .int16 => self.pos += 2,
            .uint32, .int32, .float32 => self.pos += 4,
            .uint64, .int64, .float64 => self.pos += 8,
            .string => _ = try self.readString(),
            .array => {
                const item_type: GgufValueType = @enumFromInt(try self.readU32());
                const len = try self.readU64();
                const item_size: u64 = switch (item_type) {
                    .uint8, .int8, .bool_ => 1,
                    .uint16, .int16 => 2,
                    .uint32, .int32, .float32 => 4,
                    .uint64, .int64, .float64 => 8,
                    else => 0,
                };
                if (item_size != 0) {
                    self.pos += len * item_size;
                } else {
                    var i: u64 = 0;
                    while (i < len) : (i += 1) {
                        try self.skipValue(item_type, depth + 1);
                    }
                }
            },
        }
    }
};

fn alignUp(value: u64, alignment: u64) u64 {
    const rem = value % alignment;
    return if (rem == 0) value else value + alignment - rem;
}

pub fn tensorTypeInfo(dtype: TensorType) ?TypeInfo {
    return type_table.get(dtype);
}

pub fn tensorNbytes(dtype: TensorType, elements: u64) !u64 {
    const info = tensorTypeInfo(dtype) orelse return error.UnsupportedType;
    const blocks = (elements + info.block_elems - 1) / info.block_elems;
    return blocks * info.block_bytes;
}

/// Open and map a GGUF file.
pub fn modelOpen(allocator: std.mem.Allocator, path: []const u8, m: *Model, metal_mapping: bool) !void {
    m.fd = -1;
    m.map = &[_]u8{};
    m.size = 0;

    const path_z = try allocator.dupeZ(u8, path);
    defer allocator.free(path_z);
    const fd = std.c.open(path_z.ptr, std.c.O{}, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    errdefer _ = std.c.close(fd);

    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
    if (st.size < 32) return error.FileTooSmall;

    const len: usize = @intCast(st.size);
    const mmap_flags: std.posix.MAP = if (metal_mapping) .{ .TYPE = .SHARED } else .{ .TYPE = .PRIVATE };
    const ptr = try std.posix.mmap(
        null,
        len,
        std.posix.PROT{ .READ = true },
        mmap_flags,
        fd,
        0,
    );
    errdefer std.posix.munmap(ptr);

    m.fd = fd;
    m.map = ptr;
    m.size = len;

    var c = Cursor.init(m.map, m.size, 0);

    // Header
    const magic = try c.readU32();
    if (magic != GGUF_MAGIC) return error.BadMagic;
    m.version = try c.readU32();
    if (m.version != 2 and m.version != 3) return error.UnsupportedVersion;
    m.n_tensors = try c.readU64();
    m.n_kv = try c.readU64();

    // Metadata
    try parseMetadata(allocator, m, &c);
    errdefer allocator.free(m.kv);

    // Tensor directory
    try parseTensors(allocator, m, &c);
    errdefer allocator.free(m.tensors);
}

fn parseMetadata(allocator: std.mem.Allocator, m: *Model, c: *Cursor) !void {
    m.kv = try allocator.alloc(Kv, m.n_kv);
    m.alignment = 32;

    var i: u64 = 0;
    while (i < m.n_kv) : (i += 1) {
        const key = try c.readString();
        const value_type: GgufValueType = @enumFromInt(try c.readU32());
        const value_pos = c.pos;

        if (std.mem.eql(u8, key, "general.alignment") and value_type == .uint32) {
            var tmp = Cursor.init(m.map, m.size, value_pos);
            const alignment = tmp.readU32() catch m.alignment;
            if (alignment != 0) m.alignment = alignment;
        }

        try c.skipValue(value_type, 0);

        m.kv[i] = .{
            .key = key,
            .value_type = value_type,
            .value_pos = value_pos,
        };
    }
}

fn parseTensors(allocator: std.mem.Allocator, m: *Model, c: *Cursor) !void {
    m.tensors = try allocator.alloc(Tensor, m.n_tensors);

    var i: u64 = 0;
    while (i < m.n_tensors) : (i += 1) {
        const name = try c.readString();
        const ndim = try c.readU32();
        if (ndim == 0 or ndim > MAX_DIMS) return error.BadDimensions;

        var t: Tensor = .{
            .name = name,
            .ndim = ndim,
            .dim = std.mem.zeroes([MAX_DIMS]u64),
            .dtype = @enumFromInt(try c.readU32()),
            .rel_offset = try c.readU64(),
            .abs_offset = 0,
            .elements = 1,
            .bytes = 0,
        };

        var d: u32 = 0;
        while (d < ndim) : (d += 1) {
            t.dim[d] = try c.readU64();
            t.elements *= t.dim[d];
        }

        t.bytes = tensorNbytes(t.dtype, t.elements) catch 0;
        m.tensors[i] = t;
    }

    m.tensor_data_pos = alignUp(c.pos, m.alignment);

    i = 0;
    while (i < m.n_tensors) : (i += 1) {
        m.tensors[i].abs_offset = m.tensor_data_pos + m.tensors[i].rel_offset;
        if (m.tensors[i].bytes != 0 and
            (m.tensors[i].abs_offset > m.size or
            m.tensors[i].bytes > m.size - m.tensors[i].abs_offset))
        {
            return error.TensorOutOfBounds;
        }
    }
}

/// Close a model and unmap resources.
pub fn modelClose(m: *Model) void {
    if (m.map.len > 0) {
        std.posix.munmap(m.map);
        m.map = @as([]align(std.heap.page_size_min) const u8, &[_]u8{});
    }
    if (m.fd >= 0) {
        _ = std.c.close(m.fd);
        m.fd = -1;
    }
    // Note: kv and tensors slices are freed by the engine allocator
    m.kv = &[_]Kv{};
    m.tensors = &[_]Tensor{};
}

/// Prefetch the CPU mapping into page cache.
pub fn modelPrefetchCpuMapping(m: *const Model) void {
    if (m.map.len == 0) return;
    // posix_madvise is best-effort; ignore errors
    std.posix.madvise(@ptrCast(@alignCast(@constCast(m.map.ptr))), m.map.len, std.posix.MADV.WILLNEED) catch {};
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "alignUp" {
    try std.testing.expectEqual(@as(u64, 32), alignUp(30, 32));
    try std.testing.expectEqual(@as(u64, 32), alignUp(32, 32));
    try std.testing.expectEqual(@as(u64, 64), alignUp(33, 32));
}

test "tensorNbytes" {
    try std.testing.expectEqual(@as(u64, 4), try tensorNbytes(.f32, 1));
    try std.testing.expectEqual(@as(u64, 84), try tensorNbytes(.q2_k, 256));
    try std.testing.expectEqual(@as(u64, 66), try tensorNbytes(.iq2_xxs, 256));
}
