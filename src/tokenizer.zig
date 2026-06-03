//! BPE tokenizer implementation.

const std = @import("std");

pub const Tokenizer = struct {
    allocator: std.mem.Allocator,
    vocab: std.hash_map.StringHashMap(i32),
    id_to_token: std.AutoHashMap(i32, []const u8),
    scores: []f32,
    max_token_len: u32,

    pub fn init(allocator: std.mem.Allocator) Tokenizer {
        return .{
            .allocator = allocator,
            .vocab = std.hash_map.StringHashMap(i32).init(allocator),
            .id_to_token = std.AutoHashMap(i32, []const u8).init(allocator),
            .scores = &[_]f32{},
            .max_token_len = 0,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        var it = self.vocab.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.vocab.deinit();
        self.id_to_token.deinit();
        self.allocator.free(self.scores);
    }

    pub fn load(self: *Tokenizer, vocab_json_path: []const u8) !void {
        const data = try std.fs.cwd().readFileAlloc(self.allocator, vocab_json_path, 64 * 1024 * 1024);
        defer self.allocator.free(data);

        // Minimal JSON parser for vocab.json {"token": id, ...}
        var p = JsonParser{ .data = data, .pos = 0 };
        try p.expectChar('{');

        var count: usize = 0;
        while (true) {
            p.skipWhitespace();
            if (p.peek() == '}') {
                _ = p.next();
                break;
            }
            const key = try p.parseString(self.allocator);
            errdefer self.allocator.free(key);
            p.skipWhitespace();
            try p.expectChar(':');
            p.skipWhitespace();
            const id = try p.parseInt();

            try self.vocab.put(key, @intCast(id));
        try self.id_to_token.put(@intCast(id), key);
        if (key.len > self.max_token_len) self.max_token_len = @intCast(key.len);
        count += 1;

            p.skipWhitespace();
            if (p.peek() == ',') {
                _ = p.next();
            }
        }

        self.scores = try self.allocator.alloc(f32, count);
        @memset(self.scores, 0);
        for (0..count) |i| self.scores[i] = -@as(f32, @floatFromInt(i));
    }

    pub fn encode(self: *const Tokenizer, text: []const u8, out: *std.array_list.Managed(i32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            // Greedy longest-match from vocab
            var best_len: usize = 0;
            var best_id: i32 = -1;
            var len = @min(text.len - i, self.max_token_len);
            while (len > 0) : (len -= 1) {
                const slice = text[i..][0..len];
                if (self.vocab.get(slice)) |id| {
                    best_len = len;
                    best_id = id;
                    break;
                }
            }
            if (best_id < 0) {
                // Unknown byte — encode as single byte
                try out.append(256); // fallback
                i += 1;
            } else {
                try out.append(best_id);
                i += best_len;
            }
        }
    }

    pub fn decode(self: *const Tokenizer, token_ids: []const i32, out: *std.array_list.Managed(u8)) !void {
        for (token_ids) |id| {
            if (self.id_to_token.get(id)) |token| {
                try out.appendSlice(token);
            } else {
                // Unknown token — output replacement character
                try out.appendSlice("�");
            }
        }
    }
};

const JsonParser = struct {
    data: []const u8,
    pos: usize,

    fn peek(self: *JsonParser) u8 {
        if (self.pos >= self.data.len) return 0;
        return self.data[self.pos];
    }

    fn next(self: *JsonParser) u8 {
        const c = self.peek();
        self.pos += 1;
        return c;
    }

    fn skipWhitespace(self: *JsonParser) void {
        while (self.pos < self.data.len) {
            switch (self.data[self.pos]) {
                ' ', '\n', '\r', '\t' => self.pos += 1,
                else => break,
            }
        }
    }

    fn expectChar(self: *JsonParser, expected: u8) !void {
        if (self.next() != expected) return error.UnexpectedChar;
    }

    fn parseString(self: *JsonParser, allocator: std.mem.Allocator) ![]u8 {
        try self.expectChar('"');
        const start = self.pos;
        while (self.peek() != '"') {
            if (self.peek() == '\\') {
                self.pos += 1;
            }
            self.pos += 1;
        }
        const raw = self.data[start..self.pos];
        _ = self.next(); // closing quote

        // Simple unescape
        var result = try allocator.alloc(u8, raw.len);
        var j: usize = 0;
        var i: usize = 0;
        while (i < raw.len) : (i += 1) {
            if (raw[i] == '\\' and i + 1 < raw.len) {
                i += 1;
                result[j] = switch (raw[i]) {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '\\' => '\\',
                    '"' => '"',
                    else => raw[i],
                };
            } else {
                result[j] = raw[i];
            }
            j += 1;
        }
        if (j < raw.len) result = try allocator.realloc(result, j);
        return result;
    }

    fn parseInt(self: *JsonParser) !i32 {
        const start = self.pos;
        if (self.peek() == '-') self.pos += 1;
        while (self.pos < self.data.len and std.ascii.isDigit(self.data[self.pos])) self.pos += 1;
        return std.fmt.parseInt(i32, self.data[start..self.pos], 10);
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "tokenizer init/deinit" {
    var tok = Tokenizer.init(std.testing.allocator);
    defer tok.deinit();
    try std.testing.expectEqual(@as(usize, 0), tok.vocab.count());
}
