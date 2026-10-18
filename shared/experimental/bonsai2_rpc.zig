//! Opt-in bounded command transport, separate from Qwen3 inference/program ABI.
const std = @import("std");
const wire = @import("../protocol/wire.zig");
pub const identity: u32 = 0xb05a4200;
pub const interface_version: u32 = 0x00010000;
pub const layout: u64 = 0x27904b09d5569bfa;
pub const scratch_version: u32 = 2;
pub const protocol_version: u32 = 1;
pub const feature: u32 = 1 << 3;
pub const record_len: usize = 128;
pub const header_len: usize = 64;
pub const binding_len: usize = 32;
pub const relocation_len: usize = 40;
pub const max_bindings: usize = 512;
pub const max_records: usize = 262144;
pub const max_relocations: usize = 524288;
pub const max_batch_len = header_len + max_records * record_len + max_relocations * relocation_len;
pub const Record = [32]u32;
pub const Action = enum(u16) { inspect = 1, install = 2, reset = 3, close = 4, execute = 5, download = 6 };
pub const Kind = enum(u32) { immutable = 1, state = 2, work = 3 };
pub const Binding = struct { range: wire.TensorRange, kind: Kind };
pub const Relocation = struct { record_index: u32, address_slot: u32, range: wire.TensorRange };
pub const Header = struct {
    session: u64 = 0,
    epoch: u32 = 0,
    first_position: u32 = 0,
    token_count: u32 = 0,
    record_count: u32 = 0,
    relocation_count: u32 = 0,
    binding_count: u32 = 0,
};
pub const Error = error{ InvalidLength, InvalidIdentity, InvalidReserved, InvalidOperand, InvalidRange, InvalidRecord, OutputTooSmall };
pub fn put32(b: []u8, o: usize, x: u32) void {
    std.mem.writeInt(u32, b[o..][0..4], x, .little);
}
pub fn put64(b: []u8, o: usize, x: u64) void {
    std.mem.writeInt(u64, b[o..][0..8], x, .little);
}
pub fn get32(b: []const u8, o: usize) u32 {
    return std.mem.readInt(u32, b[o..][0..4], .little);
}
pub fn get64(b: []const u8, o: usize) u64 {
    return std.mem.readInt(u64, b[o..][0..8], .little);
}
pub fn zero(b: []const u8) bool {
    for (b) |v| {
        if (v != 0) return false;
    }
    return true;
}
pub fn encodeHeader(h: Header, out: []u8) Error!void {
    if (out.len < header_len) return error.OutputTooSmall;
    @memset(out[0..header_len], 0);
    put32(out, 0, protocol_version);
    put32(out, 4, identity);
    put32(out, 8, interface_version);
    put32(out, 12, scratch_version);
    put64(out, 16, layout);
    put64(out, 24, h.session);
    put32(out, 32, h.epoch);
    put32(out, 36, h.first_position);
    put32(out, 40, h.token_count);
    put32(out, 44, h.record_count);
    put32(out, 48, h.relocation_count);
    put32(out, 52, h.binding_count);
}
pub fn decodeHeader(b: []const u8) Error!Header {
    if (b.len < header_len) return error.InvalidLength;
    if (get32(b, 0) != protocol_version or get32(b, 4) != identity or get32(b, 8) != interface_version or get32(b, 12) != scratch_version or get64(b, 16) != layout) return error.InvalidIdentity;
    if (!zero(b[56..64])) return error.InvalidReserved;
    return .{ .session = get64(b, 24), .epoch = get32(b, 32), .first_position = get32(b, 36), .token_count = get32(b, 40), .record_count = get32(b, 44), .relocation_count = get32(b, 48), .binding_count = get32(b, 52) };
}
pub fn putRange(out: []u8, o: usize, r: wire.TensorRange) void {
    put64(out, o, r.handle);
    put64(out, o + 8, r.offset);
    put64(out, o + 16, r.nbytes);
}
pub fn getRange(b: []const u8, o: usize) wire.TensorRange {
    return .{ .handle = get64(b, o), .offset = get64(b, o + 8), .nbytes = get64(b, o + 16) };
}
pub fn encodeBinding(out: []u8, b: Binding) Error!void {
    if (out.len < binding_len) return error.OutputTooSmall;
    @memset(out[0..binding_len], 0);
    putRange(out, 0, b.range);
    put32(out, 24, @intFromEnum(b.kind));
}
pub fn decodeBinding(b: []const u8) Error!Binding {
    if (b.len != binding_len) return error.InvalidLength;
    if (get32(b, 28) != 0) return error.InvalidReserved;
    return .{ .range = getRange(b, 0), .kind = std.enums.fromInt(Kind, get32(b, 24)) orelse return error.InvalidOperand };
}
pub fn encodeRelocation(out: []u8, r: Relocation) Error!void {
    if (out.len < relocation_len) return error.OutputTooSmall;
    @memset(out[0..relocation_len], 0);
    put32(out, 0, r.record_index);
    put32(out, 4, r.address_slot);
    putRange(out, 8, r.range);
}
pub fn decodeRelocation(b: []const u8) Error!Relocation {
    if (b.len != relocation_len) return error.InvalidLength;
    if (get64(b, 32) != 0) return error.InvalidReserved;
    return .{ .record_index = get32(b, 0), .address_slot = get32(b, 4), .range = getRange(b, 8) };
}
pub fn decodeRecord(b: []const u8) Error!Record {
    if (b.len != record_len) return error.InvalidLength;
    var r: Record = undefined;
    for (&r, 0..) |*v, i| v.* = get32(b, i * 4);
    return r;
}
pub fn encodeRecord(r: Record, out: []u8) Error!void {
    if (out.len < record_len) return error.OutputTooSmall;
    for (r, 0..) |v, i| put32(out, i * 4, v);
}
pub fn op(r: Record) u8 {
    return @truncate(r[0]);
}
pub fn columns(r: Record) u32 {
    return r[2] >> 16;
}
pub fn tokens(r: Record) u32 {
    return r[2] & 255;
}
pub fn region(v: u32) u32 {
    return (v >> 17) & 3;
}
pub fn offset(v: u32) u32 {
    return v & 131071;
}
fn empty(r: Record, a: usize, b: usize) bool {
    for (r[a..b]) |x| {
        if (x != 0) return false;
    }
    return true;
}
fn raw(v: u32) bool {
    return region(v) < 2;
}
fn q8(v: u32) bool {
    return region(v) >= 2 and offset(v) == 0;
}
fn fits(v: u32, n: u64) bool {
    return raw(v) and n != 0 and offset(v) % 16 == 0 and @as(u64, offset(v)) + n <= (if (region(v) == 0) @as(u64, 98304) else 65536);
}
fn overlap(a: u32, an: u64, b: u32, bn: u64) bool {
    return region(a) == region(b) and @as(u64, offset(a)) < @as(u64, offset(b)) + bn and @as(u64, offset(b)) < @as(u64, offset(a)) + an;
}
fn normalPositive(x: u32) bool {
    return x >> 31 == 0 and (x >> 23) & 255 != 0 and (x >> 23) & 255 != 255;
}
/// Validate the finite schema and local spans before acquiring a hardware lease.
/// Data-dependent arithmetic/weight validation remains in RTL; its failure poisons.
/// All DDR slots must be zero here and are filled only by validated relocations.
pub fn validateRecord(r: Record) Error!void {
    const code = op(r);
    const c = columns(r);
    const t = tokens(r);
    const first = (r[2] >> 8) & 255;
    const l2 = (r[0] & 256) != 0;
    if (r[0] >> 16 != 1 or code > 12 or r[0] & 0xfe00 != 0 or (code != 0 and l2) or !empty(r, 18, 32)) return error.InvalidRecord;
    for (r[4..10]) |v| {
        if (v >> 19 != 0) return error.InvalidRecord;
    }
    if (code != 9 and code != 10 and !empty(r, 11, 18)) return error.InvalidRecord;
    if (code == 9 and !empty(r, 12, 18)) return error.InvalidRecord;
    if ((code < 6 or code >= 8) and !empty(r, 7, 10)) return error.InvalidRecord;
    if (code < 4 and r[3] != 0) return error.InvalidRecord;
    if (code != 2 and first != 0) return error.InvalidRecord;
    const width = @as(u64, c) * 4;
    const extent = width * t;
    switch (code) {
        0 => {
            if (t < 1 or t > 8 or (c != 128 and c != 256 and c != 2048) or !normalPositive(r[10]) or !fits(r[4], extent) or !fits(r[5], extent) or (r[4] != r[5] and overlap(r[4], extent, r[5], extent))) return error.InvalidRecord;
            if (l2) {
                if (r[6] != 0) return error.InvalidRecord;
            } else if (!fits(r[6], width) or overlap(r[6], width, r[5], extent)) return error.InvalidRecord;
        },
        1 => {
            if (c != 512 or t != 1 or r[10] != 0 or !fits(r[4], 2048) or !fits(r[5], 2048) or !fits(r[6], 2048) or (r[4] != r[5] and overlap(r[4], 2048, r[5], 2048)) or overlap(r[6], 2048, r[5], 2048)) return error.InvalidRecord;
        },
        2 => {
            if (t < 1 or t > 8 or (c != 512 and c != 2048 and c != 6144) or first + t > 8 or r[6] != 0 or r[10] > 255 or r[10] + c / 32 > 256 or !fits(r[4], extent) or !q8(r[5])) return error.InvalidRecord;
        },
        3 => {
            if (t < 1 or t > 8 or (c != 2048 and c != 6144) or !q8(r[4]) or region(r[5]) != 0 or r[6] != 0 or r[10] < 64 or r[10] > 131071 or r[10] % 16 != 0 or !fits(r[5], @as(u64, t - 1) * r[10] + 64)) return error.InvalidRecord;
        },
        4, 5 => {
            if (r[2] != 0 or r[6] != 0 or r[10] != 0 or r[3] == 0 or r[3] > 131071 or r[3] % 16 != 0 or (if (code == 4) r[4] != 0 else r[5] != 0) or !fits(r[if (code == 4) 5 else 4], r[3])) return error.InvalidRecord;
        },
        6, 7 => {
            if (t != 1 or r[3] != 0) return error.InvalidRecord;
            var spans: [6]u64 = undefined;
            if (code == 7) {
                if (c != 0 or r[10] >= 16) return error.InvalidRecord;
                spans = .{ 512, 512, 32, 2048, 32, 128 };
            } else switch (r[10]) {
                0 => {
                    if (c < 4 or c > 1536 or c % 4 != 0) return error.InvalidRecord;
                    spans = .{ @as(u64, c) * 12, width, @as(u64, c) * 16, 0, width, 0 };
                },
                1 => {
                    if (c != 0) return error.InvalidRecord;
                    spans = .{ 8192, 32768, 0, 0, 16, 0 };
                },
                2 => {
                    if (c != 0) return error.InvalidRecord;
                    spans = .{ 64, 64, 64, 64, 64, 64 };
                },
                else => return error.InvalidRecord,
            }
            for (spans, 0..) |n, i| {
                if (n == 0) {
                    if (r[4 + i] != 0) return error.InvalidRecord;
                    continue;
                }
                if (!fits(r[4 + i], n)) return error.InvalidRecord;
                for (0..i) |j| {
                    if (spans[j] != 0 and overlap(r[4 + i], n, r[4 + j], spans[j]) and !(code == 6 and r[10] == 0 and j == 1 and i == 4 and r[4 + i] == r[4 + j])) return error.InvalidRecord;
                }
            }
        },
        8 => {
            if (t != 1 or r[3] != 0 or c < 4 or c > 24576 or c % 4 != 0 or r[10] > 4 or !fits(r[4], width) or !fits(r[5], width) or (r[4] != r[5] and overlap(r[4], width, r[5], width))) return error.InvalidRecord;
            if (r[10] == 2) {
                if (r[6] != 0) return error.InvalidRecord;
            } else if (!fits(r[6], width) or (r[6] != r[5] and overlap(r[6], width, r[5], width))) return error.InvalidRecord;
        },
        9 => {
            if (c != 256 or t < 1 or t > 8 or r[3] != 0 or (r[10] != 2 and r[10] != 8) or r[11] >= 512 or r[11] + t > 512) return error.InvalidRecord;
            const n = @as(u64, t) * r[10] * 1024;
            const coefficients = @as(u64, t) * 256;
            if (!fits(r[4], n) or !fits(r[5], n) or !fits(r[6], coefficients) or (r[4] != r[5] and overlap(r[4], n, r[5], n)) or overlap(r[6], coefficients, r[4], n) or overlap(r[6], coefficients, r[5], n)) return error.InvalidRecord;
        },
        10 => {
            if (c != 2048 or t < 1 or t > 8 or r[3] != 0 or r[4] != 0 or r[6] != 0 or !fits(r[5], extent)) return error.InvalidRecord;
            for (0..8) |i| {
                if (i < t) {
                    if (r[10 + i] >= 248320) return error.InvalidRecord;
                } else if (r[10 + i] != 0) return error.InvalidRecord;
            }
        },
        11 => {
            if (c != 256 or t < 1 or t > 8 or r[3] != 0 or r[6] != 0 or r[10] >= 512 or r[10] + t > 512) return error.InvalidRecord;
            const n = @as(u64, t) * 8192;
            if (!fits(r[4], n) or !fits(r[5], n) or (r[4] != r[5] and overlap(r[4], n, r[5], n))) return error.InvalidRecord;
        },
        12 => {
            if (c < 8 or c > 16384 or c % 8 != 0 or t != 1 or r[3] != 0 or r[6] != 0 or r[10] != 0 or !fits(r[4], width) or !fits(r[5], width / 2) or (r[4] != r[5] and overlap(r[4], width, r[5], width / 2))) return error.InvalidRecord;
        },
        else => return error.InvalidRecord,
    }
}
pub fn addressMask(r: Record) u4 {
    return switch (op(r)) {
        3, 4, 5, 10 => 1,
        11 => 3,
        else => 0,
    };
}
pub fn addressBytes(r: Record, slot: u32) Error!u64 {
    if (slot > 3 or (addressMask(r) & (@as(u4, 1) << @intCast(slot))) == 0) return error.InvalidOperand;
    return switch (op(r)) {
        3 => if (columns(r) == 6144) 27648 else 9216,
        10 => 143032320,
        11 => (@as(u64, r[10]) + tokens(r)) * 1024,
        else => r[3],
    };
}
pub fn writesAddress(r: Record, slot: u32) bool {
    return slot == 0 and op(r) == 5;
}
pub fn immutableAddress(r: Record, slot: u32) bool {
    return slot == 0 and (op(r) == 3 or op(r) == 10);
}
pub fn addressAlignment(r: Record) u64 {
    return if (op(r) == 3 or op(r) == 10) 64 else 16;
}
pub const result_len: usize = 48;
pub const Result = struct { session: u64, epoch: u32, committed_tokens: u32, completed_records: u32, failed_record: u32 = 0xffffffff, status: u32 = 0, poisoned: bool = false, quarantined: bool = false, cycles: u64 = 0 };
pub fn encodeResult(r: Result, b: []u8) Error!void {
    if (b.len < result_len) return error.OutputTooSmall;
    @memset(b[0..result_len], 0);
    put64(b, 0, r.session);
    put32(b, 8, r.epoch);
    put32(b, 12, r.committed_tokens);
    put32(b, 16, r.completed_records);
    put32(b, 20, r.failed_record);
    put32(b, 24, r.status);
    put32(b, 28, @as(u32, @intFromBool(r.poisoned)) | (@as(u32, @intFromBool(r.quarantined)) << 1));
    put64(b, 32, r.cycles);
}
pub fn decodeResult(b: []const u8) Error!Result {
    if (b.len != result_len) return error.InvalidLength;
    if (get32(b, 28) & ~@as(u32, 3) != 0 or !zero(b[40..])) return error.InvalidReserved;
    return .{ .session = get64(b, 0), .epoch = get32(b, 8), .committed_tokens = get32(b, 12), .completed_records = get32(b, 16), .failed_record = get32(b, 20), .status = get32(b, 24), .poisoned = get32(b, 28) & 1 != 0, .quarantined = get32(b, 28) & 2 != 0, .cycles = get64(b, 32) };
}
test "experimental protocol fits existing frame budget and keeps identity strict" {
    try std.testing.expect(max_batch_len < 64 * 1024 * 1024);
    var h: [header_len]u8 = undefined;
    try encodeHeader(.{ .session = 7, .epoch = 3 }, &h);
    try std.testing.expectEqual(@as(u64, 7), (try decodeHeader(&h)).session);
    h[16] ^= 1;
    try std.testing.expectError(error.InvalidIdentity, decodeHeader(&h));
}
test "record validates raw extent and rejects physical address injection" {
    var r: Record = @splat(0);
    r[0] = 0x10004;
    r[3] = 98304;
    try validateRecord(r);
    r[18] = 0x1000;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    r[18] = 0;
    r[5] = 16;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
}

test "attention exact alias is legal but partial alias and coefficient aliases are not" {
    var r: Record = @splat(0);
    r[0] = 0x1000b;
    r[2] = 256 << 16 | 8;
    r[10] = 504;
    try validateRecord(r);
    r[5] = 16;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    r[0] = 0x10009;
    r[2] = 256 << 16 | 1;
    r[4] = 0;
    r[5] = 8192;
    r[6] = 0;
    r[10] = 8;
    r[11] = 0;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    r[6] = 16384;
    try validateRecord(r);
}
