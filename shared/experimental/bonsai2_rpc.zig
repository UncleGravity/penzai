//! Opt-in bounded command transport, separate from Qwen3 inference/program ABI.
const std = @import("std");
const wire = @import("../protocol/wire.zig");
pub const identity: u32 = 0xb05a4200;
pub const interface_version: u32 = 0x00010002;
pub const layout: u64 = 0x57553fb31c480857;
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
pub const Action = enum(u16) { inspect = 1, install = 2, reset = 3, close = 4, execute = 5, download = 6, execute_profiled = 7, execute_cached = 8, install_plan = 9, run_plan = 10 };
pub const StagingMode = enum(u32) { full = 0, dirty = 1, resident = 2 };
pub const profile_options_len: usize = 8;
pub const max_profiled_batch_len = max_batch_len + profile_options_len;
pub fn encodeProfileOptions(mode: StagingMode, out: []u8) Error!void {
    if (out.len < profile_options_len) return error.OutputTooSmall;
    put32(out, 0, @intFromEnum(mode));
    put32(out, 4, 0);
}
pub fn decodeProfileOptions(b: []const u8) Error!StagingMode {
    if (b.len != profile_options_len) return error.InvalidLength;
    if (get32(b, 4) != 0) return error.InvalidReserved;
    const mode = std.enums.fromInt(StagingMode, get32(b, 0)) orelse return error.InvalidOperand;
    if (mode == .resident) return error.InvalidOperand;
    return mode;
}
pub const CacheKind = enum(u32) { full = 0, delta = 1 };
pub const CacheOptions = struct { kind: CacheKind, body_len: u32, base_generation: u64 = 0, patch_count: u32 = 0 };
pub const cache_options_len: usize = 24;
pub const cache_patch_len: usize = 8;
pub const cached_result_len = result_len + metrics_len + 8;
pub const max_cached_batch_len = max_profiled_batch_len + cache_options_len;
pub fn encodeCacheOptions(options: CacheOptions, out: []u8) Error!void {
    if (out.len < cache_options_len) return error.OutputTooSmall;
    @memset(out[0..cache_options_len], 0);
    put32(out, 0, @intFromEnum(options.kind));
    put32(out, 4, options.body_len);
    put64(out, 8, options.base_generation);
    put32(out, 16, options.patch_count);
}
pub fn decodeCacheOptions(b: []const u8) Error!CacheOptions {
    if (b.len != cache_options_len) return error.InvalidLength;
    if (get32(b, 20) != 0) return error.InvalidReserved;
    return .{ .kind = std.enums.fromInt(CacheKind, get32(b, 0)) orelse return error.InvalidOperand, .body_len = get32(b, 4), .base_generation = get64(b, 8), .patch_count = get32(b, 16) };
}
pub const plan_abi: u32 = 1;
pub const plan_capabilities: u32 = 3;
pub const max_resident_plans: usize = 2;
pub const plan_run_len: usize = 48;
pub const plan_install_result_len: usize = result_len + 16;
pub const plan_run_result_len: usize = result_len + metrics_len;
pub const PatchKind = enum(u32) { none = 0, embedding_tokens = 1, rope_position = 2, attention_position = 3, coefficient_address = 4, cache_append_address = 5 };
pub const PlanRun = struct { id: u64, ids: [8]u32 = @splat(0) };
pub fn encodePlanRun(run: PlanRun, out: []u8) Error!void {
    if (out.len < plan_run_len) return error.OutputTooSmall;
    @memset(out[0..plan_run_len], 0);
    put64(out, 0, run.id);
    for (run.ids, 0..) |id, i| put32(out, 8 + i * 4, id);
}
pub fn decodePlanRun(b: []const u8, count: u32) Error!PlanRun {
    if (b.len != plan_run_len or count == 0 or count > 8) return error.InvalidLength;
    if (!zero(b[40..])) return error.InvalidReserved;
    var run: PlanRun = .{ .id = get64(b, 0) };
    if (run.id == 0) return error.InvalidOperand;
    for (&run.ids, 0..) |*id, i| {
        id.* = get32(b, 8 + i * 4);
        if (if (i < count) id.* >= 248320 else id.* != 0) return error.InvalidOperand;
    }
    return run;
}
/// Origin records contain virtual/relocated addresses only outside this check.
/// The daemon strips typed metadata before the existing canonical validation.
/// Only these monotone dynamic fields are admitted; other reserved words stay
/// zero. Endpoint validation therefore covers every allowed context position.
pub fn validateTemplate(r: Record, count: u32) Error!PatchKind {
    if (count == 0 or count > 8) return error.InvalidOperand;
    const kind = std.enums.fromInt(PatchKind, r[26]) orelse return error.InvalidRecord;
    var base = r;
    base[26] = 0;
    if (r[27] != 0 and (op(r) != 7 or r[27] > 2)) return error.InvalidRecord;
    base[27] = 0;
    try validateRecord(base);
    switch (kind) {
        .none => if (op(r) == 9 or op(r) == 10 or op(r) == 11) return error.InvalidRecord,
        .embedding_tokens => {
            if (op(r) != 10 or tokens(r) != count or !empty(r, 10, 18)) return error.InvalidRecord;
        },
        .rope_position => if (op(r) != 9 or tokens(r) != count or r[11] != 0) return error.InvalidRecord,
        .attention_position => if (op(r) != 11 or tokens(r) != count or r[10] != 0) return error.InvalidRecord,
        .coefficient_address => if (op(r) != 4 or r[3] != count * 256) return error.InvalidRecord,
        .cache_append_address => if (op(r) != 5 or r[3] != count * 1024) return error.InvalidRecord,
    }
    if (kind == .rope_position) base[11] = 512 - count;
    if (kind == .attention_position) base[10] = 512 - count;
    try validateRecord(base);
    return kind;
}
/// Bounded overlap groups contain one GDN followed by one or two sequential
/// DMA records. The GDN owns all six views until completion; readers may share
/// its read-only inputs, while writers must be disjoint from every view.
pub fn validateTemplateGroups(records: []const u8) Error!void {
    if (records.len == 0 or records.len % record_len != 0) return error.InvalidLength;
    const count = records.len / record_len;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const owner = try decodeRecord(records[i * record_len ..][0..record_len]);
        const followers = owner[27];
        if (followers == 0) continue;
        if (op(owner) != 7 or followers > 2 or followers >= count - i) return error.InvalidRecord;
        const spans = [_]u64{ 512, 512, 64, 4096, 64, 128 };
        for (1..followers + 1) |j| {
            const dma = try decodeRecord(records[(i + j) * record_len ..][0..record_len]);
            const code = op(dma);
            if ((code != 4 and code != 5) or dma[27] != 0) return error.InvalidRecord;
            const view = dma[if (code == 4) 5 else 4];
            for (spans, 0..) |bytes, role| {
                if ((code == 4 or role == 3 or role == 4) and overlap(view, dma[3], owner[4 + role], bytes)) return error.InvalidRecord;
            }
        }
        i += followers;
    }
}
pub fn templateAddressBytes(r: Record, slot: u32, count: u32) Error!u64 {
    if (count == 0 or count > 8) return error.InvalidOperand;
    const base = try addressBytes(r, slot);
    return switch (std.enums.fromInt(PatchKind, r[26]) orelse return error.InvalidRecord) {
        .attention_position => 512 * 1024,
        .coefficient_address => base + @as(u64, 512 - count) * 256,
        .cache_append_address => base + @as(u64, 512 - count) * 1024,
        else => base,
    };
}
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
    if (code != 3 and code != 9 and code != 10 and !empty(r, 11, 18)) return error.InvalidRecord;
    if ((code == 3 or code == 9) and !empty(r, 12, 18)) return error.InvalidRecord;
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
            const rows = r[11];
            if (rows < 16 or rows > 16384 or rows % 16 != 0 or t < 1 or t > 8 or (c != 2048 and c != 6144) or !q8(r[4]) or region(r[5]) != 0 or r[6] != 0 or r[10] < 64 or r[10] > 131071 or r[10] % 16 != 0 or (t > 1 and r[10] < rows * 4) or !fits(r[5], @as(u64, t - 1) * r[10] + @as(u64, rows) * 4)) return error.InvalidRecord;
        },
        4, 5 => {
            if (r[2] != 0 or r[6] != 0 or r[10] != 0 or r[3] == 0 or r[3] > 131071 or r[3] % 16 != 0 or (if (code == 4) r[4] != 0 else r[5] != 0) or !fits(r[if (code == 4) 5 else 4], r[3])) return error.InvalidRecord;
        },
        6, 7 => {
            if (t != 1 or r[3] != 0) return error.InvalidRecord;
            var spans: [6]u64 = undefined;
            if (code == 7) {
                if (c != 0 or r[10] >= 16) return error.InvalidRecord;
                spans = .{ 512, 512, 64, 4096, 64, 128 };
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
        3 => @as(u64, columns(r)) / 128 * 9 * 64 * (r[11] / 16),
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
/// One profiled batch, including prepare/ack and any error-drain MMIO. Counts
/// saturate; opcode counts include returned error completions, unlike Result's
/// successful-record count. Times are coarse phase intervals, never per-MMIO.
pub const opcode_count = 13;
pub const metrics_version: u32 = 1;
pub const metrics_len: usize = 80 + opcode_count * 16;
pub const OpcodeMetrics = struct { count: u64 = 0, cycles: u64 = 0 };
pub const Metrics = struct {
    staging_mode: StagingMode = .full,
    preflight_ns: u64 = 0,
    dispatch_ns: u64 = 0,
    mmio_reads: u64 = 0,
    mmio_writes: u64 = 0,
    poll_reads: u64 = 0,
    descriptor_writes: u64 = 0,
    submitted_records: u64 = 0,
    completed_records: u64 = 0,
    opcodes: [opcode_count]OpcodeMetrics = @splat(.{}),
};
const metric_fields = .{ "preflight_ns", "dispatch_ns", "mmio_reads", "mmio_writes", "poll_reads", "descriptor_writes", "submitted_records", "completed_records" };
pub fn encodeMetrics(m: Metrics, b: []u8) Error!void {
    if (b.len < metrics_len) return error.OutputTooSmall;
    @memset(b[0..metrics_len], 0);
    put32(b, 0, metrics_version);
    put32(b, 4, metrics_len);
    put32(b, 8, @intFromEnum(m.staging_mode));
    inline for (metric_fields, 0..) |field, i| put64(b, 16 + i * 8, @field(m, field));
    for (m.opcodes, 0..) |o, i| {
        put64(b, 80 + i * 16, o.count);
        put64(b, 88 + i * 16, o.cycles);
    }
}
pub fn decodeMetrics(b: []const u8) Error!Metrics {
    if (b.len != metrics_len or get32(b, 4) != metrics_len) return error.InvalidLength;
    if (get32(b, 0) != metrics_version) return error.InvalidIdentity;
    if (get32(b, 12) != 0) return error.InvalidReserved;
    var m: Metrics = .{ .staging_mode = std.enums.fromInt(StagingMode, get32(b, 8)) orelse return error.InvalidOperand };
    inline for (metric_fields, 0..) |field, i| @field(m, field) = get64(b, 16 + i * 8);
    var completed: u64 = 0;
    for (&m.opcodes, 0..) |*o, i| {
        o.* = .{ .count = get64(b, 80 + i * 16), .cycles = get64(b, 88 + i * 16) };
        completed +|= o.count;
    }
    if (m.poll_reads > m.mmio_reads or m.descriptor_writes > m.mmio_writes or m.completed_records > m.submitted_records or completed != m.completed_records) return error.InvalidOperand;
    return m;
}
test "experimental protocol fits existing frame budget and keeps identity strict" {
    try std.testing.expect(max_batch_len < 64 * 1024 * 1024);
    try std.testing.expect(max_profiled_batch_len < 64 * 1024 * 1024);
    try std.testing.expect(max_cached_batch_len < 64 * 1024 * 1024);
    var h: [header_len]u8 = undefined;
    try encodeHeader(.{ .session = 7, .epoch = 3 }, &h);
    try std.testing.expectEqual(@as(u64, 7), (try decodeHeader(&h)).session);
    h[16] ^= 1;
    try std.testing.expectError(error.InvalidIdentity, decodeHeader(&h));
}

test "cached execution options preserve exact schema and reserved zeros" {
    var bytes: [cache_options_len]u8 = undefined;
    const options: CacheOptions = .{ .kind = .delta, .body_len = 1000, .base_generation = 0x100000000, .patch_count = 3 };
    try encodeCacheOptions(options, &bytes);
    try std.testing.expectEqualDeep(options, try decodeCacheOptions(&bytes));
    try std.testing.expectError(error.InvalidLength, decodeCacheOptions(bytes[0..23]));
    bytes[20] = 1;
    try std.testing.expectError(error.InvalidReserved, decodeCacheOptions(&bytes));
    bytes[20] = 0;
    bytes[0] = 2;
    try std.testing.expectError(error.InvalidOperand, decodeCacheOptions(&bytes));
    try std.testing.expectEqual(@as(usize, 344), cached_result_len);
}

test "profile options and metrics reject malformed versions lengths reserved fields and counts" {
    var options: [profile_options_len]u8 = undefined;
    for ([_]StagingMode{ .full, .dirty }) |mode| {
        try encodeProfileOptions(mode, &options);
        try std.testing.expectEqual(mode, try decodeProfileOptions(&options));
    }
    try std.testing.expectError(error.InvalidLength, decodeProfileOptions(options[0..7]));
    options[4] = 1;
    try std.testing.expectError(error.InvalidReserved, decodeProfileOptions(&options));
    options[4] = 0;
    options[0] = 2;
    try std.testing.expectError(error.InvalidOperand, decodeProfileOptions(&options));
    var metrics: Metrics = .{ .staging_mode = .dirty, .preflight_ns = 37, .dispatch_ns = 800, .mmio_reads = 29, .mmio_writes = 39, .poll_reads = 8, .descriptor_writes = 35, .submitted_records = 2, .completed_records = 2 };
    metrics.opcodes[4] = .{ .count = 1, .cycles = 123 };
    metrics.opcodes[12] = .{ .count = 1, .cycles = 987 };
    var encoded: [metrics_len]u8 = undefined;
    try encodeMetrics(metrics, &encoded);
    try std.testing.expectEqualDeep(metrics, try decodeMetrics(&encoded));
    try std.testing.expectError(error.InvalidLength, decodeMetrics(encoded[0 .. metrics_len - 1]));
    for ([_]usize{ 0, 4, 8, 12, 48, 56, 64, 72, 80 }) |field_offset| {
        var invalid = encoded;
        put32(&invalid, field_offset, if (field_offset == 64) 0 else 0xffffffff);
        try std.testing.expect(if (decodeMetrics(&invalid)) |_| false else |_| true);
    }
    // The legacy result remains exactly 48 bytes, with its reserved tail intact.
    var reply: [result_len + metrics_len]u8 = undefined;
    const result: Result = .{ .session = 9, .epoch = 1, .committed_tokens = 2, .completed_records = 2, .cycles = 1110 };
    try encodeResult(result, &reply);
    try encodeMetrics(metrics, reply[result_len..]);
    try std.testing.expectEqualDeep(result, try decodeResult(reply[0..result_len]));
    try std.testing.expectEqualDeep(metrics, try decodeMetrics(reply[result_len..]));
    try std.testing.expectError(error.InvalidLength, decodeResult(&reply));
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

test "projection ranges validate complete scratch spans and immutable weight extents" {
    var r: Record = @splat(0);
    r[0] = 0x10003;
    r[2] = 2048 << 16 | 1;
    r[4] = 2 << 17;
    r[10] = 64; // Unused token stride is legal for a single-token output.
    r[11] = 16384;
    r[5] = 32768;
    try validateRecord(r);
    try std.testing.expectEqual(@as(u64, 9437184), try addressBytes(r, 0));
    r[5] += 16;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    r[5] = 0;
    for ([_]u32{ 0, 1, 15, 17, 16385, 0xffffffff }) |rows| {
        r[11] = rows;
        try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    }
    r[11] = 2048;
    r[2] = 6144 << 16 | 8;
    r[10] = 8192;
    r[5] = 32768;
    try validateRecord(r);
    try std.testing.expectEqual(@as(u64, 3538944), try addressBytes(r, 0));
    r[5] += 16;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    r[5] = 0;
    r[10] = 8176;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    r[10] = 0xfffffff0;
    try std.testing.expectError(error.InvalidRecord, validateRecord(r));
    r[10] = 8192;
    r[12] = 1;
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

test "resident run parameters are bounded and carry no executable records" {
    var bytes: [plan_run_len]u8 = undefined;
    const run: PlanRun = .{ .id = 0x100000000, .ids = .{ 0, 248319, 0, 0, 0, 0, 0, 0 } };
    try encodePlanRun(run, &bytes);
    try std.testing.expectEqualDeep(run, try decodePlanRun(&bytes, 2));
    try std.testing.expectError(error.InvalidOperand, decodePlanRun(&bytes, 1));
    try std.testing.expectError(error.InvalidLength, decodePlanRun(&bytes, 0));
    put32(&bytes, 12, 248320);
    try std.testing.expectError(error.InvalidOperand, decodePlanRun(&bytes, 2));
    put32(&bytes, 12, 248319);
    bytes[40] = 1;
    try std.testing.expectError(error.InvalidReserved, decodePlanRun(&bytes, 2));
    bytes[40] = 0;
    put64(&bytes, 0, 0);
    try std.testing.expectError(error.InvalidOperand, decodePlanRun(&bytes, 2));
}

test "resident dynamic templates validate origin shape and complete position extents" {
    var r: Record = @splat(0);
    r[0] = 0x10004;
    r[3] = 8 * 256;
    r[26] = 4;
    try std.testing.expectEqual(PatchKind.coefficient_address, try validateTemplate(r, 8));
    try std.testing.expectEqual(@as(u64, 512 * 256), try templateAddressBytes(r, 0, 8));
    r[26] = 5;
    try std.testing.expectError(error.InvalidRecord, validateTemplate(r, 8));
    r[0] = 0x10005;
    r[3] = 8 * 1024;
    try std.testing.expectEqual(PatchKind.cache_append_address, try validateTemplate(r, 8));
    try std.testing.expectEqual(@as(u64, 512 * 1024), try templateAddressBytes(r, 0, 8));
    r = @splat(0);
    r[0] = 0x1000b;
    r[2] = 256 << 16 | 8;
    r[26] = 3;
    try std.testing.expectEqual(PatchKind.attention_position, try validateTemplate(r, 8));
    try std.testing.expectEqual(@as(u64, 512 * 1024), try templateAddressBytes(r, 1, 8));
    r[10] = 1;
    try std.testing.expectError(error.InvalidRecord, validateTemplate(r, 8));
    r[10] = 0;
    r[26] = 0;
    try std.testing.expectError(error.InvalidRecord, validateTemplate(r, 8));
    r[26] = 6;
    try std.testing.expectError(error.InvalidRecord, validateTemplate(r, 8));
    r = @splat(0);
    r[0] = 0x1000a;
    r[2] = 2048 << 16 | 8;
    r[26] = 1;
    try std.testing.expectEqual(PatchKind.embedding_tokens, try validateTemplate(r, 8));
    r[10] = 1;
    try std.testing.expectError(error.InvalidRecord, validateTemplate(r, 8));
    r = @splat(0);
    r[0] = 0x10009;
    r[2] = 256 << 16 | 8;
    r[10] = 2;
    r[6] = 32768;
    r[26] = 2;
    try std.testing.expectEqual(PatchKind.rope_position, try validateTemplate(r, 8));
    try std.testing.expectError(error.InvalidRecord, validateTemplate(r, 7));
    r[28] = 1;
    try std.testing.expectError(error.InvalidRecord, validateTemplate(r, 8));
}

test "resident GDN overlap admits only bounded conflict-free DMA followers" {
    var owner: Record = @splat(0);
    owner[0] = 0x10007;
    owner[2] = 1;
    owner[4] = 0;
    owner[5] = 512;
    owner[6] = 1024;
    owner[7] = 4096;
    owner[8] = 1088;
    owner[9] = 1152;
    owner[27] = 2;
    _ = try validateTemplate(owner, 1);
    try std.testing.expectError(error.InvalidRecord, validateRecord(owner));
    var dma: Record = @splat(0);
    dma[0] = 0x10004;
    dma[3] = 4096;
    dma[5] = 8192;
    _ = try validateTemplate(dma, 1);
    var records: [record_len * 3]u8 = undefined;
    try encodeRecord(owner, records[0..record_len]);
    try encodeRecord(dma, records[record_len..][0..record_len]);
    try encodeRecord(dma, records[record_len * 2 ..]);
    try validateTemplateGroups(&records);
    try std.testing.expectError(error.InvalidRecord, validateTemplateGroups(records[0 .. record_len * 2]));
    for ([_]u32{ 0, 512, 1024, 4096, 1088, 1152 }) |view| {
        dma[5] = view;
        dma[3] = 16;
        try encodeRecord(dma, records[record_len..][0..record_len]);
        try std.testing.expectError(error.InvalidRecord, validateTemplateGroups(&records));
    }
    dma[0] = 0x10005;
    dma[5] = 0;
    dma[4] = 0;
    try encodeRecord(dma, records[record_len..][0..record_len]);
    try validateTemplateGroups(&records); // Shared read-only Q input is legal.
    for ([_]u32{ 4096, 1088 }) |view| {
        dma[4] = view;
        try encodeRecord(dma, records[record_len..][0..record_len]);
        try std.testing.expectError(error.InvalidRecord, validateTemplateGroups(&records));
    }
    dma[4] = 8192;
    dma[27] = 1;
    try encodeRecord(dma, records[record_len..][0..record_len]);
    try std.testing.expectError(error.InvalidRecord, validateTemplateGroups(&records));
    dma[27] = 0;
    dma[0] = 0x10008;
    try encodeRecord(dma, records[record_len..][0..record_len]);
    try std.testing.expectError(error.InvalidRecord, validateTemplateGroups(&records));
    owner[27] = 3;
    try std.testing.expectError(error.InvalidRecord, validateTemplate(owner, 1));
}
