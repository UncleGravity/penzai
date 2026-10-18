const std = @import("std");
const shared = @import("shared");
const memory = @import("memory");
const rpc = shared.bonsai2;
const Range = shared.wire.TensorRange;
const Session = @import("session.zig").SessionFor(Driver);
pub const Heap = struct {
    inner: memory.fake.Heap,
    base: u64 = 0x100000,
    released: ?*bool = null,
    pub fn init(a: std.mem.Allocator, n: usize) !Heap {
        return .{ .inner = try memory.fake.Heap.init(a, n) };
    }
    pub fn deinit(s: *Heap) void {
        if (s.released) |p| p.* = true;
        s.inner.deinit();
    }
    pub fn allocate(s: *Heap, n: u64, a: u32) !Range {
        return s.inner.allocate(n, a);
    }
    pub fn free(s: *Heap, h: u64) !void {
        return s.inner.free(h);
    }
    pub fn write(s: *Heap, r: Range, b: []const u8) !void {
        return s.inner.write(r, b);
    }
    pub fn read(s: *Heap, r: Range) ![]const u8 {
        return s.inner.read(r);
    }
    pub fn fill(s: *Heap, r: Range, v: u8) !void {
        return s.inner.fill(r, v);
    }
    pub fn syncToDevice(s: *Heap, r: Range) !void {
        _ = try s.inner.bytes(r);
    }
    pub fn syncFromDevice(s: *Heap, r: Range) !void {
        _ = try s.inner.bytes(r);
    }
    pub fn deviceAddress(s: *Heap, r: Range) !u64 {
        return s.base + try s.inner.regions.absolute(r.handle, r.offset, r.nbytes);
    }
};
pub const Driver = struct {
    released: ?*bool = null,
    calls: usize = 0,
    fail_at: usize = std.math.maxInt(usize),
    transport_error: bool = false,
    drain_failure: bool = false,
    quarantined: bool = false,
    last: rpc.Record = @splat(0),
    pub fn open(_: i64) !Driver {
        return .{};
    }
    pub fn deinit(s: *Driver) void {
        if (s.released) |p| p.* = true;
    }
    pub fn identity(_: *Driver) !void {}
    pub fn ready(s: *Driver) bool {
        return !s.quarantined;
    }
    pub fn prepare(s: *Driver) !void {
        if (!s.ready()) return error.Busy;
    }
    pub fn clearRun(s: *Driver) !void {
        if (s.drain_failure) {
            s.quarantined = true;
            return error.Timeout;
        }
        s.quarantined = false;
    }
    pub fn execute(s: *Driver, r: rpc.Record) !@import("driver.zig").Completion {
        s.last = r;
        const fail = s.calls == s.fail_at;
        s.calls += 1;
        if (fail and s.transport_error) return error.Timeout;
        return .{ .status = if (fail) 7 else 0, .cycles = 100 };
    }
};
const Fixture = struct {
    heap: Heap,
    session: Session,
    state: Range,
    work: Range,
    asset: Range,
    fn init() !Fixture {
        var h = try Heap.init(std.testing.allocator, 32768);
        errdefer h.deinit();
        const state = try h.allocate(1024, 64);
        const work = try h.allocate(1024, 64);
        const asset = try h.allocate(9216, 64);
        var f = Fixture{ .heap = h, .session = Session.init(.{}), .state = state, .work = work, .asset = asset };
        var bindings: [rpc.binding_len * 3]u8 = undefined;
        try rpc.encodeBinding(bindings[0..32], .{ .range = state, .kind = .state });
        try rpc.encodeBinding(bindings[32..64], .{ .range = work, .kind = .work });
        try rpc.encodeBinding(bindings[64..96], .{ .range = asset, .kind = .immutable });
        const installed = try f.session.install(&f.heap, .{ .epoch = 1, .binding_count = 3 }, &bindings);
        try std.testing.expectEqual(@as(u64, 1), installed.session);
        return f;
    }
    fn deinit(f: *Fixture) void {
        std.debug.assert(f.session.tryDeinit());
        f.heap.deinit();
    }
    fn header(f: *Fixture) rpc.Header {
        return .{ .session = f.session.id, .epoch = f.session.epoch, .first_position = f.session.committed, .token_count = 8, .record_count = 2, .relocation_count = 2 };
    }
    fn batch(f: *Fixture) ![2 * rpc.record_len + 2 * rpc.relocation_len]u8 {
        var bytes: [2 * rpc.record_len + 2 * rpc.relocation_len]u8 = undefined;
        var r: rpc.Record = @splat(0);
        r[0] = 0x10004;
        r[1] = 123;
        r[3] = 16;
        try rpc.encodeRecord(r, bytes[0..128]);
        r[0] = 0x10005;
        r[1] = 124;
        try rpc.encodeRecord(r, bytes[128..256]);
        var range = f.work;
        range.nbytes = 16;
        try rpc.encodeRelocation(bytes[256..296], .{ .record_index = 0, .address_slot = 0, .range = range });
        range = f.state;
        range.nbytes = 16;
        try rpc.encodeRelocation(bytes[296..336], .{ .record_index = 1, .address_slot = 0, .range = range });
        return bytes;
    }
};
test "batch preflight is complete before hardware and resolves owned ranges" {
    var f = try Fixture.init();
    defer f.deinit();
    var bytes = try f.batch();
    const h = f.header();
    bytes[128 + 26 * 4] = 1;
    try std.testing.expectError(error.InvalidRequest, f.session.execute(std.testing.allocator, &f.heap, h, &bytes));
    try std.testing.expectEqual(@as(usize, 0), f.session.driver.calls);
    bytes = try f.batch();
    rpc.put32(&bytes, 296, 0);
    try std.testing.expectError(error.InvalidRequest, f.session.execute(std.testing.allocator, &f.heap, h, &bytes));
    bytes = try f.batch();
    rpc.put64(&bytes, 296 + 8, f.asset.handle);
    try std.testing.expectError(error.InvalidRequest, f.session.execute(std.testing.allocator, &f.heap, h, &bytes));
    bytes = try f.batch();
    rpc.put64(&bytes, 256 + 16, 1008);
    rpc.put64(&bytes, 256 + 24, 32);
    try std.testing.expectError(error.InvalidRequest, f.session.execute(std.testing.allocator, &f.heap, h, &bytes));
    bytes = try f.batch();
    f.heap.base = (@as(u64, 1) << 40) - 16;
    try std.testing.expectError(error.InvalidRequest, f.session.execute(std.testing.allocator, &f.heap, h, &bytes));
    f.heap.base = 0x100000;
    try std.testing.expectEqual(@as(usize, 0), f.session.driver.calls);
    const result = try f.session.execute(std.testing.allocator, &f.heap, h, &bytes);
    try std.testing.expectEqual(@as(u32, 8), result.committed_tokens);
    try std.testing.expectEqual(@as(u32, 2), result.completed_records);
    try std.testing.expectEqual(@as(u64, 200), result.cycles);
    try std.testing.expectEqual(@as(u32, 0x100000), f.session.driver.last[18]);
    try std.testing.expectError(error.InvalidRequest, f.session.execute(std.testing.allocator, &f.heap, h, &bytes));
}
test "owned assets cannot upload free or rebind; poisoned state only resets after drain" {
    var f = try Fixture.init();
    defer f.deinit();
    try std.testing.expect(!f.session.allowUpload(f.asset) and !f.session.allowUpload(f.state) and f.session.allowUpload(f.work));
    try std.testing.expect(!f.session.allowFree(f.asset.handle));
    try std.testing.expectError(error.InvalidRequest, f.session.install(&f.heap, .{ .epoch = 1, .binding_count = 3 }, &.{}));
    var bytes = try f.batch();
    f.session.driver.fail_at = 1;
    f.session.driver.drain_failure = true;
    const failed = try f.session.execute(std.testing.allocator, &f.heap, f.header(), &bytes);
    try std.testing.expect(failed.poisoned and failed.quarantined);
    try std.testing.expectEqual(@as(u32, 1), failed.failed_record);
    try std.testing.expectEqual(@as(u32, 1), failed.completed_records);
    try std.testing.expectEqual(@as(u32, 0), failed.committed_tokens);
    try std.testing.expect(!f.session.allowUpload(f.work));
    try std.testing.expectError(error.InvalidRequest, f.session.execute(std.testing.allocator, &f.heap, f.header(), &bytes));
    try std.testing.expectError(error.BackendFailure, f.session.close(.{ .session = 1, .epoch = 1 }));
    try std.testing.expect(f.session.ownsHandle(f.asset.handle));
    try f.heap.fill(f.state, 0xac);
    f.session.driver.drain_failure = false;
    const reset = try f.session.reset(&f.heap, .{ .session = 1, .epoch = 2 });
    try std.testing.expect(!reset.poisoned and !reset.quarantined);
    try std.testing.expect(rpc.zero(try f.heap.read(f.state)));
    f.session.driver.fail_at = std.math.maxInt(usize);
    _ = try f.session.execute(std.testing.allocator, &f.heap, f.header(), &bytes);
    const out = try f.session.download(&f.heap, .{ .session = 1, .epoch = 2 }, f.state);
    try std.testing.expectEqual(@as(usize, 1024), out.len);
    _ = try f.session.close(.{ .session = 1, .epoch = 2 });
    try std.testing.expect(f.session.allowFree(f.asset.handle));
}
test "transport failure poisons even when clear drains successfully" {
    var f = try Fixture.init();
    defer f.deinit();
    const bytes = try f.batch();
    f.session.driver.fail_at = 0;
    f.session.driver.transport_error = true;
    const result = try f.session.execute(std.testing.allocator, &f.heap, f.header(), &bytes);
    try std.testing.expect(result.poisoned and !result.quarantined);
    try std.testing.expectEqual(@as(u32, 0x100), result.status);
}
