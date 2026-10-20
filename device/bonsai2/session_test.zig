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
    fail_free: bool = false,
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
        if (s.fail_free) return error.InjectedFreeFailure;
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
    counters: @import("driver.zig").Counters = .{},
    invalidations: usize = 0,
    last_mode: ?rpc.StagingMode = null,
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
    pub fn planIdentity(_: *Driver) !void {}
    pub fn executePlan(s: *Driver, request: @import("driver.zig").PlanRequest) !@import("driver.zig").PlanCompletion {
        const fail = s.calls == s.fail_at;
        s.calls += 1;
        s.counters.submitted_records += request.count;
        if (fail and s.transport_error) return error.Timeout;
        var opcodes: [rpc.opcode_count]rpc.OpcodeMetrics = @splat(.{});
        opcodes[4] = .{ .count = if (fail) 1 else request.count, .cycles = 100 };
        s.counters.completed_records += opcodes[4].count;
        return .{ .status = if (fail) 7 else 0, .cycles = 100, .completed = if (fail) 0 else request.count, .failed = if (fail) 0 else 0xffffffff, .opcodes = opcodes };
    }
    pub fn invalidateShadow(s: *Driver) void {
        s.invalidations += 1;
    }
    pub fn resetCounters(s: *Driver) void {
        s.counters = .{};
    }
    pub fn ready(s: *Driver) bool {
        return !s.quarantined;
    }
    pub fn prepare(s: *Driver) !void {
        if (!s.ready()) return error.Busy;
    }
    pub fn clearRun(s: *Driver) !void {
        s.invalidateShadow();
        if (s.drain_failure) {
            s.quarantined = true;
            return error.Timeout;
        }
        s.quarantined = false;
    }
    pub fn execute(s: *Driver, r: rpc.Record) !@import("driver.zig").Completion {
        return s.executeMode(r, .full);
    }
    pub fn executeMode(s: *Driver, r: rpc.Record, mode: rpc.StagingMode) !@import("driver.zig").Completion {
        s.last = r;
        s.last_mode = mode;
        const fail = s.calls == s.fail_at;
        s.calls += 1;
        s.counters.submitted_records +|= 1;
        if (fail and s.transport_error) return error.Timeout;
        s.counters.completed_records +|= 1;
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
test "projection preflight requires the complete multi-row immutable extent" {
    var heap = try Heap.init(std.testing.allocator, 32768);
    defer heap.deinit();
    const asset = try heap.allocate(18432, 64);
    var session = Session.init(.{});
    defer std.debug.assert(session.tryDeinit());
    var binding: [rpc.binding_len]u8 = undefined;
    try rpc.encodeBinding(&binding, .{ .range = asset, .kind = .immutable });
    const installed = try session.install(&heap, .{ .epoch = 1, .binding_count = 1 }, &binding);
    const header: rpc.Header = .{ .session = installed.session, .epoch = 1, .token_count = 1, .record_count = 1, .relocation_count = 1 };
    var record: rpc.Record = @splat(0);
    record[0] = 0x10003;
    record[1] = 1;
    record[2] = (2048 << 16) | 1;
    record[4] = 2 << 17;
    record[10] = 64;
    record[11] = 32;
    var bytes: [rpc.record_len + rpc.relocation_len]u8 = undefined;
    try rpc.encodeRecord(record, bytes[0..rpc.record_len]);
    var extent = asset;
    extent.nbytes = 9216;
    try rpc.encodeRelocation(bytes[rpc.record_len..], .{ .record_index = 0, .address_slot = 0, .range = extent });
    try std.testing.expectError(error.InvalidRequest, session.execute(std.testing.allocator, &heap, header, &bytes));
    extent = asset;
    extent.offset = 64;
    try rpc.encodeRelocation(bytes[rpc.record_len..], .{ .record_index = 0, .address_slot = 0, .range = extent });
    try std.testing.expectError(error.InvalidRequest, session.execute(std.testing.allocator, &heap, header, &bytes));
    try std.testing.expectEqual(@as(usize, 0), session.driver.calls);
    try rpc.encodeRelocation(bytes[rpc.record_len..], .{ .record_index = 0, .address_slot = 0, .range = asset });
    const result = try session.execute(std.testing.allocator, &heap, header, &bytes);
    try std.testing.expectEqual(@as(u32, 1), result.completed_records);
    try std.testing.expectEqual(@as(u32, 1), result.committed_tokens);
    try std.testing.expectEqual(@as(u32, 32), session.driver.last[11]);
    try std.testing.expectEqual(@as(u32, 0x100000), session.driver.last[18]);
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
    try std.testing.expectError(error.BackendFailure, f.session.close(&f.heap, .{ .session = 1, .epoch = 1 }));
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
    _ = try f.session.close(&f.heap, .{ .session = 1, .epoch = 2 });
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

test "profiled preflight and failed completions retain position and opcode accounting" {
    var f = try Fixture.init();
    defer f.deinit();
    var bytes = try f.batch();
    bytes[128 + 26 * 4] = 1;
    try std.testing.expectError(error.InvalidRequest, f.session.executeProfiled(std.testing.allocator, &f.heap, f.header(), &bytes, .dirty, null));
    try std.testing.expectEqual(@as(usize, 0), f.session.driver.calls);
    bytes = try f.batch();
    f.session.driver.fail_at = 1;
    const failed = try f.session.executeProfiled(std.testing.allocator, &f.heap, f.header(), &bytes, .dirty, null);
    try std.testing.expectEqual(@as(u32, 0), failed.result.committed_tokens);
    try std.testing.expectEqual(@as(u32, 1), failed.result.completed_records);
    try std.testing.expectEqual(@as(u64, 2), failed.metrics.submitted_records);
    try std.testing.expectEqual(@as(u64, 2), failed.metrics.completed_records);
    try std.testing.expectEqual(@as(u64, 100), failed.metrics.opcodes[4].cycles);
    try std.testing.expectEqual(@as(u64, 100), failed.metrics.opcodes[5].cycles);
    try std.testing.expectEqual(@as(u64, 1), failed.metrics.opcodes[5].count);
    try std.testing.expectEqual(rpc.StagingMode.dirty, f.session.driver.last_mode.?);
    _ = try f.session.reset(&f.heap, .{ .session = 1, .epoch = 2 });
    f.session.driver.fail_at = f.session.driver.calls;
    f.session.driver.transport_error = true;
    const transport = try f.session.executeProfiled(std.testing.allocator, &f.heap, f.header(), &bytes, .full, null);
    try std.testing.expectEqual(@as(u64, 1), transport.metrics.submitted_records);
    try std.testing.expectEqual(@as(u64, 0), transport.metrics.completed_records);
    try std.testing.expectEqual(@as(u64, 0), transport.metrics.opcodes[4].count);
}

const Mailbox = struct {
    const State = struct {
        record: rpc.Record = @splat(0xdeadbeef),
        history: [6]rpc.Record = undefined,
        count: usize = 0,
        status: u32 = 1,
    };
    state: *State,
    pub fn rd(s: Mailbox, offset: u32) u32 {
        return switch (offset) {
            0 => rpc.identity,
            4 => rpc.interface_version,
            8 => @truncate(rpc.layout),
            12 => @truncate(rpc.layout >> 32),
            16 => rpc.scratch_version,
            20 => 0x1fff,
            24 => s.state.status,
            32 => s.state.record[1],
            36 => 0,
            40 => 97,
            else => unreachable,
        };
    }
    pub fn wr(s: Mailbox, offset: u32, value: u32) void {
        if (offset >= 0x100) {
            s.state.record[(offset - 0x100) / 4] = value;
        } else if (offset == 28 and value == 1) {
            s.state.history[s.state.count] = s.state.record;
            s.state.count += 1;
            s.state.status = 4;
        } else if (offset == 28 and (value == 2 or value == 4)) {
            s.state.status = 1;
        } else unreachable;
    }
    pub fn deinit(_: Mailbox) void {}
};

test "session relocates before dirty comparison and preserves hardware records across reset" {
    var heap = try Heap.init(std.testing.allocator, 4096);
    defer heap.deinit();
    heap.base = 0x7f00000000; // Exercise both halves of resolved physical addresses.
    const work = try heap.allocate(64, 64);
    var mailbox: Mailbox.State = .{};
    const RealDriver = @import("driver.zig").DriverFor(Mailbox, 8);
    var session = SessionForReal.init(try RealDriver.initWindow(.{ .state = &mailbox }));
    defer std.debug.assert(session.tryDeinit());
    var binding_bytes: [rpc.binding_len]u8 = undefined;
    try rpc.encodeBinding(&binding_bytes, .{ .range = work, .kind = .work });
    _ = try session.install(&heap, .{ .epoch = 1, .binding_count = 1 }, &binding_bytes);
    var bytes: [3 * rpc.record_len + 2 * rpc.relocation_len]u8 = undefined;
    var record: rpc.Record = @splat(0);
    record[0] = 0x10004;
    record[1] = 10;
    record[3] = 16;
    try rpc.encodeRecord(record, bytes[0..128]);
    record[0] = 0x10005;
    record[1] = 11;
    try rpc.encodeRecord(record, bytes[128..256]);
    record = @splat(0);
    record[0] = 0x1000c;
    record[1] = 12;
    record[2] = 8 << 16 | 1;
    try rpc.encodeRecord(record, bytes[256..384]);
    const range: Range = .{ .handle = work.handle, .offset = 0, .nbytes = 16 };
    for (0..2) |i| try rpc.encodeRelocation(bytes[384 + i * 40 ..][0..40], .{ .record_index = @intCast(i), .address_slot = 0, .range = range });
    var header: rpc.Header = .{ .session = 1, .epoch = 1, .token_count = 1, .record_count = 3, .relocation_count = 2 };
    const full = try session.executeProfiled(std.testing.allocator, &heap, header, &bytes, .full, null);
    _ = try session.reset(&heap, .{ .session = 1, .epoch = 2 });
    header.epoch = 2;
    const dirty = try session.executeProfiled(std.testing.allocator, &heap, header, &bytes, .dirty, null);
    try std.testing.expectEqualDeep(mailbox.history[0..3], mailbox.history[3..6]);
    try std.testing.expectEqual(@as(u32, 0x7f), mailbox.history[3][19]);
    try std.testing.expectEqual(@as(u32, 0), mailbox.history[5][19]);
    try std.testing.expectEqual(@as(u64, 96), full.metrics.descriptor_writes);
    try std.testing.expectEqual(@as(u64, 39), dirty.metrics.descriptor_writes);
    try std.testing.expectEqual(@as(u64, 45), dirty.metrics.mmio_writes);
    try std.testing.expectEqual(@as(u64, 25), dirty.metrics.mmio_reads);
    try std.testing.expectEqual(@as(u64, 6), dirty.metrics.poll_reads);
    try std.testing.expectEqual(@as(u64, 3), dirty.metrics.completed_records);
    try std.testing.expectEqual(@as(u64, 97), dirty.metrics.opcodes[12].cycles);
    try std.testing.expectEqual(@as(u64, 0), dirty.metrics.preflight_ns);
    try std.testing.expectEqual(@as(u64, 0), dirty.metrics.dispatch_ns);
    try std.testing.expectEqual(@as(u64, 291), dirty.result.cycles);
}
const SessionForReal = @import("session.zig").SessionFor(@import("driver.zig").DriverFor(Mailbox, 8));

fn residentBatch(f: *Fixture) ![2 * rpc.record_len + 2 * rpc.relocation_len]u8 {
    var bytes = try f.batch();
    rpc.put32(&bytes, 4, 1);
    rpc.put32(&bytes, 128 + 4, 2);
    return bytes;
}
test "resident plans are private immutable bounded allocations and runs commit once" {
    var f = try Fixture.init();
    defer f.deinit();
    const bytes = try residentBatch(&f);
    const installed = try f.session.installPlan(std.testing.allocator, &f.heap, f.header(), &bytes);
    try std.testing.expectEqual(@as(usize, 0), f.session.driver.calls);
    const private = f.session.plans[0].range;
    try std.testing.expect(f.session.ownsPrivateHandle(private.handle));
    try std.testing.expect(!f.session.allowUpload(private));
    try std.testing.expect(!f.session.allowFree(private.handle));
    const image = try f.heap.read(private);
    const first = try rpc.decodeRecord(image[0..128]);
    try std.testing.expectEqual(try f.heap.deviceAddress(.{ .handle = f.work.handle, .offset = 0, .nbytes = 16 }), @as(u64, first[18]) | (@as(u64, first[19]) << 32));
    var h: rpc.Header = .{ .session = f.session.id, .epoch = 1, .token_count = 8 };
    const run: rpc.PlanRun = .{ .id = installed.id, .ids = .{ 1, 2, 3, 4, 5, 6, 7, 8 } };
    const result = try f.session.runPlan(h, run, null);
    try std.testing.expectEqual(@as(u32, 8), result.result.committed_tokens);
    try std.testing.expectEqual(@as(u64, 2), result.metrics.completed_records);
    try std.testing.expectEqual(rpc.StagingMode.resident, result.metrics.staging_mode);
    try std.testing.expectError(error.InvalidRequest, f.session.runPlan(h, run, null));
    h.first_position = 8;
    _ = try f.session.runPlan(h, run, null);
    try std.testing.expectEqualSlices(u8, image, try f.heap.read(private));
    var template_header = f.header();
    template_header.first_position = 0;
    const second = try f.session.installPlan(std.testing.allocator, &f.heap, template_header, &bytes);
    const third = try f.session.installPlan(std.testing.allocator, &f.heap, template_header, &bytes);
    try std.testing.expect(second.id != third.id);
    h.first_position = 16;
    try std.testing.expectError(error.InvalidRequest, f.session.runPlan(h, run, null));
    try std.testing.expectError(error.UnknownHandle, f.heap.read(private));
    _ = try f.session.close(&f.heap, .{ .session = f.session.id, .epoch = 1 });
    try f.session.releasePlans(&f.heap);
    for (f.session.plans) |plan| try std.testing.expectEqual(@as(u64, 0), plan.id);
}
test "resident faults poison without committing and retain images until successful clear" {
    var f = try Fixture.init();
    defer f.deinit();
    const bytes = try residentBatch(&f);
    const plan = try f.session.installPlan(std.testing.allocator, &f.heap, f.header(), &bytes);
    const private = f.session.plans[0].range;
    f.session.driver.fail_at = 0;
    f.session.driver.transport_error = true;
    f.session.driver.drain_failure = true;
    const result = try f.session.runPlan(.{ .session = f.session.id, .epoch = 1, .token_count = 8 }, .{ .id = plan.id }, null);
    try std.testing.expect(result.result.poisoned and result.result.quarantined);
    try std.testing.expectEqual(@as(u32, 0), f.session.committed);
    try std.testing.expect(!f.session.allowFree(private.handle));
    try std.testing.expectError(error.BackendFailure, f.session.reset(&f.heap, .{ .session = f.session.id, .epoch = 2 }));
    _ = try f.heap.read(private);
    f.session.driver.drain_failure = false;
    _ = try f.session.reset(&f.heap, .{ .session = f.session.id, .epoch = 2 });
    try std.testing.expectError(error.UnknownHandle, f.heap.read(private));
    try std.testing.expect(!f.session.poisoned);
}
test "resident preflight rejects short dynamic coefficient extents before allocation or execution" {
    var heap = try Heap.init(std.testing.allocator, 256 * 1024);
    defer heap.deinit();
    const asset = try heap.allocate(131072, 64);
    var session = Session.init(.{});
    defer std.debug.assert(session.tryDeinit());
    var binding: [rpc.binding_len]u8 = undefined;
    try rpc.encodeBinding(&binding, .{ .range = asset, .kind = .immutable });
    _ = try session.install(&heap, .{ .epoch = 1, .binding_count = 1 }, &binding);
    var record: rpc.Record = @splat(0);
    record[0] = 0x10004;
    record[1] = 1;
    record[3] = 8 * 256;
    record[26] = @intFromEnum(rpc.PatchKind.coefficient_address);
    var bytes: [rpc.record_len + rpc.relocation_len]u8 = undefined;
    try rpc.encodeRecord(record, bytes[0..128]);
    var range = asset;
    range.nbytes = 2048;
    try rpc.encodeRelocation(bytes[128..], .{ .record_index = 0, .address_slot = 0, .range = range });
    const header: rpc.Header = .{ .session = session.id, .epoch = 1, .token_count = 8, .record_count = 1, .relocation_count = 1 };
    try std.testing.expectError(error.InvalidRequest, session.installPlan(std.testing.allocator, &heap, header, &bytes));
    try std.testing.expectEqual(@as(u64, 1), session.next_plan_id);
    try rpc.encodeRelocation(bytes[128..], .{ .record_index = 0, .address_slot = 0, .range = asset });
    _ = try session.installPlan(std.testing.allocator, &heap, header, &bytes);
    try std.testing.expectEqual(@as(usize, 0), session.driver.calls);
    rpc.put32(&bytes, 26 * 4, @intFromEnum(rpc.PatchKind.cache_append_address));
    try std.testing.expectError(error.InvalidRequest, session.installPlan(std.testing.allocator, &heap, header, &bytes));
}

test "resident close retains session and bindings if private image release fails" {
    var f = try Fixture.init();
    defer f.deinit();
    const bytes = try residentBatch(&f);
    const plan = try f.session.installPlan(std.testing.allocator, &f.heap, f.header(), &bytes);
    const private = f.session.plans[0].range;
    f.heap.fail_free = true;
    try std.testing.expectError(error.BackendFailure, f.session.close(&f.heap, .{ .session = f.session.id, .epoch = 1 }));
    try std.testing.expect(f.session.id != 0 and f.session.ownsHandle(f.state.handle) and f.session.ownsPrivateHandle(private.handle));
    try std.testing.expectEqual(plan.id, f.session.plans[0].id);
    f.heap.fail_free = false;
    _ = try f.session.close(&f.heap, .{ .session = f.session.id, .epoch = 1 });
    try std.testing.expectEqual(@as(u64, 0), f.session.id);
    try std.testing.expectError(error.UnknownHandle, f.heap.read(private));
}

test "resident installation rollback retains an unpublished private image if freeing fails" {
    var f = try Fixture.init();
    defer f.deinit();
    const bytes = try residentBatch(&f);
    _ = try f.session.installPlan(std.testing.allocator, &f.heap, f.header(), &bytes);
    _ = try f.session.installPlan(std.testing.allocator, &f.heap, f.header(), &bytes);
    f.heap.fail_free = true;
    try std.testing.expectError(error.BackendFailure, f.session.installPlan(std.testing.allocator, &f.heap, f.header(), &bytes));
    const pending = f.session.pending_plan.?;
    try std.testing.expect(f.session.poisoned and f.session.ownsPrivateHandle(pending.handle));
    try std.testing.expect(!f.session.allowFree(pending.handle) and !f.session.allowUpload(pending));
    try std.testing.expectEqual(@as(u64, 3), f.session.next_plan_id);
    f.heap.fail_free = false;
    _ = try f.session.reset(&f.heap, .{ .session = f.session.id, .epoch = 2 });
    try std.testing.expect(f.session.pending_plan == null and !f.session.poisoned);
    try std.testing.expectError(error.UnknownHandle, f.heap.read(pending));
}
