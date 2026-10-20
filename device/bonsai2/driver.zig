//! MMIO driver for the separately identified experimental command mailbox.
const std = @import("std");
const rpc = @import("shared").bonsai2;
const regwin = @import("regwin");
pub const Error = error{ BadIdentity, BadLayout, BadScratch, BadCapabilities, Busy, Timeout, BadCompletion, Quarantined };
pub const Completion = struct { status: u8, cycles: u32 };
pub const PlanRequest = struct { address: u64, count: u32, tag: u32, position: u32, tokens: u32, ids: [8]u32 };
pub const PlanCompletion = struct { status: u32, cycles: u64, completed: u32, failed: u32, opcodes: [rpc.opcode_count]rpc.OpcodeMetrics };
pub const Counters = struct {
    mmio_reads: u64 = 0,
    mmio_writes: u64 = 0,
    poll_reads: u64 = 0,
    descriptor_writes: u64 = 0,
    submitted_records: u64 = 0,
    completed_records: u64 = 0,
};
pub const Driver = DriverFor(regwin.RegWindow, regwin.wait_limit);
pub fn DriverFor(comptime Window: type, comptime poll_limit: usize) type {
    return struct {
        const Self = @This();
        win: Window,
        quarantined: bool = false,
        counters: Counters = .{},
        staging_mode: ?rpc.StagingMode = null,
        shadow_valid: bool = false,
        shadow: rpc.Record = undefined,
        pub fn resetCounters(self: *Self) void {
            self.counters = .{};
        }
        pub fn invalidateShadow(self: *Self) void {
            self.shadow_valid = false;
        }
        fn read(self: *Self, off: u32) u32 {
            self.counters.mmio_reads +|= 1;
            return self.win.rd(off);
        }
        fn poll(self: *Self) u32 {
            self.counters.poll_reads +|= 1;
            return self.read(24);
        }
        fn write(self: *Self, off: u32, value: u32) void {
            self.counters.mmio_writes +|= 1;
            self.win.wr(off, value);
        }
        pub fn open(base: i64) !Self {
            var win = try Window.mapWindow(base);
            errdefer win.deinit();
            var self = try initWindow(win);
            try self.clearRun();
            return self;
        }
        pub fn initWindow(win: Window) Error!Self {
            var self = Self{ .win = win };
            try self.identity();
            return self;
        }
        pub fn deinit(self: *Self) void {
            self.win.deinit();
            self.* = undefined;
        }
        pub fn identity(self: *Self) Error!void {
            errdefer self.invalidateShadow();
            if (self.read(0) != rpc.identity or self.read(4) != rpc.interface_version) return error.BadIdentity;
            if ((@as(u64, self.read(8)) | (@as(u64, self.read(12)) << 32)) != rpc.layout) return error.BadLayout;
            if (self.read(16) != rpc.scratch_version) return error.BadScratch;
            if (self.read(20) != 0x1fff) return error.BadCapabilities;
        }
        pub fn ready(self: *Self) bool {
            return !self.quarantined and self.read(24) == 1;
        }
        pub fn prepare(self: *Self) Error!void {
            errdefer self.invalidateShadow();
            if (self.quarantined) return error.Quarantined;
            try self.identity();
            if (!self.ready()) return error.Busy;
        }
        pub fn clearRun(self: *Self) Error!void {
            self.invalidateShadow();
            self.identity() catch |err| {
                self.quarantined = true;
                return err;
            };
            self.write(28, 4);
            for (0..poll_limit) |_| {
                if (self.poll() == 1) {
                    self.quarantined = false;
                    return;
                }
            }
            self.quarantined = true;
            return error.Timeout;
        }
        pub fn planIdentity(self: *Self) Error!void {
            try self.identity();
            if (self.read(0x38) != rpc.plan_abi or self.read(0x3c) != rpc.plan_capabilities) return error.BadCapabilities;
        }
        pub fn executePlan(self: *Self, request: PlanRequest) Error!PlanCompletion {
            self.invalidateShadow();
            if (request.address == 0 or request.address % 128 != 0 or request.address >= (@as(u64, 1) << 40) or
                request.count == 0 or request.count > rpc.max_records or @as(u64, request.count) * 128 > (@as(u64, 1) << 40) - request.address or
                request.tokens == 0 or request.tokens > 8 or request.position > 512 - request.tokens) return error.BadCompletion;
            for (request.ids, 0..) |id, i| if (if (i < request.tokens) id >= 248320 else id != 0) return error.BadCompletion;
            try self.planIdentity();
            if (!self.ready()) return error.Busy;
            self.write(0x40, @truncate(request.address));
            self.write(0x44, @truncate(request.address >> 32));
            self.write(0x48, request.count);
            self.write(0x4c, request.tag);
            self.write(0x50, request.position);
            self.write(0x54, request.tokens);
            for (request.ids, 0..) |id, i| self.write(@intCast(0x58 + i * 4), id);
            self.write(0x1c, 8);
            self.counters.submitted_records +|= request.count;
            // One plan can cover eight complete tokens. Keep a finite budget
            // while allowing substantially longer runs than a single record.
            for (0..poll_limit * 8) |_| {
                const status = self.poll();
                if (status & ~@as(u32, 15) != 0) return error.BadCompletion;
                if (status & 4 == 0) continue;
                const tag = self.read(0x20);
                var result: PlanCompletion = .{ .status = self.read(0x24), .cycles = @as(u64, self.read(0x28)) | (@as(u64, self.read(0x2c)) << 32), .completed = self.read(0x30), .failed = self.read(0x34), .opcodes = @splat(.{}) };
                if (tag != request.tag or result.status > 255 or result.completed > request.count or
                    (result.status == 0 and (result.completed != request.count or result.failed != 0xffffffff)) or
                    (result.status != 0 and (result.failed >= request.count or result.completed > result.failed))) return error.BadCompletion;
                var completed: u64 = 0;
                for (&result.opcodes, 0..) |*op, i| {
                    const offset: u32 = @intCast(0x300 + i * 16);
                    op.* = .{ .count = self.read(offset), .cycles = @as(u64, self.read(offset + 4)) | (@as(u64, self.read(offset + 8)) << 32) };
                    if (self.read(offset + 12) != 0) return error.BadCompletion;
                    completed += op.count;
                }
                if (completed > request.count or completed < result.completed) return error.BadCompletion;
                self.write(0x1c, 2);
                for (0..poll_limit) |_| if (self.poll() == 1) {
                    self.counters.completed_records +|= completed;
                    return result;
                };
                return error.Timeout;
            }
            return error.Timeout;
        }
        pub fn execute(self: *Self, record: rpc.Record) Error!Completion {
            return self.executeMode(record, .full);
        }
        pub fn executeMode(self: *Self, record: rpc.Record, mode: rpc.StagingMode) Error!Completion {
            errdefer self.invalidateShadow();
            if (self.staging_mode != mode) self.invalidateShadow();
            self.staging_mode = mode;
            if (!self.ready()) return error.Busy;
            // Compare the actual relocated record, including zero-valued fields.
            // Shadow validity belongs to this exclusive MMIO owner, not a plan.
            for (record, 0..) |word, i| {
                if (mode == .full or !self.shadow_valid or self.shadow[i] != word) {
                    self.write(@intCast(0x100 + i * 4), word);
                    self.counters.descriptor_writes +|= 1;
                }
            }
            self.shadow = record;
            self.shadow_valid = true;
            self.write(28, 1);
            self.counters.submitted_records +|= 1;
            for (0..poll_limit) |_| {
                const status = self.poll();
                if (status & ~@as(u32, 15) != 0) return error.BadCompletion;
                if (status & 4 != 0) {
                    const tag = self.read(32);
                    const result = self.read(36);
                    const cycles = self.read(40);
                    if (tag != record[1] or result > 255) return error.BadCompletion;
                    self.write(28, 2);
                    for (0..poll_limit) |_| {
                        if (self.poll() == 1) {
                            self.counters.completed_records +|= 1;
                            if (result != 0) self.invalidateShadow();
                            return .{ .status = @intCast(result), .cycles = cycles };
                        }
                    }
                    return error.Timeout;
                }
            }
            return error.Timeout;
        }
    };
}
const Fake = struct {
    const State = struct {
        regs: [256]u32 = @splat(0),
        writes: usize = 0,
        reads: usize = 0,
        submitted: bool = false,
        stuck: bool = false,
        wrong_tag: bool = false,
        result: u32 = 0,
        missing_completion: bool = false,
        history: [16]rpc.Record = undefined,
        submissions: usize = 0,
    };
    state: *State,
    fn rd(self: Fake, off: u32) u32 {
        self.state.reads += 1;
        return self.state.regs[off / 4];
    }
    fn wr(self: Fake, off: u32, x: u32) void {
        self.state.writes += 1;
        if (off != 28) {
            self.state.regs[off / 4] = x;
            return;
        }
        if (x == 1) {
            self.state.submitted = true;
            self.state.history[self.state.submissions] = self.state.regs[0x100 / 4 ..][0..32].*;
            self.state.submissions += 1;
            self.state.regs[6] = if (self.state.missing_completion) 2 else 4;
            self.state.regs[8] = self.state.regs[0x104 / 4] + @intFromBool(self.state.wrong_tag);
            self.state.regs[9] = self.state.result;
            self.state.regs[10] = 97;
        } else if (x == 8) {
            self.state.submitted = true;
            self.state.regs[6] = if (self.state.missing_completion) 2 else 4;
            self.state.regs[8] = self.state.regs[0x4c / 4] + @intFromBool(self.state.wrong_tag);
            self.state.regs[9] = self.state.result;
            self.state.regs[10] = 97;
            self.state.regs[11] = 1;
            self.state.regs[12] = if (self.state.result == 0) self.state.regs[0x48 / 4] else 1;
            self.state.regs[13] = if (self.state.result == 0) 0xffffffff else 1;
            @memset(self.state.regs[0x300 / 4 ..][0 .. 13 * 4], 0);
            self.state.regs[0x340 / 4] = if (self.state.result == 0) self.state.regs[0x48 / 4] else 2;
            self.state.regs[0x344 / 4] = 90;
        } else if (!self.state.stuck) self.state.regs[6] = 1;
    }
    fn deinit(_: Fake) void {}
};
fn fakeState() Fake.State {
    var s: Fake.State = .{};
    s.regs[0] = rpc.identity;
    s.regs[1] = rpc.interface_version;
    s.regs[2] = @truncate(rpc.layout);
    s.regs[3] = @truncate(rpc.layout >> 32);
    s.regs[4] = rpc.scratch_version;
    s.regs[5] = 0x1fff;
    s.regs[6] = 1;
    s.regs[0x38 / 4] = rpc.plan_abi;
    s.regs[0x3c / 4] = rpc.plan_capabilities;
    return s;
}
test "driver exact identity before any write and tagged completion" {
    var state = fakeState();
    var d = try DriverFor(Fake, 8).initWindow(.{ .state = &state });
    try d.prepare();
    var r: rpc.Record = @splat(0);
    r[1] = 77;
    const done = try d.execute(r);
    try std.testing.expectEqual(@as(u32, 97), done.cycles);
    try std.testing.expectEqual(@as(usize, 34), state.writes);
    state.regs[0] ^= 1;
    const writes = state.writes;
    try std.testing.expectError(error.BadIdentity, d.clearRun());
    try std.testing.expectEqual(writes, state.writes);
    try std.testing.expect(d.quarantined);
}
test "driver wrong tag and undrained clear never imply successful execution" {
    var state = fakeState();
    var d = try DriverFor(Fake, 8).initWindow(.{ .state = &state });
    state.wrong_tag = true;
    var r: rpc.Record = @splat(0);
    r[1] = 9;
    try std.testing.expectError(error.BadCompletion, d.execute(r));
    state.stuck = true;
    try std.testing.expectError(error.Timeout, d.clearRun());
    try std.testing.expectError(error.Quarantined, d.prepare());
    state.stuck = false;
    try d.clearRun();
    try d.prepare();
}

test "dirty and full staging publish identical relocated records including zeroing and mode changes" {
    var full_state = fakeState();
    var dirty_state = fakeState();
    var full = try DriverFor(Fake, 8).initWindow(.{ .state = &full_state });
    var dirty = try DriverFor(Fake, 8).initWindow(.{ .state = &dirty_state });
    full.resetCounters();
    dirty.resetCounters();
    const before_reads = dirty_state.reads;
    var records: [4]rpc.Record = @splat(@splat(0));
    records[0][0] = 0x1000b;
    records[0][1] = 77;
    records[0][18] = 0x12345600;
    records[0][19] = 0x7f;
    records[0][20] = 0x76543200;
    records[0][21] = 0xff;
    records[1] = records[0]; // Identical records need no descriptor writes.
    records[2][0] = 0x10004;
    records[2][1] = 78;
    records[2][18] = 0x100000; // Clear prior high address/second address.
    records[3] = records[2];
    records[3][1] = 79;
    for (records) |record| {
        _ = try full.execute(record);
        _ = try dirty.executeMode(record, .dirty);
    }
    try std.testing.expectEqualDeep(full_state.history[0..4], dirty_state.history[0..4]);
    try std.testing.expectEqualDeep(&records, dirty_state.history[0..4]);
    try std.testing.expectEqual(@as(u64, 128), full.counters.descriptor_writes);
    try std.testing.expectEqual(@as(u64, 39), dirty.counters.descriptor_writes);
    try std.testing.expectEqual(@as(u64, 47), dirty.counters.mmio_writes);
    try std.testing.expectEqual(@as(u64, 24), dirty.counters.mmio_reads);
    try std.testing.expectEqual(@as(u64, 8), dirty.counters.poll_reads);
    try std.testing.expectEqual(@as(u64, 4), dirty.counters.submitted_records);
    try std.testing.expectEqual(@as(u64, 4), dirty.counters.completed_records);
    try std.testing.expectEqual(dirty.counters.mmio_reads, dirty_state.reads - before_reads);
    _ = try dirty.executeMode(records[3], .full);
    _ = try dirty.executeMode(records[3], .dirty);
    try std.testing.expectEqual(@as(u64, 103), dirty.counters.descriptor_writes);
    dirty.invalidateShadow(); // Ownership replacement always stages completely.
    _ = try dirty.executeMode(records[3], .dirty);
    try std.testing.expectEqual(@as(u64, 135), dirty.counters.descriptor_writes);
}

test "every driver failure and clear invalidates dirty staging before recovery" {
    for (0..5) |fault| {
        var state = fakeState();
        var d = try DriverFor(Fake, 8).initWindow(.{ .state = &state });
        var record: rpc.Record = @splat(0);
        record[1] = 31;
        _ = try d.executeMode(record, .dirty);
        switch (fault) {
            0 => state.wrong_tag = true,
            1 => state.result = 7,
            2 => state.stuck = true,
            3 => state.missing_completion = true,
            4 => state.regs[6] = 2,
            else => unreachable,
        }
        if (fault == 1) {
            try std.testing.expectEqual(@as(u8, 7), (try d.executeMode(record, .dirty)).status);
        } else if (fault == 0) {
            try std.testing.expectError(error.BadCompletion, d.executeMode(record, .dirty));
        } else if (fault == 4) {
            try std.testing.expectError(error.Busy, d.executeMode(record, .dirty));
        } else {
            try std.testing.expectError(error.Timeout, d.executeMode(record, .dirty));
        }
        try std.testing.expect(!d.shadow_valid);
        state.wrong_tag = false;
        state.result = 0;
        state.stuck = false;
        state.missing_completion = false;
        try d.clearRun();
        d.resetCounters();
        _ = try d.executeMode(record, .dirty);
        try std.testing.expectEqual(@as(u64, 32), d.counters.descriptor_writes);
        try std.testing.expectEqualDeep(record, state.history[state.submissions - 1]);
        try d.clearRun();
        try std.testing.expect(!d.shadow_valid);
    }
}

test "driver counters saturate rather than wrap" {
    var state = fakeState();
    var d = try DriverFor(Fake, 8).initWindow(.{ .state = &state });
    inline for (std.meta.fields(Counters)) |field| @field(d.counters, field.name) = std.math.maxInt(u64) - 1;
    _ = try d.execute(@splat(0));
    _ = try d.execute(@splat(0));
    inline for (std.meta.fields(Counters)) |field| try std.testing.expectEqual(std.math.maxInt(u64), @field(d.counters, field.name));
}

test "resident driver stages bounded parameters once and reads tagged 64-bit completion" {
    var state = fakeState();
    var d = try DriverFor(Fake, 8).initWindow(.{ .state = &state });
    const request: PlanRequest = .{ .address = 0x123400, .count = 3, .tag = 87, .position = 4, .tokens = 2, .ids = .{ 9, 10, 0, 0, 0, 0, 0, 0 } };
    const done = try d.executePlan(request);
    try std.testing.expectEqual(@as(u64, 0x100000061), done.cycles);
    try std.testing.expectEqual(@as(u32, 3), done.completed);
    try std.testing.expectEqual(@as(u32, 0xffffffff), done.failed);
    try std.testing.expectEqual(@as(u64, 3), done.opcodes[4].count);
    try std.testing.expectEqual(@as(u64, 0), d.counters.descriptor_writes);
    try std.testing.expectEqual(@as(u32, 10), state.regs[0x5c / 4]);
    try std.testing.expect(!d.shadow_valid);
    state.result = 7;
    const failed = try d.executePlan(request);
    try std.testing.expectEqual(@as(u32, 1), failed.completed);
    try std.testing.expectEqual(@as(u32, 1), failed.failed);
    try std.testing.expectEqual(@as(u64, 2), failed.opcodes[4].count);
    state.result = 256;
    try std.testing.expectError(error.BadCompletion, d.executePlan(request));
    try d.clearRun();
    state.result = 0;
    state.wrong_tag = true;
    try std.testing.expectError(error.BadCompletion, d.executePlan(request));
    state.wrong_tag = false;
    try d.clearRun();
    state.missing_completion = true;
    try std.testing.expectError(error.Timeout, d.executePlan(request));
    state.missing_completion = false;
    try d.clearRun();
    state.regs[0x38 / 4] = 99;
    const writes = state.writes;
    try std.testing.expectError(error.BadCapabilities, d.executePlan(request));
    try std.testing.expectEqual(writes, state.writes);
}
