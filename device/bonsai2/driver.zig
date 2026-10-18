//! MMIO driver for the separately identified experimental command mailbox.
const std = @import("std");
const rpc = @import("shared").bonsai2;
const regwin = @import("regwin");
pub const Error = error{ BadIdentity, BadLayout, BadScratch, BadCapabilities, Busy, Timeout, BadCompletion, Quarantined };
pub const Completion = struct { status: u8, cycles: u32 };
pub const Driver = DriverFor(regwin.RegWindow, regwin.wait_limit);
pub fn DriverFor(comptime Window: type, comptime poll_limit: usize) type {
    return struct {
        const Self = @This();
        win: Window,
        quarantined: bool = false,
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
            if (self.win.rd(0) != rpc.identity or self.win.rd(4) != rpc.interface_version) return error.BadIdentity;
            if ((@as(u64, self.win.rd(8)) | (@as(u64, self.win.rd(12)) << 32)) != rpc.layout) return error.BadLayout;
            if (self.win.rd(16) != rpc.scratch_version) return error.BadScratch;
            if (self.win.rd(20) != 0x1fff) return error.BadCapabilities;
        }
        pub fn ready(self: *Self) bool {
            return !self.quarantined and self.win.rd(24) == 1;
        }
        pub fn prepare(self: *Self) Error!void {
            if (self.quarantined) return error.Quarantined;
            try self.identity();
            if (!self.ready()) return error.Busy;
        }
        pub fn clearRun(self: *Self) Error!void {
            self.identity() catch |err| {
                self.quarantined = true;
                return err;
            };
            self.win.wr(28, 4);
            for (0..poll_limit) |_| {
                if (self.win.rd(24) == 1) {
                    self.quarantined = false;
                    return;
                }
            }
            self.quarantined = true;
            return error.Timeout;
        }
        pub fn execute(self: *Self, record: rpc.Record) Error!Completion {
            if (!self.ready()) return error.Busy;
            for (record, 0..) |word, i| self.win.wr(@intCast(0x100 + i * 4), word);
            self.win.wr(28, 1);
            for (0..poll_limit) |_| {
                const status = self.win.rd(24);
                if (status & ~@as(u32, 15) != 0) return error.BadCompletion;
                if (status & 4 != 0) {
                    const tag = self.win.rd(32);
                    const result = self.win.rd(36);
                    const cycles = self.win.rd(40);
                    if (tag != record[1] or result > 255) return error.BadCompletion;
                    self.win.wr(28, 2);
                    for (0..poll_limit) |_| {
                        if (self.win.rd(24) == 1) return .{ .status = @intCast(result), .cycles = cycles };
                    }
                    return error.Timeout;
                }
            }
            return error.Timeout;
        }
    };
}
const Fake = struct {
    const State = struct { regs: [160]u32 = @splat(0), writes: usize = 0, submitted: bool = false, stuck: bool = false, wrong_tag: bool = false };
    state: *State,
    fn rd(self: Fake, off: u32) u32 {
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
            self.state.regs[6] = 4;
            self.state.regs[8] = self.state.regs[0x104 / 4] + @intFromBool(self.state.wrong_tag);
            self.state.regs[9] = 0;
            self.state.regs[10] = 97;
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
