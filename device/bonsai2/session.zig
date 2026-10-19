//! A single immutable binding set and one lease across a prevalidated batch.
//! Hardware failure may have changed scratch/state: position is not committed,
//! the session is poisoned, and reset explicitly zeroes persistent state.
const std = @import("std");
const shared = @import("shared");
const rpc = shared.bonsai2;
const Range = shared.wire.TensorRange;
pub const Error = error{ InvalidRequest, OutOfMemory, UnknownHandle, OutOfBounds, BackendFailure };
pub const ProfiledResult = struct { result: rpc.Result, metrics: rpc.Metrics };
pub fn SessionFor(comptime Driver: type) type {
    return struct {
        const Self = @This();
        driver: Driver,
        bindings: [rpc.max_bindings]rpc.Binding = undefined,
        binding_count: usize = 0,
        id: u64 = 0,
        next_id: u64 = 1,
        epoch: u32 = 0,
        committed: u32 = 0,
        active: bool = false,
        poisoned: bool = false,
        pub fn init(driver: Driver) Self {
            var self = Self{ .driver = driver };
            self.driver.invalidateShadow();
            return self;
        }
        pub fn tryDeinit(self: *Self) bool {
            self.driver.clearRun() catch return false;
            self.driver.deinit();
            return true;
        }
        pub fn ownsHandle(self: *const Self, handle: u64) bool {
            for (self.bindings[0..self.binding_count]) |b| if (b.range.handle == handle) return true;
            return false;
        }
        fn binding(self: *const Self, range: Range) ?rpc.Binding {
            for (self.bindings[0..self.binding_count]) |b| {
                if (range.handle == b.range.handle and range.offset >= b.range.offset and range.nbytes != 0 and range.offset - b.range.offset <= b.range.nbytes and range.nbytes <= b.range.nbytes - (range.offset - b.range.offset)) return b;
            }
            return null;
        }
        pub fn allowUpload(self: *Self, range: Range) bool {
            if (self.active or self.driver.quarantined) return false;
            if (!self.ownsHandle(range.handle)) return true;
            const b = self.binding(range) orelse return false;
            return !self.poisoned and b.kind == .work and self.driver.ready();
        }
        pub fn allowFree(self: *const Self, handle: u64) bool {
            return !self.active and !self.driver.quarantined and !self.ownsHandle(handle);
        }
        fn check(self: *const Self, h: rpc.Header) Error!void {
            if (self.id == 0 or h.session != self.id or h.epoch != self.epoch or self.active) return error.InvalidRequest;
        }
        fn address(heap: anytype, range: Range, alignment: u64) Error!u64 {
            if (range.nbytes == 0 or range.offset % 16 != 0 or range.nbytes % 16 != 0) return error.InvalidRequest;
            const a = heap.deviceAddress(range) catch |err| return heapError(err);
            if (a == 0 or a % alignment != 0 or a >= (@as(u64, 1) << 40) or range.nbytes > (@as(u64, 1) << 40) - a) return error.InvalidRequest;
            return a;
        }
        pub fn install(self: *Self, heap: anytype, h: rpc.Header, bytes: []const u8) Error!rpc.Result {
            if (self.id != 0 or self.active or h.session != 0 or h.epoch != 1 or h.first_position != 0 or h.token_count != 0 or h.record_count != 0 or h.relocation_count != 0 or h.binding_count == 0 or h.binding_count > rpc.max_bindings or bytes.len != @as(usize, h.binding_count) * rpc.binding_len or self.next_id == 0) return error.InvalidRequest;
            var bindings: [rpc.max_bindings]rpc.Binding = undefined;
            for (0..h.binding_count) |i| {
                bindings[i] = rpc.decodeBinding(bytes[i * rpc.binding_len ..][0..rpc.binding_len]) catch return error.InvalidRequest;
                _ = try address(heap, bindings[i].range, 16);
                for (bindings[0..i]) |prior| if (prior.range.handle == bindings[i].range.handle) return error.InvalidRequest;
            }
            self.driver.prepare() catch return error.BackendFailure;
            self.driver.invalidateShadow();
            // Publish ownership before any fallible synchronization. On failure
            // the bound session remains poisoned and can only reset or close.
            self.bindings = bindings;
            self.binding_count = h.binding_count;
            self.id = self.next_id;
            self.next_id +%= 1;
            self.epoch = 1;
            self.committed = 0;
            self.poisoned = true;
            for (self.bindings[0..self.binding_count]) |b| {
                if (b.kind == .state) heap.fill(b.range, 0) catch {
                    var failed = self.snapshot();
                    failed.status = 0x101;
                    return failed;
                } else heap.syncToDevice(b.range) catch {
                    var failed = self.snapshot();
                    failed.status = 0x101;
                    return failed;
                };
            }
            self.poisoned = false;
            return self.snapshot();
        }
        pub fn reset(self: *Self, heap: anytype, h: rpc.Header) Error!rpc.Result {
            if (self.id == 0 or h.session != self.id or h.epoch <= self.epoch or h.first_position != 0 or h.token_count != 0 or h.record_count != 0 or h.relocation_count != 0 or h.binding_count != 0 or self.active) return error.InvalidRequest;
            self.poisoned = true;
            self.driver.clearRun() catch return error.BackendFailure;
            for (self.bindings[0..self.binding_count]) |b| if (b.kind == .state) {
                heap.fill(b.range, 0) catch |err| return heapError(err);
            };
            self.epoch = h.epoch;
            self.committed = 0;
            self.poisoned = false;
            return self.snapshot();
        }
        pub fn close(self: *Self, h: rpc.Header) Error!rpc.Result {
            try self.check(h);
            if (h.first_position != 0 or h.token_count != 0 or h.record_count != 0 or h.relocation_count != 0 or h.binding_count != 0) return error.InvalidRequest;
            self.driver.clearRun() catch return error.BackendFailure;
            const result = self.snapshot();
            self.id = 0;
            self.binding_count = 0;
            self.epoch = 0;
            self.committed = 0;
            self.poisoned = false;
            return result;
        }
        pub fn download(self: *Self, heap: anytype, h: rpc.Header, range: Range) Error![]const u8 {
            try self.check(h);
            if (h.first_position != 0 or h.token_count != 0 or h.record_count != 0 or h.relocation_count != 0 or h.binding_count != 0 or self.binding(range) == null or !self.driver.ready()) return error.InvalidRequest;
            heap.syncFromDevice(range) catch |err| return heapError(err);
            return heap.read(range) catch |err| return heapError(err);
        }
        pub fn snapshot(self: *const Self) rpc.Result {
            return .{ .session = self.id, .epoch = self.epoch, .committed_tokens = self.committed, .completed_records = 0, .poisoned = self.poisoned, .quarantined = self.driver.quarantined };
        }
        pub fn execute(self: *Self, allocator: std.mem.Allocator, heap: anytype, h: rpc.Header, bytes: []const u8) Error!rpc.Result {
            return self.executeImpl(allocator, heap, h, bytes, .full, null, null);
        }
        pub fn executeProfiled(self: *Self, allocator: std.mem.Allocator, heap: anytype, h: rpc.Header, bytes: []const u8, mode: rpc.StagingMode, io: ?std.Io) Error!ProfiledResult {
            var metrics: rpc.Metrics = .{ .staging_mode = mode };
            const result = try self.executeImpl(allocator, heap, h, bytes, mode, io, &metrics);
            return .{ .result = result, .metrics = metrics };
        }
        fn executeImpl(self: *Self, allocator: std.mem.Allocator, heap: anytype, h: rpc.Header, bytes: []const u8, mode: rpc.StagingMode, io: ?std.Io, metrics: ?*rpc.Metrics) Error!rpc.Result {
            const preflight_start = if (metrics != null) shared.timing.nowNs(io) else 0;
            try self.check(h);
            if (self.poisoned or self.driver.quarantined or h.first_position != self.committed or h.token_count == 0 or h.token_count > 8 or h.first_position > 512 - h.token_count or h.binding_count != 0 or h.record_count == 0 or h.record_count > rpc.max_records or h.relocation_count > rpc.max_relocations) return error.InvalidRequest;
            const records_len = @as(usize, h.record_count) * rpc.record_len;
            if (bytes.len != records_len + @as(usize, h.relocation_count) * rpc.relocation_len) return error.InvalidRequest;
            const addresses = allocator.alloc(u64, h.relocation_count) catch return error.OutOfMemory;
            defer allocator.free(addresses);
            var relocation_index: usize = 0;
            for (0..h.record_count) |i| {
                const r = rpc.decodeRecord(bytes[i * rpc.record_len ..][0..rpc.record_len]) catch return error.InvalidRequest;
                rpc.validateRecord(r) catch return error.InvalidRequest;
                var previous_address: u64 = 0;
                for (0..4) |slot| {
                    if ((rpc.addressMask(r) & (@as(u4, 1) << @intCast(slot))) == 0) continue;
                    if (relocation_index >= h.relocation_count) return error.InvalidRequest;
                    const relocation = rpc.decodeRelocation(bytes[records_len + relocation_index * rpc.relocation_len ..][0..rpc.relocation_len]) catch return error.InvalidRequest;
                    if (relocation.record_index != i or relocation.address_slot != slot or relocation.range.nbytes != (rpc.addressBytes(r, @intCast(slot)) catch return error.InvalidRequest)) return error.InvalidRequest;
                    const b = self.binding(relocation.range) orelse return error.InvalidRequest;
                    if ((rpc.immutableAddress(r, @intCast(slot)) and b.kind != .immutable) or (rpc.writesAddress(r, @intCast(slot)) and b.kind == .immutable) or (rpc.op(r) == 11 and b.kind != .state)) return error.InvalidRequest;
                    const a = try address(heap, relocation.range, rpc.addressAlignment(r));
                    if (rpc.op(r) == 11 and slot == 1 and a < previous_address + relocation.range.nbytes and previous_address < a + relocation.range.nbytes) return error.InvalidRequest;
                    addresses[relocation_index] = a;
                    previous_address = a;
                    relocation_index += 1;
                }
            }
            if (relocation_index != h.relocation_count) return error.InvalidRequest;
            const dispatch_start = if (metrics != null) shared.timing.nowNs(io) else 0;
            if (metrics) |m| m.preflight_ns = shared.timing.elapsed(preflight_start, dispatch_start);
            self.driver.resetCounters();
            defer if (metrics) |m| {
                m.dispatch_ns = shared.timing.elapsed(dispatch_start, shared.timing.nowNs(io));
                inline for (std.meta.fields(@import("driver.zig").Counters)) |field| @field(m, field.name) = @field(self.driver.counters, field.name);
            };
            self.driver.prepare() catch return error.BackendFailure;
            self.active = true;
            defer self.active = false;
            var result = self.snapshot();
            relocation_index = 0;
            for (0..h.record_count) |i| {
                var r = rpc.decodeRecord(bytes[i * rpc.record_len ..][0..rpc.record_len]) catch unreachable;
                for (0..4) |slot| if ((rpc.addressMask(r) & (@as(u4, 1) << @intCast(slot))) != 0) {
                    const a = addresses[relocation_index];
                    relocation_index += 1;
                    r[18 + slot * 2] = @truncate(a);
                    r[19 + slot * 2] = @truncate(a >> 32);
                };
                const completion = self.driver.executeMode(r, mode) catch {
                    self.poisoned = true;
                    self.driver.clearRun() catch {};
                    result.failed_record = @intCast(i);
                    result.status = 0x100;
                    result.poisoned = true;
                    result.quarantined = self.driver.quarantined;
                    return result;
                };
                result.cycles +|= completion.cycles;
                if (metrics) |m| {
                    m.opcodes[rpc.op(r)].count +|= 1;
                    m.opcodes[rpc.op(r)].cycles +|= completion.cycles;
                }
                if (completion.status != 0) {
                    self.poisoned = true;
                    self.driver.clearRun() catch {};
                    result.failed_record = @intCast(i);
                    result.status = completion.status;
                    result.poisoned = true;
                    result.quarantined = self.driver.quarantined;
                    return result;
                }
                result.completed_records += 1;
            }
            self.committed += h.token_count;
            result.committed_tokens = self.committed;
            return result;
        }
    };
}
pub fn heapError(err: anyerror) Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.UnknownHandle => error.UnknownHandle,
        error.OutOfBounds => error.OutOfBounds,
        else => error.BackendFailure,
    };
}
