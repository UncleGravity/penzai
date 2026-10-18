//! Synchronous finite-model callbacks over the existing opt-in Bonsai2 RPC.
//! C++ sees virtual ranges; every device address is replaced by a checked
//! handle relocation before transmission. No physical address leaves daemon.
const std = @import("std");
const c = @import("c");
const shared = @import("shared");
const rpc = shared.bonsai2;
const Range = shared.wire.TensorRange;

pub fn Bridge(comptime Link: type) type {
    return struct {
        const Self = @This();
        const Allocation = struct { address: u64, range: Range, kind: rpc.Kind };
        allocator: std.mem.Allocator,
        link: *Link,
        allocations: std.ArrayList(Allocation) = .empty,
        next_address: u64 = 0x100000,
        session: u64 = 0,
        epoch: u32 = 1,
        committed: u32 = 0,
        last_error: ?anyerror = null,
        poisoned: bool = false,
        close_failed: bool = false,
        executions: u64 = 0,
        device_cycles: u64 = 0,
        preserve_readback: bool = false,
        readback: std.ArrayList(u8) = .empty,

        pub fn init(allocator: std.mem.Allocator, link: *Link) Self {
            return .{ .allocator = allocator, .link = link };
        }
        pub fn deinit(self: *Self) void {
            self.close() catch |err| {
                self.last_error = err;
                self.close_failed = true;
            };
            // A failed close can still own DMA transactions: retain remote
            // allocations for explicit recovery instead of freeing live memory.
            if (!self.close_failed) for (self.allocations.items) |a| {
                _ = self.link.free(a.range) catch {};
            };
            self.allocations.deinit(self.allocator);
            self.readback.deinit(self.allocator);
        }
        fn owner(user: ?*anyopaque) *Self {
            return @ptrCast(@alignCast(user.?));
        }
        fn failed(self: *Self, err: anyerror) bool {
            self.last_error = err;
            self.poisoned = true;
            return false;
        }
        pub fn callbacks(self: *Self) c.struct_penzai_bonsai2_callbacks {
            return .{ .user = self, .install = installCallback, .release = releaseCallback, .execute = executeCallback, .read = readCallback };
        }
        fn installCallback(user: ?*anyopaque, _: [*c]const u8, data: ?*const anyopaque, bytes: usize, role: u32, out: [*c]c.struct_penzai_bonsai2_asset) callconv(.c) bool {
            const self = owner(user);
            const result = self.install(@as([*]const u8, @ptrCast(data.?))[0..bytes], role) catch |err| return self.failed(err);
            out.* = result;
            return true;
        }
        fn releaseCallback(user: ?*anyopaque, asset: c.struct_penzai_bonsai2_asset) callconv(.c) void {
            const self = owner(user);
            self.release(asset) catch |err| {
                _ = self.failed(err);
            };
        }
        fn executeCallback(user: ?*anyopaque, records: [*c]const u8, count: usize, position: u32, tokens: u32) callconv(.c) bool {
            const self = owner(user);
            if (count > rpc.max_records) return self.failed(error.InvalidRecordCount);
            self.execute(records[0 .. count * rpc.record_len], position, tokens) catch |err| return self.failed(err);
            return true;
        }
        fn readCallback(user: ?*anyopaque, asset: c.struct_penzai_bonsai2_asset, offset: usize, output: ?*anyopaque, bytes: usize) callconv(.c) bool {
            const self = owner(user);
            self.read(asset, offset, @as([*]u8, @ptrCast(output.?))[0..bytes]) catch |err| return self.failed(err);
            return true;
        }
        pub fn install(self: *Self, data: []const u8, role: u32) !c.struct_penzai_bonsai2_asset {
            if (self.poisoned or self.session != 0 or data.len == 0 or data.len % 64 != 0 or self.allocations.items.len == rpc.max_bindings) return error.InvalidInstall;
            const kind = std.enums.fromInt(rpc.Kind, role) orelse return error.InvalidRole;
            const virtual_limit = @as(u64, 1) << 40;
            if (self.next_address > virtual_limit - 64 or data.len > virtual_limit - self.next_address - 64) return error.VirtualAddressOverflow;
            const allocated = try self.link.alloc(data.len, 64);
            errdefer _ = self.link.free(allocated.range) catch {};
            if (allocated.range.nbytes != data.len or allocated.range.offset != 0 or allocated.range.handle == 0) return error.InvalidAllocation;
            for (self.allocations.items) |a| if (a.range.handle == allocated.range.handle) return error.DuplicateHandle;
            // Persistent state is zeroed by the install RPC, never uploaded as
            // an authoritative CPU shadow. Work/immutable images are copied.
            if (kind == .state) {
                if (!rpc.zero(data)) return error.NonzeroInitialState;
            } else _ = try self.link.upload(allocated.range, data);
            const address = self.next_address;
            try self.allocations.append(self.allocator, .{ .address = address, .range = allocated.range, .kind = kind });
            self.next_address += data.len + 64;
            return .{ .address = address, .bytes = data.len };
        }
        fn bind(self: *Self) !void {
            if (self.session != 0) return;
            if (self.allocations.items.len == 0) return error.NoAssets;
            const payload = try self.allocator.alloc(u8, rpc.header_len + self.allocations.items.len * rpc.binding_len);
            defer self.allocator.free(payload);
            try rpc.encodeHeader(.{ .epoch = 1, .binding_count = @intCast(self.allocations.items.len) }, payload);
            for (self.allocations.items, 0..) |a, i| try rpc.encodeBinding(payload[rpc.header_len + i * rpc.binding_len ..][0..rpc.binding_len], .{ .range = a.range, .kind = a.kind });
            // A broken reply can leave ownership published without revealing
            // its session ID. In that case retain the handles for recovery.
            self.close_failed = true;
            var reply = try self.link.bonsai2(.install, payload);
            defer reply.deinit(self.allocator);
            const result = try rpc.decodeResult(reply.payload);
            // Even a synchronization failure publishes ownership in daemon.
            self.session = result.session;
            self.epoch = result.epoch;
            self.close_failed = result.session == 0;
            if (result.session == 0 or result.epoch != 1 or result.committed_tokens != 0 or result.completed_records != 0 or result.status != 0 or result.poisoned or result.quarantined) return error.RemoteInstallFailed;
        }
        fn locate(self: *Self, address: u64, bytes: u64, write: bool, immutable: bool) !Range {
            for (self.allocations.items) |a| {
                if (address < a.address) continue;
                const offset = address - a.address;
                if (offset > a.range.nbytes or bytes > a.range.nbytes - offset) continue;
                if (write and a.kind == .immutable) return error.ImmutableWrite;
                if (immutable and a.kind != .immutable) return error.MutableWeight;
                return .{ .handle = a.range.handle, .offset = offset, .nbytes = bytes };
            }
            return error.UnboundAsset;
        }
        // Preflight every record and relocation before opening a device lease.
        pub fn prepare(self: *Self, records: []const u8, position: u32, tokens: u32) ![]u8 {
            if (records.len == 0 or records.len % rpc.record_len != 0 or records.len / rpc.record_len > rpc.max_records or tokens == 0 or tokens > 8 or position > 512 - tokens or position != self.committed) return error.InvalidBatch;
            const count = records.len / rpc.record_len;
            var relocated: std.ArrayList(rpc.Relocation) = .empty;
            defer relocated.deinit(self.allocator);
            const copy = try self.allocator.dupe(u8, records);
            defer self.allocator.free(copy);
            for (0..count) |i| {
                var record = try rpc.decodeRecord(copy[i * rpc.record_len ..][0..rpc.record_len]);
                if (record[1] != i + 1) return error.InvalidTag;
                const mask = rpc.addressMask(record);
                for (0..4) |slot| {
                    const address = @as(u64, record[18 + slot * 2]) | (@as(u64, record[19 + slot * 2]) << 32);
                    if (mask & (@as(u4, 1) << @intCast(slot)) == 0) {
                        if (address != 0) return error.UnexpectedAddress;
                        continue;
                    }
                    const bytes = try rpc.addressBytes(record, @intCast(slot));
                    if (address == 0 or address % rpc.addressAlignment(record) != 0) return error.UnalignedAsset;
                    const range = try self.locate(address, bytes, rpc.writesAddress(record, @intCast(slot)), rpc.immutableAddress(record, @intCast(slot)));
                    try relocated.append(self.allocator, .{ .record_index = @intCast(i), .address_slot = @intCast(slot), .range = range });
                    record[18 + slot * 2] = 0;
                    record[19 + slot * 2] = 0;
                }
                try rpc.validateRecord(record);
                try rpc.encodeRecord(record, copy[i * rpc.record_len ..][0..rpc.record_len]);
            }
            if (relocated.items.len > rpc.max_relocations) return error.TooManyRelocations;
            const payload = try self.allocator.alloc(u8, rpc.header_len + records.len + relocated.items.len * rpc.relocation_len);
            errdefer self.allocator.free(payload);
            try rpc.encodeHeader(.{ .session = self.session, .epoch = self.epoch, .first_position = position, .token_count = tokens, .record_count = @intCast(count), .relocation_count = @intCast(relocated.items.len) }, payload);
            @memcpy(payload[rpc.header_len..][0..copy.len], copy);
            for (relocated.items, 0..) |r, i| try rpc.encodeRelocation(payload[rpc.header_len + copy.len + i * rpc.relocation_len ..][0..rpc.relocation_len], r);
            return payload;
        }
        pub fn execute(self: *Self, records: []const u8, position: u32, tokens: u32) !void {
            if (self.poisoned) return error.Poisoned;
            errdefer self.poisoned = true;
            // First validate with virtual addresses; installation itself has
            // no graph execution. Then bind once and update only the header.
            const payload = try self.prepare(records, position, tokens);
            defer self.allocator.free(payload);
            try self.bind();
            rpc.put64(payload, 24, self.session);
            rpc.put32(payload, 32, self.epoch);
            var reply = try self.link.bonsai2(.execute, payload);
            defer reply.deinit(self.allocator);
            const result = try rpc.decodeResult(reply.payload);
            self.device_cycles +|= result.cycles;
            if (result.session != self.session or result.epoch != self.epoch or result.status != 0 or result.poisoned or result.quarantined or result.failed_record != 0xffffffff or result.completed_records != records.len / rpc.record_len or result.committed_tokens != position + tokens) return error.RemoteExecutionFailed;
            self.committed = result.committed_tokens;
            self.executions += 1;
        }
        pub fn read(self: *Self, asset: c.struct_penzai_bonsai2_asset, offset: usize, output: []u8) !void {
            errdefer self.poisoned = true;
            if (self.poisoned or self.session == 0 or offset > asset.bytes or output.len > asset.bytes - offset or output.len == 0) return error.InvalidReadback;
            const range = try self.locate(std.math.add(u64, asset.address, offset) catch return error.InvalidReadback, output.len, false, false);
            var payload: [rpc.header_len + 24]u8 = undefined;
            try rpc.encodeHeader(.{ .session = self.session, .epoch = self.epoch }, &payload);
            rpc.putRange(&payload, rpc.header_len, range);
            var reply = try self.link.bonsai2(.download, &payload);
            defer reply.deinit(self.allocator);
            if (reply.payload.len != output.len) return error.InvalidReadback;
            @memcpy(output, reply.payload);
            if (self.preserve_readback) {
                try self.readback.resize(self.allocator, output.len);
                @memcpy(self.readback.items, output);
            }
        }
        pub fn close(self: *Self) !void {
            if (self.close_failed) return error.RemoteCloseFailed;
            if (self.session == 0) return;
            var payload: [rpc.header_len]u8 = undefined;
            try rpc.encodeHeader(.{ .session = self.session, .epoch = self.epoch }, &payload);
            var reply = try self.link.bonsai2(.close, &payload);
            defer reply.deinit(self.allocator);
            const result = try rpc.decodeResult(reply.payload);
            if (result.session != self.session or result.epoch != self.epoch or result.quarantined or result.status != 0 or result.completed_records != 0 or result.failed_record != 0xffffffff) return error.RemoteCloseFailed;
            self.session = 0;
        }
        pub fn release(self: *Self, asset: c.struct_penzai_bonsai2_asset) !void {
            self.close() catch |err| {
                self.close_failed = true;
                return err;
            };
            if (self.close_failed or self.allocations.items.len == 0) return error.InvalidRelease;
            const a = self.allocations.items[self.allocations.items.len - 1];
            if (asset.address != a.address or asset.bytes != a.range.nbytes) return error.InvalidRelease;
            _ = try self.link.free(a.range);
            _ = self.allocations.pop();
        }
    };
}

const MockLink = struct {
    const Fault = enum { none, install_sync, install_lost, execute_status, execute_lost, read_short, close_quarantine, close_status, close_completed, close_failed_index };
    allocator: std.mem.Allocator = std.testing.allocator,
    fault: Fault = .none,
    next_handle: u64 = 1,
    allocations: u32 = 0,
    uploads: u32 = 0,
    frees: u32 = 0,
    rpc_calls: u32 = 0,
    installs: u32 = 0,
    executes: u32 = 0,
    closes: u32 = 0,
    bound: bool = false,
    committed: u32 = 0,
    last: std.ArrayList(u8) = .empty,
    const Reply = struct {
        payload: []u8,
        fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            allocator.free(self.payload);
        }
    };
    fn deinit(self: *@This()) void {
        self.last.deinit(self.allocator);
    }
    fn alloc(self: *@This(), bytes: u64, alignment: u32) !struct { range: Range } {
        try std.testing.expectEqual(@as(u32, 64), alignment);
        const handle = self.next_handle;
        self.next_handle += 1;
        self.allocations += 1;
        return .{ .range = .{ .handle = handle, .offset = 0, .nbytes = bytes } };
    }
    fn free(self: *@This(), _: Range) !void {
        if (self.bound) return error.HandleStillBound;
        self.frees += 1;
    }
    fn upload(self: *@This(), range: Range, data: []const u8) !void {
        try std.testing.expectEqual(range.nbytes, data.len);
        self.uploads += 1;
    }
    fn bonsai2(self: *@This(), action: rpc.Action, payload: []const u8) !Reply {
        self.rpc_calls += 1;
        try self.last.resize(self.allocator, payload.len);
        @memcpy(self.last.items, payload);
        const h = try rpc.decodeHeader(payload);
        var result: rpc.Result = .{ .session = 99, .epoch = 1, .committed_tokens = self.committed, .completed_records = 0 };
        switch (action) {
            .install => {
                self.installs += 1;
                try std.testing.expect(!self.bound);
                try std.testing.expectEqual(@as(u64, 0), h.session);
                try std.testing.expectEqual(@as(u32, 1), h.epoch);
                try std.testing.expectEqual(rpc.header_len + h.binding_count * rpc.binding_len, payload.len);
                for (0..h.binding_count) |i| _ = try rpc.decodeBinding(payload[rpc.header_len + i * rpc.binding_len ..][0..rpc.binding_len]);
                self.bound = true;
                if (self.fault == .install_lost) return error.ConnectionLost;
                if (self.fault == .install_sync) {
                    result.status = 0x101;
                    result.poisoned = true;
                }
            },
            .execute => {
                self.executes += 1;
                try std.testing.expect(self.bound);
                try std.testing.expectEqual(@as(u64, 99), h.session);
                try std.testing.expectEqual(self.committed, h.first_position);
                const start = rpc.header_len + h.record_count * rpc.record_len;
                try std.testing.expectEqual(start + h.relocation_count * rpc.relocation_len, payload.len);
                for (0..h.record_count) |i| try rpc.validateRecord(try rpc.decodeRecord(payload[rpc.header_len + i * rpc.record_len ..][0..rpc.record_len]));
                for (0..h.relocation_count) |i| _ = try rpc.decodeRelocation(payload[start + i * rpc.relocation_len ..][0..rpc.relocation_len]);
                if (self.fault == .execute_lost) return error.ConnectionLost;
                if (self.fault == .execute_status) {
                    result.status = 5;
                    result.poisoned = true;
                    result.failed_record = 1;
                    result.completed_records = 1;
                } else {
                    self.committed += h.token_count;
                    result.committed_tokens = self.committed;
                    result.completed_records = h.record_count;
                    result.cycles = 123;
                }
            },
            .close => {
                self.closes += 1;
                try std.testing.expect(self.bound);
                try std.testing.expectEqual(@as(u64, 99), h.session);
                result.quarantined = self.fault == .close_quarantine;
                if (self.fault == .close_status) result.status = 1;
                if (self.fault == .close_completed) result.completed_records = 1;
                if (self.fault == .close_failed_index) result.failed_record = 0;
                if (!result.quarantined) self.bound = false;
            },
            .download => {
                try std.testing.expect(self.bound);
                const range = rpc.getRange(payload, rpc.header_len);
                const bytes = try self.allocator.alloc(u8, @intCast(range.nbytes - @intFromBool(self.fault == .read_short)));
                @memset(bytes, 0x5a);
                return .{ .payload = bytes };
            },
            else => return error.UnexpectedAction,
        }
        const bytes = try self.allocator.alloc(u8, rpc.result_len);
        try rpc.encodeResult(result, bytes);
        return .{ .payload = bytes };
    }
};
fn testDma(op: u8, tag: u32, address: u64, bytes: u32) [rpc.record_len]u8 {
    var r: rpc.Record = @splat(0);
    r[0] = 0x10000 | @as(u32, op);
    r[1] = tag;
    r[3] = bytes;
    r[18] = @truncate(address);
    r[19] = @truncate(address >> 32);
    var out: [rpc.record_len]u8 = undefined;
    rpc.encodeRecord(r, &out) catch unreachable;
    return out;
}

test "bridge relocates exact spans and binds once before successful commits" {
    var link: MockLink = .{};
    defer link.deinit();
    var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
    defer bridge.deinit();
    bridge.preserve_readback = true;
    const image = [_]u8{0x19} ** 128;
    const zeros = [_]u8{0} ** 128;
    const immutable = try bridge.install(&image, 1);
    const state = try bridge.install(&zeros, 2);
    const work = try bridge.install(&zeros, 3);
    try std.testing.expectEqual(@as(u32, 2), link.uploads);
    var records = testDma(4, 1, immutable.address + 16, 32) ++ testDma(5, 2, state.address + 64, 64) ++ testDma(4, 3, work.address, 128);
    const prepared = try bridge.prepare(&records, 0, 8);
    defer std.testing.allocator.free(prepared);
    const header = try rpc.decodeHeader(prepared);
    try std.testing.expectEqual(@as(u32, 3), header.relocation_count);
    const relocation = try rpc.decodeRelocation(prepared[rpc.header_len + records.len ..][0..rpc.relocation_len]);
    try std.testing.expectEqual(@as(u64, 1), relocation.range.handle);
    try std.testing.expectEqual(@as(u64, 16), relocation.range.offset);
    try std.testing.expectEqual(@as(u64, 32), relocation.range.nbytes);
    try std.testing.expectEqual(@as(u32, 0), link.rpc_calls);
    try bridge.execute(&records, 0, 8);
    try bridge.execute(&records, 8, 1);
    try std.testing.expectEqual(@as(u32, 1), link.installs);
    try std.testing.expectEqual(@as(u32, 9), bridge.committed);
    try std.testing.expectEqual(@as(u64, 246), bridge.device_cycles);
    var output: [32]u8 = undefined;
    try bridge.read(work, 16, &output);
    try std.testing.expectEqualSlices(u8, &([_]u8{0x5a} ** 32), &output);
    try std.testing.expectEqualSlices(u8, &output, bridge.readback.items);
    try bridge.release(work);
    try bridge.release(state);
    try bridge.release(immutable);
    try std.testing.expectEqual(@as(u32, 1), link.closes);
    try std.testing.expectEqual(@as(u32, 3), link.frees);
}

test "bridge rejects complete malformed plans before device ownership" {
    var link: MockLink = .{};
    defer link.deinit();
    var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
    defer bridge.deinit();
    const zeros = [_]u8{0} ** 128;
    const immutable = try bridge.install(&zeros, 1);
    const good = testDma(4, 1, immutable.address, 128);
    var bad = good ++ testDma(4, 2, immutable.address, 128);
    rpc.put32(&bad, rpc.record_len + 26 * 4, 1);
    try std.testing.expectError(error.InvalidRecord, bridge.prepare(&bad, 0, 1));
    try std.testing.expectError(error.ImmutableWrite, bridge.prepare(&testDma(5, 1, immutable.address, 128), 0, 1));
    try std.testing.expectError(error.UnboundAsset, bridge.prepare(&testDma(4, 1, immutable.address + 64, 128), 0, 1));
    try std.testing.expectError(error.UnalignedAsset, bridge.prepare(&testDma(4, 1, immutable.address + 1, 16), 0, 1));
    try std.testing.expectError(error.InvalidTag, bridge.prepare(&testDma(4, 2, immutable.address, 128), 0, 1));
    try std.testing.expectError(error.InvalidBatch, bridge.prepare(&good, 1, 1));
    try std.testing.expectError(error.InvalidBatch, bridge.prepare(&good, 0, 9));
    try std.testing.expectEqual(@as(u32, 0), link.rpc_calls);
    try std.testing.expectEqual(@as(u32, 0), bridge.committed);
    const nonzero = [_]u8{1} ** 128;
    try std.testing.expectError(error.NonzeroInitialState, bridge.install(&nonzero, 2));
    try std.testing.expectEqual(@as(u32, 1), link.frees);
}

test "bridge poisons after partial or lost execution without committing or retrying" {
    for ([_]MockLink.Fault{ .execute_status, .execute_lost }) |fault| {
        var link: MockLink = .{};
        defer link.deinit();
        var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
        defer bridge.deinit();
        const asset = try bridge.install(&([_]u8{0} ** 128), 3);
        const records = testDma(4, 1, asset.address, 128);
        try bridge.execute(&records, 0, 1);
        link.fault = fault;
        if (fault == .execute_status) try std.testing.expectError(error.RemoteExecutionFailed, bridge.execute(&records, 1, 1)) else try std.testing.expectError(error.ConnectionLost, bridge.execute(&records, 1, 1));
        try std.testing.expect(bridge.poisoned);
        try std.testing.expectEqual(@as(u32, 1), bridge.committed);
        const calls = link.rpc_calls;
        try std.testing.expectError(error.Poisoned, bridge.execute(&records, 1, 1));
        try std.testing.expectEqual(calls, link.rpc_calls);
        try bridge.release(asset);
        try std.testing.expectEqual(@as(u32, 1), link.closes);
    }
}

test "bridge closes published failed installation and retains unknown or undrained ownership" {
    for ([_]MockLink.Fault{ .install_sync, .install_lost, .close_quarantine }) |fault| {
        var link: MockLink = .{ .fault = fault };
        defer link.deinit();
        var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
        const asset = try bridge.install(&([_]u8{0} ** 128), 3);
        const records = testDma(4, 1, asset.address, 128);
        if (fault == .install_sync) try std.testing.expectError(error.RemoteInstallFailed, bridge.execute(&records, 0, 1)) else if (fault == .install_lost) try std.testing.expectError(error.ConnectionLost, bridge.execute(&records, 0, 1)) else try bridge.execute(&records, 0, 1);
        bridge.deinit();
        try std.testing.expectEqual(@as(u32, if (fault == .install_sync) 1 else 0), link.frees);
        try std.testing.expectEqual(fault != .install_sync, link.bound);
    }
}

test "bridge readback failure poisons after transport commit" {
    var link: MockLink = .{};
    defer link.deinit();
    var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
    defer bridge.deinit();
    const asset = try bridge.install(&([_]u8{0} ** 128), 3);
    try bridge.execute(&testDma(4, 1, asset.address, 128), 0, 1);
    link.fault = .read_short;
    var output: [32]u8 = @splat(0x33);
    try std.testing.expectError(error.InvalidReadback, bridge.read(asset, 0, &output));
    try std.testing.expectEqualSlices(u8, &([_]u8{0x33} ** 32), &output);
    try std.testing.expect(bridge.poisoned);
    try std.testing.expectEqual(@as(u32, 1), bridge.committed);
}

test "bridge requires immutable weight bindings and C callback errors stay terminal" {
    var link: MockLink = .{};
    defer link.deinit();
    var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
    defer bridge.deinit();
    const asset = try bridge.install(&([_]u8{0} ** 9216), 3);
    var r: rpc.Record = @splat(0);
    r[0] = 0x10003;
    r[1] = 1;
    r[2] = (2048 << 16) | 1;
    r[4] = 2 << 17;
    r[10] = 64;
    r[18] = @truncate(asset.address);
    r[19] = @truncate(asset.address >> 32);
    var bytes: [rpc.record_len]u8 = undefined;
    try rpc.encodeRecord(r, &bytes);
    try std.testing.expectError(error.MutableWeight, bridge.prepare(&bytes, 0, 1));
    const callbacks = bridge.callbacks();
    try std.testing.expect(!callbacks.execute.?(callbacks.user, &bytes, 1, 0, 1));
    try std.testing.expectEqual(error.MutableWeight, bridge.last_error.?);
    try std.testing.expect(bridge.poisoned);
    try std.testing.expect(!callbacks.execute.?(callbacks.user, &testDma(4, 1, asset.address, 128), 1, 0, 1));
    try std.testing.expectEqual(@as(u32, 0), link.rpc_calls);
}

test "bridge checks virtual exhaustion before subtraction and refuses malformed close acknowledgements" {
    {
        var link: MockLink = .{};
        defer link.deinit();
        var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
        defer bridge.deinit();
        bridge.next_address = (@as(u64, 1) << 40) - 128;
        _ = try bridge.install(&([_]u8{0} ** 64), 3);
        try std.testing.expectEqual(@as(u64, 1) << 40, bridge.next_address);
        try std.testing.expectError(error.VirtualAddressOverflow, bridge.install(&([_]u8{0} ** 64), 3));
        try std.testing.expectEqual(@as(u32, 1), link.allocations);
    }
    for ([_]MockLink.Fault{ .close_status, .close_completed, .close_failed_index }) |fault| {
        var link: MockLink = .{ .fault = fault };
        defer link.deinit();
        var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
        const asset = try bridge.install(&([_]u8{0} ** 128), 3);
        try bridge.execute(&testDma(4, 1, asset.address, 128), 0, 1);
        try std.testing.expectError(error.RemoteCloseFailed, bridge.release(asset));
        try std.testing.expectEqual(@as(u32, 0), link.frees);
        bridge.deinit();
        try std.testing.expectEqual(@as(u32, 0), link.frees);
        try std.testing.expectEqual(@as(u32, 1), link.closes);
    }
}
