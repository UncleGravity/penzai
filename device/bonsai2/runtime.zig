//! Opt-in daemon runtime for the separately identified Bonsai2 mailbox.
//! Fake memory is transport-only: it never advertises or accepts execution.
const std = @import("std");
const shared = @import("shared");
const memory = @import("memory");
const driver_mod = @import("driver.zig");
const session_mod = @import("session.zig");
const rpc = shared.bonsai2;
const wire = shared.wire;
const capabilities = shared.capabilities;
pub const RuntimeError = error{ InvalidRequest, OutOfMemory, UnknownHandle, OutOfBounds, UnsupportedOp, BackendFailure };
pub const Runtime = RuntimeFor(memory.fake.Heap, void);
pub const XrtRuntime = RuntimeFor(memory.xrt.Heap, driver_mod.Driver);
pub fn RuntimeFor(comptime Heap: type, comptime Driver: type) type {
    const hardware = Driver != void;
    return struct {
        const Self = @This();
        const CachedBody = struct { bytes: []u8, header: rpc.Header, committed: u32, generation: u64 };
        allocator: std.mem.Allocator,
        heap: Heap,
        session: if (hardware) session_mod.SessionFor(Driver) else void,
        receipt: capabilities.Receipt = .{},
        // Canonical unrelocated records and relocations only. Never physical
        // addresses or a static-validation cache; every reconstructed body
        // goes through the complete existing Session preflight.
        cached_body: ?CachedBody = null,
        cache_generation: u64 = 0,
        fn invalidateCache(self: *Self) void {
            if (self.cached_body) |cached| self.allocator.free(cached.bytes);
            self.cached_body = null;
        }
        pub fn init(allocator: std.mem.Allocator, size: usize) !Self {
            return initWithReceipt(allocator, size, .{});
        }
        pub fn initWithReceipt(allocator: std.mem.Allocator, size: usize, receipt: capabilities.Receipt) !Self {
            var heap = try Heap.init(allocator, size);
            errdefer heap.deinit();
            if (comptime hardware) {
                const d = Driver.open(0xa0000000) catch return error.EngineOpenFailed;
                if (!@import("builtin").is_test) std.debug.print("Bonsai2 experimental mailbox ready (interface {x}, layout {x})\n", .{ rpc.interface_version, rpc.layout });
                return .{ .allocator = allocator, .heap = heap, .session = .init(d), .receipt = receipt };
            }
            return .{ .allocator = allocator, .heap = heap, .session = {}, .receipt = receipt };
        }
        /// A failed drain retains the BO, its CPU mapping, and MMIO ownership.
        /// The caller may retry; no device-visible allocation is released.
        pub fn tryDeinit(self: *Self) bool {
            self.invalidateCache();
            if (comptime hardware) {
                if (!self.session.tryDeinit()) return false;
            }
            self.heap.deinit();
            self.* = undefined;
            return true;
        }
        pub fn deinit(self: *Self) void {
            if (self.tryDeinit()) return;
            std.debug.print("Bonsai2 shutdown quarantined: retaining device memory and MMIO until AXI drain completes\n", .{});
            // Deliberately refuse graceful process exit while hardware could
            // still reference the BO. An external forced kill is not recovery.
            while (!self.tryDeinit()) {}
        }
        pub fn dispatch(self: *Self, request: wire.Request, io: ?std.Io) RuntimeError!DispatchResult {
            return self.dispatchMeasured(request, io, 0);
        }
        pub fn dispatchMeasured(self: *Self, request: wire.Request, io: ?std.Io, decode_ns: u64) RuntimeError!DispatchResult {
            _ = decode_ns;
            switch (request) {
                .hello => |id| return .{ .meta = ok(id) },
                .capabilities => |id| {
                    var report: capabilities.Report = .{ .wire_abi = wire.version };
                    report.applyReceipt(self.receipt);
                    if (comptime hardware) {
                        // Recheck identity before advertising the opt-in feature.
                        self.session.driver.identity() catch return error.BackendFailure;
                        report.feature_mask = rpc.feature;
                        report.engine = .{ .interface_id = rpc.identity, .interface_version = rpc.interface_version, .token_tile_max = 8, .token_lanes = 8, .context_tokens_max = 512, .address_record_bytes = rpc.record_len };
                    }
                    const bytes = self.allocator.alloc(u8, capabilities.encoded_len) catch return error.OutOfMemory;
                    _ = capabilities.encode(report, bytes) catch unreachable;
                    return owned(id, bytes);
                },
                .alloc => |a| {
                    if (comptime hardware) {
                        if (self.session.active or self.session.driver.quarantined) return error.InvalidRequest;
                    }
                    const r = self.heap.allocate(a.nbytes, a.alignment) catch |err| return mapError(err);
                    return .{ .meta = .{ .request_id = a.request_id, .status = .ok, .handle = r.handle, .nbytes = r.nbytes } };
                },
                .free => |f| {
                    if (comptime hardware) {
                        if (!self.session.allowFree(f.handle)) return error.InvalidRequest;
                    }
                    self.heap.free(f.handle) catch |err| return mapError(err);
                    return .{ .meta = ok(f.request_id) };
                },
                .upload => |u| {
                    if (comptime hardware) {
                        if (!self.session.allowUpload(u.range)) return error.InvalidRequest;
                    }
                    self.heap.write(u.range, u.bytes) catch |err| return mapError(err);
                    return .{ .meta = .{ .request_id = u.request_id, .status = .ok, .nbytes = u.bytes.len } };
                },
                .inference => return error.UnsupportedOp,
                .bonsai2 => |b| return self.command(b, io),
            }
        }
        fn command(self: *Self, request: wire.Bonsai2Request, io: ?std.Io) RuntimeError!DispatchResult {
            if (comptime !hardware) return error.UnsupportedOp;
            const action = std.enums.fromInt(rpc.Action, request.action) orelse return error.UnsupportedOp;
            switch (action) {
                .install, .reset, .close, .execute, .execute_profiled, .install_plan, .run_plan => self.invalidateCache(),
                else => {},
            }
            errdefer if (action == .execute_cached) self.invalidateCache();
            const h = rpc.decodeHeader(request.bytes) catch return error.InvalidRequest;
            const body = request.bytes[rpc.header_len..];
            if (action == .execute_cached) return self.executeCached(request.request_id, h, body, io);
            if (action == .install_plan) {
                // The image is a private daemon allocation: the client gets
                // only a session-scoped plan identity, never its heap handle.
                const bytes = self.allocator.alloc(u8, rpc.plan_install_result_len) catch return error.OutOfMemory;
                errdefer self.allocator.free(bytes);
                const plan = self.session.installPlan(self.allocator, &self.heap, h, body) catch |err| return mapError(err);
                rpc.encodeResult(self.session.snapshot(), bytes[0..rpc.result_len]) catch unreachable;
                rpc.put64(bytes, rpc.result_len, plan.id);
                rpc.put32(bytes, rpc.result_len + 8, plan.records);
                rpc.put32(bytes, rpc.result_len + 12, plan.tokens);
                return owned(request.request_id, bytes);
            }
            if (action == .run_plan) {
                const run = rpc.decodePlanRun(body, h.token_count) catch return error.InvalidRequest;
                const bytes = self.allocator.alloc(u8, rpc.plan_run_result_len) catch return error.OutOfMemory;
                errdefer self.allocator.free(bytes);
                const profiled = self.session.runPlan(h, run, io) catch |err| return mapError(err);
                rpc.encodeResult(profiled.result, bytes[0..rpc.result_len]) catch unreachable;
                rpc.encodeMetrics(profiled.metrics, bytes[rpc.result_len..]) catch unreachable;
                return owned(request.request_id, bytes);
            }
            if (action == .inspect) {
                if (!std.meta.eql(h, rpc.Header{}) or body.len != 0) return error.InvalidRequest;
                self.session.driver.identity() catch return error.BackendFailure;
                const bytes = self.allocator.alloc(u8, rpc.header_len + rpc.result_len) catch return error.OutOfMemory;
                rpc.encodeHeader(.{ .session = self.session.id, .epoch = self.session.epoch, .first_position = self.session.committed, .record_count = rpc.max_records, .relocation_count = rpc.max_relocations, .binding_count = rpc.max_bindings }, bytes) catch unreachable;
                rpc.encodeResult(self.session.snapshot(), bytes[rpc.header_len..]) catch unreachable;
                return owned(request.request_id, bytes);
            }
            if (action == .download) {
                if (body.len != 24) return error.InvalidRequest;
                const data = self.session.download(&self.heap, h, rpc.getRange(body, 0)) catch |err| return mapError(err);
                if (data.len > shared.framing.max_payload_len) return error.InvalidRequest;
                const bytes = self.allocator.dupe(u8, data) catch return error.OutOfMemory;
                return owned(request.request_id, bytes);
            }
            if (action == .execute_profiled) {
                if (body.len < rpc.profile_options_len) return error.InvalidRequest;
                const mode = rpc.decodeProfileOptions(body[0..rpc.profile_options_len]) catch return error.InvalidRequest;
                // Reserve both result and metrics before a command may mutate state.
                const bytes = self.allocator.alloc(u8, rpc.result_len + rpc.metrics_len) catch return error.OutOfMemory;
                errdefer self.allocator.free(bytes);
                const profiled = self.session.executeProfiled(self.allocator, &self.heap, h, body[rpc.profile_options_len..], mode, io) catch |err| return mapError(err);
                rpc.encodeResult(profiled.result, bytes[0..rpc.result_len]) catch unreachable;
                rpc.encodeMetrics(profiled.metrics, bytes[rpc.result_len..]) catch unreachable;
                return owned(request.request_id, bytes);
            }
            if (action != .install and action != .execute and body.len != 0) return error.InvalidRequest;
            // Reserve the response before any operation can publish/commit state.
            const bytes = self.allocator.alloc(u8, rpc.result_len) catch return error.OutOfMemory;
            errdefer self.allocator.free(bytes);
            const result = switch (action) {
                .install => self.session.install(&self.heap, h, body),
                .reset => self.session.reset(&self.heap, h),
                .close => self.session.close(&self.heap, h),
                .execute => self.session.execute(self.allocator, &self.heap, h, body),
                else => unreachable,
            } catch |err| return mapError(err);
            rpc.encodeResult(result, bytes) catch unreachable;
            return owned(request.request_id, bytes);
        }
        fn executeCached(self: *Self, request_id: u64, h: rpc.Header, body: []const u8, io: ?std.Io) RuntimeError!DispatchResult {
            const prefix = rpc.profile_options_len + rpc.cache_options_len;
            if (body.len < prefix or body.len > rpc.max_cached_batch_len - rpc.header_len) return error.InvalidRequest;
            const mode = rpc.decodeProfileOptions(body[0..rpc.profile_options_len]) catch return error.InvalidRequest;
            const options = rpc.decodeCacheOptions(body[rpc.profile_options_len..prefix]) catch return error.InvalidRequest;
            if (h.record_count == 0 or h.record_count > rpc.max_records or h.relocation_count > rpc.max_relocations) return error.InvalidRequest;
            const body_len = @as(usize, h.record_count) * rpc.record_len + @as(usize, h.relocation_count) * rpc.relocation_len;
            if (options.body_len != body_len or self.cache_generation == std.math.maxInt(u64)) return error.InvalidRequest;
            const payload = body[prefix..];
            switch (options.kind) {
                .full => if (options.base_generation != 0 or options.patch_count != 0 or payload.len != body_len) return error.InvalidRequest,
                .delta => {
                    const cached = self.cached_body orelse return error.InvalidRequest;
                    if (options.base_generation == 0 or options.base_generation != cached.generation or cached.header.session != h.session or cached.header.epoch != h.epoch or cached.header.record_count != h.record_count or cached.header.relocation_count != h.relocation_count or cached.committed != h.first_position or cached.bytes.len != body_len) return error.InvalidRequest;
                    if (options.patch_count > body_len / 4 or payload.len != @as(usize, options.patch_count) * rpc.cache_patch_len) return error.InvalidRequest;
                    var previous: ?u32 = null;
                    for (0..options.patch_count) |i| {
                        const offset = rpc.get32(payload, i * rpc.cache_patch_len);
                        if (offset % 4 != 0 or offset > body_len - 4 or (previous != null and offset <= previous.?)) return error.InvalidRequest;
                        previous = offset;
                    }
                },
            }
            // Both allocations precede preflight/MMIO. The prior cache is
            // immutable until complete success; failed requests invalidate it.
            const reply = self.allocator.alloc(u8, rpc.cached_result_len) catch return error.OutOfMemory;
            errdefer self.allocator.free(reply);
            const candidate = self.allocator.alloc(u8, body_len) catch return error.OutOfMemory;
            var published = false;
            defer if (!published) self.allocator.free(candidate);
            if (options.kind == .full) {
                @memcpy(candidate, payload);
            } else {
                @memcpy(candidate, self.cached_body.?.bytes);
                for (0..options.patch_count) |i| rpc.put32(candidate, rpc.get32(payload, i * rpc.cache_patch_len), rpc.get32(payload, i * rpc.cache_patch_len + 4));
            }
            const profiled = self.session.executeProfiled(self.allocator, &self.heap, h, candidate, mode, io) catch |err| return mapError(err);
            rpc.encodeResult(profiled.result, reply[0..rpc.result_len]) catch unreachable;
            rpc.encodeMetrics(profiled.metrics, reply[rpc.result_len..][0..rpc.metrics_len]) catch unreachable;
            var generation: u64 = 0;
            self.invalidateCache();
            if (profiled.result.status == 0 and !profiled.result.poisoned and !profiled.result.quarantined and profiled.result.failed_record == 0xffffffff and profiled.result.completed_records == h.record_count and profiled.result.committed_tokens == h.first_position + h.token_count) {
                self.cache_generation += 1;
                generation = self.cache_generation;
                self.cached_body = .{ .bytes = candidate, .header = h, .committed = profiled.result.committed_tokens, .generation = generation };
                published = true;
            }
            rpc.put64(reply, rpc.result_len + rpc.metrics_len, generation);
            return owned(request_id, reply);
        }
    };
}
pub const DispatchResult = struct {
    meta: wire.ResponseMeta,
    payload: []const u8 = &.{},
    owns_payload: bool = false,
    pub fn deinit(self: *DispatchResult, allocator: std.mem.Allocator) void {
        if (self.owns_payload) allocator.free(@constCast(self.payload));
        self.* = undefined;
    }
};
fn owned(id: u64, payload: []u8) DispatchResult {
    return .{ .meta = .{ .request_id = id, .status = .ok, .nbytes = payload.len }, .payload = payload, .owns_payload = true };
}
fn ok(id: u64) wire.ResponseMeta {
    return .{ .request_id = id, .status = .ok };
}
fn mapError(err: anyerror) RuntimeError {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.UnknownHandle => error.UnknownHandle,
        error.OutOfBounds => error.OutOfBounds,
        error.InvalidRequest, error.InvalidAlignment => error.InvalidRequest,
        else => error.BackendFailure,
    };
}
pub fn errorCode(err: RuntimeError) wire.ErrorCode {
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.UnknownHandle => .unknown_handle,
        error.OutOfBounds => .out_of_bounds,
        error.InvalidRequest => .invalid_request,
        error.UnsupportedOp => .unsupported_op,
        error.BackendFailure => .backend_failure,
    };
}
test "fake experimental daemon never advertises hardware or accepts either execution ABI" {
    var r = try Runtime.init(std.testing.allocator, 4096);
    defer r.deinit();
    var cap = try r.dispatch(.{ .capabilities = 1 }, null);
    defer cap.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 0), (try capabilities.decode(cap.payload)).feature_mask);
    try std.testing.expectError(error.UnsupportedOp, r.dispatch(.{ .bonsai2 = .{ .request_id = 2, .action = 1, .bytes = &.{} } }, null));
    try std.testing.expectError(error.UnsupportedOp, r.dispatch(.{ .inference = .{ .request_id = 3, .action = .close_session, .bytes = &.{} } }, null));
}
test {
    _ = @import("session_test.zig");
    _ = driver_mod;
}

test "hardware runtime dispatches only the experimental identity and preserves owned handles" {
    const fake = @import("session_test.zig");
    var r = try RuntimeFor(fake.Heap, fake.Driver).init(std.testing.allocator, 16384);
    defer r.deinit();
    var cap = try r.dispatch(.{ .capabilities = 1 }, null);
    defer cap.deinit(std.testing.allocator);
    const report = try capabilities.decode(cap.payload);
    try std.testing.expectEqual(rpc.feature, report.feature_mask);
    try std.testing.expectEqual(rpc.identity, report.engine.interface_id);
    const state = try r.heap.allocate(64, 64);
    const work = try r.heap.allocate(64, 64);
    var payload: [rpc.header_len + 2 * rpc.binding_len]u8 = undefined;
    try rpc.encodeHeader(.{ .epoch = 1, .binding_count = 2 }, &payload);
    try rpc.encodeBinding(payload[64..96], .{ .range = state, .kind = .state });
    try rpc.encodeBinding(payload[96..], .{ .range = work, .kind = .work });
    var installed = try r.dispatch(.{ .bonsai2 = .{ .request_id = 2, .action = 2, .bytes = &payload } }, null);
    defer installed.deinit(std.testing.allocator);
    const result = try rpc.decodeResult(installed.payload);
    try std.testing.expectEqual(@as(u64, 1), result.session);
    try std.testing.expectError(error.InvalidRequest, r.dispatch(.{ .free = .{ .request_id = 3, .handle = state.handle } }, null));
    try std.testing.expectError(error.InvalidRequest, r.dispatch(.{ .upload = .{ .request_id = 4, .range = state, .bytes = &(@as([64]u8, @splat(1))) } }, null));
    var uploaded = try r.dispatch(.{ .upload = .{ .request_id = 5, .range = work, .bytes = &(@as([64]u8, @splat(1))) } }, null);
    uploaded.deinit(std.testing.allocator);
    var header: [rpc.header_len]u8 = undefined;
    try rpc.encodeHeader(.{}, &header);
    var inspected = try r.dispatch(.{ .bonsai2 = .{ .request_id = 6, .action = 1, .bytes = &header } }, null);
    defer inspected.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, rpc.max_bindings), (try rpc.decodeHeader(inspected.payload)).binding_count);
    try rpc.encodeHeader(.{ .session = 1, .epoch = 1 }, &header);
    var closed = try r.dispatch(.{ .bonsai2 = .{ .request_id = 7, .action = 4, .bytes = &header } }, null);
    closed.deinit(std.testing.allocator);
    var freed = try r.dispatch(.{ .free = .{ .request_id = 8, .handle = state.handle } }, null);
    freed.deinit(std.testing.allocator);
}

test "shutdown retains the heap and MMIO until quarantined AXI drains" {
    const fake = @import("session_test.zig");
    var runtime = try RuntimeFor(fake.Heap, fake.Driver).init(std.testing.allocator, 4096);
    var heap_released = false;
    var mmio_released = false;
    runtime.heap.released = &heap_released;
    runtime.session.driver.released = &mmio_released;
    runtime.session.driver.drain_failure = true;
    try std.testing.expect(!runtime.tryDeinit());
    try std.testing.expect(runtime.session.driver.quarantined and !heap_released and !mmio_released);
    const range = try runtime.heap.allocate(16, 16);
    try runtime.heap.fill(range, 0xab);
    try std.testing.expectEqual(@as(u8, 0xab), (try runtime.heap.read(range))[0]);
    runtime.session.driver.drain_failure = false;
    try std.testing.expect(runtime.tryDeinit());
    try std.testing.expect(heap_released and mmio_released);
}

test "profile action validates options and returns fixed metrics without changing legacy execute" {
    const fake = @import("session_test.zig");
    var runtime = try RuntimeFor(fake.Heap, fake.Driver).init(std.testing.allocator, 4096);
    defer runtime.deinit();
    const work = try runtime.heap.allocate(16, 16);
    var binding: [rpc.binding_len]u8 = undefined;
    try rpc.encodeBinding(&binding, .{ .range = work, .kind = .work });
    _ = try runtime.session.install(&runtime.heap, .{ .epoch = 1, .binding_count = 1 }, &binding);
    var payload: [rpc.header_len + rpc.profile_options_len + rpc.record_len + rpc.relocation_len]u8 = undefined;
    var header: rpc.Header = .{ .session = 1, .epoch = 1, .token_count = 1, .record_count = 1, .relocation_count = 1 };
    try rpc.encodeHeader(header, &payload);
    try rpc.encodeProfileOptions(.dirty, payload[64..72]);
    var record: rpc.Record = @splat(0);
    record[0] = 0x10004;
    record[3] = 16;
    try rpc.encodeRecord(record, payload[72..200]);
    try rpc.encodeRelocation(payload[200..], .{ .record_index = 0, .address_slot = 0, .range = work });
    payload[68] = 1;
    try std.testing.expectError(error.InvalidRequest, runtime.dispatch(.{ .bonsai2 = .{ .request_id = 1, .action = 7, .bytes = &payload } }, null));
    payload[68] = 0;
    payload[64] = 2;
    try std.testing.expectError(error.InvalidRequest, runtime.dispatch(.{ .bonsai2 = .{ .request_id = 1, .action = 7, .bytes = &payload } }, null));
    try std.testing.expectEqual(@as(usize, 0), runtime.session.driver.calls);
    payload[64] = 1;
    var reply = try runtime.dispatch(.{ .bonsai2 = .{ .request_id = 1, .action = 7, .bytes = &payload } }, null);
    defer reply.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, rpc.result_len + rpc.metrics_len), reply.payload.len);
    try std.testing.expectEqual(@as(u32, 1), (try rpc.decodeResult(reply.payload[0..rpc.result_len])).committed_tokens);
    const metrics = try rpc.decodeMetrics(reply.payload[rpc.result_len..]);
    try std.testing.expectEqual(rpc.StagingMode.dirty, metrics.staging_mode);
    try std.testing.expectEqual(@as(u64, 1), metrics.opcodes[4].count);
    try std.testing.expectEqual(@as(u64, 100), metrics.opcodes[4].cycles);
    var legacy: [rpc.header_len + rpc.record_len + rpc.relocation_len]u8 = undefined;
    header.first_position = 1;
    try rpc.encodeHeader(header, &legacy);
    @memcpy(legacy[rpc.header_len..], payload[72..]);
    var old_reply = try runtime.dispatch(.{ .bonsai2 = .{ .request_id = 2, .action = 5, .bytes = &legacy } }, null);
    defer old_reply.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, rpc.result_len), old_reply.payload.len);
    try std.testing.expectEqual(@as(u32, 2), (try rpc.decodeResult(old_reply.payload)).committed_tokens);
    try std.testing.expectEqual(rpc.StagingMode.full, runtime.session.driver.last_mode.?);
}

const CacheFixture = struct {
    const fake = @import("session_test.zig");
    const TestRuntime = RuntimeFor(fake.Heap, fake.Driver);
    runtime: TestRuntime,
    work: wire.TensorRange,
    fn init() !CacheFixture {
        var runtime = try TestRuntime.init(std.testing.allocator, 4096);
        errdefer runtime.deinit();
        const work = try runtime.heap.allocate(64, 64);
        var binding: [rpc.binding_len]u8 = undefined;
        try rpc.encodeBinding(&binding, .{ .range = work, .kind = .work });
        _ = try runtime.session.install(&runtime.heap, .{ .epoch = 1, .binding_count = 1 }, &binding);
        return .{ .runtime = runtime, .work = work };
    }
    fn header(f: *CacheFixture) rpc.Header {
        return .{ .session = f.runtime.session.id, .epoch = f.runtime.session.epoch, .first_position = f.runtime.session.committed, .token_count = 1, .record_count = 2, .relocation_count = 2 };
    }
    fn body(f: *CacheFixture) ![336]u8 {
        var bytes: [336]u8 = undefined;
        var r: rpc.Record = @splat(0);
        r[0] = 0x10004;
        r[1] = 10;
        r[3] = 16;
        try rpc.encodeRecord(r, bytes[0..128]);
        r[0] = 0x10005;
        r[1] = 20;
        try rpc.encodeRecord(r, bytes[128..256]);
        var range = f.work;
        range.nbytes = 16;
        for (0..2) |i| try rpc.encodeRelocation(bytes[256 + i * 40 ..][0..40], .{ .record_index = @intCast(i), .address_slot = 0, .range = range });
        return bytes;
    }
    fn call(f: *CacheFixture, h: rpc.Header, options: rpc.CacheOptions, payload: []const u8) !DispatchResult {
        var bytes: [1024]u8 = undefined;
        try rpc.encodeHeader(h, &bytes);
        try rpc.encodeProfileOptions(.dirty, bytes[64..72]);
        try rpc.encodeCacheOptions(options, bytes[72..96]);
        @memcpy(bytes[96..][0..payload.len], payload);
        return f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 1, .action = 8, .bytes = bytes[0 .. 96 + payload.len] } }, null);
    }
    fn seed(f: *CacheFixture) !u64 {
        const bytes = try f.body();
        var reply = try f.call(f.header(), .{ .kind = .full, .body_len = bytes.len }, &bytes);
        defer reply.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, rpc.cached_result_len), reply.payload.len);
        return rpc.get64(reply.payload, rpc.result_len + rpc.metrics_len);
    }
};

test "cached full and delta execute canonical records with fresh full preflight and generations" {
    var f = try CacheFixture.init();
    defer f.runtime.deinit();
    const original = try f.body();
    try std.testing.expectEqual(@as(u64, 1), try f.seed());
    try std.testing.expectEqualSlices(u8, &original, f.runtime.cached_body.?.bytes);
    var patches: [16]u8 = undefined;
    rpc.put32(&patches, 0, 132); // Zero a formerly nonzero tag.
    rpc.put32(&patches, 4, 0);
    rpc.put32(&patches, 8, 312); // Change an owned relocation's byte offset.
    rpc.put32(&patches, 12, 16);
    var reply = try f.call(f.header(), .{ .kind = .delta, .body_len = 336, .base_generation = 1, .patch_count = 2 }, &patches);
    defer reply.deinit(std.testing.allocator);
    const result = try rpc.decodeResult(reply.payload[0..48]);
    const metrics = try rpc.decodeMetrics(reply.payload[48..336]);
    try std.testing.expectEqual(@as(u32, 2), result.committed_tokens);
    try std.testing.expectEqual(@as(u64, 2), metrics.completed_records);
    try std.testing.expectEqual(@as(u64, 2), rpc.get64(reply.payload, 336));
    try std.testing.expectEqual(@as(u32, 0), f.runtime.session.driver.last[1]);
    try std.testing.expectEqual(@as(u32, 0x100010), f.runtime.session.driver.last[18]);
    try std.testing.expectEqual(@as(u32, 0), rpc.get32(f.runtime.cached_body.?.bytes, 128 + 18 * 4));
    var same = try f.call(f.header(), .{ .kind = .delta, .body_len = 336, .base_generation = 2 }, &.{});
    defer same.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 3), rpc.get64(same.payload, 336));
    // Inspect and readback do not mutate the execution cache.
    var header: [rpc.header_len + 24]u8 = undefined;
    try rpc.encodeHeader(.{}, &header);
    var inspect = try f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 2, .action = 1, .bytes = header[0..64] } }, null);
    inspect.deinit(std.testing.allocator);
    try rpc.encodeHeader(.{ .session = 1, .epoch = 1 }, &header);
    rpc.putRange(&header, 64, f.work);
    var read = try f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 3, .action = 6, .bytes = &header } }, null);
    read.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 3), f.runtime.cached_body.?.generation);
    try std.testing.expectEqual(@as(u64, 4), try f.seed());
}

test "cached malformed headers deltas and reconstructed records reject before any execution" {
    for (0..23) |mutation| {
        var f = try CacheFixture.init();
        defer f.runtime.deinit();
        _ = try f.seed();
        const calls = f.runtime.session.driver.calls;
        var h = f.header();
        var options: rpc.CacheOptions = .{ .kind = .delta, .body_len = 336, .base_generation = 1, .patch_count = 1 };
        var patch: [16]u8 = @splat(0);
        rpc.put32(&patch, 0, 4);
        rpc.put32(&patch, 4, 99);
        var payload: []const u8 = patch[0..8];
        const full = try f.body();
        switch (mutation) {
            0 => options.body_len += 4,
            1 => options.base_generation = 0,
            2 => options.base_generation = 2,
            3 => h.session += 1,
            4 => h.epoch += 1,
            5 => {
                h.record_count = 1;
                options.body_len = 208;
            },
            6 => {
                h.relocation_count = 1;
                options.body_len = 296;
            },
            7 => h.first_position += 1,
            8 => rpc.put32(&patch, 0, 1),
            9 => rpc.put32(&patch, 0, 0xfffffffc),
            10 => {
                options.patch_count = 2;
                payload = &patch;
                rpc.put32(&patch, 8, 4);
            },
            11 => {
                options.patch_count = 2;
                payload = &patch;
                rpc.put32(&patch, 0, 8);
                rpc.put32(&patch, 8, 4);
            },
            12 => options.patch_count = 2,
            13 => {
                rpc.put32(&patch, 0, 0);
                rpc.put32(&patch, 4, 0x100ff);
            },
            14 => {
                rpc.put32(&patch, 0, 18 * 4);
                rpc.put32(&patch, 4, 0x100000);
            },
            15 => {
                rpc.put32(&patch, 0, 264);
                rpc.put32(&patch, 4, 0xffffffff);
            },
            16 => h.token_count = 0,
            17 => f.runtime.cache_generation = std.math.maxInt(u64),
            18 => {
                options.kind = .full;
                options.patch_count = 0;
                payload = &full;
            },
            19 => {
                options.kind = .full;
                options.base_generation = 0;
                payload = &full;
            },
            20 => h.record_count = rpc.max_records + 1,
            21 => {
                options.kind = .full;
                options.base_generation = 0;
                options.patch_count = 0;
                payload = full[0..332];
            },
            22 => options.patch_count = std.math.maxInt(u32),
            else => unreachable,
        }
        try std.testing.expectError(error.InvalidRequest, f.call(h, options, payload));
        try std.testing.expectEqual(calls, f.runtime.session.driver.calls);
        try std.testing.expect(f.runtime.cached_body == null and !f.runtime.session.poisoned);
        try std.testing.expectError(error.InvalidRequest, f.call(f.header(), .{ .kind = .delta, .body_len = 336, .base_generation = 1 }, &.{}));
        if (mutation != 17) try std.testing.expectEqual(@as(u64, 2), try f.seed());
    }
}

test "cached partial dispatch publishes zero and reset recovers without generation reuse" {
    var f = try CacheFixture.init();
    defer f.runtime.deinit();
    _ = try f.seed();
    f.runtime.session.driver.fail_at = f.runtime.session.driver.calls + 1;
    var reply = try f.call(f.header(), .{ .kind = .delta, .body_len = 336, .base_generation = 1 }, &.{});
    defer reply.deinit(std.testing.allocator);
    const result = try rpc.decodeResult(reply.payload[0..48]);
    try std.testing.expect(result.poisoned and result.failed_record == 1 and result.completed_records == 1 and result.committed_tokens == 1);
    try std.testing.expectEqual(@as(u64, 0), rpc.get64(reply.payload, 336));
    try std.testing.expect(f.runtime.cached_body == null);
    var header: [64]u8 = undefined;
    try rpc.encodeHeader(.{ .session = 1, .epoch = 2 }, &header);
    var reset = try f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 2, .action = 3, .bytes = &header } }, null);
    reset.deinit(std.testing.allocator);
    f.runtime.session.driver.fail_at = std.math.maxInt(usize);
    try std.testing.expectEqual(@as(u64, 2), try f.seed());
}

test "legacy mutations invalidate cached execution even when the legacy request fails" {
    for ([_]u16{ 2, 3, 4, 5, 7 }) |action| {
        var f = try CacheFixture.init();
        defer f.runtime.deinit();
        _ = try f.seed();
        var bytes: [64 + 8 + 336]u8 = undefined;
        var h = f.header();
        var len: usize = 64;
        if (action == 5 or action == 7) {
            const body = try f.body();
            const prefix: usize = if (action == 7) 72 else 64;
            if (action == 7) try rpc.encodeProfileOptions(.full, bytes[64..72]);
            @memcpy(bytes[prefix..][0..body.len], &body);
            len = prefix + body.len;
        } else h = .{ .session = 1, .epoch = if (action == 3) 2 else 1 };
        try rpc.encodeHeader(h, &bytes);
        const request: wire.Request = .{ .bonsai2 = .{ .request_id = 2, .action = action, .bytes = bytes[0..len] } };
        if (action == 2) {
            try std.testing.expectError(error.InvalidRequest, f.runtime.dispatch(request, null));
        } else {
            var reply = try f.runtime.dispatch(request, null);
            reply.deinit(std.testing.allocator);
        }
        try std.testing.expect(f.runtime.cached_body == null);
        try std.testing.expectError(error.InvalidRequest, f.call(f.header(), .{ .kind = .delta, .body_len = 336, .base_generation = 1 }, &.{}));
    }
}

test "cached allocation failures happen before MMIO and invalidate the acknowledged base" {
    // Reply, private reconstruction, then Session's resolved-address array.
    for (0..3) |allocation_index| {
        var f = try CacheFixture.init();
        defer f.runtime.deinit();
        _ = try f.seed();
        const calls = f.runtime.session.driver.calls;
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = allocation_index });
        f.runtime.allocator = failing.allocator();
        try std.testing.expectError(error.OutOfMemory, f.call(f.header(), .{ .kind = .delta, .body_len = 336, .base_generation = 1 }, &.{}));
        f.runtime.allocator = std.testing.allocator;
        try std.testing.expectEqual(calls, f.runtime.session.driver.calls);
        try std.testing.expect(f.runtime.cached_body == null and !f.runtime.session.poisoned);
        try std.testing.expectEqual(@as(u64, 2), try f.seed());
    }
}

test "resident RPC keeps executable images private and returns bounded run metrics" {
    var f = try CacheFixture.init();
    defer f.runtime.deinit();
    var install: [rpc.header_len + 336]u8 = undefined;
    try rpc.encodeHeader(f.header(), &install);
    const body = try f.body();
    @memcpy(install[rpc.header_len..], &body);
    rpc.put32(&install, rpc.header_len + 4, 1);
    rpc.put32(&install, rpc.header_len + 128 + 4, 2);
    var installed = try f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 1, .action = 9, .bytes = &install } }, null);
    defer installed.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, rpc.plan_install_result_len), installed.payload.len);
    const id = rpc.get64(installed.payload, rpc.result_len);
    const private = f.runtime.session.plans[0].range;
    try std.testing.expectEqual(@as(u32, 2), rpc.get32(installed.payload, rpc.result_len + 8));
    try std.testing.expectEqual(@as(usize, 0), f.runtime.session.driver.calls);
    try std.testing.expectError(error.InvalidRequest, f.runtime.dispatch(.{ .free = .{ .request_id = 2, .handle = private.handle } }, null));
    try std.testing.expectError(error.InvalidRequest, f.runtime.dispatch(.{ .upload = .{ .request_id = 3, .range = private, .bytes = &(@as([256]u8, @splat(0))) } }, null));
    var read: [rpc.header_len + 24]u8 = undefined;
    try rpc.encodeHeader(.{ .session = 1, .epoch = 1 }, &read);
    rpc.putRange(&read, rpc.header_len, private);
    try std.testing.expectError(error.InvalidRequest, f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 4, .action = 6, .bytes = &read } }, null));
    var run: [rpc.header_len + rpc.plan_run_len]u8 = undefined;
    try rpc.encodeHeader(.{ .session = 1, .epoch = 1, .token_count = 1 }, &run);
    try rpc.encodePlanRun(.{ .id = id, .ids = .{ 123, 0, 0, 0, 0, 0, 0, 0 } }, run[rpc.header_len..]);
    var result = try f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 5, .action = 10, .bytes = &run } }, null);
    defer result.deinit(std.testing.allocator);
    const done = try rpc.decodeResult(result.payload[0..rpc.result_len]);
    try std.testing.expectEqual(@as(u32, 1), done.committed_tokens);
    const measured = try rpc.decodeMetrics(result.payload[rpc.result_len..]);
    try std.testing.expectEqual(rpc.StagingMode.resident, measured.staging_mode);
    try std.testing.expectEqual(@as(u64, 2), measured.completed_records);
    try std.testing.expectEqual(@as(u64, 0), measured.descriptor_writes);
    try std.testing.expectError(error.InvalidRequest, f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 6, .action = 10, .bytes = &run } }, null));
    var close: [rpc.header_len]u8 = undefined;
    try rpc.encodeHeader(.{ .session = 1, .epoch = 1 }, &close);
    f.runtime.session.driver.drain_failure = true;
    try std.testing.expectError(error.BackendFailure, f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 7, .action = 4, .bytes = &close } }, null));
    try std.testing.expect(f.runtime.session.ownsPrivateHandle(private.handle) and f.runtime.session.ownsHandle(f.work.handle));
    _ = try f.runtime.heap.read(private);
    f.runtime.session.driver.drain_failure = false;
    var closed = try f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 8, .action = 4, .bytes = &close } }, null);
    defer closed.deinit(std.testing.allocator);
    try std.testing.expectError(error.UnknownHandle, f.runtime.heap.read(private));
}

test "resident RPC rejects stale identities malformed parameters and allocation failures before dispatch" {
    var f = try CacheFixture.init();
    defer f.runtime.deinit();
    var install: [rpc.header_len + 336]u8 = undefined;
    try rpc.encodeHeader(f.header(), &install);
    const body = try f.body();
    @memcpy(install[rpc.header_len..], &body);
    rpc.put32(&install, rpc.header_len + 4, 1);
    rpc.put32(&install, rpc.header_len + 128 + 4, 2);
    for (0..2) |allocation_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = allocation_index });
        f.runtime.allocator = failing.allocator();
        try std.testing.expectError(error.OutOfMemory, f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 1, .action = 9, .bytes = &install } }, null));
        f.runtime.allocator = std.testing.allocator;
        try std.testing.expectEqual(@as(u64, 1), f.runtime.session.next_plan_id);
        try std.testing.expectEqual(@as(usize, 0), f.runtime.session.driver.calls);
    }
    var installed = try f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 1, .action = 9, .bytes = &install } }, null);
    defer installed.deinit(std.testing.allocator);
    var origin: [rpc.header_len + rpc.plan_run_len]u8 = undefined;
    try rpc.encodeHeader(.{ .session = 1, .epoch = 1, .token_count = 1 }, &origin);
    try rpc.encodePlanRun(.{ .id = rpc.get64(installed.payload, rpc.result_len) }, origin[rpc.header_len..]);
    for (0..8) |fault| {
        var run = origin;
        switch (fault) {
            0 => rpc.put64(&run, 24, 2),
            1 => rpc.put32(&run, 32, 2),
            2 => rpc.put32(&run, 36, 1),
            3 => rpc.put32(&run, 40, 2),
            4 => rpc.put32(&run, 44, 1),
            5 => rpc.put64(&run, 64, 2),
            6 => rpc.put32(&run, 72, 248320),
            7 => rpc.put32(&run, 104, 1),
            else => unreachable,
        }
        try std.testing.expectError(error.InvalidRequest, f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 2, .action = 10, .bytes = &run } }, null));
        try std.testing.expectEqual(@as(usize, 0), f.runtime.session.driver.calls);
        try std.testing.expect(!f.runtime.session.poisoned);
    }
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    f.runtime.allocator = failing.allocator();
    try std.testing.expectError(error.OutOfMemory, f.runtime.dispatch(.{ .bonsai2 = .{ .request_id = 3, .action = 10, .bytes = &origin } }, null));
    f.runtime.allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 0), f.runtime.session.driver.calls);
    try std.testing.expectEqual(@as(u32, 0), f.runtime.session.committed);
}
