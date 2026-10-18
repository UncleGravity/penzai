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
        allocator: std.mem.Allocator,
        heap: Heap,
        session: if (hardware) session_mod.SessionFor(Driver) else void,
        receipt: capabilities.Receipt = .{},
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
            _ = io;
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
                .bonsai2 => |b| return self.command(b),
            }
        }
        fn command(self: *Self, request: wire.Bonsai2Request) RuntimeError!DispatchResult {
            if (comptime !hardware) return error.UnsupportedOp;
            const action = std.enums.fromInt(rpc.Action, request.action) orelse return error.UnsupportedOp;
            const h = rpc.decodeHeader(request.bytes) catch return error.InvalidRequest;
            const body = request.bytes[rpc.header_len..];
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
            if (action != .install and action != .execute and body.len != 0) return error.InvalidRequest;
            // Reserve the response before any operation can publish/commit state.
            const bytes = self.allocator.alloc(u8, rpc.result_len) catch return error.OutOfMemory;
            errdefer self.allocator.free(bytes);
            const result = switch (action) {
                .install => self.session.install(&self.heap, h, body),
                .reset => self.session.reset(&self.heap, h),
                .close => self.session.close(h),
                .execute => self.session.execute(self.allocator, &self.heap, h, body),
                else => unreachable,
            } catch |err| return mapError(err);
            rpc.encodeResult(result, bytes) catch unreachable;
            return owned(request.request_id, bytes);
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
