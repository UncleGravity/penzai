//! Typed host client for the resident inference daemon.
const std = @import("std");
const shared = @import("shared");
const tcp = @import("tcp.zig");

const capabilities_schema = shared.capabilities;
const framing = shared.framing;
const inference_rpc = shared.engine.rpc;
const bonsai2_rpc = shared.bonsai2;
const protocol_transport = shared.protocol_transport;
const wire = shared.wire;

const max_transfer_payload: usize = @intCast(framing.max_payload_len);

pub const LinkError = error{
    OutOfMemory,
    Protocol,
    RemoteFailed,
    RemoteInvalidRequest,
    RemoteOutOfMemory,
    RemoteUnknownHandle,
    RemoteOutOfBounds,
    RemoteUnsupportedOp,
    RemoteBackendFailure,
    Transport,
};

pub const OpTiming = struct {
    device_rpc_ns: u64 = 0,
};

pub const AllocResult = struct {
    range: wire.TensorRange,
    timing: OpTiming = .{},
};

pub const Bonsai2Inspection = struct { limits: bonsai2_rpc.Header, state: bonsai2_rpc.Result };
pub const Bonsai2Reply = struct {
    frame: []u8,
    payload: []const u8,
    timing: OpTiming,
    pub fn deinit(self: *Bonsai2Reply, allocator: std.mem.Allocator) void {
        allocator.free(self.frame);
        self.* = undefined;
    }
};

pub const InferenceReply = struct {
    timing: OpTiming = .{},
    result: ?inference_rpc.ExecuteResult = null,
};

/// Stable type-erased link held by the llama executor registry.
pub const Client = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    const VTable = struct {
        hello: *const fn (*anyopaque) LinkError!void,
        capabilities: *const fn (*anyopaque) LinkError!capabilities_schema.Report,
        alloc: *const fn (*anyopaque, u64, u32) LinkError!AllocResult,
        free: *const fn (*anyopaque, wire.TensorRange) LinkError!OpTiming,
        upload: *const fn (
            *anyopaque,
            wire.TensorRange,
            []const u8,
        ) LinkError!OpTiming,
        inference: *const fn (
            *anyopaque,
            inference_rpc.Payload,
        ) LinkError!InferenceReply,
    };

    pub fn init(link: anytype) Client {
        const Ptr = @TypeOf(link);
        const info = @typeInfo(Ptr);
        if (info != .pointer)
            @compileError("Client.init expects a pointer");
        const Child = info.pointer.child;

        const adapter = struct {
            fn ptr(ctx: *anyopaque) *Child {
                return @ptrCast(@alignCast(ctx));
            }

            fn callHello(ctx: *anyopaque) LinkError!void {
                return ptr(ctx).hello();
            }

            fn callCapabilities(
                ctx: *anyopaque,
            ) LinkError!capabilities_schema.Report {
                return ptr(ctx).capabilities();
            }

            fn callAlloc(
                ctx: *anyopaque,
                nbytes: u64,
                alignment: u32,
            ) LinkError!AllocResult {
                return ptr(ctx).alloc(nbytes, alignment);
            }

            fn callFree(
                ctx: *anyopaque,
                range: wire.TensorRange,
            ) LinkError!OpTiming {
                return ptr(ctx).free(range);
            }

            fn callUpload(
                ctx: *anyopaque,
                range: wire.TensorRange,
                bytes: []const u8,
            ) LinkError!OpTiming {
                return ptr(ctx).upload(range, bytes);
            }

            fn callInference(
                ctx: *anyopaque,
                payload: inference_rpc.Payload,
            ) LinkError!InferenceReply {
                return ptr(ctx).inference(payload);
            }

            const vtable: VTable = .{
                .hello = callHello,
                .capabilities = callCapabilities,
                .alloc = callAlloc,
                .free = callFree,
                .upload = callUpload,
                .inference = callInference,
            };
        };

        return .{ .ctx = @ptrCast(link), .vtable = &adapter.vtable };
    }

    pub fn hello(self: Client) LinkError!void {
        return self.vtable.hello(self.ctx);
    }

    pub fn capabilities(self: Client) LinkError!capabilities_schema.Report {
        return self.vtable.capabilities(self.ctx);
    }

    pub fn alloc(
        self: Client,
        nbytes: u64,
        alignment: u32,
    ) LinkError!AllocResult {
        return self.vtable.alloc(self.ctx, nbytes, alignment);
    }

    pub fn free(self: Client, range: wire.TensorRange) LinkError!OpTiming {
        return self.vtable.free(self.ctx, range);
    }

    pub fn upload(
        self: Client,
        range: wire.TensorRange,
        bytes: []const u8,
    ) LinkError!OpTiming {
        return self.vtable.upload(self.ctx, range, bytes);
    }

    pub fn inference(
        self: Client,
        payload: inference_rpc.Payload,
    ) LinkError!InferenceReply {
        return self.vtable.inference(self.ctx, payload);
    }
};

pub fn Link(comptime Transport: type) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        transport: Transport,
        next_request_id: u64 = 1,
        bonsai2_verified: bool = false,

        pub fn from(
            allocator: std.mem.Allocator,
            transport: Transport,
        ) Self {
            return .{ .allocator = allocator, .transport = transport };
        }

        pub fn connect(
            allocator: std.mem.Allocator,
            io: std.Io,
            spec: protocol_transport.TcpSpec,
        ) LinkError!Self {
            return from(allocator, try Transport.connect(io, spec));
        }

        pub fn deinit(self: *Self) void {
            if (@hasDecl(Transport, "deinit")) self.transport.deinit();
            self.* = undefined;
        }

        pub fn hello(self: *Self) LinkError!void {
            var metadata: [16]u8 = undefined;
            const request_id = self.nextId();
            const metadata_len = wire.encodeHello(
                &metadata,
                request_id,
            ) catch return error.Protocol;
            var response = try self.call(metadata[0..metadata_len], "");
            defer response.deinit(self.allocator);
            try response.expectOk(request_id);
        }

        pub fn capabilities(
            self: *Self,
        ) LinkError!capabilities_schema.Report {
            var metadata: [16]u8 = undefined;
            const request_id = self.nextId();
            const metadata_len = wire.encodeCapabilities(
                &metadata,
                request_id,
            ) catch return error.Protocol;
            var response = try self.call(metadata[0..metadata_len], "");
            defer response.deinit(self.allocator);
            try response.expectOk(request_id);
            if (response.meta.nbytes != response.payload.len)
                return error.Protocol;
            return capabilities_schema.decode(response.payload) catch
                return error.Protocol;
        }

        pub fn alloc(
            self: *Self,
            nbytes: u64,
            alignment: u32,
        ) LinkError!AllocResult {
            var metadata: [32]u8 = undefined;
            const request_id = self.nextId();
            const metadata_len = wire.encodeAlloc(
                &metadata,
                request_id,
                nbytes,
                alignment,
            ) catch return error.Protocol;
            var response = try self.call(metadata[0..metadata_len], "");
            defer response.deinit(self.allocator);
            try response.expectOk(request_id);
            return .{
                .range = .{
                    .handle = response.meta.handle,
                    .offset = 0,
                    .nbytes = response.meta.nbytes,
                },
                .timing = opTiming(response.meta),
            };
        }

        pub fn free(
            self: *Self,
            range: wire.TensorRange,
        ) LinkError!OpTiming {
            var metadata: [24]u8 = undefined;
            const request_id = self.nextId();
            const metadata_len = wire.encodeFree(
                &metadata,
                request_id,
                range.handle,
            ) catch return error.Protocol;
            var response = try self.call(metadata[0..metadata_len], "");
            defer response.deinit(self.allocator);
            try response.expectOk(request_id);
            return opTiming(response.meta);
        }

        pub fn upload(
            self: *Self,
            range: wire.TensorRange,
            bytes: []const u8,
        ) LinkError!OpTiming {
            return self.uploadChunked(range, bytes, max_transfer_payload);
        }

        fn uploadChunked(
            self: *Self,
            range: wire.TensorRange,
            bytes: []const u8,
            chunk_limit: usize,
        ) LinkError!OpTiming {
            if (!validTransfer(range, bytes.len) or
                chunk_limit == 0 or
                chunk_limit > max_transfer_payload)
            {
                return error.Protocol;
            }
            if (bytes.len == 0) return self.uploadOne(range, bytes);

            var total: OpTiming = .{};
            var offset: usize = 0;
            while (offset < bytes.len) {
                const chunk_len = @min(chunk_limit, bytes.len - offset);
                const chunk = try transferChunkRange(
                    range,
                    offset,
                    chunk_len,
                );
                const timing = try self.uploadOne(
                    chunk,
                    bytes[offset..][0..chunk_len],
                );
                total.device_rpc_ns +|= timing.device_rpc_ns;
                offset += chunk_len;
            }
            return total;
        }

        fn uploadOne(
            self: *Self,
            range: wire.TensorRange,
            bytes: []const u8,
        ) LinkError!OpTiming {
            var metadata: [40]u8 = undefined;
            const request_id = self.nextId();
            const metadata_len = wire.encodeUpload(
                &metadata,
                request_id,
                range,
            ) catch return error.Protocol;
            var response = try self.call(metadata[0..metadata_len], bytes);
            defer response.deinit(self.allocator);
            try response.expectOk(request_id);
            return opTiming(response.meta);
        }

        pub fn inference(
            self: *Self,
            payload_in: inference_rpc.Payload,
        ) LinkError!InferenceReply {
            const request_id = self.nextId();
            var payload = payload_in;
            if (payload == .execute)
                payload.execute.request_id = request_id;

            var payload_bytes: [inference_rpc.max_payload_len]u8 = undefined;
            const payload_bytes_encoded = inference_rpc.encode(
                payload,
                &payload_bytes,
            ) catch return error.Protocol;
            var metadata: [24]u8 = undefined;
            const metadata_len = wire.encodeInference(
                &metadata,
                request_id,
                std.meta.activeTag(payload),
            ) catch return error.Protocol;
            var response = try self.call(
                metadata[0..metadata_len],
                payload_bytes_encoded,
            );
            defer response.deinit(self.allocator);
            try response.expectOk(request_id);

            const result = if (payload == .execute) blk: {
                const decoded = inference_rpc.decodeResult(response.payload) catch
                    return error.Protocol;
                if (decoded.metrics_level != payload.execute.metrics_level)
                    return error.Protocol;
                break :blk decoded;
            } else blk: {
                if (response.payload.len != 0) return error.Protocol;
                break :blk null;
            };
            return .{ .timing = opTiming(response.meta), .result = result };
        }

        /// Explicitly opt in; protocol v20 alone is never sufficient. This
        /// feature is deliberately absent from the normal inference vtable.
        pub fn bonsai2Inspect(self: *Self) LinkError!Bonsai2Inspection {
            self.bonsai2_verified = false;
            const report = try self.capabilities();
            if (report.wire_abi != wire.version or report.feature_mask & bonsai2_rpc.feature == 0 or report.engine.interface_id != bonsai2_rpc.identity or report.engine.interface_version != bonsai2_rpc.interface_version or report.engine.address_record_bytes != bonsai2_rpc.record_len or report.engine.context_tokens_max != 512 or report.engine.token_tile_max != 8) return error.RemoteUnsupportedOp;
            var header: [bonsai2_rpc.header_len]u8 = undefined;
            bonsai2_rpc.encodeHeader(.{}, &header) catch unreachable;
            var reply = try self.bonsai2Raw(.inspect, &header);
            defer reply.deinit(self.allocator);
            if (reply.payload.len != bonsai2_rpc.header_len + bonsai2_rpc.result_len) return error.Protocol;
            const limits = bonsai2_rpc.decodeHeader(reply.payload) catch return error.Protocol;
            const state = bonsai2_rpc.decodeResult(reply.payload[bonsai2_rpc.header_len..]) catch return error.Protocol;
            if (limits.record_count != bonsai2_rpc.max_records or limits.relocation_count != bonsai2_rpc.max_relocations or limits.binding_count != bonsai2_rpc.max_bindings or limits.session != state.session or limits.epoch != state.epoch or limits.first_position != state.committed_tokens or limits.token_count != 0) return error.Protocol;
            self.bonsai2_verified = true;
            return .{ .limits = limits, .state = state };
        }
        pub fn bonsai2(self: *Self, action: bonsai2_rpc.Action, payload: []const u8) LinkError!Bonsai2Reply {
            if (!self.bonsai2_verified) _ = try self.bonsai2Inspect();
            _ = bonsai2_rpc.decodeHeader(payload) catch return error.Protocol;
            const limit = switch (action) {
                .execute_cached => bonsai2_rpc.max_cached_batch_len,
                .execute_profiled => bonsai2_rpc.max_profiled_batch_len,
                else => bonsai2_rpc.max_batch_len,
            };
            if (payload.len > limit) return error.Protocol;
            return self.bonsai2Raw(action, payload) catch |err| {
                self.bonsai2_verified = false;
                return err;
            };
        }
        fn bonsai2Raw(self: *Self, action: bonsai2_rpc.Action, payload: []const u8) LinkError!Bonsai2Reply {
            const request_id = self.nextId();
            var metadata: [24]u8 = undefined;
            const n = wire.encodeBonsai2(&metadata, request_id, @intFromEnum(action)) catch return error.Protocol;
            var response = try self.call(metadata[0..n], payload);
            errdefer response.deinit(self.allocator);
            try response.expectOk(request_id);
            if (response.meta.nbytes != response.payload.len) return error.Protocol;
            return .{ .frame = response.frame, .payload = response.payload, .timing = opTiming(response.meta) };
        }

        fn call(
            self: *Self,
            metadata: []const u8,
            payload: []const u8,
        ) LinkError!Response {
            const request_len = framing.encodedLen(
                metadata.len,
                payload.len,
            ) catch return error.Protocol;
            const request = try self.allocator.alloc(u8, request_len);
            defer self.allocator.free(request);
            _ = framing.encode(metadata, payload, request) catch
                return error.Protocol;

            const response_bytes = try self.transport.call(
                self.allocator,
                request,
            );
            errdefer self.allocator.free(response_bytes);
            const frame = framing.decode(response_bytes) catch
                return error.Protocol;
            const metadata_out = wire.decodeResponseMeta(frame.metadata) catch
                return error.Protocol;
            return .{
                .frame = response_bytes,
                .meta = metadata_out,
                .payload = frame.payload,
            };
        }

        fn nextId(self: *Self) u64 {
            const request_id = self.next_request_id;
            self.next_request_id += 1;
            return request_id;
        }
    };
}

pub const TcpLink = Link(tcp.TcpTransport);

fn opTiming(meta: wire.ResponseMeta) OpTiming {
    return .{
        .device_rpc_ns = meta.device_service_ns +| meta.device_encode_ns,
    };
}

fn validTransfer(range: wire.TensorRange, len: usize) bool {
    const nbytes = std.math.cast(u64, len) orelse return false;
    if (range.nbytes != nbytes) return false;
    _ = std.math.add(u64, range.offset, range.nbytes) catch return false;
    return true;
}

fn transferChunkRange(
    range: wire.TensorRange,
    offset: usize,
    len: usize,
) LinkError!wire.TensorRange {
    const offset_u64 = std.math.cast(u64, offset) orelse
        return error.Protocol;
    const len_u64 = std.math.cast(u64, len) orelse return error.Protocol;
    return .{
        .handle = range.handle,
        .offset = std.math.add(u64, range.offset, offset_u64) catch
            return error.Protocol,
        .nbytes = len_u64,
    };
}

const Response = struct {
    frame: []u8,
    meta: wire.ResponseMeta,
    payload: []const u8,

    fn deinit(self: *Response, allocator: std.mem.Allocator) void {
        allocator.free(self.frame);
        self.* = undefined;
    }

    fn expectOk(self: Response, request_id: u64) LinkError!void {
        return expectResponseOk(self.meta, request_id);
    }
};

fn expectResponseOk(meta: wire.ResponseMeta, request_id: u64) LinkError!void {
    if (meta.request_id != request_id) return error.Protocol;
    if (meta.status == .ok) return;
    return switch (meta.error_code) {
        .none => error.RemoteFailed,
        .invalid_request => error.RemoteInvalidRequest,
        .out_of_memory => error.RemoteOutOfMemory,
        .unknown_handle => error.RemoteUnknownHandle,
        .out_of_bounds => error.RemoteOutOfBounds,
        .unsupported_op => error.RemoteUnsupportedOp,
        .backend_failure => error.RemoteBackendFailure,
    };
}

test "remote response errors retain their wire cause" {
    const failed: wire.ResponseMeta = .{
        .request_id = 7,
        .status = .failed,
        .error_code = .backend_failure,
    };
    try std.testing.expectError(
        error.RemoteBackendFailure,
        expectResponseOk(failed, 7),
    );
    try std.testing.expectError(error.Protocol, expectResponseOk(failed, 8));
}

test "inference transports a complete recorded model install larger than an execute payload" {
    const TestTransport = struct {
        received: ?inference_rpc.ModelInstall = null,

        pub fn call(
            self: *@This(),
            allocator: std.mem.Allocator,
            request_bytes: []const u8,
        ) LinkError![]u8 {
            const frame = framing.decode(request_bytes) catch return error.Protocol;
            const request = wire.decodeRequest(frame.metadata, frame.payload) catch
                return error.Protocol;
            if (request != .inference or request.inference.action != .install_model)
                return error.Protocol;
            const decoded = inference_rpc.decode(.install_model, request.inference.bytes) catch
                return error.Protocol;
            self.received = decoded.install_model;
            var metadata: [wire.response_meta_len]u8 = undefined;
            const metadata_len = wire.encodeResponseMeta(&metadata, .{
                .request_id = request.inference.request_id,
                .status = .ok,
            }) catch return error.Protocol;
            const response_len = framing.encodedLen(metadata_len, 0) catch return error.Protocol;
            const response = try allocator.alloc(u8, response_len);
            errdefer allocator.free(response);
            _ = framing.encode(metadata[0..metadata_len], "", response) catch return error.Protocol;
            return response;
        }
    };
    const model = shared.engine.model_spec.bonsai_8b;
    const plan = try shared.engine.model_spec.planModelImage(model.id, .q2_0, 0);
    const install: inference_rpc.ModelInstall = .{
        .image = .{ .handle = 7, .offset = 0, .nbytes = plan.image_bytes },
        .model_hash = 123,
        .model_slot = 0,
        .spec_id = model.id,
        .weight_format = .q2_0,
        .program = try shared.engine.program.testing.qwen3(try shared.engine.program.Shape.fromModel(model)),
    };
    var link = Link(TestTransport).from(std.testing.allocator, .{});
    const reply = try link.inference(.{ .install_model = install });
    try std.testing.expect(reply.result == null);
    try std.testing.expectEqualDeep(install, link.transport.received.?);
}

test "chunked upload preserves ranges, bytes, and timing" {
    const TestTransport = struct {
        ranges: [4]wire.TensorRange = undefined,
        range_count: usize = 0,
        uploaded: [8]u8 = undefined,
        uploaded_len: usize = 0,

        pub fn call(
            self: *@This(),
            allocator: std.mem.Allocator,
            request_bytes: []const u8,
        ) LinkError![]u8 {
            const frame = framing.decode(request_bytes) catch
                return error.Protocol;
            const request = wire.decodeRequest(
                frame.metadata,
                frame.payload,
            ) catch return error.Protocol;
            const upload = switch (request) {
                .upload => |value| value,
                else => return error.Protocol,
            };
            self.ranges[self.range_count] = upload.range;
            self.range_count += 1;
            @memcpy(
                self.uploaded[self.uploaded_len..][0..upload.bytes.len],
                upload.bytes,
            );
            self.uploaded_len += upload.bytes.len;

            var metadata: [wire.response_meta_len]u8 = undefined;
            const metadata_len = wire.encodeResponseMeta(&metadata, .{
                .request_id = upload.request_id,
                .status = .ok,
                .device_service_ns = 3,
                .device_encode_ns = 4,
            }) catch return error.Protocol;
            const response_len = framing.encodedLen(
                metadata_len,
                0,
            ) catch return error.Protocol;
            const response = try allocator.alloc(u8, response_len);
            errdefer allocator.free(response);
            _ = framing.encode(
                metadata[0..metadata_len],
                "",
                response,
            ) catch return error.Protocol;
            return response;
        }
    };

    var link = Link(TestTransport).from(std.testing.allocator, .{});
    const range: wire.TensorRange = .{
        .handle = 9,
        .offset = 10,
        .nbytes = 7,
    };
    const timing = try link.uploadChunked(range, "abcdefg", 3);
    try std.testing.expectEqual(@as(u64, 21), timing.device_rpc_ns);
    try std.testing.expectEqualSlices(
        u8,
        "abcdefg",
        link.transport.uploaded[0..link.transport.uploaded_len],
    );
    try std.testing.expectEqual(
        wire.TensorRange{ .handle = 9, .offset = 10, .nbytes = 3 },
        link.transport.ranges[0],
    );
    try std.testing.expectEqual(
        wire.TensorRange{ .handle = 9, .offset = 13, .nbytes = 3 },
        link.transport.ranges[1],
    );
    try std.testing.expectEqual(
        wire.TensorRange{ .handle = 9, .offset = 16, .nbytes = 1 },
        link.transport.ranges[2],
    );

    try std.testing.expectError(
        error.Protocol,
        link.uploadChunked(
            .{ .handle = 9, .offset = 10, .nbytes = 6 },
            "abcdefg",
            3,
        ),
    );
}

test "Bonsai opt-in requires advertised identity before sending the new wire tag" {
    const Mock = struct {
        mode: u8 = 0,
        experimental: usize = 0,
        pub fn call(s: *@This(), a: std.mem.Allocator, b: []const u8) LinkError![]u8 {
            const f = framing.decode(b) catch return error.Protocol;
            const req = wire.decodeRequest(f.metadata, f.payload) catch return error.Protocol;
            var data: [capabilities_schema.encoded_len]u8 = undefined;
            var n: usize = 0;
            switch (req) {
                .capabilities => {
                    var report: capabilities_schema.Report = .{ .wire_abi = wire.version };
                    if (s.mode > 0) {
                        report.feature_mask = bonsai2_rpc.feature;
                        report.engine = .{ .interface_id = bonsai2_rpc.identity, .interface_version = bonsai2_rpc.interface_version, .address_record_bytes = 128, .context_tokens_max = 512, .token_tile_max = 8 };
                    }
                    n = capabilities_schema.encode(report, &data) catch return error.Protocol;
                },
                .bonsai2 => |r| {
                    s.experimental += 1;
                    if (r.action == 1) {
                        bonsai2_rpc.encodeHeader(.{ .record_count = bonsai2_rpc.max_records, .relocation_count = bonsai2_rpc.max_relocations, .binding_count = bonsai2_rpc.max_bindings }, &data) catch return error.Protocol;
                        bonsai2_rpc.encodeResult(.{ .session = 0, .epoch = 0, .committed_tokens = 0, .completed_records = 0 }, data[64..]) catch return error.Protocol;
                        n = 64 + bonsai2_rpc.result_len;
                        if (s.mode == 1) data[16] ^= 1;
                    } else {
                        bonsai2_rpc.encodeResult(.{ .session = 7, .epoch = 1, .committed_tokens = 8, .completed_records = 2 }, &data) catch return error.Protocol;
                        n = bonsai2_rpc.result_len;
                    }
                },
                else => return error.Protocol,
            }
            var meta: [wire.response_meta_len]u8 = undefined;
            const m = wire.encodeResponseMeta(&meta, .{ .request_id = req.requestId(), .status = .ok, .nbytes = n }) catch return error.Protocol;
            const bytes = try a.alloc(u8, framing.encodedLen(m, n) catch return error.Protocol);
            _ = framing.encode(meta[0..m], data[0..n], bytes) catch return error.Protocol;
            return bytes;
        }
    };
    var link = Link(Mock).from(std.testing.allocator, .{});
    try std.testing.expectError(error.RemoteUnsupportedOp, link.bonsai2Inspect());
    try std.testing.expectEqual(@as(usize, 0), link.transport.experimental);
    link.transport.mode = 1;
    try std.testing.expectError(error.Protocol, link.bonsai2Inspect());
    try std.testing.expect(!link.bonsai2_verified);
    link.transport.mode = 2;
    _ = try link.bonsai2Inspect();
    var h: [bonsai2_rpc.header_len]u8 = undefined;
    try bonsai2_rpc.encodeHeader(.{ .session = 7, .epoch = 1 }, &h);
    var reply = try link.bonsai2(.execute, &h);
    defer reply.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 8), (try bonsai2_rpc.decodeResult(reply.payload)).committed_tokens);
}
