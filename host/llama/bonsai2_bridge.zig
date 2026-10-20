//! Synchronous finite-model callbacks over the existing opt-in Bonsai2 RPC.
//! C++ sees virtual ranges; every device address is replaced by a checked
//! handle relocation before transmission. No physical address leaves daemon.
const std = @import("std");
const c = @import("c");
const shared = @import("shared");
const rpc = shared.bonsai2;
const Range = shared.wire.TensorRange;

// Cumulative phase measurements. RPC wall time includes transport and server
// work; server time is nested within it, not an additional duration.
pub const Metrics = struct {
    prepare_ns: u64 = 0,
    execute_rpc_ns: u64 = 0,
    execute_server_ns: u64 = 0,
    read_rpc_ns: u64 = 0,
    read_server_ns: u64 = 0,
    execute_bytes: u64 = 0,
    read_bytes: u64 = 0,
    records: u64 = 0,
    relocations: u64 = 0,
    cache_encode_ns: u64 = 0,
    cache_full_requests: u64 = 0,
    cache_delta_requests: u64 = 0,
    cache_patch_words: u64 = 0,
    plan_installs: u64 = 0,
    plan_install_bytes: u64 = 0,
    plan_runs: u64 = 0,
};

pub fn Bridge(comptime Link: type) type {
    return struct {
        const Self = @This();
        const Allocation = struct { address: u64, range: Range, kind: rpc.Kind };
        const Resident = struct { template_id: u64 = 0, remote_id: u64 = 0, records: u32 = 0, tokens: u32 = 0, used: u64 = 0 };
        allocator: std.mem.Allocator,
        link: *Link,
        io: ?std.Io = null,
        metrics: Metrics = .{},
        staging_mode: ?rpc.StagingMode = null,
        transport_cache: bool = false,
        resident_plans: bool = false,
        plans: [rpc.max_resident_plans]Resident = @splat(.{}),
        plan_serial: u64 = 0,
        cached_payload: ?[]u8 = null,
        cache_generation: u64 = 0,
        last_device_metrics: ?rpc.Metrics = null,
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
        fn invalidateCache(self: *Self) void {
            if (self.cached_payload) |bytes| self.allocator.free(bytes);
            self.cached_payload = null;
            self.cache_generation = 0;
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
            return .{ .user = self, .install = installCallback, .release = releaseCallback, .execute = executeCallback, .read = readCallback, .install_plan = if (self.resident_plans) installPlanCallback else null, .run_plan = if (self.resident_plans) runPlanCallback else null };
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
        fn installPlanCallback(user: ?*anyopaque, id: u64, records: [*c]const u8, count: usize, tokens: u32) callconv(.c) bool {
            const self = owner(user);
            if (count > rpc.max_records) return self.failed(error.InvalidRecordCount);
            self.installPlan(id, records[0 .. count * rpc.record_len], tokens) catch |err| return self.failed(err);
            return true;
        }
        fn runPlanCallback(user: ?*anyopaque, id: u64, ids: [*c]const u32, position: u32, tokens: u32) callconv(.c) bool {
            const self = owner(user);
            if (tokens == 0 or tokens > 8) return self.failed(error.InvalidBatch);
            self.runPlan(id, ids[0..tokens], position) catch |err| return self.failed(err);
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
            return self.prepareImpl(records, position, tokens, false);
        }
        fn prepareImpl(self: *Self, records: []const u8, position: u32, tokens: u32, template: bool) ![]u8 {
            if (records.len == 0 or records.len % rpc.record_len != 0 or records.len / rpc.record_len > rpc.max_records or tokens == 0 or tokens > 8 or position > 512 - tokens or (!template and position != self.committed) or (template and position != 0)) return error.InvalidBatch;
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
                    const bytes = if (template) try rpc.templateAddressBytes(record, @intCast(slot), tokens) else try rpc.addressBytes(record, @intCast(slot));
                    if (address == 0 or address % rpc.addressAlignment(record) != 0) return error.UnalignedAsset;
                    const range = try self.locate(address, bytes, rpc.writesAddress(record, @intCast(slot)), rpc.immutableAddress(record, @intCast(slot)));
                    try relocated.append(self.allocator, .{ .record_index = @intCast(i), .address_slot = @intCast(slot), .range = range });
                    record[18 + slot * 2] = 0;
                    record[19 + slot * 2] = 0;
                }
                if (template) {
                    _ = try rpc.validateTemplate(record, tokens);
                } else try rpc.validateRecord(record);
                try rpc.encodeRecord(record, copy[i * rpc.record_len ..][0..rpc.record_len]);
            }
            if (relocated.items.len > rpc.max_relocations) return error.TooManyRelocations;
            if (template) try rpc.validateTemplateGroups(copy);
            const body_start = rpc.header_len + @as(usize, if (!template and self.staging_mode != null) rpc.profile_options_len else 0);
            const payload = try self.allocator.alloc(u8, body_start + records.len + relocated.items.len * rpc.relocation_len);
            errdefer self.allocator.free(payload);
            try rpc.encodeHeader(.{ .session = self.session, .epoch = self.epoch, .first_position = position, .token_count = tokens, .record_count = @intCast(count), .relocation_count = @intCast(relocated.items.len) }, payload);
            if (!template) {
                if (self.staging_mode) |mode| try rpc.encodeProfileOptions(mode, payload[rpc.header_len..][0..rpc.profile_options_len]);
            }
            @memcpy(payload[body_start..][0..copy.len], copy);
            for (relocated.items, 0..) |r, i| try rpc.encodeRelocation(payload[body_start + copy.len + i * rpc.relocation_len ..][0..rpc.relocation_len], r);
            return payload;
        }
        // Transport compression only: the reconstructed canonical body still
        // receives the daemon's complete record, relocation and range checks.
        fn cachedPayload(self: *Self, prepared: []const u8) ![]u8 {
            const start = rpc.header_len + rpc.profile_options_len;
            const body = prepared[start..];
            var count: usize = 0;
            var delta = false;
            if (self.cached_payload) |base| {
                if (self.cache_generation != 0 and base.len == prepared.len and
                    rpc.get64(base, 24) == rpc.get64(prepared, 24) and
                    rpc.get32(base, 32) == rpc.get32(prepared, 32) and
                    rpc.get32(base, 44) == rpc.get32(prepared, 44) and
                    rpc.get32(base, 48) == rpc.get32(prepared, 48))
                {
                    for (0..body.len / 4) |i| {
                        if (rpc.get32(base, start + i * 4) != rpc.get32(body, i * 4)) count += 1;
                    }
                    delta = count * rpc.cache_patch_len < body.len;
                }
            }
            const bytes = try self.allocator.alloc(u8, start + rpc.cache_options_len + if (delta) count * rpc.cache_patch_len else body.len);
            errdefer self.allocator.free(bytes);
            @memcpy(bytes[0..start], prepared[0..start]);
            try rpc.encodeCacheOptions(.{ .kind = if (delta) .delta else .full, .body_len = @intCast(body.len), .base_generation = if (delta) self.cache_generation else 0, .patch_count = if (delta) @intCast(count) else 0 }, bytes[start..][0..rpc.cache_options_len]);
            const out = bytes[start + rpc.cache_options_len ..];
            if (delta) {
                const base = self.cached_payload.?;
                var index: usize = 0;
                for (0..body.len / 4) |i| {
                    const word = rpc.get32(body, i * 4);
                    if (rpc.get32(base, start + i * 4) == word) continue;
                    rpc.put32(out, index, @intCast(i * 4));
                    rpc.put32(out, index + 4, word);
                    index += rpc.cache_patch_len;
                }
                self.metrics.cache_delta_requests +|= 1;
                self.metrics.cache_patch_words +|= count;
            } else {
                @memcpy(out, body);
                self.metrics.cache_full_requests +|= 1;
            }
            return bytes;
        }
        pub fn installPlan(self: *Self, template_id: u64, records: []const u8, tokens: u32) !void {
            if (self.poisoned or template_id == 0) return error.InvalidPlan;
            errdefer self.poisoned = true;
            for (self.plans) |plan| if (plan.template_id == template_id) return error.DuplicatePlan;
            const started = shared.timing.nowNs(self.io);
            const payload = try self.prepareImpl(records, 0, tokens, true);
            defer self.allocator.free(payload);
            self.metrics.prepare_ns +|= shared.timing.elapsed(started, shared.timing.nowNs(self.io));
            try self.bind();
            rpc.put64(payload, 24, self.session);
            rpc.put32(payload, 32, self.epoch);
            var reply = try self.link.bonsai2(.install_plan, payload);
            defer reply.deinit(self.allocator);
            if (reply.payload.len != rpc.plan_install_result_len) return error.InvalidPlanReply;
            const result = try rpc.decodeResult(reply.payload[0..rpc.result_len]);
            const remote_id = rpc.get64(reply.payload, rpc.result_len);
            const count: u32 = @intCast(records.len / rpc.record_len);
            if (result.session != self.session or result.epoch != self.epoch or result.committed_tokens != self.committed or result.status != 0 or result.poisoned or result.quarantined or result.completed_records != 0 or result.failed_record != 0xffffffff or remote_id == 0 or rpc.get32(reply.payload, rpc.result_len + 8) != count or rpc.get32(reply.payload, rpc.result_len + 12) != tokens) return error.InvalidPlanReply;
            var victim: usize = 0;
            for (self.plans, 0..) |plan, i| if (plan.used < self.plans[victim].used) {
                victim = i;
            };
            self.plan_serial +|= 1;
            self.plans[victim] = .{ .template_id = template_id, .remote_id = remote_id, .records = count, .tokens = tokens, .used = self.plan_serial };
            self.metrics.plan_installs +|= 1;
            self.metrics.plan_install_bytes +|= payload.len;
            self.metrics.relocations +|= rpc.get32(payload, 48);
            self.invalidateCache();
        }
        pub fn runPlan(self: *Self, template_id: u64, ids: []const u32, position: u32) !void {
            if (self.poisoned or self.session == 0 or ids.len == 0 or ids.len > 8 or position != self.committed or position > 512 - ids.len) return error.InvalidBatch;
            errdefer self.poisoned = true;
            self.last_device_metrics = null;
            var selected: ?*Resident = null;
            for (&self.plans) |*plan| if (plan.template_id == template_id and plan.template_id != 0) {
                selected = plan;
            };
            const plan = selected orelse return error.UnknownPlan;
            if (plan.tokens != ids.len) return error.InvalidBatch;
            var run: rpc.PlanRun = .{ .id = plan.remote_id };
            for (ids, 0..) |id, i| {
                if (id >= 248320) return error.InvalidToken;
                run.ids[i] = id;
            }
            var payload: [rpc.header_len + rpc.plan_run_len]u8 = undefined;
            try rpc.encodeHeader(.{ .session = self.session, .epoch = self.epoch, .first_position = position, .token_count = @intCast(ids.len) }, &payload);
            try rpc.encodePlanRun(run, payload[rpc.header_len..]);
            const started = shared.timing.nowNs(self.io);
            var reply = try self.link.bonsai2(.run_plan, &payload);
            defer reply.deinit(self.allocator);
            self.metrics.execute_rpc_ns +|= shared.timing.elapsed(started, shared.timing.nowNs(self.io));
            self.metrics.execute_server_ns +|= reply.timing.device_rpc_ns;
            self.metrics.execute_bytes +|= payload.len;
            self.metrics.records +|= plan.records;
            if (reply.payload.len != rpc.plan_run_result_len) return error.InvalidExecutionReply;
            const result = try rpc.decodeResult(reply.payload[0..rpc.result_len]);
            const measured = try rpc.decodeMetrics(reply.payload[rpc.result_len..]);
            if (measured.staging_mode != .resident or measured.submitted_records != plan.records or measured.descriptor_writes != 0 or (result.status == 0 and measured.completed_records != plan.records)) return error.InvalidExecutionMetrics;
            self.last_device_metrics = measured;
            self.device_cycles +|= result.cycles;
            if (result.session != self.session or result.epoch != self.epoch or result.status != 0 or result.poisoned or result.quarantined or result.failed_record != 0xffffffff or result.completed_records != plan.records or result.committed_tokens != position + ids.len) return error.RemoteExecutionFailed;
            self.committed = result.committed_tokens;
            self.executions += 1;
            self.metrics.plan_runs +|= 1;
            self.plan_serial +|= 1;
            plan.used = self.plan_serial;
        }
        pub fn execute(self: *Self, records: []const u8, position: u32, tokens: u32) !void {
            if (self.poisoned) return error.Poisoned;
            errdefer {
                self.poisoned = true;
                self.invalidateCache();
            }
            const cached = self.transport_cache and self.staging_mode != null;
            if (!cached) self.invalidateCache();
            self.last_device_metrics = null;
            // First validate with virtual addresses; installation itself has
            // no graph execution. Then bind once and update only the header.
            const prepare_start = shared.timing.nowNs(self.io);
            const payload = try self.prepare(records, position, tokens);
            self.metrics.prepare_ns +|= shared.timing.elapsed(prepare_start, shared.timing.nowNs(self.io));
            var retain_payload = false;
            defer if (!retain_payload) self.allocator.free(payload);
            try self.bind();
            rpc.put64(payload, 24, self.session);
            rpc.put32(payload, 32, self.epoch);
            const cache_start = shared.timing.nowNs(self.io);
            const wire_payload = if (cached) try self.cachedPayload(payload) else payload;
            defer if (cached) self.allocator.free(wire_payload);
            self.metrics.cache_encode_ns +|= shared.timing.elapsed(cache_start, shared.timing.nowNs(self.io));
            const rpc_start = shared.timing.nowNs(self.io);
            var reply = try self.link.bonsai2(if (cached) .execute_cached else if (self.staging_mode != null) .execute_profiled else .execute, wire_payload);
            defer reply.deinit(self.allocator);
            self.metrics.execute_rpc_ns +|= shared.timing.elapsed(rpc_start, shared.timing.nowNs(self.io));
            self.metrics.execute_server_ns +|= reply.timing.device_rpc_ns;
            self.metrics.execute_bytes +|= wire_payload.len;
            self.metrics.records +|= records.len / rpc.record_len;
            self.metrics.relocations +|= rpc.get32(payload, 48);
            const expected_reply = if (cached) rpc.cached_result_len else rpc.result_len + @as(usize, if (self.staging_mode != null) rpc.metrics_len else 0);
            if (reply.payload.len != expected_reply) return error.InvalidExecutionReply;
            const result = try rpc.decodeResult(reply.payload[0..rpc.result_len]);
            if (self.staging_mode) |mode| {
                const measured = try rpc.decodeMetrics(reply.payload[rpc.result_len..][0..rpc.metrics_len]);
                if (measured.staging_mode != mode) return error.InvalidExecutionMetrics;
                self.last_device_metrics = measured;
            }
            self.device_cycles +|= result.cycles;
            if (result.session != self.session or result.epoch != self.epoch or result.status != 0 or result.poisoned or result.quarantined or result.failed_record != 0xffffffff or result.completed_records != records.len / rpc.record_len or result.committed_tokens != position + tokens) return error.RemoteExecutionFailed;
            if (cached) {
                const generation = rpc.get64(reply.payload, rpc.result_len + rpc.metrics_len);
                if (generation == 0 or generation <= self.cache_generation) return error.InvalidCacheGeneration;
                self.invalidateCache();
                self.cached_payload = payload;
                self.cache_generation = generation;
                retain_payload = true;
            }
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
            const rpc_start = shared.timing.nowNs(self.io);
            var reply = try self.link.bonsai2(.download, &payload);
            defer reply.deinit(self.allocator);
            self.metrics.read_rpc_ns +|= shared.timing.elapsed(rpc_start, shared.timing.nowNs(self.io));
            self.metrics.read_server_ns +|= reply.timing.device_rpc_ns;
            self.metrics.read_bytes +|= reply.payload.len;
            if (reply.payload.len != output.len) return error.InvalidReadback;
            @memcpy(output, reply.payload);
            if (self.preserve_readback) {
                try self.readback.resize(self.allocator, output.len);
                @memcpy(self.readback.items, output);
            }
        }
        pub fn close(self: *Self) !void {
            self.invalidateCache();
            if (self.close_failed) return error.RemoteCloseFailed;
            if (self.session == 0) return;
            var payload: [rpc.header_len]u8 = undefined;
            try rpc.encodeHeader(.{ .session = self.session, .epoch = self.epoch }, &payload);
            var reply = try self.link.bonsai2(.close, &payload);
            defer reply.deinit(self.allocator);
            const result = try rpc.decodeResult(reply.payload);
            if (result.session != self.session or result.epoch != self.epoch or result.quarantined or result.status != 0 or result.completed_records != 0 or result.failed_record != 0xffffffff) return error.RemoteCloseFailed;
            self.session = 0;
            self.plans = @splat(.{});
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
    const Fault = enum { none, install_sync, install_lost, execute_status, execute_lost, profile_mode, profile_reserved, cache_zero_generation, cache_stale_generation, plan_zero_id, plan_shape, read_short, close_quarantine, close_status, close_completed, close_failed_index };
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
    plan_installs: u32 = 0,
    plan_runs: u32 = 0,
    plan_records: u32 = 0,
    plan_tokens: u32 = 0,
    bound: bool = false,
    committed: u32 = 0,
    last: std.ArrayList(u8) = .empty,
    cached_body: std.ArrayList(u8) = .empty,
    cache_generation: u64 = 0,
    const Reply = struct {
        payload: []u8,
        timing: struct { device_rpc_ns: u64 = 0 } = .{},
        fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            allocator.free(self.payload);
        }
    };
    fn deinit(self: *@This()) void {
        self.last.deinit(self.allocator);
        self.cached_body.deinit(self.allocator);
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
        var mode: rpc.StagingMode = .full;
        var measured_records = h.record_count;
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
            .execute, .execute_profiled, .execute_cached => {
                self.executes += 1;
                try std.testing.expect(self.bound);
                try std.testing.expectEqual(@as(u64, 99), h.session);
                try std.testing.expectEqual(self.committed, h.first_position);
                const records_start = rpc.header_len + @as(usize, if (action != .execute) rpc.profile_options_len else 0);
                if (action != .execute) mode = try rpc.decodeProfileOptions(payload[rpc.header_len..records_start]);
                var body = payload[records_start..];
                if (action == .execute_cached) {
                    const options = try rpc.decodeCacheOptions(body[0..rpc.cache_options_len]);
                    const transmitted = body[rpc.cache_options_len..];
                    if (options.kind == .full) {
                        try std.testing.expectEqual(@as(u64, 0), options.base_generation);
                        try std.testing.expectEqual(options.body_len, transmitted.len);
                        try self.cached_body.resize(self.allocator, transmitted.len);
                        @memcpy(self.cached_body.items, transmitted);
                    } else {
                        try std.testing.expectEqual(self.cache_generation, options.base_generation);
                        try std.testing.expectEqual(self.cached_body.items.len, options.body_len);
                        try std.testing.expectEqual(options.patch_count * rpc.cache_patch_len, transmitted.len);
                        var previous: ?u32 = null;
                        for (0..options.patch_count) |i| {
                            const offset = rpc.get32(transmitted, i * rpc.cache_patch_len);
                            try std.testing.expect(offset % 4 == 0 and offset + 4 <= self.cached_body.items.len and (previous == null or offset > previous.?));
                            rpc.put32(self.cached_body.items, offset, rpc.get32(transmitted, i * rpc.cache_patch_len + 4));
                            previous = offset;
                        }
                    }
                    body = self.cached_body.items;
                }
                const start = h.record_count * rpc.record_len;
                try std.testing.expectEqual(start + h.relocation_count * rpc.relocation_len, body.len);
                for (0..h.record_count) |i| try rpc.validateRecord(try rpc.decodeRecord(body[i * rpc.record_len ..][0..rpc.record_len]));
                for (0..h.relocation_count) |i| _ = try rpc.decodeRelocation(body[start + i * rpc.relocation_len ..][0..rpc.relocation_len]);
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
                    if (action == .execute_cached) self.cache_generation += 1;
                }
            },
            .install_plan => {
                try std.testing.expect(self.bound);
                try std.testing.expectEqual(@as(u64, 99), h.session);
                try std.testing.expectEqual(@as(u32, 0), h.first_position);
                const records = payload[rpc.header_len..][0 .. h.record_count * rpc.record_len];
                try std.testing.expectEqual(rpc.header_len + records.len + h.relocation_count * rpc.relocation_len, payload.len);
                for (0..h.record_count) |i| _ = try rpc.validateTemplate(try rpc.decodeRecord(records[i * rpc.record_len ..][0..rpc.record_len]), h.token_count);
                try rpc.validateTemplateGroups(records);
                self.plan_installs += 1;
                self.plan_records = h.record_count;
                self.plan_tokens = h.token_count;
            },
            .run_plan => {
                try std.testing.expect(self.bound and self.plan_installs != 0);
                try std.testing.expectEqual(@as(u64, 99), h.session);
                try std.testing.expectEqual(self.committed, h.first_position);
                try std.testing.expectEqual(self.plan_tokens, h.token_count);
                try std.testing.expectEqual(@as(u32, 0), h.record_count | h.relocation_count | h.binding_count);
                const run = try rpc.decodePlanRun(payload[rpc.header_len..], h.token_count);
                try std.testing.expectEqual(@as(u64, self.plan_installs), run.id);
                mode = .resident;
                measured_records = self.plan_records;
                self.plan_runs += 1;
                if (self.fault == .execute_lost) return error.ConnectionLost;
                if (self.fault == .execute_status) {
                    result.status = 7;
                    result.poisoned = true;
                    result.failed_record = 1;
                    result.completed_records = 1;
                } else {
                    self.committed += h.token_count;
                    result.committed_tokens = self.committed;
                    result.completed_records = self.plan_records;
                    result.cycles = 0x10000007b;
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
        const profiled = action == .execute_profiled or action == .execute_cached or action == .run_plan;
        const bytes = try self.allocator.alloc(u8, if (action == .execute_cached) rpc.cached_result_len else if (action == .install_plan) rpc.plan_install_result_len else rpc.result_len + @as(usize, if (profiled) rpc.metrics_len else 0));
        try rpc.encodeResult(result, bytes[0..rpc.result_len]);
        if (profiled) {
            var measured: rpc.Metrics = .{ .staging_mode = if (self.fault == .profile_mode) .full else mode, .submitted_records = measured_records, .completed_records = measured_records, .descriptor_writes = if (action == .run_plan) 0 else 7, .mmio_writes = 17, .mmio_reads = 60, .poll_reads = 2 };
            measured.opcodes[4] = .{ .count = measured_records, .cycles = result.cycles };
            try rpc.encodeMetrics(measured, bytes[rpc.result_len..][0..rpc.metrics_len]);
            if (self.fault == .profile_reserved) rpc.put32(bytes, rpc.result_len + 12, 1);
        }
        if (action == .install_plan) {
            rpc.put64(bytes, rpc.result_len, if (self.fault == .plan_zero_id) 0 else self.plan_installs);
            rpc.put32(bytes, rpc.result_len + 8, h.record_count);
            rpc.put32(bytes, rpc.result_len + 12, h.token_count + @intFromBool(self.fault == .plan_shape));
        }
        if (action == .execute_cached) rpc.put64(bytes, rpc.result_len + rpc.metrics_len, if (self.fault == .cache_zero_generation) 0 else self.cache_generation - @intFromBool(self.fault == .cache_stale_generation));
        return .{ .payload = bytes, .timing = .{ .device_rpc_ns = 17 } };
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

test "transport cache reconstructs exact canonical records and relocations across shape changes" {
    var link: MockLink = .{};
    defer link.deinit();
    var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
    defer bridge.deinit();
    bridge.staging_mode = .dirty;
    bridge.transport_cache = true;
    const asset = try bridge.install(&([_]u8{0} ** 256), 3);
    const start = rpc.header_len + rpc.profile_options_len;
    for (0..6) |i| {
        const record = testDma(4, 1, asset.address + (if (i == 1) @as(u64, 64) else 0), 64);
        const two = record ++ testDma(4, 2, asset.address + 128, 64);
        const records: []const u8 = if (i == 3) &two else &record;
        const expected = try bridge.prepare(records, @intCast(i), 1);
        defer std.testing.allocator.free(expected);
        try bridge.execute(records, @intCast(i), 1);
        try std.testing.expectEqualSlices(u8, expected[start..], link.cached_body.items);
        const options = try rpc.decodeCacheOptions(link.last.items[start..][0..rpc.cache_options_len]);
        try std.testing.expectEqual(if (i == 1 or i == 2 or i == 5) rpc.CacheKind.delta else .full, options.kind);
        if (i == 2) try std.testing.expectEqual(@as(u32, 1), options.patch_count); // Clears a prior nonzero relocation offset.
        if (i == 5) try std.testing.expectEqual(@as(u32, 0), options.patch_count);
        try std.testing.expectEqual(i + 1, bridge.cache_generation);
    }
    try std.testing.expectEqual(@as(u64, 3), bridge.metrics.cache_full_requests);
    try std.testing.expectEqual(@as(u64, 3), bridge.metrics.cache_delta_requests);
    bridge.transport_cache = false;
    const record = testDma(4, 1, asset.address, 64);
    try bridge.execute(&record, 6, 1);
    try std.testing.expect(bridge.cached_payload == null and bridge.cache_generation == 0);
    bridge.transport_cache = true;
    try bridge.execute(&record, 7, 1);
    try std.testing.expectEqual(rpc.CacheKind.full, (try rpc.decodeCacheOptions(link.last.items[start..][0..rpc.cache_options_len])).kind);
    try bridge.close();
    try std.testing.expect(bridge.cached_payload == null and bridge.cache_generation == 0);
}

test "cached execution failures never publish a local base or retry an uncertain request" {
    for ([_]MockLink.Fault{ .execute_lost, .execute_status, .cache_zero_generation, .cache_stale_generation, .profile_reserved }) |fault| {
        var link: MockLink = .{};
        defer link.deinit();
        var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
        defer bridge.deinit();
        bridge.staging_mode = .dirty;
        bridge.transport_cache = true;
        const asset = try bridge.install(&([_]u8{0} ** 128), 3);
        const record = testDma(4, 1, asset.address, 64);
        try bridge.execute(&record, 0, 1);
        link.fault = fault;
        const expected = switch (fault) {
            .execute_lost => error.ConnectionLost,
            .execute_status => error.RemoteExecutionFailed,
            .profile_reserved => error.InvalidReserved,
            else => error.InvalidCacheGeneration,
        };
        try std.testing.expectError(expected, bridge.execute(&record, 1, 1));
        try std.testing.expect(bridge.poisoned and bridge.cached_payload == null and bridge.cache_generation == 0);
        try std.testing.expectEqual(@as(u32, 1), bridge.committed);
        const calls = link.rpc_calls;
        try std.testing.expectError(error.Poisoned, bridge.execute(&record, 1, 1));
        try std.testing.expectEqual(calls, link.rpc_calls);
    }
}

test "profiled execution preserves relocation framing and rejects invalid measurement replies" {
    for ([_]MockLink.Fault{ .none, .profile_mode, .profile_reserved }) |fault| {
        var link: MockLink = .{ .fault = fault };
        defer link.deinit();
        var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
        defer bridge.deinit();
        bridge.staging_mode = .dirty;
        const asset = try bridge.install(&([_]u8{0} ** 128), 3);
        const record = testDma(4, 1, asset.address, 128);
        if (fault == .none) {
            try bridge.execute(&record, 0, 1);
            try std.testing.expectEqual(@as(u32, 1), bridge.committed);
            try std.testing.expectEqual(@as(u64, 7), bridge.last_device_metrics.?.descriptor_writes);
            try std.testing.expectEqual(@as(u64, 1), bridge.metrics.relocations);
            try std.testing.expectEqual(@as(u64, 17), bridge.metrics.execute_server_ns);
            try std.testing.expectEqual(@as(u64, rpc.header_len + rpc.profile_options_len + rpc.record_len + rpc.relocation_len), bridge.metrics.execute_bytes);
        } else {
            if (fault == .profile_mode) try std.testing.expectError(error.InvalidExecutionMetrics, bridge.execute(&record, 0, 1)) else try std.testing.expectError(error.InvalidReserved, bridge.execute(&record, 0, 1));
            try std.testing.expect(bridge.poisoned);
            try std.testing.expectEqual(@as(u32, 0), bridge.committed);
            const calls = link.rpc_calls;
            try std.testing.expectError(error.Poisoned, bridge.execute(&record, 0, 1));
            try std.testing.expectEqual(calls, link.rpc_calls);
        }
    }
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

test "bridge binds the complete multi-row projection weight span before device ownership" {
    var link: MockLink = .{};
    defer link.deinit();
    var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
    defer bridge.deinit();
    const asset = try bridge.install(&([_]u8{0} ** 18432), 1);
    var r: rpc.Record = @splat(0);
    r[0] = 0x10003;
    r[1] = 1;
    r[2] = (2048 << 16) | 1;
    r[4] = 2 << 17;
    r[10] = 64; // The token stride is unused for one token.
    r[11] = 32;
    r[18] = @truncate(asset.address);
    r[19] = @truncate(asset.address >> 32);
    var bytes: [rpc.record_len]u8 = undefined;
    try rpc.encodeRecord(r, &bytes);
    const prepared = try bridge.prepare(&bytes, 0, 1);
    defer std.testing.allocator.free(prepared);
    const header = try rpc.decodeHeader(prepared);
    try std.testing.expectEqual(@as(u32, 1), header.relocation_count);
    const relocated = try rpc.decodeRecord(prepared[rpc.header_len..][0..rpc.record_len]);
    try std.testing.expectEqual(@as(u32, 32), relocated[11]);
    try std.testing.expectEqual(@as(u32, 0), relocated[18]);
    try std.testing.expectEqual(@as(u32, 0), relocated[19]);
    const relocation = try rpc.decodeRelocation(prepared[rpc.header_len + rpc.record_len ..][0..rpc.relocation_len]);
    try std.testing.expectEqual(@as(u64, 1), relocation.range.handle);
    try std.testing.expectEqual(@as(u64, 0), relocation.range.offset);
    try std.testing.expectEqual(@as(u64, 18432), relocation.range.nbytes);
    r[11] = 48;
    try rpc.encodeRecord(r, &bytes);
    try std.testing.expectError(error.UnboundAsset, bridge.prepare(&bytes, 0, 1));
    r[11] = 32;
    r[18] = @truncate(asset.address + 64);
    r[19] = @truncate((asset.address + 64) >> 32);
    try rpc.encodeRecord(r, &bytes);
    try std.testing.expectError(error.UnboundAsset, bridge.prepare(&bytes, 0, 1));
    try std.testing.expectEqual(@as(u32, 0), link.rpc_calls);
    try std.testing.expectEqual(@as(u64, 0), bridge.session);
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
    r[11] = 16;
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

test "resident bridge installs once and repeats only bounded run parameters" {
    var link: MockLink = .{};
    defer link.deinit();
    var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
    defer bridge.deinit();
    bridge.resident_plans = true;
    try std.testing.expect(bridge.callbacks().install_plan != null and bridge.callbacks().run_plan != null);
    var data: [64]u8 = @splat(0);
    const a = try bridge.install(&data, 2);
    var records: [rpc.record_len * 2]u8 = undefined;
    @memcpy(records[0..rpc.record_len], &testDma(4, 1, a.address, 64));
    @memcpy(records[rpc.record_len..], &testDma(5, 2, a.address, 64));
    try bridge.installPlan(123, &records, 1);
    const install_bytes = bridge.metrics.plan_install_bytes;
    const relocations = bridge.metrics.relocations;
    try std.testing.expectEqual(@as(u32, 1), link.plan_installs);
    for (0..3) |position| try bridge.runPlan(123, &.{@intCast(position + 19)}, @intCast(position));
    try std.testing.expectEqual(@as(u32, 3), bridge.committed);
    try std.testing.expectEqual(@as(u32, 3), link.plan_runs);
    try std.testing.expectEqual(@as(u32, 0), link.executes);
    try std.testing.expectEqual(@as(usize, 112), link.last.items.len);
    try std.testing.expectEqual(@as(u64, 3 * 112), bridge.metrics.execute_bytes);
    try std.testing.expectEqual(install_bytes, bridge.metrics.plan_install_bytes);
    try std.testing.expectEqual(relocations, bridge.metrics.relocations);
    try std.testing.expectEqual(rpc.StagingMode.resident, bridge.last_device_metrics.?.staging_mode);
    try std.testing.expectEqual(@as(u64, 0), bridge.last_device_metrics.?.descriptor_writes);
    try std.testing.expectEqual(@as(u64, 3 * 0x10000007b), bridge.device_cycles);
    try bridge.close();
    try std.testing.expectEqual(@as(u64, 0), bridge.plans[0].template_id);
}

test "resident bridge rejects malformed install and execution replies without committing" {
    for ([_]MockLink.Fault{ .plan_zero_id, .plan_shape, .execute_lost, .execute_status, .profile_mode, .profile_reserved }) |fault| {
        var link: MockLink = .{};
        defer link.deinit();
        var bridge = Bridge(MockLink).init(std.testing.allocator, &link);
        defer bridge.deinit();
        var data: [64]u8 = @splat(0);
        const a = try bridge.install(&data, 2);
        const record = testDma(4, 1, a.address, 64);
        if (fault == .plan_zero_id or fault == .plan_shape) {
            link.fault = fault;
            try std.testing.expectError(error.InvalidPlanReply, bridge.installPlan(1, &record, 1));
        } else {
            try bridge.installPlan(1, &record, 1);
            link.fault = fault;
            try std.testing.expect(if (bridge.runPlan(1, &.{17}, 0)) |_| false else |_| true);
        }
        try std.testing.expect(bridge.poisoned);
        try std.testing.expectEqual(@as(u32, 0), bridge.committed);
    }
}
