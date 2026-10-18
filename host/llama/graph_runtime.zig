//! Private append-only graph executor. A graph miss proves the whole program;
//! a hit checks only live inputs before using the already installed session.
const std = @import("std");
const c = @import("c");
const shared = @import("shared");
const backend = @import("backend");
const lower = @import("graph_lower.zig");
const plans = @import("graph_plan.zig");
const clock = shared.timing;

pub const Runtime = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: *backend.Device,
    metadata: shared.engine.model_spec.GgufMetadata,
    capacity: u32,
    cache: plans.Cache,
    capture: *c.struct_penzai_graph_capture,
    session: ?*backend.GraphSession = null,
    failure: ?anyerror = null,
    requests: u64 = 0,
    cpu_eval_nodes: u64 = 0,
    install_ns: u64 = 0,
    validation_ns: u64 = 0,
    execute_ns: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, device: *backend.Device, model: *const c.llama_model, capacity: u32, buffers: backend.engine.runner.Buffers) !Runtime {
        const metadata = try @import("graph_model.zig").metadata(model);
        return .{
            .allocator = allocator,
            .io = io,
            .device = device,
            .metadata = metadata,
            .capacity = capacity,
            .cache = plans.Cache.init(allocator, buffers),
            .capture = c.penzai_graph_capture_create(4 * 1024 * 1024) orelse return error.OutOfMemory,
        };
    }

    /// Destroy the llama context first: its callback borrows this object's address.
    pub fn deinit(self: *Runtime) void {
        if (self.session) |session| session.destroy();
        self.cache.deinit();
        c.penzai_graph_capture_free(self.capture);
    }

    pub fn contextParams(self: *Runtime, params: *c.llama_context_params) void {
        params.cb_eval = &countCpuEvaluation;
        params.cb_eval_user_data = self;
    }

    pub fn attach(self: *Runtime, ctx: *c.llama_context) !void {
        if (!c.penzai_llama_set_graph_executor(ctx, self.capacity, &execute, self)) return error.GraphAttachFailed;
    }

    pub fn report(self: *const Runtime, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("graph_runtime schema=1 requests={d} plan_hits={d} plan_misses={d} structural_validations={d} cpu_eval_nodes={d} install_ns={d} validation_ns={d} execute_ns={d} failure={s}\n", .{
            self.requests,                                       self.cache.stats.hits, self.cache.stats.misses, self.cache.stats.structural_validations,
            self.cpu_eval_nodes,                                 self.install_ns,       self.validation_ns,      self.execute_ns,
            if (self.failure) |err| @errorName(err) else "none",
        });
    }

    fn countCpuEvaluation(_: ?*c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
        const self: *Runtime = @ptrCast(@alignCast(user_data.?));
        if (ask) self.cpu_eval_nodes += 1;
        return true;
    }

    fn execute(user_data: ?*anyopaque, raw: [*c]const c.struct_penzai_graph_request, result: [*c]c.struct_penzai_graph_result) callconv(.c) i32 {
        const self: *Runtime = @ptrCast(@alignCast(user_data.?));
        if (self.failure != null) return -1;
        self.executeRequest(raw, result) catch |err| {
            self.failure = err;
            std.debug.print("graph executor failed: {s}\n", .{@errorName(err)});
            return -1;
        };
        return 0;
    }

    fn executeRequest(self: *Runtime, raw: [*c]const c.struct_penzai_graph_request, output: [*c]c.struct_penzai_graph_result) !void {
        if (raw == null or output == null or raw.*.struct_size != @sizeOf(c.struct_penzai_graph_request) or
            raw.*.reserved != 0 or raw.*.token_count == 0 or raw.*.token_count > 8 or raw.*.graph == null or
            raw.*.tokens == null or raw.*.positions == null or raw.*.capacity_tokens != self.capacity)
            return error.InvalidGraphRequest;
        const value = raw.*;
        const emit = value.output_index != std.math.maxInt(u32);
        if (emit and value.output_index != value.token_count - 1) return error.InvalidGraphRequest;
        var tokens: [8]u32 = undefined;
        for (0..value.token_count) |index| {
            tokens[index] = std.math.cast(u32, value.tokens[index]) orelse return error.InvalidGraphRequest;
            if (value.positions[index] < 0 or @as(u64, @intCast(value.positions[index])) != @as(u64, value.first_position) + index)
                return error.InvalidGraphRequest;
        }
        const request: lower.Request = .{
            .tokens = tokens[0..value.token_count],
            .first_position = value.first_position,
            .capacity_tokens = value.capacity_tokens,
            .metadata = self.metadata,
            .emit = emit,
        };
        const key: plans.Key = .{ .generation = value.generation, .graph_identity = @intFromPtr(value.graph) };
        const validation_start = clock.nowNs(self.io);
        const plan = (try self.cache.probe(key, request)) orelse blk: {
            c.penzai_graph_capture_reset(self.capture);
            const count = c.ggml_graph_n_nodes(value.graph);
            if (count <= 0) return error.InvalidGraph;
            for (0..@intCast(count)) |index| {
                _ = c.penzai_graph_capture_eval(c.ggml_graph_node(value.graph, @intCast(index)), true, self.capture);
            }
            if (!c.penzai_graph_capture_ok(self.capture)) return error.GraphCaptureFailed;
            const graph: lower.Graph = .{
                .tensors = c.penzai_graph_capture_tensors(self.capture)[0..c.penzai_graph_capture_tensor_count(self.capture)],
                .schedule = c.penzai_graph_capture_schedule(self.capture)[0..c.penzai_graph_capture_schedule_count(self.capture)],
                .inputs = c.penzai_graph_capture_inputs(self.capture)[0..c.penzai_graph_capture_input_count(self.capture)],
            };
            break :blk try self.cache.install(key, graph, request);
        };
        self.validation_ns += clock.elapsed(validation_start, clock.nowNs(self.io));
        if (self.session == null) {
            const install_start = clock.nowNs(self.io);
            self.session = try self.device.installGraph(plan.sources, plan.program, self.capacity);
            self.install_ns += clock.elapsed(install_start, clock.nowNs(self.io));
        }
        const execution_start = clock.nowNs(self.io);
        const result = try self.session.?.execute(request.tokens, request.first_position, emit);
        self.execute_ns += clock.elapsed(execution_start, clock.nowNs(self.io));
        if (result.committed_tokens != @as(u64, value.first_position) + value.token_count or (result.token != null) != emit)
            return error.InvalidGraphResult;
        output.* = .{
            .struct_size = @sizeOf(c.struct_penzai_graph_result),
            .committed_tokens = result.committed_tokens,
            .flags = if (emit) c.PENZAI_GRAPH_RESULT_HAS_WINNER else 0,
            .token = if (result.token) |token| @intCast(token) else c.LLAMA_TOKEN_NULL,
            .winning_logit = result.winning_logit,
        };
        self.requests += 1;
        if (self.cpu_eval_nodes != 0) return error.UnexpectedCpuComputation;
    }
};
