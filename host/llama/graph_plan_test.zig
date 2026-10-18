//! Offline integration test of the real pre-compute hook and reusable plans.
//! No device or CPU graph execution: the callback validates the actual graph,
//! then supplies a deterministic winner. Pass a validated Q1 or Q2_0_g64 model.
const std = @import("std");
const c = @import("c");
const backend = @import("backend");
const shared = @import("shared");
const models = @import("graph_model.zig");
const lower = @import("graph_lower.zig");
const plans = @import("graph_plan.zig");

const Harness = struct {
    cache: plans.Cache,
    capture: *c.struct_penzai_graph_capture,
    metadata: shared.engine.model_spec.GgufMetadata,
    oracle: shared.engine.program.Program,
    failure: ?anyerror = null,
    requests: u32 = 0,
    cpu_nodes: u32 = 0,
    input_rejections: u32 = 0,
    weight_format: ?shared.engine.model_spec.WeightFormat = null,
    format_rejections: u32 = 0,

    fn cpuEval(_: ?*c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
        const self: *Harness = @ptrCast(@alignCast(user_data.?));
        if (ask) self.cpu_nodes += 1;
        return false;
    }

    fn execute(user_data: ?*anyopaque, raw: [*c]const c.struct_penzai_graph_request, output: [*c]c.struct_penzai_graph_result) callconv(.c) i32 {
        const self: *Harness = @ptrCast(@alignCast(user_data.?));
        self.executeRequest(raw.*, output) catch |err| {
            self.failure = err;
            std.debug.print("graph_plan_test rejected position={d} tokens={d} generation={d}: {s}\n", .{
                raw.*.first_position, raw.*.token_count, raw.*.generation, @errorName(err),
            });
            return -1;
        };
        return 0;
    }

    fn executeRequest(self: *Harness, raw: c.struct_penzai_graph_request, output: [*c]c.struct_penzai_graph_result) !void {
        if (self.failure != null or raw.token_count == 0 or raw.token_count > 8 or raw.capacity_tokens != 512)
            return error.InvalidHookRequest;
        var tokens: [8]u32 = undefined;
        for (0..raw.token_count) |i| tokens[i] = @intCast(raw.tokens[i]);
        const request: lower.Request = .{
            .tokens = tokens[0..raw.token_count],
            .first_position = raw.first_position,
            .capacity_tokens = raw.capacity_tokens,
            .metadata = self.metadata,
            .emit = raw.output_index != std.math.maxInt(u32),
        };
        const key: plans.Key = .{ .generation = raw.generation, .graph_identity = @intFromPtr(raw.graph) };
        const plan = (try self.cache.probe(key, request)) orelse blk: {
            c.penzai_graph_capture_reset(self.capture);
            const count = c.ggml_graph_n_nodes(raw.graph);
            if (count <= 0) return error.EmptyGraph;
            for (0..@intCast(count)) |i|
                _ = c.penzai_graph_capture_eval(c.ggml_graph_node(raw.graph, @intCast(i)), true, self.capture);
            if (!c.penzai_graph_capture_ok(self.capture)) return error.CaptureFailed;
            const graph: lower.Graph = .{
                .tensors = c.penzai_graph_capture_tensors(self.capture)[0..c.penzai_graph_capture_tensor_count(self.capture)],
                .schedule = c.penzai_graph_capture_schedule(self.capture)[0..c.penzai_graph_capture_schedule_count(self.capture)],
                .inputs = c.penzai_graph_capture_inputs(self.capture)[0..c.penzai_graph_capture_input_count(self.capture)],
            };
            const format = try graphWeightFormat(graph);
            if (self.weight_format) |previous| {
                if (format != previous) return error.GraphWeightFormatChanged;
            } else self.weight_format = format;
            break :blk try self.cache.install(key, graph, request);
        };
        if (!std.mem.eql(u32, plan.program.slice(), self.oracle.slice())) return error.ProgramMismatch;
        try sourceWeightFormat(plan.sources, self.weight_format.?);
        if (self.requests == 0) {
            // The operation program is identical for Q1 and Q2. Its identity
            // alone must never authorize a change to the installed format.
            var changed = plan.*;
            changed.sources.weight_format = switch (plan.sources.weight_format) {
                .q1_0 => .q2_0,
                .q2_0 => .q1_0,
            };
            if (plans.validateContinuity(plan, &changed)) |_| return error.FormatSwitchAccepted else |err| {
                if (err != error.WeightBindingsChanged) return err;
            }
            self.format_rejections += 1;
        }
        // Exercise the cached proof with actual populated input storage. The
        // trusted graph metadata stays unchanged; restore every byte promptly.
        if (raw.first_position == 8 or raw.first_position == 268) {
            for (plan.runtime_inputs) |binding| {
                if (binding.bytes == 0) continue;
                const byte: *u8 = @ptrFromInt(binding.address);
                byte.* ^= 1;
                const rejected = self.cache.probe(key, request);
                byte.* ^= 1;
                if (rejected) |_| return error.ChangedInputAccepted else |err| {
                    if (err != error.InvalidGraphInput) return err;
                }
                self.input_rejections += 1;
            }
            if (try self.cache.probe(key, request) == null) return error.PlanLostAfterInputRejection;
        }
        output.* = .{
            .struct_size = @sizeOf(c.struct_penzai_graph_result),
            .committed_tokens = raw.first_position + raw.token_count,
            .flags = if (request.emit) c.PENZAI_GRAPH_RESULT_HAS_WINNER else 0,
            .token = if (request.emit) 123 else c.LLAMA_TOKEN_NULL,
            .winning_logit = 1.25,
        };
        self.requests += 1;
    }
};

fn graphWeightFormat(graph: lower.Graph) !shared.engine.model_spec.WeightFormat {
    var selected: ?shared.engine.model_spec.WeightFormat = null;
    for (graph.tensors) |tensor| {
        const format: shared.engine.model_spec.WeightFormat = switch (tensor.type) {
            c.GGML_TYPE_Q1_0 => .q1_0,
            c.GGML_TYPE_Q2_0 => .q2_0,
            else => continue,
        };
        if (selected) |previous| {
            if (format != previous) return error.MixedGraphWeights;
        } else selected = format;
    }
    return selected orelse error.MissingGraphWeights;
}

fn sourceWeightFormat(sources: backend.engine.model.ModelSources, expected: shared.engine.model_spec.WeightFormat) !void {
    if (sources.weight_format != expected or sources.embedding.format != expected or
        (sources.lm_head orelse return error.MissingOutputWeight).format != expected)
        return error.IncorrectDerivedFormat;
    for (sources.layers) |layer| {
        inline for (std.meta.fields(backend.engine.model.LayerSources)) |field| {
            if (field.type == backend.engine.model.LowBitTensor and @field(layer, field.name).format != expected)
                return error.IncorrectDerivedFormat;
        }
    }
}

fn quietLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(.c) void {}

fn decode(ctx: *c.llama_context, first: u32, count: u32, emit: bool) !void {
    var batch = c.llama_batch_init(@intCast(count), 0, 1);
    defer c.llama_batch_free(batch);
    batch.n_tokens = @intCast(count);
    for (0..count) |i| {
        batch.token[i] = @intCast(123 + (first + i) % 17);
        batch.pos[i] = @intCast(first + i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = @intFromBool(emit and i + 1 == count);
    }
    if (c.llama_decode(ctx, batch) != 0) return error.DecodeFailed;
    var result: c.struct_penzai_graph_result = std.mem.zeroes(c.struct_penzai_graph_result);
    result.struct_size = @sizeOf(c.struct_penzai_graph_result);
    if (c.penzai_llama_get_graph_result(ctx, &result) != emit) return error.IncorrectOutputPolicy;
    if (emit and (result.token != 123 or result.committed_tokens != first + count or result.winning_logit != 1.25))
        return error.IncorrectWinner;
}

pub fn main(init: std.process.Init) !void {
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer args.deinit();
    _ = args.next();
    const path = try init.gpa.dupeZ(u8, args.next() orelse return error.MissingModel);
    defer init.gpa.free(path);
    c.llama_backend_init();
    defer c.llama_backend_free();
    c.llama_log_set(quietLog, null);
    var model_params = c.llama_model_default_params();
    var devices = [_]c.ggml_backend_dev_t{null};
    model_params.devices = &devices;
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    const model = c.llama_model_load_from_file(path.ptr, model_params) orelse return error.ModelLoadFailed;
    defer c.llama_model_free(model);
    const metadata = try models.metadata(model);
    const spec = try models.profile(metadata);
    const capture = c.penzai_graph_capture_create(4 * 1024 * 1024) orelse return error.OutOfMemory;
    defer c.penzai_graph_capture_free(capture);
    var harness: Harness = .{
        .cache = plans.Cache.init(init.gpa, .{}),
        .capture = capture,
        .metadata = metadata,
        .oracle = try backend.engine.runner.qwen3WithBuffers(spec, .{}),
    };
    defer harness.cache.deinit();
    var params = c.llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = 8;
    params.n_ubatch = 8;
    params.n_seq_max = 1;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.flash_attn_type = c.LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.op_offload = false;
    params.cb_eval = Harness.cpuEval;
    params.cb_eval_user_data = &harness;
    const ctx = c.llama_init_from_model(model, params) orelse return error.ContextInitFailed;
    defer c.llama_free(ctx);
    if (!c.penzai_llama_set_graph_executor(ctx, 512, Harness.execute, &harness)) return error.AttachFailed;
    for (0..33) |tile| try decode(ctx, @intCast(tile * 8), 8, false);
    try decode(ctx, 264, 3, true);
    try decode(ctx, 267, 1, true);
    try decode(ctx, 268, 1, true);
    if (harness.failure) |err| return err;
    if (harness.cpu_nodes != 0 or harness.requests != 36 or harness.input_rejections != 11 or harness.format_rejections != 1 or
        harness.cache.stats.structural_validations != 4 or harness.cache.stats.misses != 4 or
        harness.cache.stats.hits != 34) return error.UnexpectedPlanStatistics;
    // Two successful probes after restoring mutated inputs are included in hits.
    std.debug.print("graph_plan_test=ok model={s} format={s} words={d} requests={d} plan_hits={d} plan_misses={d} restored_input_hits=2 cpu_graph_execution={d} changed_inputs_rejected={d} format_switch_rejected={d} kv_boundary=ok\n", .{
        spec.name, @tagName(harness.weight_format.?), harness.oracle.len, harness.requests, harness.cache.stats.hits, harness.cache.stats.misses, harness.cpu_nodes, harness.input_rejections, harness.format_rejections,
    });
}
