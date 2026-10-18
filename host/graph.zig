//! Experimental, CPU-shadowed graph frontend. This deliberately does not claim
//! to be a general GGML backend: every request is validated as a complete graph
//! before the existing winner-only device session may execute it.
const std = @import("std");
const c = @import("c");
const cli = @import("cli/args.zig");
const backend = @import("backend");
const shared = @import("shared");
const link_mod = @import("link");
const lower = @import("llama/graph_lower.zig");

const Mode = enum { capture, board };
const Layout = enum { default, relocated };

pub fn main(init: std.process.Init) !void {
    var buffer: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    run(init, &out.interface) catch |err| {
        try out.interface.print("graph_check=failed error={s}\n", .{@errorName(err)});
        try out.interface.flush();
        std.process.exit(1);
    };
    try out.interface.flush();
}

fn quietLog(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(.c) void {}

fn captured(handle: *const c.struct_penzai_graph_capture) !lower.Graph {
    if (!c.penzai_graph_capture_ok(handle)) {
        std.debug.print("capture: {s}\n", .{c.penzai_graph_capture_error(handle)});
        return error.GraphCaptureFailed;
    }
    return .{
        .tensors = c.penzai_graph_capture_tensors(handle)[0..c.penzai_graph_capture_tensor_count(handle)],
        .schedule = c.penzai_graph_capture_schedule(handle)[0..c.penzai_graph_capture_schedule_count(handle)],
        .inputs = c.penzai_graph_capture_inputs(handle)[0..c.penzai_graph_capture_input_count(handle)],
    };
}

fn sameBindings(a: backend.engine.model.ModelSources, b: backend.engine.model.ModelSources) !void {
    if (a.weight_format != b.weight_format or
        !std.meta.eql(a.embedding, b.embedding) or !std.meta.eql(a.lm_head, b.lm_head) or
        !std.meta.eql(a.output_norm, b.output_norm) or a.layers.len != b.layers.len)
        return error.BindingChanged;
    for (a.layers, b.layers) |left, right| {
        if (!std.meta.eql(left, right)) return error.BindingChanged;
    }
}

fn sameState(a: lower.Lowered, b: lower.Lowered) !void {
    // This diagnostic exclusively owns the CPU context and only appends.
    // Its state buffers cannot be reset, replaced or reassigned between tiles.
    if (!std.meta.eql(a.cache_bindings, b.cache_bindings)) return error.KvBindingChanged;
}

fn run(init: std.process.Init, writer: *std.Io.Writer) !void {
    var iterator = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer iterator.deinit();
    _ = iterator.next();
    const mode_text = iterator.next() orelse "--help";
    if (std.mem.eql(u8, mode_text, "--help")) {
        try writer.writeAll("usage: penzai-graph capture|board default|relocated [verify logits options]\n" ++
            "Example: penzai-graph capture default -m MODEL --raw-prompt --prompt-tokens 8 --context 128 --batch 8 --ubatch 8 --max-tokens 8\n" ++
            "Experimental contract: Bonsai 1.7B Q1/Q2_0_g64 and 4B Q1, raw tokens, one causal sequence, last-token output; CPU shadows every request.\n");
        return;
    }
    const mode = std.meta.stringToEnum(Mode, mode_text) orelse return error.InvalidMode;
    const layout = std.meta.stringToEnum(Layout, iterator.next() orelse return error.MissingLayout) orelse return error.InvalidLayout;
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(init.gpa);
    try args.appendSlice(init.gpa, &.{ "verify", "logits" });
    while (iterator.next()) |arg| try args.append(init.gpa, arg);
    const parsed = try cli.parse(args.items);
    const options = parsed.verify_logits;
    if (!options.raw_prompt or options.thinking or options.batch == 0 or options.batch > 8 or
        options.ubatch < options.batch or options.max_tokens == 0 or options.metrics == .full)
        return error.UnsupportedRequest;
    const buffers: backend.engine.runner.Buffers = switch (layout) {
        .default => .{},
        .relocated => .{
            .attention_norm = .{ .block_base = 256 },
            .attention_output = .{ .block_base = 384 },
            .ffn_norm = .{ .block_base = 384 },
            .ffn_intermediate = .{ .block_base = 0 },
            .final_norm = .{ .block_base = 128 },
        },
    };
    c.llama_backend_init();
    defer c.llama_backend_free();
    c.llama_log_set(quietLog, null);
    var model_params = c.llama_model_default_params();
    model_params.n_gpu_layers = 0;
    // The graph's leaves must expose canonical GGML weight bytes for packing.
    model_params.use_extra_bufts = false;
    const path = try init.gpa.dupeZ(u8, options.model.?);
    defer init.gpa.free(path);
    const model = c.llama_model_load_from_file(path, model_params) orelse return error.ModelLoadFailed;
    defer c.llama_model_free(model);
    const model_metadata = try @import("llama/graph_model.zig").metadata(model);
    const vocab = c.llama_model_get_vocab(model) orelse return error.InvalidModel;
    const capture = c.penzai_graph_capture_create(4 * 1024 * 1024) orelse return error.OutOfMemory;
    defer c.penzai_graph_capture_free(capture);
    var params = c.llama_context_default_params();
    params.n_ctx = options.context;
    params.n_batch = options.batch;
    params.n_ubatch = options.batch;
    params.n_seq_max = 1;
    params.n_threads = 1;
    params.n_threads_batch = 1;
    params.flash_attn_type = c.LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.op_offload = false;
    params.cb_eval = c.penzai_graph_capture_eval;
    params.cb_eval_user_data = capture;
    const ctx = c.llama_init_from_model(model, params) orelse return error.ContextInitFailed;
    defer c.llama_free(ctx);

    const needed_raw = c.llama_tokenize(vocab, options.prompt.ptr, @intCast(options.prompt.len), null, 0, true, false);
    if (needed_raw >= 0) return error.TokenizeFailed;
    const needed: usize = @intCast(-needed_raw);
    const prompt_len = options.prompt_tokens orelse @as(u32, @intCast(needed));
    if (prompt_len == 0 or @as(u64, prompt_len) + options.max_tokens > options.context) return error.UnsupportedRequest;
    const tokens = try init.gpa.alloc(i32, @max(needed, prompt_len) + options.max_tokens);
    defer init.gpa.free(tokens);
    if (c.llama_tokenize(vocab, options.prompt.ptr, @intCast(options.prompt.len), tokens.ptr, @intCast(needed), true, false) != needed_raw * -1)
        return error.TokenizeFailed;
    if (prompt_len > needed) {
        const repeat_start: usize = if (needed > 1) 1 else 0;
        for (needed..prompt_len) |i| tokens[i] = tokens[repeat_start + (i - needed) % (needed - repeat_start)];
    }

    var link: ?link_mod.TcpLink = null;
    defer if (link) |*value| value.deinit();
    var device: ?*backend.Device = null;
    defer if (device) |value| value.destroy();
    var session: ?*backend.GraphSession = null;
    defer if (session) |value| value.destroy();
    var installed: ?lower.Lowered = null;
    defer if (installed) |*value| value.deinit(init.gpa);
    var position: u32 = 0;
    var generated: u32 = 0;
    var requests: u32 = 0;
    var mutations: u32 = 0;
    var max_diff: f32 = 0;
    while (generated < options.max_tokens) {
        const count = if (position < prompt_len) @min(options.batch, prompt_len - position) else 1;
        const input = tokens[position..][0..count];
        var batch = c.llama_batch_init(@intCast(count), 0, 1);
        defer c.llama_batch_free(batch);
        batch.n_tokens = @intCast(count);
        for (input, 0..) |token, i| {
            batch.token[i] = token;
            batch.pos[i] = @intCast(position + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = @intFromBool(i + 1 == count);
        }
        c.penzai_graph_capture_reset(capture);
        if (c.llama_decode(ctx, batch) != 0) return error.DecodeFailed;
        c.llama_synchronize(ctx);
        const graph = try captured(capture);
        var request_tokens: [8]u32 = undefined;
        for (input, request_tokens[0..count]) |token, *dest| dest.* = @intCast(token);
        const request: lower.Request = .{
            .tokens = request_tokens[0..count],
            .first_position = position,
            // The matcher separately validates llama's padded KV allocation.
            .capacity_tokens = options.context,
            .metadata = model_metadata,
        };
        var derived = try lower.lower(init.gpa, graph, request, buffers);
        var keep = false;
        defer if (!keep) derived.deinit(init.gpa);
        const oracle = try backend.engine.runner.qwen3WithBuffers(try shared.engine.model_spec.matchGgufMetadata(model_metadata), buffers);
        if (!std.mem.eql(u32, oracle.slice(), derived.program.slice())) return error.ProgramMismatch;
        if (installed) |previous| {
            try sameBindings(previous.sources, derived.sources);
            try sameState(previous, derived);
            if (!std.mem.eql(u32, previous.program.slice(), derived.program.slice())) return error.ProgramChanged;
        } else {
            installed = derived;
            keep = true;
            if (mode == .board) {
                link = try link_mod.TcpLink.connect(init.gpa, init.io, .{ .host = options.endpoint.host, .port = options.endpoint.port });
                device = try backend.Device.create(init.gpa, link_mod.Client.init(&link.?));
                try device.?.setMetricsLevel(@enumFromInt(@intFromEnum(options.metrics)));
                session = try device.?.installGraph(derived.sources, derived.program, options.context);
            }
        }
        if (requests == 0 or (count == 1 and position == prompt_len))
            mutations += try mutationChecks(init.gpa, graph, request, buffers);
        const logits = c.llama_get_logits_ith(ctx, -1);
        if (logits == null) return error.MissingLogits;
        var winner: u32 = 0;
        for (0..model_metadata.vocabulary_size) |i| {
            if (logits[i] > logits[winner]) winner = @intCast(i);
        }
        var result: ?backend.GraphResult = null;
        var mismatch = false;
        if (session) |value| {
            result = try value.execute(request_tokens[0..count], position, true);
            const diff = @abs(logits[winner] - result.?.winning_logit);
            max_diff = @max(diff, max_diff);
            mismatch = result.?.token != winner or !std.math.isFinite(diff) or diff > options.tolerance;
        }
        try writer.print("graph_request schema=1 position={d} tokens={d} nodes={d} tensors={d} words={d} format={s} cpu_token={d} cpu_bits=0x{X:0>8}", .{
            position, count, graph.schedule.len, graph.tensors.len, derived.program.len, @tagName(derived.sources.weight_format), winner, @as(u32, @bitCast(logits[winner])),
        });
        if (result) |value| try writer.print(" device_token={d} device_bits=0x{X:0>8} cycles={d}", .{ value.token.?, @as(u32, @bitCast(value.winning_logit)), value.device_cycles });
        try writer.writeByte('\n');
        try writer.flush();
        if (mismatch) return error.LogitMismatch;
        requests += 1;
        position += count;
        if (position >= prompt_len) {
            tokens[position] = @intCast(winner);
            generated += 1;
        }
    }
    try writer.print("graph_check=ok mode={s} layout={s} requests={d} generated={d} mutations_rejected={d} max_winner_abs_diff={d:.6}\n", .{
        @tagName(mode), @tagName(layout), requests, generated, mutations, max_diff,
    });
}

fn mutationChecks(allocator: std.mem.Allocator, graph: lower.Graph, request: lower.Request, buffers: backend.engine.runner.Buffers) !u32 {
    const tensors = try allocator.dupe(c.struct_penzai_graph_tensor, graph.tensors);
    defer allocator.free(tensors);
    const inputs = try allocator.dupe(u8, graph.inputs);
    defer allocator.free(inputs);
    const schedule = try allocator.alloc(u32, graph.schedule.len + 1);
    defer allocator.free(schedule);
    @memcpy(schedule[0..graph.schedule.len], graph.schedule);
    var mutated = graph;
    mutated.tensors = tensors;
    mutated.inputs = inputs;
    mutated.schedule = schedule[0..graph.schedule.len];
    // Tensor names are diagnostics, never an acceptance criterion.
    for (tensors) |*tensor| @memset(&tensor.name, 0);
    var unnamed = try lower.lower(allocator, mutated, request, buffers);
    unnamed.deinit(allocator);
    @memcpy(tensors, graph.tensors);
    var rejected: u32 = 0;
    for ([_]c_int{ c.GGML_OP_RMS_NORM, c.GGML_OP_ROPE, c.GGML_OP_FLASH_ATTN_EXT, c.GGML_OP_GLU }) |op| {
        const id = try findOp(graph, op);
        // RoPE's first word is unused; mutate its frequency scale instead.
        tensors[id].op_params[if (op == c.GGML_OP_ROPE) 24 else 0] ^= 1;
        try expectRejected(allocator, mutated, request, buffers, "operation parameter");
        tensors[id] = graph.tensors[id];
        rejected += 1;
    }
    for ([_]c_int{ c.GGML_OP_MUL_MAT, c.GGML_OP_ADD }) |op| {
        const id = try findOp(graph, op);
        tensors[id].src[1] = tensors[id].src[0];
        try expectRejected(allocator, mutated, request, buffers, "dataflow edge");
        tensors[id] = graph.tensors[id];
        rejected += 1;
    }
    const view = try findOp(graph, c.GGML_OP_VIEW);
    tensors[view].nb[1] += 4;
    try expectRejected(allocator, mutated, request, buffers, "view stride");
    tensors[view] = graph.tensors[view];
    rejected += 1;
    const add = try findOp(graph, c.GGML_OP_ADD);
    tensors[add].op = c.GGML_OP_SUB;
    try expectRejected(allocator, mutated, request, buffers, "unsupported computation");
    tensors[add] = graph.tensors[add];
    rejected += 1;
    const matrix = try findOp(graph, c.GGML_OP_MUL_MAT);
    tensors[matrix].ne[0] -= 1;
    try expectRejected(allocator, mutated, request, buffers, "result shape");
    tensors[matrix] = graph.tensors[matrix];
    rejected += 1;
    const weight = tensors[matrix].src[0];
    const original_weight = graph.tensors[weight];
    const group: u64 = switch (original_weight.type) {
        c.GGML_TYPE_Q1_0 => 128,
        c.GGML_TYPE_Q2_0 => 64,
        else => return error.MissingLowBitWeight,
    };
    tensors[weight].nb[0] = 17;
    try expectExactRejection(allocator, mutated, request, buffers, "quantized block stride", error.InvalidGraphLayout);
    tensors[weight] = original_weight;
    // Q2_0_g64 uses 64 values per block; the legacy 32-value row layout
    // cannot be silently accepted under the same graph type tag.
    tensors[weight].nb[1] = @as(u64, @intCast(original_weight.ne[0])) / (group / 2) * 18;
    try expectExactRejection(allocator, mutated, request, buffers, "quantized block grouping", error.InvalidGraphLayout);
    tensors[weight] = original_weight;
    tensors[weight].data_size -= 1;
    try expectExactRejection(allocator, mutated, request, buffers, "truncated weight bytes", error.InvalidGraphLayout);
    tensors[weight] = original_weight;
    tensors[weight].data_size += 18;
    try expectExactRejection(allocator, mutated, request, buffers, "oversized weight bytes", error.InvalidGraphLayout);
    tensors[weight] = original_weight;
    rejected += 4;
    {
        // Give the opposite quantization a completely valid physical layout
        // and owned backing. Rejection must prove uniform model format, not
        // merely catch malformed strides or an insufficient byte span.
        const other_group: u64 = if (group == 128) 64 else 128;
        const row = @as(u64, @intCast(original_weight.ne[0])) / other_group * 18;
        const bytes = row * @as(u64, @intCast(original_weight.ne[1]));
        const backing = try allocator.alloc(u8, @intCast(bytes));
        defer allocator.free(backing);
        @memset(backing, 0);
        tensors[weight].type = if (group == 128) c.GGML_TYPE_Q2_0 else c.GGML_TYPE_Q1_0;
        tensors[weight].nb = .{ 18, row, bytes, bytes };
        tensors[weight].data = backing.ptr;
        tensors[weight].data_size = bytes;
        try expectExactRejection(allocator, mutated, request, buffers, "mixed Q1/Q2 weights", error.MixedWeightFormat);
        tensors[weight] = original_weight;
        rejected += 1;
    }
    const write = try findOp(graph, c.GGML_OP_SET_ROWS);
    const write_index = std.mem.indexOfScalar(u32, graph.schedule, @intCast(write)) orelse return error.MissingEffect;
    @memcpy(schedule[write_index .. graph.schedule.len - 1], graph.schedule[write_index + 1 ..]);
    mutated.schedule = schedule[0 .. graph.schedule.len - 1];
    try expectRejected(allocator, mutated, request, buffers, "missing KV write");
    // Move a state write just past its attention consumer. Keep the final
    // logits node last so this specifically checks state-effect ordering.
    const attention = try findOp(graph, c.GGML_OP_FLASH_ATTN_EXT);
    const attention_index = std.mem.indexOfScalar(u32, graph.schedule, @intCast(attention)).?;
    @memcpy(schedule[write_index..attention_index], graph.schedule[write_index + 1 .. attention_index + 1]);
    schedule[attention_index] = @intCast(write);
    @memcpy(schedule[attention_index + 1 .. graph.schedule.len], graph.schedule[attention_index + 1 ..]);
    mutated.schedule = schedule[0..graph.schedule.len];
    try expectRejected(allocator, mutated, request, buffers, "late KV write");
    @memcpy(schedule[0..graph.schedule.len], graph.schedule);
    schedule[graph.schedule.len] = @intCast(write);
    mutated.schedule = schedule;
    try expectRejected(allocator, mutated, request, buffers, "duplicate effect");
    mutated.schedule = schedule[0..graph.schedule.len];
    rejected += 3;
    const destination = tensors[write].src[2];
    const other_write = blk: {
        for (graph.schedule) |id| {
            if (id != write and tensors[id].op == c.GGML_OP_SET_ROWS) break :blk id;
        }
        return error.MissingEffect;
    };
    const other_destination = tensors[other_write].src[2];
    tensors[write].src[2] = other_destination;
    try expectRejected(allocator, mutated, request, buffers, "wrong cache destination");
    tensors[write] = graph.tensors[write];
    tensors[view].view_offset += 4;
    try expectRejected(allocator, mutated, request, buffers, "view offset");
    tensors[view] = graph.tensors[view];
    tensors[attention].src[4] = tensors[attention].src[0];
    try expectRejected(allocator, mutated, request, buffers, "attention sink");
    tensors[attention] = graph.tensors[attention];
    rejected += 3;
    // Independently cover tokens, positions, K/V indices, mask and output row.
    for (tensors) |tensor| {
        if (tensor.input_size == 0) continue;
        const offset = tensor.input_offset;
        inputs[offset] ^= 1;
        try expectRejected(allocator, mutated, request, buffers, "runtime input");
        inputs[offset] = graph.inputs[offset];
        rejected += 1;
    }
    {
        // A validly ordered extra computation must not silently disappear.
        const extended = try allocator.alloc(c.struct_penzai_graph_tensor, tensors.len + 1);
        defer allocator.free(extended);
        @memcpy(extended[0..tensors.len], graph.tensors);
        const embedding = graph.schedule[0];
        extended[tensors.len] = graph.tensors[embedding];
        extended[tensors.len].identity += 1;
        extended[tensors.len].op = c.GGML_OP_SQR;
        extended[tensors.len].src = @splat(c.PENZAI_GRAPH_NO_TENSOR);
        extended[tensors.len].src[0] = embedding;
        schedule[0] = embedding;
        schedule[1] = @intCast(tensors.len);
        @memcpy(schedule[2..], graph.schedule[1..]);
        const extra: lower.Graph = .{ .tensors = extended, .schedule = schedule, .inputs = graph.inputs };
        if (lower.lower(allocator, extra, request, buffers)) |result| {
            var value = result;
            value.deinit(allocator);
            return error.ExtraComputationAccepted;
        } else |err| {
            if (err != error.UnconsumedGraphNode) return err;
        }
        @memcpy(schedule[0..graph.schedule.len], graph.schedule);
        rejected += 1;
    }
    // A consistent state-buffer reassignment is valid in isolation but must
    // fail continuity against the installed session's earlier graph.
    const first_data = tensors[destination].data;
    const second_data = tensors[other_destination].data;
    for (tensors) |*tensor| {
        if (tensor.data == first_data) tensor.data = second_data else if (tensor.data == second_data) tensor.data = first_data;
    }
    std.mem.swap(usize, &tensors[destination].identity, &tensors[other_destination].identity);
    var reassigned = try lower.lower(allocator, mutated, request, buffers);
    defer reassigned.deinit(allocator);
    var original = try lower.lower(allocator, graph, request, buffers);
    defer original.deinit(allocator);
    if (sameState(original, reassigned)) |_| return error.StateMutationAccepted else |err| {
        if (err != error.KvBindingChanged) return err;
    }
    rejected += 1;
    @memcpy(tensors, graph.tensors);
    // Equally shaped weights may change the computation. Binding must follow
    // those actual edges, even when the tensor names still describe old roles.
    const glu = try findOp(graph, c.GGML_OP_GLU);
    const gate = tensors[glu].src[0];
    const up = tensors[glu].src[1];
    const gate_weight = tensors[gate].src[0];
    tensors[gate].src[0] = tensors[up].src[0];
    tensors[up].src[0] = gate_weight;
    var swapped = try lower.lower(allocator, mutated, request, buffers);
    defer swapped.deinit(allocator);
    if (!std.meta.eql(original.sources.layers[0].gate, swapped.sources.layers[0].up) or
        !std.meta.eql(original.sources.layers[0].up, swapped.sources.layers[0].gate))
        return error.WeightBindingNotDerived;
    return rejected;
}

fn findOp(graph: lower.Graph, op: c_int) !usize {
    for (graph.schedule) |id| if (graph.tensors[id].op == op) return id;
    return error.MissingOperation;
}

fn expectRejected(allocator: std.mem.Allocator, graph: lower.Graph, request: lower.Request, buffers: backend.engine.runner.Buffers, label: []const u8) !void {
    if (lower.lower(allocator, graph, request, buffers)) |result| {
        var value = result;
        value.deinit(allocator);
        std.debug.print("mutation accepted: {s}\n", .{label});
        return error.MutationAccepted;
    } else |err| {
        if (err == error.OutOfMemory) return err;
    }
}

fn expectExactRejection(allocator: std.mem.Allocator, graph: lower.Graph, request: lower.Request, buffers: backend.engine.runner.Buffers, label: []const u8, expected: anyerror) !void {
    if (lower.lower(allocator, graph, request, buffers)) |result| {
        var value = result;
        value.deinit(allocator);
        std.debug.print("mutation accepted: {s}\n", .{label});
        return error.MutationAccepted;
    } else |err| {
        if (err != expected) {
            std.debug.print("mutation {s}: expected {s}, received {s}\n", .{ label, @errorName(expected), @errorName(err) });
            return err;
        }
    }
}
