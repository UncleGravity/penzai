//! Finite graph-to-program proof for the validated Bonsai model/weight pairs.
//!
//! Tensor names are diagnostic only. Regions are recognized through their
//! actual operands, layouts and parameters. The complete captured schedule,
//! including KV writes, must be accounted for before anything is installed.
//! This is deliberately not a general GGML backend: it translates one causal,
//! append-only token tile with a final-token output into the existing engine.
const std = @import("std");
const c = @import("c");
const shared = @import("shared");
const backend = @import("backend");
const model = backend.engine.model;
const contract = shared.engine.model_spec;
const program = shared.engine.program;
const profiles = @import("graph_model.zig");
const Tensor = c.struct_penzai_graph_tensor;
const absent = std.math.maxInt(u32);
const max_tensors = 4096;

pub const Graph = struct {
    tensors: []const Tensor,
    schedule: []const u32,
    inputs: []const u8,
};

pub const Request = struct {
    tokens: []const u32,
    first_position: u32,
    /// Logical session limit. The pinned CPU KV allocation rounds this up to
    /// 256 tokens; padded rows must remain masked and cannot become positions.
    capacity_tokens: u32,
    metadata: contract.GgufMetadata,
    /// Only the last token may be selected; intermediate prefill selects none.
    emit: bool = true,
};

/// Persistent CPU cache binding used to establish that successive captured
/// requests continue the same logical state. Graph-local tensor IDs are
/// intentionally excluded.
pub const CacheBinding = struct {
    identity: usize,
    data: usize,
    bytes: u64,
};

pub const LayerCacheBinding = struct { key: CacheBinding, value: CacheBinding };

pub const InputRole = enum { tokens, positions, key_indices, value_indices, mask, output_ids };

/// Live host input storage. The context owns these bytes. A caller may reuse
/// this binding only while its trusted graph/allocation generation is current.
pub const InputBinding = struct { identity: usize, address: usize, bytes: u64 };
pub const RuntimeInputs = [6]InputBinding;

pub const Lowered = struct {
    program: program.Program,
    /// Weight bytes and metadata strings remain borrowed from the caller's
    /// live model. Only the layer binding array is owned by this result.
    sources: model.ModelSources,
    layers: []model.LayerSources,
    /// Unused layer slots are zero so comparisons cover only initialized data.
    cache_bindings: [contract.max_layers]LayerCacheBinding,
    runtime_inputs: RuntimeInputs,

    pub fn deinit(self: *Lowered, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
        self.* = undefined;
    }
};

pub const Error = model.Error || program.Error || std.mem.Allocator.Error || error{
    UnsupportedGraph,
    InvalidGraph,
    InvalidGraphShape,
    InvalidGraphLayout,
    InvalidGraphParameters,
    InvalidGraphBinding,
    InvalidGraphInput,
    InvalidGraphSchedule,
    UnconsumedGraphNode,
    UnexpectedGraphOutput,
};

pub fn validateRequest(request: Request) Error!contract.ModelSpec {
    const spec = try profiles.profile(request.metadata);
    if (request.tokens.len == 0 or request.tokens.len > contract.token_tile_max or
        request.capacity_tokens == 0 or request.capacity_tokens > spec.context_length or
        request.first_position > request.capacity_tokens or
        request.tokens.len > request.capacity_tokens - request.first_position)
        return error.UnsupportedGraph;
    for (request.tokens) |token| if (token >= spec.vocab_size) return error.InvalidGraphInput;
    return spec;
}

/// Recheck changing inputs without copying the graph, allocating, or reading
/// any operation. Generation/lifetime validation belongs to the plan owner.
pub fn validateRuntimeInputs(inputs: RuntimeInputs, request: Request) Error!void {
    _ = try validateRequest(request);
    const n = request.tokens.len;
    const kv_length: usize = (request.first_position + @as(u32, @intCast(n)) + 255) / 256 * 256;
    for (inputs, 0..) |binding, role_index| {
        const role: InputRole = @enumFromInt(role_index);
        const expected_bytes: usize = switch (role) {
            .tokens, .positions => n * 4,
            .key_indices, .value_indices => n * 8,
            .mask => kv_length * n * 2,
            .output_ids => if (request.emit) 4 else 0,
        };
        if (binding.identity == 0 or binding.address == 0 or binding.bytes != expected_bytes)
            return error.InvalidGraphInput;
        const data: [*]const u8 = @ptrFromInt(binding.address);
        const bytes = data[0..expected_bytes];
        switch (role) {
            .tokens, .positions => for (0..n) |index| {
                const expected: u32 = if (role == .tokens) request.tokens[index] else request.first_position + @as(u32, @intCast(index));
                if (std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little) != expected)
                    return error.InvalidGraphInput;
            },
            .key_indices, .value_indices => for (0..n) |index| {
                if (std.mem.readInt(u64, bytes[index * 8 ..][0..8], .little) != request.first_position + index)
                    return error.InvalidGraphInput;
            },
            .mask => for (0..n) |token| {
                for (0..kv_length) |position| {
                    const expected: u16 = if (position <= request.first_position + token) 0 else 0xfc00;
                    const offset = (token * kv_length + position) * 2;
                    if (std.mem.readInt(u16, bytes[offset..][0..2], .little) != expected)
                        return error.InvalidGraphInput;
                }
            },
            .output_ids => if (request.emit and std.mem.readInt(u32, bytes[0..4], .little) != n - 1)
                return error.InvalidGraphInput,
        }
    }
}

pub fn lower(allocator: std.mem.Allocator, graph: Graph, request: Request, buffers: backend.engine.runner.Buffers) Error!Lowered {
    const spec = try validateRequest(request);
    if (graph.tensors.len == 0 or graph.tensors.len > max_tensors or graph.schedule.len == 0 or
        graph.schedule.len > graph.tensors.len or graph.inputs.len > 4 * 1024 * 1024)
        return error.InvalidGraph;

    const layers = try allocator.alloc(model.LayerSources, spec.layers);
    errdefer allocator.free(layers);
    const seen = try allocator.alloc(bool, graph.tensors.len);
    defer allocator.free(seen);
    @memset(seen, false);
    const order = try allocator.alloc(u32, graph.tensors.len);
    defer allocator.free(order);
    @memset(order, absent);
    const input_seen = try allocator.alloc(bool, graph.inputs.len);
    defer allocator.free(input_seen);
    @memset(input_seen, false);
    var matcher: Matcher = .{
        .graph = graph,
        .request = request,
        .spec = spec,
        .buffers = buffers,
        .layers = layers,
        .seen = seen,
        .order = order,
        .input_seen = input_seen,
        .tokens = @intCast(request.tokens.len),
        .cache_capacity = (request.capacity_tokens + 255) / 256 * 256,
        .kv_length = (request.first_position + @as(u32, @intCast(request.tokens.len)) + 255) / 256 * 256,
    };
    try matcher.validateGraph();
    const output_id = graph.schedule[graph.schedule.len - 1];
    const output_rows: u32 = if (request.emit) 1 else 0;
    const output = try matcher.operation(output_id, c.GGML_OP_MUL_MAT, c.GGML_TYPE_F32, .{ spec.vocab_size, output_rows, 1, 1 }, 2, &.{});
    if (output.flags & c.GGML_TENSOR_FLAG_OUTPUT == 0) return error.UnexpectedGraphOutput;
    matcher.output = output_id;
    const head = try matcher.weight(output.src[0], spec.model_dim, spec.vocab_size);
    if (!profiles.supportsFormat(spec.id, head.format)) return error.UnsupportedWeightFormat;
    matcher.final_norm = output.src[1];
    const final = try matcher.norm(output.src[1], .{ spec.model_dim, output_rows, 1, 1 });
    const last_layer = spec.layers - 1;
    try matcher.layer(last_layer, final.input);
    try matcher.recorder.appendWrite(.final_norm, last_layer, buffers.final_norm);
    try matcher.recorder.appendRead(.lm_head, last_layer, buffers.final_norm);
    const recorded = try matcher.recorder.finish(try program.Shape.fromModel(spec));
    try matcher.finish();
    const sources: model.ModelSources = .{
        .metadata = request.metadata,
        .weight_format = head.format,
        .embedding = matcher.embedding orelse return error.InvalidGraphBinding,
        .lm_head = head,
        .output_norm = final.scale,
        .layers = layers,
    };
    _ = try sources.validate();
    var runtime_inputs: RuntimeInputs = undefined;
    for (&runtime_inputs, matcher.runtime_inputs) |*binding, captured| {
        binding.* = captured orelse return error.InvalidGraphInput;
    }
    return .{
        .program = recorded,
        .sources = sources,
        .layers = layers,
        .cache_bindings = matcher.cache_bindings,
        .runtime_inputs = runtime_inputs,
    };
}

const Matcher = struct {
    graph: Graph,
    request: Request,
    spec: contract.ModelSpec,
    buffers: backend.engine.runner.Buffers,
    layers: []model.LayerSources,
    seen: []bool,
    order: []u32,
    input_seen: []bool,
    tokens: u32,
    cache_capacity: u32,
    kv_length: u32,
    output: u32 = absent,
    final_norm: u32 = absent,
    embedding: ?model.LowBitTensor = null,
    weight_format: ?contract.WeightFormat = null,
    recorder: program.Recorder = .{},
    caches: [2 * contract.max_layers]u32 = @splat(absent),
    cache_count: usize = 0,
    cache_bindings: [contract.max_layers]LayerCacheBinding = std.mem.zeroes([contract.max_layers]LayerCacheBinding),
    runtime_inputs: [6]?InputBinding = @splat(null),

    fn tensor(self: *Matcher, id: u32) Error!*const Tensor {
        if (id >= self.graph.tensors.len) return error.InvalidGraph;
        return &self.graph.tensors[id];
    }

    fn validateGraph(self: *Matcher) Error!void {
        for (self.graph.schedule, 0..) |id, index| {
            const node = try self.tensor(id);
            if (node.op == c.GGML_OP_NONE or self.order[id] != absent) return error.InvalidGraphSchedule;
            self.order[id] = @intCast(index);
        }
        for (self.graph.tensors, 0..) |node, index| {
            if (node.identity == 0 or !node.buffer_is_host or node.data == null or
                node.flags & ~(c.GGML_TENSOR_FLAG_INPUT | c.GGML_TENSOR_FLAG_OUTPUT | c.GGML_TENSOR_FLAG_COMPUTE) != 0)
                return error.InvalidGraph;
            for (node.ne) |extent| if (extent < 0 or extent > 1_000_000) return error.InvalidGraphShape;
            for (node.src) |source| {
                if (source == absent) continue;
                const parent = try self.tensor(source);
                if (source == index) return error.InvalidGraph;
                if (parent.op != c.GGML_OP_NONE and (self.order[source] == absent or
                    self.order[index] == absent or self.order[source] >= self.order[index]))
                    return error.InvalidGraphSchedule;
            }
            if (node.view_src != absent) {
                _ = try self.tensor(node.view_src);
                if (node.view_src == index) return error.InvalidGraph;
            }
            if (node.op != c.GGML_OP_NONE and self.order[index] == absent) return error.InvalidGraphSchedule;
        }
    }

    fn shape(node: *const Tensor, kind: c_int, dimensions: [4]u32) Error!void {
        if (node.type != kind) return error.InvalidGraphShape;
        for (node.ne, dimensions) |actual, expected| if (actual != expected) return error.InvalidGraphShape;
    }

    fn strides(node: *const Tensor, expected: [4]u64) Error!void {
        if (!std.mem.eql(u64, &node.nb, &expected)) return error.InvalidGraphLayout;
        // GGML keeps zero-row selected output nodes in the graph. The exact
        // region matcher permits zero extents only in that final-layer tail.
        for (node.ne) |extent| {
            if (extent == 0) {
                if (node.data_size != 0) return error.InvalidGraphLayout;
                return;
            }
        }
        const layout = try storageLayout(node.type);
        var bytes = layout.bytes;
        for (node.ne, node.nb, 0..) |extent, stride, axis| {
            if (extent <= 0) return error.InvalidGraphShape;
            const group: i64 = if (axis == 0) @intCast(layout.group) else 1;
            if (@mod(extent, group) != 0) return error.InvalidGraphLayout;
            const blocks: u64 = @intCast(@divExact(extent, group));
            const span = std.math.mul(u64, blocks - 1, stride) catch return error.InvalidGraphLayout;
            bytes = std.math.add(u64, bytes, span) catch return error.InvalidGraphLayout;
        }
        if (node.data_size != bytes) return error.InvalidGraphLayout;
    }

    fn storageLayout(kind: c_int) Error!struct { bytes: u64, group: u64 } {
        return switch (kind) {
            c.GGML_TYPE_F32, c.GGML_TYPE_I32 => .{ .bytes = 4, .group = 1 },
            c.GGML_TYPE_F16 => .{ .bytes = 2, .group = 1 },
            c.GGML_TYPE_I64 => .{ .bytes = 8, .group = 1 },
            c.GGML_TYPE_Q1_0 => .{ .bytes = 18, .group = 128 },
            c.GGML_TYPE_Q2_0 => .{ .bytes = 18, .group = 64 },
            else => return error.InvalidGraphShape,
        };
    }

    fn contiguous(node: *const Tensor) Error!void {
        const layout = try storageLayout(node.type);
        const n0: u64 = @intCast(node.ne[0]);
        if (n0 % layout.group != 0) return error.InvalidGraphLayout;
        const n1: u64 = @intCast(node.ne[1]);
        const n2: u64 = @intCast(node.ne[2]);
        const row = std.math.mul(u64, layout.bytes, n0 / layout.group) catch return error.InvalidGraphLayout;
        const plane = std.math.mul(u64, row, n1) catch return error.InvalidGraphLayout;
        const volume = std.math.mul(u64, plane, n2) catch return error.InvalidGraphLayout;
        try strides(node, .{ layout.bytes, row, plane, volume });
    }

    fn params(node: *const Tensor, expected: []const u32) Error!void {
        for (0..16) |index| {
            const actual = std.mem.readInt(u32, node.op_params[index * 4 ..][0..4], .little);
            if (actual != (if (index < expected.len) expected[index] else 0))
                return error.InvalidGraphParameters;
        }
    }

    fn sources(node: *const Tensor, count: usize) Error!void {
        for (node.src, 0..) |source, index| {
            if ((index < count) == (source == absent)) return error.InvalidGraphBinding;
        }
    }

    fn operation(self: *Matcher, id: u32, op: c_int, kind: c_int, dimensions: [4]u32, count: usize, op_params: []const u32) Error!*const Tensor {
        const node = try self.tensor(id);
        if (node.op != op or node.flags & c.GGML_TENSOR_FLAG_INPUT != 0 or
            node.flags & c.GGML_TENSOR_FLAG_COMPUTE == 0 or node.input_size != 0)
            return error.UnsupportedGraph;
        try shape(node, kind, dimensions);
        try contiguous(node);
        try sources(node, count);
        try params(node, op_params);
        if (node.view_src != absent or node.view_offset != 0) return error.InvalidGraphLayout;
        self.seen[id] = true;
        return node;
    }

    fn leaf(self: *Matcher, id: u32, kind: c_int, dimensions: [4]u32, usage: c_int, is_input: bool) Error!*const Tensor {
        const node = try self.tensor(id);
        if (node.op != c.GGML_OP_NONE or node.flags != (if (is_input) @as(c_int, c.GGML_TENSOR_FLAG_INPUT) else 0) or
            node.buffer_usage != usage or node.view_src != absent or node.view_offset != 0)
            return error.InvalidGraphBinding;
        try shape(node, kind, dimensions);
        try contiguous(node);
        try sources(node, 0);
        try params(node, &.{});
        if (!is_input and node.input_size != 0) return error.InvalidGraphInput;
        self.seen[id] = true;
        return node;
    }

    fn weight(self: *Matcher, id: u32, k: u32, rows: u32) Error!model.LowBitTensor {
        const kind = (try self.tensor(id)).type;
        const format: contract.WeightFormat = switch (kind) {
            c.GGML_TYPE_Q1_0 => .q1_0,
            c.GGML_TYPE_Q2_0 => .q2_0,
            else => return error.UnsupportedWeightFormat,
        };
        if (self.weight_format) |previous| {
            if (format != previous) return error.MixedWeightFormat;
        }
        const node = try self.leaf(id, kind, .{ k, rows, 1, 1 }, c.GGML_BACKEND_BUFFER_USAGE_WEIGHTS, false);
        self.weight_format = format;
        const bytes: [*]const u8 = @ptrCast(node.data.?);
        return .{ .identity = node.identity, .format = format, .shape = model.TensorShape.matrix(k, rows), .bytes = bytes[0..@intCast(node.data_size)] };
    }

    fn scale(self: *Matcher, id: u32, width: u32) Error!model.F32Tensor {
        const node = try self.leaf(id, c.GGML_TYPE_F32, .{ width, 1, 1, 1 }, c.GGML_BACKEND_BUFFER_USAGE_WEIGHTS, false);
        const bytes: [*]const u8 = @ptrCast(node.data.?);
        return .{ .identity = node.identity, .shape = model.TensorShape.vector(width), .bytes = bytes[0..@intCast(node.data_size)] };
    }

    fn input(self: *Matcher, role: InputRole, id: u32, kind: c_int, dimensions: [4]u32) Error![]const u8 {
        const was_seen = if (id < self.seen.len) self.seen[id] else false;
        const node = try self.leaf(id, kind, dimensions, c.GGML_BACKEND_BUFFER_USAGE_COMPUTE, true);
        const start: usize = node.input_offset;
        const length: usize = node.input_size;
        if (length != node.data_size or start > self.graph.inputs.len or length > self.graph.inputs.len - start)
            return error.InvalidGraphInput;
        const binding: InputBinding = .{ .identity = node.identity, .address = @intFromPtr(node.data.?), .bytes = node.data_size };
        const slot = &self.runtime_inputs[@intFromEnum(role)];
        if (slot.*) |previous| {
            // The pinned graph shares one tensor per role across layers. Do
            // not silently cache only the first of several independent inputs.
            if (!std.meta.eql(previous, binding)) return error.InvalidGraphBinding;
        } else slot.* = binding;
        if (!was_seen) {
            for (self.input_seen[start..][0..length]) |*seen| {
                if (seen.*) return error.InvalidGraphInput;
                seen.* = true;
            }
        }
        return self.graph.inputs[start..][0..length];
    }

    const Norm = struct { input: u32, scale: model.F32Tensor };
    fn norm(self: *Matcher, id: u32, dimensions: [4]u32) Error!Norm {
        const mul = try self.operation(id, c.GGML_OP_MUL, c.GGML_TYPE_F32, dimensions, 2, &.{});
        const rms = try self.operation(mul.src[0], c.GGML_OP_RMS_NORM, c.GGML_TYPE_F32, dimensions, 1, &.{@as(u32, @bitCast(self.request.metadata.rms_epsilon))});
        const source = try self.tensor(rms.src[0]);
        try shape(source, c.GGML_TYPE_F32, dimensions);
        try contiguous(source);
        return .{ .input = rms.src[0], .scale = try self.scale(mul.src[1], dimensions[0]) };
    }

    const Matrix = struct { input: u32, weight: model.LowBitTensor };
    fn matrix(self: *Matcher, id: u32, k: u32, rows: u32, tokens: u32) Error!Matrix {
        const node = try self.operation(id, c.GGML_OP_MUL_MAT, c.GGML_TYPE_F32, .{ rows, tokens, 1, 1 }, 2, &.{});
        const source = try self.tensor(node.src[1]);
        try shape(source, c.GGML_TYPE_F32, .{ k, tokens, 1, 1 });
        try contiguous(source);
        return .{ .input = node.src[1], .weight = try self.weight(node.src[0], k, rows) };
    }

    fn alias(self: *Matcher, node: *const Tensor, source_id: u32) Error!void {
        const source = try self.tensor(source_id);
        const root_id = if (source.view_src == absent) source_id else source.view_src;
        if (node.view_src != root_id or node.view_offset != source.view_offset or node.data != source.data)
            return error.InvalidGraphLayout;
    }

    fn view(self: *Matcher, id: u32, op: c_int, kind: c_int, dimensions: [4]u32, expected_strides: [4]u64) Error!u32 {
        const node = try self.tensor(id);
        if (node.op != op or node.flags != c.GGML_TENSOR_FLAG_COMPUTE or node.input_size != 0)
            return error.UnsupportedGraph;
        try shape(node, kind, dimensions);
        try strides(node, expected_strides);
        try sources(node, 1);
        try params(node, &.{});
        try self.alias(node, node.src[0]);
        self.seen[id] = true;
        return node.src[0];
    }

    fn reshape(self: *Matcher, id: u32, dimensions: [4]u32) Error!u32 {
        const row: u64 = @as(u64, dimensions[0]) * 4;
        const id_source = try self.view(id, c.GGML_OP_RESHAPE, c.GGML_TYPE_F32, dimensions, .{ 4, row, row * dimensions[1], row * dimensions[1] * dimensions[2] });
        const source = try self.tensor(id_source);
        try contiguous(source);
        if (source.data_size != (try self.tensor(id)).data_size) return error.InvalidGraphLayout;
        return id_source;
    }

    fn permute(self: *Matcher, id: u32, kind: c_int, before: [4]u32, before_strides: [4]u64) Error!u32 {
        const node = try self.tensor(id);
        if (node.op != c.GGML_OP_PERMUTE or node.flags != c.GGML_TENSOR_FLAG_COMPUTE or node.input_size != 0)
            return error.UnsupportedGraph;
        try shape(node, kind, .{ before[0], before[2], before[1], before[3] });
        try strides(node, .{ before_strides[0], before_strides[2], before_strides[1], before_strides[3] });
        try sources(node, 1);
        try params(node, &.{ 0, 2, 1, 3 });
        try self.alias(node, node.src[0]);
        self.seen[id] = true;
        return node.src[0];
    }

    fn rowSelection(self: *Matcher, id: u32) Error!u32 {
        const rows: u32 = if (self.request.emit) 1 else 0;
        const node = try self.operation(id, c.GGML_OP_GET_ROWS, c.GGML_TYPE_F32, .{ self.spec.model_dim, rows, 1, 1 }, 2, &.{});
        const indices = try self.input(.output_ids, node.src[1], c.GGML_TYPE_I32, .{ rows, 1, 1, 1 });
        if (self.request.emit and std.mem.readInt(u32, indices[0..4], .little) != self.tokens - 1) return error.InvalidGraphInput;
        const source = try self.tensor(node.src[0]);
        try shape(source, c.GGML_TYPE_F32, .{ self.spec.model_dim, self.tokens, 1, 1 });
        try contiguous(source);
        return node.src[0];
    }

    const Rotary = struct { input: u32, weight: model.LowBitTensor, norm: model.F32Tensor };
    fn rotary(self: *Matcher, id: u32, heads: u32) Error!Rotary {
        const spec = self.spec;
        const dimensions: [4]u32 = .{ spec.key_head_dim, heads, self.tokens, 1 };
        const node = try self.operation(id, c.GGML_OP_ROPE, c.GGML_TYPE_F32, dimensions, 2, &.{
            0,                                       spec.key_head_dim,                                c.GGML_ROPE_TYPE_NEOX,           0,                               spec.rope_original_context,
            @as(u32, @bitCast(spec.rope_freq_base)), @as(u32, @bitCast(1 / spec.rope_scaling_factor)), @as(u32, @bitCast(@as(f32, 1))), @as(u32, @bitCast(@as(f32, 1))), @as(u32, @bitCast(@as(f32, 32))),
            @as(u32, @bitCast(@as(f32, 1))),
        });
        const positions = try self.input(.positions, node.src[1], c.GGML_TYPE_I32, .{ self.tokens, 1, 1, 1 });
        for (0..self.tokens) |index| {
            if (std.mem.readInt(u32, positions[index * 4 ..][0..4], .little) != self.request.first_position + index)
                return error.InvalidGraphInput;
        }
        const normed = try self.norm(node.src[0], dimensions);
        const projected = try self.reshape(normed.input, dimensions);
        const result = try self.matrix(projected, spec.model_dim, spec.key_head_dim * heads, self.tokens);
        return .{ .input = result.input, .weight = result.weight, .norm = normed.scale };
    }

    const Cache = struct { new_values: u32, write: u32, binding: CacheBinding };
    fn cache(self: *Matcher, id: u32, attention_id: u32, role: InputRole) Error!Cache {
        const head_dim: u32 = if (role == .key_indices) self.spec.key_head_dim else self.spec.value_head_dim;
        const width: u32 = head_dim * self.spec.kv_heads;
        const row_bytes: u64 = @as(u64, width) * 2;
        const cache_stride: u64 = @as(u64, self.cache_capacity) * row_bytes;
        const dimensions: [4]u32 = .{ head_dim, self.spec.kv_heads, self.kv_length, 1 };
        const cache_strides: [4]u64 = .{ 2, @as(u64, head_dim) * 2, row_bytes, cache_stride };
        const view_id = try self.permute(id, c.GGML_TYPE_F16, dimensions, cache_strides);
        const base_id = try self.view(view_id, c.GGML_OP_VIEW, c.GGML_TYPE_F16, dimensions, cache_strides);
        const base = try self.leaf(base_id, c.GGML_TYPE_F16, .{ width, self.cache_capacity, 1, 1 }, c.GGML_BACKEND_BUFFER_USAGE_ANY, false);
        for (self.caches[0..self.cache_count]) |other_id| {
            const other = try self.tensor(other_id);
            const begin = @intFromPtr(base.data.?);
            const other_begin = @intFromPtr(other.data.?);
            const end = std.math.add(u64, begin, base.data_size) catch return error.InvalidGraphLayout;
            const other_end = std.math.add(u64, other_begin, other.data_size) catch return error.InvalidGraphLayout;
            if (base_id == other_id or base.identity == other.identity or
                (begin < other_end and other_begin < end))
                return error.InvalidGraphBinding;
        }
        if (self.cache_count == self.caches.len) return error.InvalidGraphBinding;
        self.caches[self.cache_count] = base_id;
        self.cache_count += 1;
        var write_id: u32 = absent;
        for (self.graph.schedule) |candidate| {
            const candidate_node = try self.tensor(candidate);
            if (candidate_node.op == c.GGML_OP_SET_ROWS and candidate_node.src[2] == base_id) {
                if (write_id != absent) return error.InvalidGraphBinding;
                write_id = candidate;
            }
        }
        const write = try self.tensor(write_id);
        if (self.order[write_id] >= self.order[attention_id] or write.flags != c.GGML_TENSOR_FLAG_COMPUTE or write.input_size != 0)
            return error.InvalidGraphSchedule;
        try shape(write, c.GGML_TYPE_F16, .{ width, self.cache_capacity, 1, 1 });
        try contiguous(write);
        try sources(write, 3);
        try params(write, &.{});
        try self.alias(write, base_id);
        self.seen[write_id] = true;
        const indices = try self.input(role, write.src[1], c.GGML_TYPE_I64, .{ self.tokens, 1, 1, 1 });
        for (0..self.tokens) |index| {
            if (std.mem.readInt(u64, indices[index * 8 ..][0..8], .little) != self.request.first_position + index)
                return error.InvalidGraphInput;
        }
        const new_row: u64 = @as(u64, width) * 4;
        const new_values = try self.view(write.src[0], c.GGML_OP_VIEW, c.GGML_TYPE_F32, .{ width, self.tokens, 1, 1 }, .{ 4, new_row, @as(u64, self.tokens) * new_row, @as(u64, self.tokens) * new_row });
        return .{
            .new_values = new_values,
            .write = write_id,
            .binding = .{ .identity = base.identity, .data = @intFromPtr(base.data.?), .bytes = base.data_size },
        };
    }

    fn mask(self: *Matcher, id: u32) Error!void {
        const bytes = try self.input(.mask, id, c.GGML_TYPE_F16, .{ self.kv_length, self.tokens, 1, 1 });
        for (0..self.tokens) |token| {
            for (0..self.kv_length) |position| {
                const expected: u16 = if (position <= self.request.first_position + token) 0 else 0xfc00;
                const offset = (token * self.kv_length + position) * 2;
                if (std.mem.readInt(u16, bytes[offset..][0..2], .little) != expected) return error.InvalidGraphInput;
            }
        }
    }

    fn layer(self: *Matcher, index: u16, output_id: u32) Error!void {
        const spec = self.spec;
        const is_last = index == spec.layers - 1;
        const count: u32 = if (is_last) @intFromBool(self.request.emit) else self.tokens;
        const dimensions: [4]u32 = .{ spec.model_dim, count, 1, 1 };
        const residual = try self.operation(output_id, c.GGML_OP_ADD, c.GGML_TYPE_F32, dimensions, 2, &.{});
        const down = try self.matrix(residual.src[0], spec.ffn_dim, spec.model_dim, count);
        const glu = try self.operation(down.input, c.GGML_OP_GLU, c.GGML_TYPE_F32, .{ spec.ffn_dim, count, 1, 1 }, 2, &.{ c.GGML_GLU_OP_SWIGLU, 0 });
        const gate = try self.matrix(glu.src[0], spec.model_dim, spec.ffn_dim, count);
        const up = try self.matrix(glu.src[1], spec.model_dim, spec.ffn_dim, count);
        if (gate.input != up.input) return error.InvalidGraphBinding;
        const ffn_norm = try self.norm(gate.input, dimensions);
        if (ffn_norm.input != residual.src[1]) return error.InvalidGraphBinding;
        const ffn_in = try self.operation(ffn_norm.input, c.GGML_OP_ADD, c.GGML_TYPE_F32, dimensions, 2, &.{});
        // llama.cpp prunes unused final-layer FFN rows. The resident engine
        // computes those extra rows; they have no later KV writes or requested
        // output. Only this paired last-token selection can be elided.
        const projection_id = if (is_last) try self.rowSelection(ffn_in.src[0]) else ffn_in.src[0];
        const layer_input = if (is_last) try self.rowSelection(ffn_in.src[1]) else ffn_in.src[1];
        const output_projection = try self.matrix(projection_id, spec.attentionValueWidth(), spec.model_dim, self.tokens);
        const attention_id = try self.reshape(output_projection.input, .{ spec.attentionValueWidth(), self.tokens, 1, 1 });
        const attention_scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(spec.key_head_dim)));
        const attention = try self.operation(attention_id, c.GGML_OP_FLASH_ATTN_EXT, c.GGML_TYPE_F32, .{ spec.value_head_dim, spec.query_heads, self.tokens, 1 }, 4, &.{ @as(u32, @bitCast(attention_scale)), 0, 0, c.GGML_PREC_F32 });
        try self.mask(attention.src[3]);
        const query_dimensions: [4]u32 = .{ spec.key_head_dim, spec.query_heads, self.tokens, 1 };
        const query_row: u64 = @as(u64, spec.queryWidth()) * 4;
        const query_strides: [4]u64 = .{ 4, @as(u64, spec.key_head_dim) * 4, query_row, @as(u64, self.tokens) * query_row };
        const query_view = try self.permute(attention.src[0], c.GGML_TYPE_F32, query_dimensions, query_strides);
        const query_id = try self.view(query_view, c.GGML_OP_VIEW, c.GGML_TYPE_F32, query_dimensions, query_strides);
        const query = try self.rotary(query_id, spec.query_heads);
        const key_cache = try self.cache(attention.src[1], attention_id, .key_indices);
        const key = try self.rotary(key_cache.new_values, spec.kv_heads);
        const value_cache = try self.cache(attention.src[2], attention_id, .value_indices);
        self.cache_bindings[index] = .{ .key = key_cache.binding, .value = value_cache.binding };
        const value_matrix = try self.reshape(value_cache.new_values, .{ spec.value_head_dim, spec.kv_heads, self.tokens, 1 });
        const value = try self.matrix(value_matrix, spec.model_dim, spec.kvValueWidth(), self.tokens);
        if (key.input != query.input or value.input != query.input) return error.InvalidGraphBinding;
        const attention_norm = try self.norm(query.input, .{ spec.model_dim, self.tokens, 1, 1 });
        if (attention_norm.input != layer_input) return error.InvalidGraphBinding;
        self.layers[index] = .{
            .query = query.weight,
            .key = key.weight,
            .value = value.weight,
            .attention_output = output_projection.weight,
            .gate = gate.weight,
            .up = up.weight,
            .ffn_down = down.weight,
            .attention_norm = attention_norm.scale,
            .attention_q_norm = query.norm,
            .attention_k_norm = key.norm,
            .ffn_norm = ffn_norm.scale,
        };
        if (index == 0) {
            const embedding = try self.operation(layer_input, c.GGML_OP_GET_ROWS, c.GGML_TYPE_F32, .{ spec.model_dim, self.tokens, 1, 1 }, 2, &.{});
            self.embedding = try self.weight(embedding.src[0], spec.model_dim, spec.vocab_size);
            const tokens = try self.input(.tokens, embedding.src[1], c.GGML_TYPE_I32, .{ self.tokens, 1, 1, 1 });
            for (self.request.tokens, 0..) |token, offset| {
                if (std.mem.readInt(u32, tokens[offset * 4 ..][0..4], .little) != token) return error.InvalidGraphInput;
            }
            try self.recorder.append(.embed, 0);
        } else try self.layer(index - 1, layer_input);
        // Emit only after this complete region and all preceding layers have
        // matched. The handwritten runner is not used by the lowerer.
        try self.recorder.appendWrite(.attn_norm, index, self.buffers.attention_norm);
        try self.recorder.appendRead(.qkv_rope, index, self.buffers.attention_norm);
        try self.recorder.append(.kv_append, index);
        try self.recorder.appendWrite(.attention, index, self.buffers.attention_output);
        try self.recorder.appendRead(.o_resid, index, self.buffers.attention_output);
        try self.recorder.appendWrite(.ffn_norm, index, self.buffers.ffn_norm);
        try self.recorder.appendGateUp(index, self.buffers.ffn_norm, self.buffers.ffn_intermediate);
        try self.recorder.appendRead(.down, index, self.buffers.ffn_intermediate);
    }

    fn finish(self: *Matcher) Error!void {
        if (self.cache_count != 2 * self.spec.layers) return error.InvalidGraphBinding;
        for (self.graph.tensors, 0..) |node, id| {
            if (!self.seen[id]) return error.UnconsumedGraphNode;
            if (node.flags & c.GGML_TENSOR_FLAG_OUTPUT != 0 and id != self.output and id != self.final_norm)
                return error.UnexpectedGraphOutput;
        }
        for (self.input_seen) |seen| if (!seen) return error.InvalidGraphInput;
    }
};

fn testWeightTensor(kind: c_int, bytes: *[216]u8) Tensor {
    var node = std.mem.zeroes(Tensor);
    const row: u64 = if (kind == c.GGML_TYPE_Q2_0) 72 else 36;
    node.identity = @intFromPtr(bytes);
    node.data = bytes;
    node.type = kind;
    node.op = c.GGML_OP_NONE;
    node.ne = .{ 256, 3, 1, 1 };
    node.nb = .{ 18, row, row * 3, row * 3 };
    node.data_size = row * 3;
    node.buffer_usage = c.GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    node.buffer_is_host = true;
    node.src = @splat(absent);
    node.view_src = absent;
    return node;
}

test "Q2 layout requires exact 64-value blocks, strides and byte span" {
    var bytes: [216]u8 = undefined;
    const valid = testWeightTensor(c.GGML_TYPE_Q2_0, &bytes);
    try Matcher.contiguous(&valid);
    var wrong = valid;
    wrong.nb = .{ 18, 36, 108, 108 }; // Q1 row layout cannot describe Q2.
    try std.testing.expectError(error.InvalidGraphLayout, Matcher.contiguous(&wrong));
    wrong = valid;
    wrong.data_size -= 1;
    try std.testing.expectError(error.InvalidGraphLayout, Matcher.contiguous(&wrong));
    wrong = valid;
    wrong.ne[0] = 255;
    try std.testing.expectError(error.InvalidGraphLayout, Matcher.contiguous(&wrong));
    wrong = valid;
    wrong.type = c.GGML_TYPE_TQ2_0; // Another ternary encoding is not Q2_0_g64.
    try std.testing.expectError(error.InvalidGraphShape, Matcher.contiguous(&wrong));
}

test "weight leaves determine a uniform format without accepting mixed quantization" {
    var bytes: [2][216]u8 = undefined;
    for ([_]c_int{ c.GGML_TYPE_Q1_0, c.GGML_TYPE_Q2_0 }) |kind| {
        var nodes = [_]Tensor{ testWeightTensor(kind, &bytes[0]), testWeightTensor(kind, &bytes[1]) };
        var seen = [_]bool{ false, false };
        var matcher: Matcher = .{
            .graph = .{ .tensors = &nodes, .schedule = &.{}, .inputs = &.{} },
            .request = .{ .tokens = &.{}, .first_position = 0, .capacity_tokens = 0, .metadata = std.mem.zeroes(contract.GgufMetadata) },
            .spec = contract.bonsai_1_7b,
            .buffers = .{},
            .layers = &.{},
            .seen = &seen,
            .order = &.{},
            .input_seen = &.{},
            .tokens = 0,
            .cache_capacity = 0,
            .kv_length = 0,
        };
        const first = try matcher.weight(0, 256, 3);
        const second = try matcher.weight(1, 256, 3);
        const expected: contract.WeightFormat = if (kind == c.GGML_TYPE_Q2_0) .q2_0 else .q1_0;
        try std.testing.expectEqual(expected, first.format);
        try std.testing.expectEqual(expected, second.format);
        try std.testing.expectEqual(nodes[0].data_size, first.bytes.len);
        nodes[1] = testWeightTensor(if (kind == c.GGML_TYPE_Q2_0) c.GGML_TYPE_Q1_0 else c.GGML_TYPE_Q2_0, &bytes[1]);
        try std.testing.expectError(error.MixedWeightFormat, matcher.weight(1, 256, 3));
        nodes[1].type = c.GGML_TYPE_F32;
        try std.testing.expectError(error.UnsupportedWeightFormat, matcher.weight(1, 256, 3));
    }
}

test "graph format qualification is specific to each model profile" {
    try std.testing.expect(profiles.supportsFormat(.bonsai_1_7b, .q1_0));
    try std.testing.expect(profiles.supportsFormat(.bonsai_1_7b, .q2_0));
    try std.testing.expect(profiles.supportsFormat(.bonsai_4b, .q1_0));
    try std.testing.expect(!profiles.supportsFormat(.bonsai_4b, .q2_0));
    try std.testing.expect(!profiles.supportsFormat(.bonsai_8b, .q1_0));
    try std.testing.expect(!profiles.supportsFormat(.bonsai_8b, .q2_0));
}
