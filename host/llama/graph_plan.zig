//! One validated plan per live llama graph/allocation generation.
//!
//! The pinned pre-execution hook owns generation changes. A generation may be
//! reused only while graph topology, parameters, tensor objects and allocated
//! addresses remain immutable. Request input contents are deliberately not
//! part of that promise: every cache hit validates those six live buffers.
//! This cache belongs to one private, append-only model context and is not
//! shared across contexts or threads.
const std = @import("std");
const lower = @import("graph_lower.zig");
const backend = @import("backend");
const model = backend.engine.model;
const contract = @import("shared").engine.model_spec;

pub const Key = struct {
    generation: u64,
    graph_identity: usize,
};

pub const Stats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    structural_validations: u64 = 0,
};

pub const Error = lower.Error || error{
    InvalidPlanKey,
    StalePlanGeneration,
    GraphGenerationContract,
    PlanShapeChanged,
    PlanAlreadyCached,
    ProgramChanged,
    WeightBindingsChanged,
    CacheBindingsChanged,
};

const Shape = struct {
    model_id: contract.SpecId,
    tokens: u32,
    kv_length: u32,
    capacity: u32,
    emit: bool,

    fn from(request: lower.Request, spec: contract.ModelSpec) Shape {
        const count: u32 = @intCast(request.tokens.len);
        return .{
            .model_id = spec.id,
            .tokens = count,
            .kv_length = (request.first_position + count + 255) / 256 * 256,
            .capacity = request.capacity_tokens,
            .emit = request.emit,
        };
    }
};

const Entry = struct { key: Key, shape: Shape, plan: lower.Lowered };

pub const Cache = struct {
    allocator: std.mem.Allocator,
    buffers: backend.engine.runner.Buffers,
    stats: Stats = .{},
    latest: ?Key = null,
    entry: ?Entry = null,

    pub fn init(allocator: std.mem.Allocator, buffers: backend.engine.runner.Buffers) Cache {
        return .{ .allocator = allocator, .buffers = buffers };
    }

    pub fn deinit(self: *Cache) void {
        if (self.entry) |*entry| entry.plan.deinit(self.allocator);
        self.* = undefined;
    }

    fn observe(self: *Cache, key: Key) Error!void {
        if (key.generation == 0 or key.graph_identity == 0) return error.InvalidPlanKey;
        if (self.latest) |previous| {
            if (key.generation < previous.generation) return error.StalePlanGeneration;
            if (key.generation == previous.generation and key.graph_identity != previous.graph_identity)
                return error.GraphGenerationContract;
        }
        self.latest = key;
    }

    /// Call before capturing any graph metadata. A hit performs no allocation,
    /// structural traversal or snapshot. The returned plan is borrowed until
    /// the next successful install or deinit.
    pub fn probe(self: *Cache, key: Key, request: lower.Request) Error!?*const lower.Lowered {
        const spec = try lower.validateRequest(request);
        try self.observe(key);
        if (self.entry) |*entry| {
            if (std.meta.eql(entry.key, key)) {
                if (!std.meta.eql(entry.shape, Shape.from(request, spec))) return error.PlanShapeChanged;
                try lower.validateRuntimeInputs(entry.plan.runtime_inputs, request);
                self.stats.hits += 1;
                return &entry.plan;
            }
        }
        self.stats.misses += 1;
        return null;
    }

    /// On a miss, capture the actual live graph and validate it completely.
    /// Keep prior model/state bindings until comparison succeeds; an invalid
    /// replacement never publishes a partial plan. Old input addresses are
    /// never dereferenced after observing a newer generation.
    pub fn install(self: *Cache, key: Key, graph: lower.Graph, request: lower.Request) Error!*const lower.Lowered {
        const spec = try lower.validateRequest(request);
        try self.observe(key);
        if (self.entry) |*entry| {
            if (std.meta.eql(entry.key, key)) return error.PlanAlreadyCached;
        }
        self.stats.structural_validations += 1;
        var candidate = try lower.lower(self.allocator, graph, request, self.buffers);
        errdefer candidate.deinit(self.allocator);
        try lower.validateRuntimeInputs(candidate.runtime_inputs, request);
        if (self.entry) |*entry| {
            try validateContinuity(&entry.plan, &candidate);
            entry.plan.deinit(self.allocator);
        }
        self.entry = .{ .key = key, .shape = Shape.from(request, spec), .plan = candidate };
        return &self.entry.?.plan;
    }
};

/// Check the state carried between graph generations, including the role of
/// each persistent KV allocation. Model bytes are immutable for this context;
/// compare bindings without hashing the entire model on every graph rebuild.
pub fn validateContinuity(a: *const lower.Lowered, b: *const lower.Lowered) Error!void {
    if (!std.meta.eql(a.program, b.program)) return error.ProgramChanged;
    if (!std.meta.eql(a.cache_bindings, b.cache_bindings)) return error.CacheBindingsChanged;
    const x = a.sources;
    const y = b.sources;
    if (x.weight_format != y.weight_format or !sameLowBit(x.embedding, y.embedding) or
        !sameF32(x.output_norm, y.output_norm) or x.layers.len != y.layers.len)
        return error.WeightBindingsChanged;
    if (x.lm_head) |head| {
        if (!sameLowBit(head, y.lm_head orelse return error.WeightBindingsChanged))
            return error.WeightBindingsChanged;
    } else if (y.lm_head != null) return error.WeightBindingsChanged;
    for (x.layers, y.layers) |left, right| {
        inline for (std.meta.fields(model.LayerSources)) |field| {
            if (field.type == model.LowBitTensor) {
                if (!sameLowBit(@field(left, field.name), @field(right, field.name))) return error.WeightBindingsChanged;
            } else {
                if (!sameF32(@field(left, field.name), @field(right, field.name))) return error.WeightBindingsChanged;
            }
        }
    }
}

fn sameLowBit(a: model.LowBitTensor, b: model.LowBitTensor) bool {
    return a.identity == b.identity and a.format == b.format and std.meta.eql(a.shape, b.shape) and
        a.bytes.ptr == b.bytes.ptr and a.bytes.len == b.bytes.len;
}

fn sameF32(a: model.F32Tensor, b: model.F32Tensor) bool {
    return a.identity == b.identity and std.meta.eql(a.shape, b.shape) and
        a.bytes.ptr == b.bytes.ptr and a.bytes.len == b.bytes.len;
}

const TestInputs = struct {
    tokens: [8]u32 = @splat(0),
    positions: [8]u32 = @splat(0),
    key_indices: [8]u64 = @splat(0),
    value_indices: [8]u64 = @splat(0),
    mask: [8 * 512]u16 = @splat(0),
    output_ids: [1]u32 = .{0},

    fn fill(self: *TestInputs, count: usize, first: u32) lower.Request {
        return self.fillFor(contract.bonsai_1_7b, count, first);
    }

    fn fillFor(self: *TestInputs, spec: contract.ModelSpec, count: usize, first: u32) lower.Request {
        for (0..count) |index| {
            self.tokens[index] = @intCast(123 + index + first);
            self.positions[index] = first + @as(u32, @intCast(index));
            self.key_indices[index] = first + index;
            self.value_indices[index] = first + index;
        }
        const kv: usize = (first + count + 255) / 256 * 256;
        for (0..count) |index| for (0..kv) |position| {
            self.mask[index * kv + position] = if (position <= first + index) 0 else 0xfc00;
        };
        self.output_ids[0] = @intCast(count - 1);
        return .{
            .tokens = self.tokens[0..count],
            .first_position = first,
            .capacity_tokens = 512,
            .metadata = .{
                .architecture = "qwen3",
                .block_count = spec.layers,
                .context_length = spec.context_length,
                .embedding_length = spec.model_dim,
                .feed_forward_length = spec.ffn_dim,
                .attention_head_count = spec.query_heads,
                .attention_head_count_kv = spec.kv_heads,
                .attention_key_length = spec.key_head_dim,
                .attention_value_length = spec.value_head_dim,
                .vocabulary_size = spec.vocab_size,
                .rope_original_context = spec.rope_original_context,
                .rope_scaling_factor = spec.rope_scaling_factor,
                .rope_freq_base = spec.rope_freq_base,
                .rms_epsilon = spec.rms_epsilon,
            },
        };
    }

    fn binding(slice: anytype, identity: usize) lower.InputBinding {
        return .{ .identity = identity, .address = @intFromPtr(slice.ptr), .bytes = slice.len * @sizeOf(@TypeOf(slice[0])) };
    }

    fn bindings(self: *TestInputs, request: lower.Request) lower.RuntimeInputs {
        const n = request.tokens.len;
        const kv: usize = (request.first_position + n + 255) / 256 * 256;
        return .{
            binding(self.tokens[0..n], 1),      binding(self.positions[0..n], 2),
            binding(self.key_indices[0..n], 3), binding(self.value_indices[0..n], 4),
            binding(self.mask[0 .. n * kv], 5), binding(self.output_ids[0..@intFromBool(request.emit)], 6),
        };
    }
};

test "both profiles validate live inputs for every tile size and a KV padding boundary" {
    var inputs: TestInputs = .{};
    for ([_]contract.ModelSpec{ contract.bonsai_1_7b, contract.bonsai_4b }) |spec| {
        for (1..9) |count| {
            for ([_]u32{ 0, 248, 256 }) |first| {
                var request = inputs.fillFor(spec, count, first);
                for ([_]bool{ false, true }) |emit| {
                    request.emit = emit;
                    try lower.validateRuntimeInputs(inputs.bindings(request), request);
                }
            }
        }
    }
}

test "graph profile allowlist rejects unvalidated hardware shapes and mixed metadata" {
    var inputs: TestInputs = .{};
    for ([_]contract.ModelSpec{ contract.bonsai_1_7b, contract.bonsai_4b }) |spec| {
        const request = inputs.fillFor(spec, 1, 0);
        try std.testing.expectEqual(spec.id, (try lower.validateRequest(request)).id);
    }
    try std.testing.expectError(error.UnsupportedSpec, lower.validateRequest(inputs.fillFor(contract.bonsai_8b, 1, 0)));
    var hybrid = inputs.fillFor(contract.bonsai_4b, 1, 0);
    hybrid.metadata.rope_freq_base = contract.bonsai_1_7b.rope_freq_base;
    try std.testing.expectError(error.MetadataMismatch, lower.validateRequest(hybrid));
    hybrid = inputs.fillFor(contract.bonsai_4b, 1, 0);
    hybrid.metadata.attention_head_count = contract.bonsai_1_7b.query_heads;
    try std.testing.expectError(error.MetadataMismatch, lower.validateRequest(hybrid));
}

test "cached runtime input changes are checked without frozen token values" {
    var inputs: TestInputs = .{};
    const first = inputs.fill(3, 0);
    const bindings = inputs.bindings(first);
    try lower.validateRuntimeInputs(bindings, first);
    const next = inputs.fill(3, 3);
    try lower.validateRuntimeInputs(bindings, next);
    const expected_tokens = inputs.tokens;
    var request = next;
    request.tokens = expected_tokens[0..3];
    inline for (std.meta.fields(TestInputs)) |field| {
        @field(inputs, field.name)[0] ^= 1;
        try std.testing.expectError(error.InvalidGraphInput, lower.validateRuntimeInputs(bindings, request));
        @field(inputs, field.name)[0] ^= 1;
    }
    var too_short = bindings;
    too_short[@intFromEnum(lower.InputRole.mask)].bytes -= 2;
    try std.testing.expectError(error.InvalidGraphInput, lower.validateRuntimeInputs(too_short, request));
}

test "generation keys cannot revive stale input pointers" {
    var cache = Cache.init(std.testing.allocator, .{});
    defer cache.deinit();
    var inputs: TestInputs = .{};
    const request = inputs.fill(1, 0);
    try std.testing.expect(try cache.probe(.{ .generation = 1, .graph_identity = 100 }, request) == null);
    try std.testing.expect(try cache.probe(.{ .generation = 2, .graph_identity = 100 }, request) == null);
    try std.testing.expectError(error.StalePlanGeneration, cache.probe(.{ .generation = 1, .graph_identity = 100 }, request));
    try std.testing.expectError(error.GraphGenerationContract, cache.probe(.{ .generation = 2, .graph_identity = 200 }, request));
    try std.testing.expectError(error.InvalidPlanKey, cache.probe(.{ .generation = 0, .graph_identity = 100 }, request));
    try std.testing.expectEqual(@as(u64, 0), cache.stats.structural_validations);
}

test "rejected graph never publishes a cached plan" {
    var cache = Cache.init(std.testing.allocator, .{});
    defer cache.deinit();
    var inputs: TestInputs = .{};
    const request = inputs.fill(1, 0);
    const key: Key = .{ .generation = 1, .graph_identity = 100 };
    try std.testing.expectError(error.InvalidGraph, cache.install(key, .{
        .tensors = &.{},
        .schedule = &.{},
        .inputs = &.{},
    }, request));
    try std.testing.expect(try cache.probe(key, request) == null);
    try std.testing.expectEqual(@as(u64, 1), cache.stats.structural_validations);
    try std.testing.expectEqual(@as(u64, 0), cache.stats.hits);
}

test "validated hit performs no allocation and rejects shape change within generation" {
    var inputs: TestInputs = .{};
    const request = inputs.fill(1, 0);
    // This fixture represents a previously accepted plan. The real-graph
    // integration tests exercise install; this unit test isolates the hot path.
    const accepted: lower.Lowered = .{
        .program = .{},
        .sources = .{
            .metadata = request.metadata,
            .weight_format = .q1_0,
            .embedding = .{ .identity = 0, .format = .q1_0, .shape = .{ .ne = @splat(0) }, .bytes = &.{} },
            .lm_head = null,
            .output_norm = .{ .identity = 0, .shape = .{ .ne = @splat(0) }, .bytes = &.{} },
            .layers = &.{},
        },
        .layers = &.{},
        .cache_bindings = std.mem.zeroes([contract.max_layers]lower.LayerCacheBinding),
        .runtime_inputs = inputs.bindings(request),
    };
    var empty_storage: [0]u8 = .{};
    var allocator = std.heap.FixedBufferAllocator.init(&empty_storage);
    var cache = Cache.init(allocator.allocator(), .{});
    defer cache.deinit();
    const key: Key = .{ .generation = 1, .graph_identity = 100 };
    cache.entry = .{ .key = key, .shape = Shape.from(request, contract.bonsai_1_7b), .plan = accepted };
    try std.testing.expect(try cache.probe(key, request) != null);
    const next = inputs.fill(1, 1);
    try std.testing.expect(try cache.probe(key, next) != null);
    try std.testing.expectEqual(@as(u64, 2), cache.stats.hits);
    const changed = inputs.fill(2, 2);
    try std.testing.expectError(error.PlanShapeChanged, cache.probe(key, changed));
    const changed_profile = inputs.fillFor(contract.bonsai_4b, 1, 2);
    try std.testing.expectError(error.PlanShapeChanged, cache.probe(key, changed_profile));
    try std.testing.expect(try cache.probe(.{ .generation = 2, .graph_identity = 100 }, changed) == null);
    try std.testing.expectEqual(@as(u64, 0), cache.stats.structural_validations);
}
