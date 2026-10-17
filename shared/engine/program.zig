//! Recorded calls to the existing fused engine services.
//!
//! The host authors serial calls and Q8 buffer views. Validation requires the
//! current Qwen3 dependency sequence, with optional NOPs; it does not schedule,
//! allocate scratch, or rewrite a graph. View extents come from model geometry.
//! FINAL_NORM and LM_HEAD are present in the installed list but skipped by
//! hardware when the execution request does not ask for logits.

const std = @import("std");
const model_spec = @import("model_spec.zig");

pub const max_words: usize = 512;
// Installed u32: stage[4:0], reserved[7:5]=0, layer[13:8], Q8 source[22:14],
// Q8 destination[31:23]. Bases count 32-value blocks; unused operands are zero.
pub const layer_shift = 8;
pub const source_shift = 14;
pub const destination_shift = 23;
pub const word_mask: u32 = 0xffff_ff1f;
pub const q8_capacity_blocks: u16 = 512;

/// One block holds 32 Q8 values and their scale per token. Token lanes/waves
/// are selected by execution, not encoded in each resident view.
pub const Q8View = struct { block_base: u16 };

pub const Shape = struct {
    layers: u16,
    hidden_blocks: u16,
    attention_blocks: u16,
    ffn_blocks: u16,

    pub fn fromModel(model: model_spec.ModelSpec) Error!Shape {
        const attention_width = model.attentionValueWidth();
        if (model.model_dim % 32 != 0 or attention_width % 32 != 0 or model.ffn_dim % 32 != 0 or
            model.model_dim / 32 > q8_capacity_blocks or attention_width / 32 > q8_capacity_blocks or
            model.ffn_dim / 32 > q8_capacity_blocks) return error.InvalidProgramShape;
        const shape: Shape = .{
            .layers = model.layers,
            .hidden_blocks = @intCast(model.model_dim / 32),
            .attention_blocks = @intCast(attention_width / 32),
            .ffn_blocks = @intCast(model.ffn_dim / 32),
        };
        try shape.validate();
        return shape;
    }

    fn validate(self: Shape) Error!void {
        if (self.layers == 0 or self.layers > 64) return error.InvalidProgramLayerCount;
        if ((self.hidden_blocks != 64 and self.hidden_blocks != 80 and self.hidden_blocks != 128) or
            (self.attention_blocks != 64 and self.attention_blocks != 128) or
            (self.ffn_blocks != 192 and self.ffn_blocks != 304 and self.ffn_blocks != 384))
            return error.InvalidProgramShape;
    }
};

// Numeric values match ENGINE_STAGE_* in fpga/rtl/engine/engine_defs.vh.
pub const Stage = enum(u5) {
    embed = 0,
    attn_norm = 1,
    qkv_rope = 2,
    kv_append = 4,
    attention = 5,
    o_resid = 6,
    ffn_norm = 8,
    gate_up = 9,
    down = 11,
    final_norm = 13,
    lm_head = 14,
    nop = 31,
};

pub const Error = error{
    ProgramFull,
    InvalidProgramLength,
    InvalidProgramLayerCount,
    InvalidProgramWord,
    InvalidProgramLayer,
    InvalidProgramSequence,
    InvalidProgramPadding,
    InvalidProgramShape,
    InvalidProgramOperands,
    ProgramScratchOutOfBounds,
    ProgramScratchOverlap,
    ProgramUninitializedQ8,
};

pub const Instruction = struct {
    stage: Stage,
    layer: u6,
    source: Q8View = .{ .block_base = 0 },
    destination: Q8View = .{ .block_base = 0 },
};

pub fn decode(word: u32) Error!Instruction {
    if (word & ~word_mask != 0) return error.InvalidProgramWord;
    const stage = std.enums.fromInt(Stage, @as(u5, @truncate(word))) orelse
        return error.InvalidProgramWord;
    const layer: u6 = @truncate(word >> layer_shift);
    if (stage == .nop and layer != 0) return error.InvalidProgramLayer;
    const source: Q8View = .{ .block_base = @intCast((word >> source_shift) & 0x1ff) };
    const destination: Q8View = .{ .block_base = @intCast((word >> destination_shift) & 0x1ff) };
    if ((!readsQ8(stage) and source.block_base != 0) or
        (!writesQ8(stage) and destination.block_base != 0)) return error.InvalidProgramOperands;
    return .{ .stage = stage, .layer = layer, .source = source, .destination = destination };
}

fn readsQ8(stage: Stage) bool {
    return switch (stage) {
        .qkv_rope, .o_resid, .gate_up, .down, .lm_head => true,
        else => false,
    };
}

fn writesQ8(stage: Stage) bool {
    return switch (stage) {
        .attn_norm, .attention, .ffn_norm, .gate_up, .final_norm => true,
        else => false,
    };
}

fn validateView(view: Q8View, blocks: u16) Error!void {
    if (@as(u32, view.block_base) + blocks > q8_capacity_blocks)
        return error.ProgramScratchOutOfBounds;
}

pub const Program = struct {
    len: u16 = 0,
    words: [max_words]u32 = @splat(0),

    /// The caller must validate the length before taking this view.
    pub fn slice(self: *const Program) []const u32 {
        return self.words[0..self.len];
    }

    pub fn validate(self: *const Program, shape: Shape) Error!void {
        if (self.len == 0 or self.len > max_words)
            return error.InvalidProgramLength;
        try shape.validate();
        const layers = shape.layers;
        for (self.words[self.len..]) |word|
            if (word != 0) return error.InvalidProgramPadding;

        const layer_stages = [_]Stage{
            .attn_norm, .qkv_rope, .kv_append, .attention,
            .o_resid,   .ffn_norm, .gate_up,   .down,
        };
        const layer_end = 1 + @as(usize, layers) * layer_stages.len;
        var ordinal: usize = 0;
        var produced: ?Q8View = null;
        for (self.slice()) |word| {
            const instruction = try decode(word);
            if (instruction.stage == .nop) continue;
            if (instruction.layer >= layers) return error.InvalidProgramLayer;
            const expected: Instruction = if (ordinal == 0)
                .{ .stage = .embed, .layer = 0 }
            else if (ordinal < layer_end)
                .{
                    .stage = layer_stages[(ordinal - 1) % layer_stages.len],
                    .layer = @intCast((ordinal - 1) / layer_stages.len),
                }
            else if (ordinal == layer_end)
                .{ .stage = .final_norm, .layer = @intCast(layers - 1) }
            else if (ordinal == layer_end + 1)
                .{ .stage = .lm_head, .layer = @intCast(layers - 1) }
            else
                return error.InvalidProgramSequence;
            if (instruction.stage != expected.stage or instruction.layer != expected.layer)
                return error.InvalidProgramSequence;
            if (readsQ8(instruction.stage)) {
                const blocks = switch (instruction.stage) {
                    .o_resid => shape.attention_blocks,
                    .down => shape.ffn_blocks,
                    else => shape.hidden_blocks,
                };
                try validateView(instruction.source, blocks);
                const input = produced orelse return error.ProgramUninitializedQ8;
                if (input.block_base != instruction.source.block_base)
                    return error.ProgramUninitializedQ8;
                produced = null;
            }
            if (writesQ8(instruction.stage)) {
                const blocks = switch (instruction.stage) {
                    .attention => shape.attention_blocks,
                    .gate_up => shape.ffn_blocks,
                    else => shape.hidden_blocks,
                };
                try validateView(instruction.destination, blocks);
                if (instruction.stage == .gate_up and
                    @as(u32, instruction.source.block_base) < @as(u32, instruction.destination.block_base) + blocks and
                    @as(u32, instruction.destination.block_base) < @as(u32, instruction.source.block_base) + shape.hidden_blocks)
                    return error.ProgramScratchOverlap;
                produced = instruction.destination;
            }
            ordinal += 1;
        }
        if (ordinal != layer_end + 2) return error.InvalidProgramSequence;
    }
};

pub const Recorder = struct {
    program: Program = .{},

    pub fn append(self: *Recorder, stage: Stage, layer: u16) Error!void {
        if (readsQ8(stage) or writesQ8(stage)) return error.InvalidProgramOperands;
        try self.appendOperands(stage, layer, .{ .block_base = 0 }, .{ .block_base = 0 });
    }

    pub fn appendRead(self: *Recorder, stage: Stage, layer: u16, source: Q8View) Error!void {
        if (!readsQ8(stage) or writesQ8(stage)) return error.InvalidProgramOperands;
        try self.appendOperands(stage, layer, source, .{ .block_base = 0 });
    }

    pub fn appendWrite(self: *Recorder, stage: Stage, layer: u16, destination: Q8View) Error!void {
        if (readsQ8(stage) or !writesQ8(stage)) return error.InvalidProgramOperands;
        try self.appendOperands(stage, layer, .{ .block_base = 0 }, destination);
    }

    pub fn appendGateUp(self: *Recorder, layer: u16, source: Q8View, destination: Q8View) Error!void {
        try self.appendOperands(.gate_up, layer, source, destination);
    }

    fn appendOperands(self: *Recorder, stage: Stage, layer: u16, source: Q8View, destination: Q8View) Error!void {
        if (self.program.len >= max_words) return error.ProgramFull;
        if (layer >= 64 or (stage == .nop and layer != 0))
            return error.InvalidProgramLayer;
        if (source.block_base >= q8_capacity_blocks or destination.block_base >= q8_capacity_blocks)
            return error.ProgramScratchOutOfBounds;
        self.program.words[self.program.len] = @as(u32, @intFromEnum(stage)) |
            (@as(u32, layer) << layer_shift) |
            (@as(u32, source.block_base) << source_shift) |
            (@as(u32, destination.block_base) << destination_shift);
        self.program.len += 1;
    }

    pub fn finish(self: *const Recorder, shape: Shape) Error!Program {
        try self.program.validate(shape);
        return self.program;
    }
};

/// Shared fixtures for device and wire tests. Production schedules belong to
/// the host's handwritten runner; this helper must not become a device default.
pub const testing = struct {
    pub fn qwen3(shape: Shape) Error!Program {
        std.debug.assert(@import("builtin").is_test);
        try shape.validate();
        const layers = shape.layers;
        var recorder: Recorder = .{};
        try recorder.append(.embed, 0);
        for (0..layers) |layer| {
            try recorder.appendWrite(.attn_norm, @intCast(layer), .{ .block_base = 0 });
            try recorder.appendRead(.qkv_rope, @intCast(layer), .{ .block_base = 0 });
            try recorder.append(.kv_append, @intCast(layer));
            try recorder.appendWrite(.attention, @intCast(layer), .{ .block_base = 0 });
            try recorder.appendRead(.o_resid, @intCast(layer), .{ .block_base = 0 });
            try recorder.appendWrite(.ffn_norm, @intCast(layer), .{ .block_base = 0 });
            try recorder.appendGateUp(@intCast(layer), .{ .block_base = 0 }, .{ .block_base = 128 });
            try recorder.appendRead(.down, @intCast(layer), .{ .block_base = 128 });
        }
        try recorder.appendWrite(.final_norm, layers - 1, .{ .block_base = 0 });
        try recorder.appendRead(.lm_head, layers - 1, .{ .block_base = 0 });
        return recorder.finish(shape);
    }
};

const test_shape: Shape = .{ .layers = 2, .hidden_blocks = 64, .attention_blocks = 64, .ffn_blocks = 192 };

fn testProgram() !Program {
    var recorder: Recorder = .{};
    try recorder.append(.nop, 0);
    try recorder.append(.embed, 0);
    for (0..2) |layer| {
        for ([_]Stage{
            .attn_norm, .qkv_rope, .kv_append, .attention,
            .o_resid,   .ffn_norm, .gate_up,   .down,
        }) |stage| {
            try recorder.appendOperands(stage, @intCast(layer), .{ .block_base = if (stage == .down) 128 else 0 }, .{ .block_base = if (stage == .gate_up) 128 else 0 });
        }
        try recorder.append(.nop, 0);
    }
    try recorder.appendWrite(.final_norm, 1, .{ .block_base = 0 });
    try recorder.append(.nop, 0);
    try recorder.appendRead(.lm_head, 1, .{ .block_base = 0 });
    try recorder.append(.nop, 0);
    return recorder.finish(test_shape);
}

test "recorder preserves explicit commands and NOPs with canonical zero padding" {
    const program = try testProgram();
    try std.testing.expectEqual(@as(u16, 24), program.len);
    try std.testing.expectEqual(@as(u32, 31), program.words[0]);
    try std.testing.expectEqual(@as(u32, 0x101), program.words[11]);
    for (program.words[program.len..]) |word|
        try std.testing.expectEqual(@as(u32, 0), word);
    try std.testing.expectEqual(Instruction{ .stage = .down, .layer = 63 }, try decode(0x3f0b));
}

test "program rejects missing reordered and out-of-range service calls" {
    var program = try testProgram();
    // Remove the final publication stage while preserving a canonical tail.
    program.len = 22;
    @memset(program.words[program.len..], 0);
    try std.testing.expectError(error.InvalidProgramSequence, program.validate(test_shape));
    program = try testProgram();
    program.words[3] = @intFromEnum(Stage.attention);
    try std.testing.expectError(error.InvalidProgramSequence, program.validate(test_shape));
    program = try testProgram();
    program.words[11] = 0x201;
    try std.testing.expectError(error.InvalidProgramLayer, program.validate(test_shape));
    program = try testProgram();
    program.words[11] = 0x001;
    try std.testing.expectError(error.InvalidProgramSequence, program.validate(test_shape));
}

test "program rejects reserved bits opcodes malformed NOPs and padding" {
    for ([_]u32{ 0x20, 0x40, 0x80, 3, 30 }) |word|
        try std.testing.expectError(error.InvalidProgramWord, decode(word));
    for ([_]u32{ 0x4000, 0x80000000, 0x4001, 0x800002, 0x80001f }) |word|
        try std.testing.expectError(error.InvalidProgramOperands, decode(word));
    try std.testing.expectError(error.InvalidProgramLayer, decode(0x11f));
    var program = try testProgram();
    program.words[program.len] = 1;
    try std.testing.expectError(error.InvalidProgramPadding, program.validate(test_shape));
    program = try testProgram();
    var invalid_shape = test_shape;
    invalid_shape.layers = 0;
    try std.testing.expectError(error.InvalidProgramLayerCount, program.validate(invalid_shape));
    invalid_shape.layers = 65;
    try std.testing.expectError(error.InvalidProgramLayerCount, program.validate(invalid_shape));
    program.len = max_words + 1;
    try std.testing.expectError(error.InvalidProgramLength, program.validate(test_shape));
    program.len = 0;
    try std.testing.expectError(error.InvalidProgramLength, program.validate(test_shape));
}

test "recorder bounds command storage and layer encoding" {
    var recorder: Recorder = .{};
    try std.testing.expectError(error.InvalidProgramLayer, recorder.append(.embed, 64));
    try std.testing.expectError(error.InvalidProgramLayer, recorder.append(.nop, 1));
    for (0..max_words) |_| try recorder.append(.nop, 0);
    try std.testing.expectError(error.ProgramFull, recorder.append(.nop, 0));
    try std.testing.expectEqual(@as(u16, max_words), recorder.program.len);
}

test "Q8 view extents follow each model including wider 4B attention" {
    for (model_spec.all_specs) |model| {
        const shape = try Shape.fromModel(model);
        const original = try testing.qwen3(shape);
        var recorder: Recorder = .{};
        for (original.slice()) |word| {
            const inst = try decode(word);
            const source: Q8View = .{ .block_base = switch (inst.stage) {
                .qkv_rope, .gate_up, .lm_head => q8_capacity_blocks - shape.hidden_blocks,
                .o_resid => q8_capacity_blocks - shape.attention_blocks,
                else => 0,
            } };
            const destination: Q8View = .{ .block_base = switch (inst.stage) {
                .attn_norm, .ffn_norm, .final_norm => q8_capacity_blocks - shape.hidden_blocks,
                .attention => q8_capacity_blocks - shape.attention_blocks,
                else => 0,
            } };
            try recorder.appendOperands(inst.stage, inst.layer, source, destination);
        }
        _ = try recorder.finish(shape);
        var out_of_bounds = recorder.program;
        out_of_bounds.words[1] += 1 << destination_shift;
        try std.testing.expectError(error.ProgramScratchOutOfBounds, out_of_bounds.validate(shape));
    }
    const four_b = try Shape.fromModel(model_spec.bonsai_4b);
    try std.testing.expectEqual(@as(u16, 80), four_b.hidden_blocks);
    try std.testing.expectEqual(@as(u16, 128), four_b.attention_blocks);
    var invalid = try testing.qwen3(four_b);
    invalid.words[4] |= 385 << destination_shift;
    invalid.words[5] |= 385 << source_shift;
    try std.testing.expectError(error.ProgramScratchOutOfBounds, invalid.validate(four_b));
    var malformed = model_spec.bonsai_1_7b;
    malformed.model_dim = 0xffff_ffe0;
    try std.testing.expectError(error.InvalidProgramShape, Shape.fromModel(malformed));
}

test "Q8 commands reject stale producers live overlap and missing explicit operands" {
    const original = try testing.qwen3(test_shape);
    for ([_]usize{ 2, 5, 7, 8, 10, 13, 15, 16, 18 }) |index| {
        // Later-layer consumers must match that layer's producer too.
        var invalid = original;
        invalid.words[index] ^= 1 << source_shift;
        try std.testing.expectError(error.ProgramUninitializedQ8, invalid.validate(test_shape));
    }
    var invalid = original;
    invalid.words[7] = @as(u32, @intFromEnum(Stage.gate_up)) | (63 << destination_shift);
    try std.testing.expectError(error.ProgramScratchOverlap, invalid.validate(test_shape));
    invalid = original;
    invalid.words[6] = @as(u32, @intFromEnum(Stage.ffn_norm)) | (191 << destination_shift);
    invalid.words[7] = @as(u32, @intFromEnum(Stage.gate_up)) | (191 << source_shift);
    try std.testing.expectError(error.ProgramScratchOverlap, invalid.validate(test_shape));
    invalid = original;
    invalid.words[7] = @as(u32, @intFromEnum(Stage.gate_up)) | (321 << destination_shift);
    try std.testing.expectError(error.ProgramScratchOutOfBounds, invalid.validate(test_shape));
    invalid = original;
    invalid.words[7] = @intFromEnum(Stage.gate_up);
    try std.testing.expectError(error.ProgramScratchOverlap, invalid.validate(test_shape));
    var recorder: Recorder = .{};
    try std.testing.expectError(error.InvalidProgramOperands, recorder.append(.ffn_norm, 0));
    try std.testing.expectError(error.InvalidProgramOperands, recorder.appendRead(.embed, 0, .{ .block_base = 0 }));
    try std.testing.expectError(error.InvalidProgramOperands, recorder.appendWrite(.gate_up, 0, .{ .block_base = 0 }));
    try std.testing.expectError(error.ProgramScratchOutOfBounds, recorder.appendWrite(.ffn_norm, 0, .{ .block_base = 512 }));
    try std.testing.expectError(error.ProgramScratchOutOfBounds, recorder.appendRead(.down, 0, .{ .block_base = 65535 }));
    try std.testing.expectEqual(@as(u16, 0), recorder.program.len);
}
