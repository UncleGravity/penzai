//! Recorded calls to the existing fused engine services.
//!
//! This prototype moves sequencing into a host-authored command list. Scratch
//! placement and service dependencies remain those of the current Qwen3 engine:
//! validation requires its canonical sequence, with optional NOPs. This is not
//! yet an arbitrary operation graph or a general scratch-memory interface.
//! FINAL_NORM and LM_HEAD are present in the installed list but skipped by
//! hardware when the execution request does not ask for logits.

const std = @import("std");

pub const max_words: usize = 512;
pub const layer_shift = 8;
pub const word_mask: u32 = 0x0000_3f1f;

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
};

pub const Instruction = struct {
    stage: Stage,
    layer: u6,
};

pub fn decode(word: u32) Error!Instruction {
    if (word & ~word_mask != 0) return error.InvalidProgramWord;
    const stage = std.enums.fromInt(Stage, @as(u5, @truncate(word))) orelse
        return error.InvalidProgramWord;
    const layer: u6 = @truncate(word >> layer_shift);
    if (stage == .nop and layer != 0) return error.InvalidProgramLayer;
    return .{ .stage = stage, .layer = layer };
}

pub const Program = struct {
    len: u16 = 0,
    words: [max_words]u32 = @splat(0),

    /// The caller must validate the length before taking this view.
    pub fn slice(self: *const Program) []const u32 {
        return self.words[0..self.len];
    }

    pub fn validate(self: *const Program, layers: u16) Error!void {
        if (self.len == 0 or self.len > max_words)
            return error.InvalidProgramLength;
        if (layers == 0 or layers > 64)
            return error.InvalidProgramLayerCount;
        for (self.words[self.len..]) |word|
            if (word != 0) return error.InvalidProgramPadding;

        const layer_stages = [_]Stage{
            .attn_norm, .qkv_rope, .kv_append, .attention,
            .o_resid,   .ffn_norm, .gate_up,   .down,
        };
        const layer_end = 1 + @as(usize, layers) * layer_stages.len;
        var ordinal: usize = 0;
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
            ordinal += 1;
        }
        if (ordinal != layer_end + 2) return error.InvalidProgramSequence;
    }
};

pub const Recorder = struct {
    program: Program = .{},

    pub fn append(self: *Recorder, stage: Stage, layer: u16) Error!void {
        if (self.program.len >= max_words) return error.ProgramFull;
        if (layer >= 64 or (stage == .nop and layer != 0))
            return error.InvalidProgramLayer;
        self.program.words[self.program.len] = @as(u32, @intFromEnum(stage)) |
            (@as(u32, layer) << layer_shift);
        self.program.len += 1;
    }

    pub fn finish(self: *const Recorder, layers: u16) Error!Program {
        try self.program.validate(layers);
        return self.program;
    }
};

/// Shared fixtures for device and wire tests. Production schedules belong to
/// the host's handwritten runner; this helper must not become a device default.
pub const testing = struct {
    pub fn qwen3(layers: u16) Error!Program {
        std.debug.assert(@import("builtin").is_test);
        if (layers == 0 or layers > 64) return error.InvalidProgramLayerCount;
        var recorder: Recorder = .{};
        try recorder.append(.embed, 0);
        for (0..layers) |layer| {
            for ([_]Stage{
                .attn_norm, .qkv_rope, .kv_append, .attention,
                .o_resid,   .ffn_norm, .gate_up,   .down,
            }) |stage| try recorder.append(stage, @intCast(layer));
        }
        try recorder.append(.final_norm, layers - 1);
        try recorder.append(.lm_head, layers - 1);
        return recorder.finish(layers);
    }
};

fn testProgram() !Program {
    var recorder: Recorder = .{};
    try recorder.append(.nop, 0);
    try recorder.append(.embed, 0);
    for (0..2) |layer| {
        for ([_]Stage{
            .attn_norm, .qkv_rope, .kv_append, .attention,
            .o_resid,   .ffn_norm, .gate_up,   .down,
        }) |stage| try recorder.append(stage, @intCast(layer));
        try recorder.append(.nop, 0);
    }
    try recorder.append(.final_norm, 1);
    try recorder.append(.nop, 0);
    try recorder.append(.lm_head, 1);
    try recorder.append(.nop, 0);
    return recorder.finish(2);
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
    try std.testing.expectError(error.InvalidProgramSequence, program.validate(2));
    program = try testProgram();
    program.words[3] = @intFromEnum(Stage.attention);
    try std.testing.expectError(error.InvalidProgramSequence, program.validate(2));
    program = try testProgram();
    program.words[11] = 0x201;
    try std.testing.expectError(error.InvalidProgramLayer, program.validate(2));
    program = try testProgram();
    program.words[11] = 0x001;
    try std.testing.expectError(error.InvalidProgramSequence, program.validate(2));
}

test "program rejects reserved bits opcodes malformed NOPs and padding" {
    for ([_]u32{ 0x20, 0x4000, 0x80000000, 3, 30 }) |word|
        try std.testing.expectError(error.InvalidProgramWord, decode(word));
    try std.testing.expectError(error.InvalidProgramLayer, decode(0x11f));
    var program = try testProgram();
    program.words[program.len] = 1;
    try std.testing.expectError(error.InvalidProgramPadding, program.validate(2));
    program = try testProgram();
    try std.testing.expectError(error.InvalidProgramLayerCount, program.validate(0));
    try std.testing.expectError(error.InvalidProgramLayerCount, program.validate(65));
    program.len = max_words + 1;
    try std.testing.expectError(error.InvalidProgramLength, program.validate(2));
    program.len = 0;
    try std.testing.expectError(error.InvalidProgramLength, program.validate(2));
}

test "recorder bounds command storage and layer encoding" {
    var recorder: Recorder = .{};
    try std.testing.expectError(error.InvalidProgramLayer, recorder.append(.embed, 64));
    try std.testing.expectError(error.InvalidProgramLayer, recorder.append(.nop, 1));
    for (0..max_words) |_| try recorder.append(.nop, 0);
    try std.testing.expectError(error.ProgramFull, recorder.append(.nop, 0));
    try std.testing.expectEqual(@as(u16, max_words), recorder.program.len);
}
