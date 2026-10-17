//! Handwritten Qwen3 schedule recorded once when the host installs a model.
//! Services retain fused arithmetic; their Q8 scratch views are explicit.

const std = @import("std");
const shared = @import("shared");
const program = shared.engine.program;
const spec = shared.engine.model_spec;
pub const scratch_projection = @import("scratch_projection.zig");

/// Experimental serial passes over caller-selected views. The projection
/// updates residual R before the loop's next normalization reads it.
pub fn scratchProjection(options: scratch_projection.Options) scratch_projection.Error!scratch_projection.Program {
    var commands = try scratch_projection.Recorder.init(options.blocks);
    for (options.passes) |pass| {
        switch (options.mode) {
            .fused => {
                if (pass.temporary.row_base != 0) return error.InvalidOperands;
                try commands.normQ8(pass.q8);
            },
            .split => {
                try commands.normF32(pass.temporary);
                try commands.packQ8(pass.temporary, pass.q8);
            },
        }
        try commands.project(pass.q8);
    }
    return commands.finish();
}

/// Experimental FFN passes keep GateUp/SwiGLU/Q8 fused. The caller selects
/// separate live input/intermediate spans and may reuse them after Down has
/// updated residual R, before the next pass begins.
pub fn scratchFeedForward(options: scratch_projection.FeedForwardOptions) scratch_projection.Error!scratch_projection.Program {
    var commands = try scratch_projection.Recorder.initFfn(options.blocks, options.ffn_blocks);
    for (options.passes) |pass| {
        switch (options.mode) {
            .fused => {
                if (pass.temporary.row_base != 0) return error.InvalidOperands;
                try commands.normQ8(pass.input);
            },
            .split => {
                try commands.normF32(pass.temporary);
                try commands.packQ8(pass.temporary, pass.input);
            },
        }
        try commands.gateUp(pass.input, pass.intermediate);
        try commands.down(pass.intermediate);
    }
    return commands.finish();
}

pub const Buffers = struct {
    attention_norm: program.Q8View = .{ .block_base = 0 },
    attention_output: program.Q8View = .{ .block_base = 0 },
    ffn_norm: program.Q8View = .{ .block_base = 0 },
    ffn_intermediate: program.Q8View = .{ .block_base = 128 },
    final_norm: program.Q8View = .{ .block_base = 0 },
};

pub fn qwen3(model: spec.ModelSpec) program.Error!program.Program {
    return qwen3WithBuffers(model, .{});
}

/// Views may alias across completed serial stages; only GateUp's input and
/// output are live together. No allocation or automatic placement is involved.
pub fn qwen3WithBuffers(model: spec.ModelSpec, buffers: Buffers) program.Error!program.Program {
    const shape = try program.Shape.fromModel(model);
    var commands: program.Recorder = .{};
    try commands.append(.embed, 0);
    for (0..model.layers) |index| {
        const layer: u16 = @intCast(index);
        try commands.appendWrite(.attn_norm, layer, buffers.attention_norm);
        try commands.appendRead(.qkv_rope, layer, buffers.attention_norm);
        try commands.append(.kv_append, layer);
        try commands.appendWrite(.attention, layer, buffers.attention_output);
        try commands.appendRead(.o_resid, layer, buffers.attention_output);
        try commands.appendWrite(.ffn_norm, layer, buffers.ffn_norm);
        try commands.appendGateUp(layer, buffers.ffn_norm, buffers.ffn_intermediate);
        try commands.appendRead(.down, layer, buffers.ffn_intermediate);
    }
    try commands.appendWrite(.final_norm, model.layers - 1, buffers.final_norm);
    try commands.appendRead(.lm_head, model.layers - 1, buffers.final_norm);
    return commands.finish(shape);
}

test "one handwritten runner records every supported Qwen3 model" {
    for (spec.all_specs) |model| {
        const recorded = try qwen3(model);
        try recorded.validate(try program.Shape.fromModel(model));
        try std.testing.expectEqual(@as(u16, 3 + 8 * model.layers), recorded.len);
        try std.testing.expectEqual(@as(u32, 0), recorded.words[0]);
        const final = try program.decode(recorded.words[recorded.len - 1]);
        try std.testing.expectEqual(program.Stage.lm_head, final.stage);
        try std.testing.expectEqual(model.layers - 1, final.layer);
        try std.testing.expectEqual(@as(u32, 0x4000_0009), recorded.words[7]);
        try std.testing.expectEqual(@as(u32, 0x0020_000b), recorded.words[8]);
    }
}

test "installed runner keeps independent scratch roles and checks attention extent" {
    for (spec.all_specs) |model| {
        const relocated = try qwen3WithBuffers(model, .{
            .attention_norm = .{ .block_base = 256 },
            .attention_output = .{ .block_base = 384 },
            .ffn_norm = .{ .block_base = 384 },
            .ffn_intermediate = .{ .block_base = 0 },
            .final_norm = .{ .block_base = 128 },
        });
        try std.testing.expectEqual(@as(u32, 0x8000_0001), relocated.words[1]);
        try std.testing.expectEqual(@as(u32, 0x0040_0002), relocated.words[2]);
        try std.testing.expectEqual(@as(u32, 0xc000_0005), relocated.words[4]);
        try std.testing.expectEqual(@as(u32, 0x0060_0006), relocated.words[5]);
        try std.testing.expectEqual(@as(u32, 0x0060_0009), relocated.words[7]);
        try std.testing.expectEqual(@as(u32, 11), relocated.words[8]);
        const final = try program.decode(relocated.words[relocated.len - 1]);
        try std.testing.expectEqual(@as(u16, 128), final.source.block_base);
    }
    try std.testing.expectError(error.ProgramScratchOutOfBounds, qwen3WithBuffers(spec.bonsai_4b, .{
        .attention_output = .{ .block_base = 385 },
    }));
    try std.testing.expectError(error.ProgramScratchOverlap, qwen3WithBuffers(spec.bonsai_8b, .{
        .ffn_intermediate = .{ .block_base = 127 },
    }));
}

test "experimental runner authors repeated projection and deliberate scratch reuse" {
    const recorded = try scratchProjection(.{
        .blocks = 64,
        .mode = .split,
        .passes = &.{
            .{ .temporary = .{ .row_base = 2048 }, .q8 = .{ .block_base = 448 } },
            .{ .temporary = .{ .row_base = 0 }, .q8 = .{ .block_base = 0 } },
            .{ .temporary = .{ .row_base = 2048 }, .q8 = .{ .block_base = 448 } },
        },
    });
    try recorded.validate(64);
    try std.testing.expectEqualSlices(u32, recorded.words[0..3], recorded.words[6..9]);
    try std.testing.expectEqual(@as(u32, 4), recorded.words[5]);
    try std.testing.expectError(error.InvalidSequence, scratchProjection(.{
        .blocks = 64,
        .mode = .fused,
        .passes = &.{},
    }));
    try std.testing.expectError(error.InvalidOperands, scratchProjection(.{
        .blocks = 64,
        .mode = .fused,
        .passes = &.{.{ .temporary = .{ .row_base = 1 }, .q8 = .{ .block_base = 0 } }},
    }));
}

test "FFN runner relocates both live buffers and reuses them after residual updates" {
    const recorded = try scratchFeedForward(.{
        .blocks = 64,
        .ffn_blocks = 192,
        .mode = .split,
        .passes = &.{
            .{ .temporary = .{ .row_base = 2048 }, .input = .{ .block_base = 448 }, .intermediate = .{ .block_base = 256 } },
            .{ .input = .{ .block_base = 0 }, .intermediate = .{ .block_base = 320 } },
            .{ .temporary = .{ .row_base = 2048 }, .input = .{ .block_base = 448 }, .intermediate = .{ .block_base = 256 } },
        },
    });
    try recorded.validateFfn(64, 192);
    try std.testing.expectEqualSlices(u32, recorded.words[0..4], recorded.words[8..12]);
    try std.testing.expectEqual(@as(u32, 0x00e0_0805), recorded.words[2]);
    try std.testing.expectEqual(@as(u32, 0x00a0_0006), recorded.words[7]);
    try std.testing.expectError(error.InvalidSequence, scratchFeedForward(.{
        .blocks = 64,
        .ffn_blocks = 192,
        .mode = .fused,
        .passes = &.{},
    }));
    try std.testing.expectError(error.InvalidOperands, scratchFeedForward(.{
        .blocks = 64,
        .ffn_blocks = 192,
        .mode = .fused,
        .passes = &.{.{ .temporary = .{ .row_base = 1 }, .input = .{ .block_base = 0 }, .intermediate = .{ .block_base = 128 } }},
    }));
    try std.testing.expectError(error.ScratchOverlap, scratchFeedForward(.{
        .blocks = 128,
        .ffn_blocks = 384,
        .mode = .fused,
        .passes = &.{.{ .input = .{ .block_base = 0 }, .intermediate = .{ .block_base = 127 } }},
    }));
}
