//! Handwritten Qwen3 schedule recorded once when the host installs a model.
//! Services retain their existing fused arithmetic and scratch placement.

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

pub fn qwen3(model: spec.ModelSpec) program.Error!program.Program {
    if (model.layers == 0 or model.layers > 64)
        return error.InvalidProgramLayerCount;
    var commands: program.Recorder = .{};
    try commands.append(.embed, 0);
    for (0..model.layers) |index| {
        const layer: u16 = @intCast(index);
        try commands.append(.attn_norm, layer);
        try commands.append(.qkv_rope, layer);
        try commands.append(.kv_append, layer);
        try commands.append(.attention, layer);
        try commands.append(.o_resid, layer);
        try commands.append(.ffn_norm, layer);
        try commands.append(.gate_up, layer);
        try commands.append(.down, layer);
    }
    try commands.append(.final_norm, model.layers - 1);
    try commands.append(.lm_head, model.layers - 1);
    return commands.finish(model.layers);
}

test "one handwritten runner records every supported Qwen3 model" {
    for (spec.all_specs) |model| {
        const recorded = try qwen3(model);
        try recorded.validate(model.layers);
        try std.testing.expectEqual(@as(u16, 3 + 8 * model.layers), recorded.len);
        try std.testing.expectEqual(@as(u32, 0), recorded.words[0]);
        const final = try program.decode(recorded.words[recorded.len - 1]);
        try std.testing.expectEqual(program.Stage.lm_head, final.stage);
        try std.testing.expectEqual(model.layers - 1, final.layer);
    }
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
