//! Handwritten Qwen3 schedule recorded once when the host installs a model.
//! Services retain their existing fused arithmetic and scratch placement.

const std = @import("std");
const shared = @import("shared");
const program = shared.engine.program;
const spec = shared.engine.model_spec;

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
