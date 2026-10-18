//! Metadata gate for the validated graph frontend. Operations and weights
//! are independently recognized from the actual GGML graph.
const std = @import("std");
const c = @import("c");
const shared = @import("shared");
const contract = shared.engine.model_spec;

/// Validated profiles share the same Qwen3 recognizer. The profile supplies
/// expected dimensions and parameters; graph operands still determine every
/// weight and operation. New hardware-supported shapes are not auto-enabled.
pub fn profile(value: contract.GgufMetadata) contract.SpecError!contract.ModelSpec {
    const spec = try contract.matchGgufMetadata(value);
    switch (spec.id) {
        .bonsai_1_7b, .bonsai_4b => return spec,
        else => return error.UnsupportedSpec,
    }
}

/// Model and weight combinations qualified for graph execution. Q2_0 here
/// means the pinned 64-value format, not another ternary storage encoding.
pub fn supportsFormat(id: contract.SpecId, format: contract.WeightFormat) bool {
    return switch (id) {
        .bonsai_1_7b => format == .q1_0 or format == .q2_0,
        .bonsai_4b => format == .q1_0,
        else => false,
    };
}

fn meta(comptime T: type, model: *const c.llama_model, key: [*:0]const u8) !T {
    var buffer: [128]u8 = undefined;
    const n = c.llama_model_meta_val_str(model, key, &buffer, buffer.len);
    if (n <= 0 or n >= buffer.len) return error.MissingMetadata;
    const text = buffer[0..@intCast(n)];
    return if (@typeInfo(T) == .float) std.fmt.parseFloat(T, text) else std.fmt.parseInt(T, text, 10);
}

pub fn metadata(model: *const c.llama_model) !shared.engine.model_spec.GgufMetadata {
    var architecture: [64]u8 = undefined;
    const n = c.llama_model_meta_val_str(model, "general.architecture", &architecture, architecture.len);
    if (n != 5 or !std.mem.eql(u8, architecture[0..5], "qwen3")) return error.UnsupportedArchitecture;
    const vocab = c.llama_model_get_vocab(model) orelse return error.InvalidModel;
    const result: shared.engine.model_spec.GgufMetadata = .{
        .architecture = "qwen3",
        .block_count = try meta(u32, model, "qwen3.block_count"),
        .context_length = try meta(u32, model, "qwen3.context_length"),
        .embedding_length = try meta(u32, model, "qwen3.embedding_length"),
        .feed_forward_length = try meta(u32, model, "qwen3.feed_forward_length"),
        .attention_head_count = try meta(u32, model, "qwen3.attention.head_count"),
        .attention_head_count_kv = try meta(u32, model, "qwen3.attention.head_count_kv"),
        .attention_key_length = try meta(u32, model, "qwen3.attention.key_length"),
        .attention_value_length = try meta(u32, model, "qwen3.attention.value_length"),
        .vocabulary_size = @intCast(c.llama_vocab_n_tokens(vocab)),
        .rope_original_context = try meta(u32, model, "qwen3.rope.scaling.original_context_length"),
        .rope_scaling_factor = try meta(f32, model, "qwen3.rope.scaling.factor"),
        .rope_freq_base = try meta(f32, model, "qwen3.rope.freq_base"),
        .rms_epsilon = try meta(f32, model, "qwen3.attention.layer_norm_rms_epsilon"),
    };
    _ = try profile(result);
    return result;
}
