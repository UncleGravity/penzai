//! Board-only diagnostic entry point. Both layouts use the normal GGUF loader,
//! immutable model install, TCP executor, and CPU winner/logit comparison.
const std = @import("std");
const cli = @import("cli/args.zig");
const llama = @import("llama/llama.zig");
const link_mod = @import("link");
const backend = @import("backend");
const shared = @import("shared");

const Layout = enum {
    default,
    relocated,

    fn buffers(self: Layout) backend.engine.runner.Buffers {
        return switch (self) {
            .default => .{},
            .relocated => .{
                .attention_norm = .{ .block_base = 256 },
                .attention_output = .{ .block_base = 384 },
                .ffn_norm = .{ .block_base = 384 },
                .ffn_intermediate = .{ .block_base = 0 },
                .final_norm = .{ .block_base = 128 },
            },
        };
    }
};

const Parsed = struct {
    layout: Layout = .default,
    command: cli.Command = .help,
};

fn parse(args: []const []const u8) cli.ParseError!Parsed {
    if (args.len == 0 or std.mem.eql(u8, args[0], "--help") or
        std.mem.eql(u8, args[0], "help")) return .{};
    const layout = std.meta.stringToEnum(Layout, args[0]) orelse return error.InvalidOption;
    const command = try cli.parse(args[1..]);
    switch (command) {
        .help, .verify_logits, .benchmark_hardware => {},
        else => return error.InvalidCommand,
    }
    return .{ .layout = layout, .command = command };
}

pub fn main(init: std.process.Init) !void {
    var out_buffer: [4096]u8 = undefined;
    var err_buffer: [1024]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(init.io, &out_buffer);
    var err = std.Io.File.stderr().writerStreaming(init.io, &err_buffer);
    run(init, &out.interface) catch |failure| {
        try out.interface.flush();
        try err.interface.print("error: {s}\n", .{@errorName(failure)});
        try err.interface.flush();
        std.process.exit(1);
    };
    try out.interface.flush();
}

fn run(init: std.process.Init, writer: *std.Io.Writer) !void {
    var iterator = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer iterator.deinit();
    _ = iterator.next();
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(init.gpa);
    while (iterator.next()) |arg| try args.append(init.gpa, arg);
    const parsed = try parse(args.items);
    const inference = switch (parsed.command) {
        .verify_logits, .benchmark_hardware => |options| options,
        .help => {
            try writer.writeAll(
                "usage: penzai-board-q8 default|relocated verify logits [normal inference options]\n" ++
                    "       penzai-board-q8 default|relocated benchmark hardware [normal inference options]\n" ++
                    "Set PENZAI_EXECUTOR_AUDIT to capture the installed program words and model hash.\n",
            );
            return;
        },
        else => unreachable,
    };
    const buffers = parsed.layout.buffers();
    try writer.print(
        "board_q8 schema=1 layout={s} attention_norm={d} attention_output={d}" ++
            " ffn_norm={d} ffn_intermediate={d} final_norm={d}\n",
        .{
            @tagName(parsed.layout),             buffers.attention_norm.block_base,
            buffers.attention_output.block_base, buffers.ffn_norm.block_base,
            buffers.ffn_intermediate.block_base, buffers.final_norm.block_base,
        },
    );
    try writer.flush();
    const options: llama.Options = .{
        .model_path = inference.model.?,
        .prompt = inference.prompt,
        .prompt_tokens = inference.prompt_tokens,
        .max_tokens = inference.max_tokens,
        .n_ctx = inference.context,
        .n_batch = inference.batch,
        .n_ubatch = inference.ubatch,
        .logits_tolerance = inference.tolerance,
        .chat_template = !inference.raw_prompt,
        .enable_thinking = inference.thinking,
        .metrics = @enumFromInt(@intFromEnum(inference.metrics)),
        .hardware_metrics = parsed.command == .benchmark_hardware,
        .device_label = inference.endpoint.label,
        .exact_tokens = inference.exact_tokens,
        .frontend = @enumFromInt(@intFromEnum(inference.frontend)),
        .buffers = buffers,
    };
    var link = try link_mod.TcpLink.connect(init.gpa, init.io, .{
        .host = inference.endpoint.host,
        .port = inference.endpoint.port,
    });
    defer link.deinit();
    switch (parsed.command) {
        .verify_logits => try llama.runLogitsCheck(init.io, init.gpa, writer, link_mod.Client.init(&link), options),
        .benchmark_hardware => try llama.runPrompt(init.io, init.gpa, writer, link_mod.Client.init(&link), options),
        else => unreachable,
    }
}

test "board diagnostic requires an explicit layout and reuses inference parsing" {
    const parsed = try parse(&.{ "relocated", "verify", "logits", "-m", "model.gguf", "--prompt-tokens", "13", "--exact-tokens" });
    try std.testing.expectEqual(Layout.relocated, parsed.layout);
    try std.testing.expectEqual(@as(?u32, 13), parsed.command.verify_logits.prompt_tokens);
    try std.testing.expect(parsed.command.verify_logits.exact_tokens);
    try std.testing.expectError(error.InvalidOption, parse(&.{ "automatic", "verify", "logits", "-m", "model.gguf" }));
    try std.testing.expectError(error.InvalidCommand, parse(&.{ "default", "run", "-m", "model.gguf" }));
}

test "board layouts produce distinct valid programs for every supported geometry" {
    for (shared.engine.model_spec.all_specs) |model| {
        const original = try backend.engine.runner.qwen3(model);
        const default = try backend.engine.runner.qwen3WithBuffers(model, Layout.default.buffers());
        try std.testing.expectEqualSlices(u32, original.slice(), default.slice());
        const relocated = try backend.engine.runner.qwen3WithBuffers(model, Layout.relocated.buffers());
        try relocated.validate(try shared.engine.program.Shape.fromModel(model));
        try std.testing.expect(!std.mem.eql(u32, default.slice(), relocated.slice()));
        try std.testing.expectEqual(@as(u32, 0x8000_0001), relocated.words[1]);
        try std.testing.expectEqual(@as(u32, 0xc000_0005), relocated.words[4]);
        try std.testing.expectEqual(@as(u32, 0xc000_0008), relocated.words[6]);
        try std.testing.expectEqual(@as(u32, 0x0060_0009), relocated.words[7]);
        try std.testing.expectEqual(@as(u32, 11), relocated.words[8]);
        const tail = try shared.engine.program.decode(relocated.words[relocated.len - 1]);
        try std.testing.expectEqual(@as(u16, 128), tail.source.block_base);
    }
}
