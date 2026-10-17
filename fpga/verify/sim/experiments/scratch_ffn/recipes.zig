//! Emit five runner-authored FFN programs as 80 readmemh words.
//! Recipe 2 is restricted to hidden/FFN blocks 64/192; other recipes support
//! all three model pairs. Arithmetic remains fused while placement varies.

const std = @import("std");
const runner = @import("runner");
const scratch = runner.scratch_projection;

pub fn recipes() scratch.Error![5]scratch.Program {
    const legacy: scratch.FeedForwardPass = .{
        .input = .{ .block_base = 0 },
        .intermediate = .{ .block_base = 128 },
    };
    const relocated: scratch.FeedForwardPass = .{
        .input = .{ .block_base = 384 },
        .intermediate = .{ .block_base = 0 },
    };
    return .{
        // 0: original normalized-input and GateUp-output placements.
        try runner.scratchFeedForward(.{
            .blocks = 128,
            .ffn_blocks = 384,
            .mode = .fused,
            .passes = &.{legacy},
        }),
        // 1: swap the live regions, reaching input block 511 at hidden 128.
        try runner.scratchFeedForward(.{
            .blocks = 128,
            .ffn_blocks = 384,
            .mode = .fused,
            .passes = &.{relocated},
        }),
        // 2: move the smaller FFN's intermediate to the exact end of Q8 RAM.
        try runner.scratchFeedForward(.{
            .blocks = 64,
            .ffn_blocks = 192,
            .mode = .fused,
            .passes = &.{.{ .input = .{ .block_base = 0 }, .intermediate = .{ .block_base = 320 } }},
        }),
        // 3: baseline for two complete FFNs, reusing both spans after Down.
        try runner.scratchFeedForward(.{
            .blocks = 128,
            .ffn_blocks = 384,
            .mode = .fused,
            .passes = &.{ legacy, legacy },
        }),
        // 4: next pass's intermediate reuses the previous normalized-input region.
        try runner.scratchFeedForward(.{
            .blocks = 128,
            .ffn_blocks = 384,
            .mode = .fused,
            .passes = &.{ legacy, relocated },
        }),
    };
}

pub fn main(init: std.process.Init) !void {
    var buffer: [2048]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    for (try recipes()) |program|
        for (program.words) |word|
            try stdout.interface.print("{x:0>8}\n", .{word});
    try stdout.interface.flush();
}

test "FFN fixtures preserve input, intermediate, and Down source selections" {
    const generated = try recipes();
    for (generated, 0..) |program, index| {
        try program.validateFfn(64, 192);
        if (index == 2) {
            try std.testing.expectError(error.ScratchOutOfBounds, program.validateFfn(80, 304));
            try std.testing.expectError(error.ScratchOutOfBounds, program.validateFfn(128, 384));
        } else {
            try program.validateFfn(80, 304);
            try program.validateFfn(128, 384);
        }
        var updates: usize = 0;
        for (program.words) |word|
            if ((try scratch.decode(word)).op == .down) {
                updates += 1;
            };
        try std.testing.expectEqual(@as(usize, if (index >= 3) 2 else 1), updates);
    }
    try std.testing.expectEqualSlices(u32, &.{ 1, 0x405, 0x0040_0006 }, generated[0].words[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 0x00c0_0001, 0x00c0_0005, 6 }, generated[1].words[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0xa05, 0x00a0_0006 }, generated[2].words[0..3]);
    try std.testing.expectEqualSlices(u32, generated[0].words[0..3], generated[4].words[0..3]);
    try std.testing.expectEqualSlices(u32, generated[1].words[0..3], generated[4].words[3..6]);
}
