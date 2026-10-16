//! Emit seven runner-authored projection programs as 112 readmemh words.
//! Only recipe 4 is restricted to 2048-wide vectors; the others support 4096.

const std = @import("std");
const runner = @import("runner");
const scratch = runner.scratch_projection;

pub fn recipes() scratch.Error![7]scratch.Program {
    return .{
        // 0: two fused passes, reusing the default Q8 span.
        try runner.scratchProjection(.{
            .blocks = 128,
            .mode = .fused,
            .passes = &.{ .{ .q8 = .{ .block_base = 0 } }, .{ .q8 = .{ .block_base = 0 } } },
        }),
        // 1: equivalent split passes, reusing Query and Q8 after projection.
        try runner.scratchProjection(.{
            .blocks = 128,
            .mode = .split,
            .passes = &.{ .{ .q8 = .{ .block_base = 0 } }, .{ .q8 = .{ .block_base = 0 } } },
        }),
        // 2 and 3: relocate both producer and real projection consumer.
        try runner.scratchProjection(.{
            .blocks = 128,
            .mode = .fused,
            .passes = &.{ .{ .q8 = .{ .block_base = 256 } }, .{ .q8 = .{ .block_base = 256 } } },
        }),
        try runner.scratchProjection(.{
            .blocks = 128,
            .mode = .split,
            .passes = &.{ .{ .q8 = .{ .block_base = 256 } }, .{ .q8 = .{ .block_base = 256 } } },
        }),
        // 4: both arenas' final addresses are used at width 2048.
        try runner.scratchProjection(.{
            .blocks = 64,
            .mode = .split,
            .passes = &.{
                .{ .temporary = .{ .row_base = 2048 }, .q8 = .{ .block_base = 448 } },
                .{ .temporary = .{ .row_base = 2048 }, .q8 = .{ .block_base = 448 } },
            },
        }),
        // 5: change Q8 location between passes, then deliberately reuse it.
        try runner.scratchProjection(.{
            .blocks = 128,
            .mode = .split,
            .passes = &.{
                .{ .q8 = .{ .block_base = 0 } },
                .{ .q8 = .{ .block_base = 256 } },
                .{ .q8 = .{ .block_base = 0 } },
            },
        }),
        // 6: fused baseline with the same three residual updates as recipe 5.
        try runner.scratchProjection(.{
            .blocks = 128,
            .mode = .fused,
            .passes = &.{
                .{ .q8 = .{ .block_base = 0 } },
                .{ .q8 = .{ .block_base = 0 } },
                .{ .q8 = .{ .block_base = 0 } },
            },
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

test "runner fixtures pair equal projection counts and preserve selected Q8 offsets" {
    const generated = try recipes();
    for (generated, 0..) |program, index| {
        try program.validate(64);
        if (index == 4) {
            try std.testing.expectError(error.ScratchOutOfBounds, program.validate(128));
        } else {
            try program.validate(128);
        }
        var projections: usize = 0;
        for (program.words) |word|
            if ((try scratch.decode(word)).op == .project) {
                projections += 1;
            };
        try std.testing.expectEqual(@as(usize, if (index >= 5) 3 else 2), projections);
    }
    try std.testing.expectEqual(@as(u32, 0x0080_0004), generated[2].words[1]);
    try std.testing.expectEqual(@as(u32, 0x00e0_0004), generated[4].words[2]);
    try std.testing.expectEqual(@as(u32, 0x0080_0004), generated[5].words[5]);
    try std.testing.expectEqual(@as(u32, 4), generated[5].words[8]);
}
