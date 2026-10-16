//! Emits six handwritten scratch recipes as 24 hexadecimal words for readmemh.
//! Runtime shapes are separate inputs; recipes 4 and 5 require 2048-wide vectors.

const std = @import("std");
const scratch = @import("scratch_experiment");

pub fn recipes() scratch.Error![6]scratch.Program {
    var fused0 = try scratch.Recorder.init(128);
    try fused0.normQ8(.{ .block_base = 0 });
    var fused256 = try scratch.Recorder.init(128);
    try fused256.normQ8(.{ .block_base = 256 });

    var split0 = try scratch.Recorder.init(128);
    try split0.normF32(.{ .row_base = 0 });
    try split0.packQ8(.{ .row_base = 0 }, .{ .block_base = 0 });
    var split256 = try scratch.Recorder.init(128);
    try split256.normF32(.{ .row_base = 0 });
    try split256.packQ8(.{ .row_base = 0 }, .{ .block_base = 256 });
    var split2048 = try scratch.Recorder.init(64);
    try split2048.normF32(.{ .row_base = 2048 });
    try split2048.packQ8(.{ .row_base = 2048 }, .{ .block_base = 256 });
    var split_boundary = try scratch.Recorder.init(64);
    try split_boundary.normF32(.{ .row_base = 2048 });
    try split_boundary.packQ8(.{ .row_base = 2048 }, .{ .block_base = 448 });

    return .{
        try fused0.finish(),   try fused256.finish(),  try split0.finish(),
        try split256.finish(), try split2048.finish(), try split_boundary.finish(),
    };
}

pub fn main(init: std.process.Init) !void {
    var buffer: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    for (try recipes()) |program|
        for (program.words) |word|
            try stdout.interface.print("{x:0>8}\n", .{word});
    try stdout.interface.flush();
}

test "fixture recipes cover both scratch offsets without encoding runtime shape" {
    const generated = try recipes();
    for (generated[0..4]) |program|
        for ([_]u16{ 64, 80, 128 }) |blocks|
            try program.validate(blocks);
    for (generated[4..]) |program| {
        try program.validate(64);
        try std.testing.expectError(error.ScratchOutOfBounds, program.validate(80));
        try std.testing.expectError(error.ScratchOutOfBounds, program.validate(128));
    }
    try std.testing.expectEqual(@as(u32, 0x0080_0001), generated[1].words[0]);
    try std.testing.expectEqual(@as(u32, 0x0080_4003), generated[4].words[1]);
    try std.testing.expectEqual(@as(u32, 0x0000_4002), generated[5].words[0]);
    try std.testing.expectEqual(@as(u32, 0x00e0_4003), generated[5].words[1]);
}
