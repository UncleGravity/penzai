//! Experimental handwritten scratch commands feeding real O/residual projection.
//!
//! Each pass normalizes residual R, optionally materializes FP32 Query scratch,
//! quantizes to a selected Q8 span, and projects that span back into residual R.
//! Projection completes before the next pass may reuse either scratch span.
//! This format is independent of the installed whole-model program ABI.

const std = @import("std");
const scratch = @import("scratch_experiment.zig");

pub const Fp32Scratch = scratch.Fp32Scratch;
pub const Q8Scratch = scratch.Q8Scratch;
pub const word_count = 16;
pub const Mode = enum { fused, split };
pub const Pass = struct {
    temporary: Fp32Scratch = .{ .row_base = 0 },
    q8: Q8Scratch,
};
pub const Options = struct {
    blocks: u16,
    mode: Mode,
    passes: []const Pass,
};

pub const Op = enum(u3) {
    end = 0,
    norm_q8 = 1,
    norm_f32 = 2,
    pack_q8 = 3,
    project = 4,
};
pub const Error = scratch.Error || error{ UninitializedQ8, MissingEnd };
pub const Instruction = struct {
    op: Op,
    temporary: Fp32Scratch,
    q8: Q8Scratch,
};

pub fn decode(word: u32) Error!Instruction {
    if (word & 0xff00_0000 != 0) return error.InvalidReserved;
    const op = std.enums.fromInt(Op, @as(u3, @truncate(word))) orelse
        return error.InvalidOpcode;
    const temporary: Fp32Scratch = .{ .row_base = @intCast((word >> 3) & 0xfff) };
    const q8: Q8Scratch = .{ .block_base = @intCast((word >> 15) & 0x1ff) };
    switch (op) {
        .end => if (word != 0) return error.InvalidOperands,
        .norm_q8, .project => if (temporary.row_base != 0) return error.InvalidOperands,
        .norm_f32 => if (q8.block_base != 0) return error.InvalidOperands,
        .pack_q8 => {},
    }
    return .{ .op = op, .temporary = temporary, .q8 = q8 };
}

pub const Program = struct {
    words: [word_count]u32 = @splat(0),

    /// Check the author's serial schedule and buffer ownership. No scheduling,
    /// allocation, overlap detection, or graph rewriting is performed.
    pub fn validate(self: Program, blocks: u16) Error!void {
        try validateShape(blocks);
        var phase: enum { norm, pack, project, ended } = .norm;
        var temporary: Fp32Scratch = .{ .row_base = 0 };
        var q8: Q8Scratch = .{ .block_base = 0 };
        var passes: usize = 0;
        for (self.words) |word| {
            const instruction = try decode(word);
            switch (phase) {
                .norm => switch (instruction.op) {
                    .end => {
                        if (passes == 0) return error.InvalidSequence;
                        phase = .ended;
                    },
                    .norm_q8 => {
                        try validateQ8(instruction.q8, blocks);
                        q8 = instruction.q8;
                        phase = .project;
                    },
                    .norm_f32 => {
                        try validateFp32(instruction.temporary, blocks);
                        temporary = instruction.temporary;
                        phase = .pack;
                    },
                    .pack_q8 => return error.UninitializedTemporary,
                    .project => return error.UninitializedQ8,
                },
                .pack => {
                    if (instruction.op != .pack_q8) return error.InvalidSequence;
                    if (instruction.temporary.row_base != temporary.row_base)
                        return error.UninitializedTemporary;
                    try validateQ8(instruction.q8, blocks);
                    q8 = instruction.q8;
                    phase = .project;
                },
                .project => {
                    if (instruction.op != .project) return error.InvalidSequence;
                    if (instruction.q8.block_base != q8.block_base)
                        return error.UninitializedQ8;
                    passes += 1;
                    phase = .norm;
                },
                .ended => if (instruction.op != .end) return error.InvalidSequence,
            }
        }
        if (phase != .ended) return error.MissingEnd;
    }
};

pub const Recorder = struct {
    blocks: u16,
    program: Program = .{},
    used: u8 = 0,

    pub fn init(blocks: u16) Error!Recorder {
        try validateShape(blocks);
        return .{ .blocks = blocks };
    }

    pub fn normQ8(self: *Recorder, output: Q8Scratch) Error!void {
        try validateQ8(output, self.blocks);
        try self.append(.norm_q8, .{ .row_base = 0 }, output);
    }

    pub fn normF32(self: *Recorder, temporary: Fp32Scratch) Error!void {
        try validateFp32(temporary, self.blocks);
        try self.append(.norm_f32, temporary, .{ .block_base = 0 });
    }

    pub fn packQ8(self: *Recorder, temporary: Fp32Scratch, output: Q8Scratch) Error!void {
        try validateFp32(temporary, self.blocks);
        try validateQ8(output, self.blocks);
        try self.append(.pack_q8, temporary, output);
    }

    pub fn project(self: *Recorder, input: Q8Scratch) Error!void {
        try validateQ8(input, self.blocks);
        try self.append(.project, .{ .row_base = 0 }, input);
    }

    /// END and all unused slots are zero from initialization.
    pub fn finish(self: *const Recorder) Error!Program {
        try self.program.validate(self.blocks);
        return self.program;
    }

    fn append(self: *Recorder, op: Op, temporary: Fp32Scratch, q8: Q8Scratch) Error!void {
        if (self.used >= word_count - 1) return error.ProgramFull;
        self.program.words[self.used] = @as(u32, @intFromEnum(op)) |
            (@as(u32, temporary.row_base) << 3) |
            (@as(u32, q8.block_base) << 15);
        self.used += 1;
    }
};

fn validateShape(blocks: u16) Error!void {
    // O projection's 16 or 32 attention heads match these two hidden widths.
    if (blocks != 64 and blocks != 128) return error.UnsupportedShape;
}

fn validateFp32(view: Fp32Scratch, blocks: u16) Error!void {
    if (@as(u32, view.row_base) + @as(u32, blocks) * 32 > scratch.query_rows)
        return error.ScratchOutOfBounds;
}

fn validateQ8(view: Q8Scratch, blocks: u16) Error!void {
    if (@as(u32, view.block_base) + blocks > scratch.q8_blocks)
        return error.ScratchOutOfBounds;
}

test "serial projection consumes the selected Q8 span before its reuse" {
    var recorder = try Recorder.init(64);
    for (0..2) |_| {
        try recorder.normF32(.{ .row_base = 2048 });
        try recorder.packQ8(.{ .row_base = 2048 }, .{ .block_base = 448 });
        try recorder.project(.{ .block_base = 448 });
    }
    const program = try recorder.finish();
    try std.testing.expectEqualSlices(u32, &.{
        0x0000_4002, 0x00e0_4003, 0x00e0_0004,
        0x0000_4002, 0x00e0_4003, 0x00e0_0004,
    }, program.words[0..6]);
    for (program.words[6..]) |word| try std.testing.expectEqual(@as(u32, 0), word);
    try std.testing.expectError(error.ScratchOutOfBounds, program.validate(128));
}

test "projection rejects uninitialized spans and overwriting a pending input" {
    var empty: Program = .{};
    try std.testing.expectError(error.InvalidSequence, empty.validate(64));
    empty.words[0] = 4;
    try std.testing.expectError(error.UninitializedQ8, empty.validate(64));
    empty.words[0] = 3;
    try std.testing.expectError(error.UninitializedTemporary, empty.validate(64));

    var recorder = try Recorder.init(64);
    try recorder.normQ8(.{ .block_base = 0 });
    try recorder.project(.{ .block_base = 256 });
    try std.testing.expectError(error.UninitializedQ8, recorder.finish());
    recorder.program.words[1] = 1;
    try std.testing.expectError(error.InvalidSequence, recorder.finish());
    recorder.program.words[1] = 0;
    try std.testing.expectError(error.InvalidSequence, recorder.finish());

    recorder = try Recorder.init(64);
    try recorder.normF32(.{ .row_base = 0 });
    try recorder.packQ8(.{ .row_base = 1 }, .{ .block_base = 0 });
    try recorder.project(.{ .block_base = 0 });
    try std.testing.expectError(error.UninitializedTemporary, recorder.finish());
}

test "projection recipe length supports five split or seven fused passes" {
    var split = try Recorder.init(128);
    for (0..5) |_| {
        try split.normF32(.{ .row_base = 0 });
        try split.packQ8(.{ .row_base = 0 }, .{ .block_base = 384 });
        try split.project(.{ .block_base = 384 });
    }
    _ = try split.finish();
    try std.testing.expectError(error.ProgramFull, split.normF32(.{ .row_base = 0 }));
    split.program.words[15] = 1;
    try std.testing.expectError(error.MissingEnd, split.program.validate(128));

    var fused = try Recorder.init(64);
    for (0..7) |_| {
        try fused.normQ8(.{ .block_base = 448 });
        try fused.project(.{ .block_base = 448 });
    }
    _ = try fused.finish();
    try fused.normQ8(.{ .block_base = 448 });
    try std.testing.expectError(error.ProgramFull, fused.project(.{ .block_base = 448 }));
    try std.testing.expectError(error.InvalidSequence, fused.finish());
}

test "projection words and launch shapes retain exact bounded encodings" {
    try std.testing.expectError(error.UnsupportedShape, Recorder.init(80));
    for ([_]u32{ 1 << 24, 1 << 31 }) |word|
        try std.testing.expectError(error.InvalidReserved, decode(word));
    for (5..8) |op|
        try std.testing.expectError(error.InvalidOpcode, decode(@intCast(op)));
    for ([_]u32{ 8, 9, 12, 0x8002 }) |word|
        try std.testing.expectError(error.InvalidOperands, decode(word));

    var recorder = try Recorder.init(128);
    try std.testing.expectError(error.ScratchOutOfBounds, recorder.normF32(.{ .row_base = 1 }));
    try std.testing.expectError(error.ScratchOutOfBounds, recorder.project(.{ .block_base = 385 }));
    try recorder.normQ8(.{ .block_base = 384 });
    try recorder.project(.{ .block_base = 384 });
    const valid = try recorder.finish();
    var invalid = valid;
    invalid.words[3] = 1;
    try std.testing.expectError(error.InvalidSequence, invalid.validate(128));
    invalid = valid;
    invalid.words[15] = 0x8000_0000;
    try std.testing.expectError(error.InvalidReserved, invalid.validate(128));
}
