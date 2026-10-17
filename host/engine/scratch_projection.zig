//! Experimental handwritten scratch commands feeding real residual projections.
//!
//! Each pass normalizes residual R, optionally materializes FP32 Query scratch,
//! quantizes to a selected Q8 span, then runs O or fused GateUp/SwiGLU/Q8 + Down.
//! Each residual update completes before the next pass may reuse scratch.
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
pub const FeedForwardPass = struct {
    temporary: Fp32Scratch = .{ .row_base = 0 },
    input: Q8Scratch,
    intermediate: Q8Scratch,
};
pub const FeedForwardOptions = struct {
    blocks: u16,
    ffn_blocks: u16,
    mode: Mode,
    passes: []const FeedForwardPass,
};

pub const Op = enum(u3) {
    end = 0,
    norm_q8 = 1,
    norm_f32 = 2,
    pack_q8 = 3,
    project = 4,
    gate_up = 5,
    down = 6,
};
pub const Error = scratch.Error || error{ UninitializedQ8, MissingEnd, ScratchOverlap };
pub const Instruction = struct {
    op: Op,
    temporary: Fp32Scratch,
    q8: Q8Scratch,
    intermediate: Q8Scratch,
};

pub fn decode(word: u32) Error!Instruction {
    if (word & 0xff00_0000 != 0) return error.InvalidReserved;
    const op = std.enums.fromInt(Op, @as(u3, @truncate(word))) orelse
        return error.InvalidOpcode;
    const temporary: Fp32Scratch = .{ .row_base = @intCast((word >> 3) & 0xfff) };
    const q8: Q8Scratch = .{ .block_base = @intCast((word >> 15) & 0x1ff) };
    switch (op) {
        .end => if (word != 0) return error.InvalidOperands,
        .norm_q8, .project, .down => if (temporary.row_base != 0) return error.InvalidOperands,
        .norm_f32 => if (q8.block_base != 0) return error.InvalidOperands,
        .pack_q8 => {},
        .gate_up => if (word & 0x7000 != 0) return error.InvalidReserved,
    }
    return .{
        .op = op,
        .temporary = if (op == .gate_up) .{ .row_base = 0 } else temporary,
        .q8 = q8,
        .intermediate = .{ .block_base = if (op == .gate_up) @intCast((word >> 3) & 0x1ff) else 0 },
    };
}

pub const Program = struct {
    words: [word_count]u32 = @splat(0),

    /// O-only compatibility entry point. Checks the author's serial schedule;
    /// never schedules commands, allocates scratch, or rewrites a graph.
    pub fn validate(self: Program, blocks: u16) Error!void {
        try validateShape(blocks);
        try self.validateSchedule(blocks, null);
    }

    /// Enables FFN commands and checks both live Q8 spans. O commands remain
    /// available at their supported hidden widths when authoring mixed passes.
    pub fn validateFfn(self: Program, blocks: u16, ffn_blocks: u16) Error!void {
        try validateFfnShape(blocks, ffn_blocks);
        try self.validateSchedule(blocks, ffn_blocks);
    }

    fn validateSchedule(self: Program, blocks: u16, ffn_blocks: ?u16) Error!void {
        var phase: enum { norm, pack, consume, down, ended } = .norm;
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
                        phase = .consume;
                    },
                    .norm_f32 => {
                        try validateFp32(instruction.temporary, blocks);
                        temporary = instruction.temporary;
                        phase = .pack;
                    },
                    .pack_q8 => return error.UninitializedTemporary,
                    .project, .gate_up, .down => return error.UninitializedQ8,
                },
                .pack => {
                    if (instruction.op != .pack_q8) return error.InvalidSequence;
                    if (instruction.temporary.row_base != temporary.row_base)
                        return error.UninitializedTemporary;
                    try validateQ8(instruction.q8, blocks);
                    q8 = instruction.q8;
                    phase = .consume;
                },
                .consume => {
                    if (instruction.op != .project and instruction.op != .gate_up)
                        return error.InvalidSequence;
                    if (instruction.q8.block_base != q8.block_base)
                        return error.UninitializedQ8;
                    if (instruction.op == .gate_up) {
                        const intermediate_blocks = ffn_blocks orelse return error.UnsupportedShape;
                        try validateGateUp(q8, blocks, instruction.intermediate, intermediate_blocks);
                        q8 = instruction.intermediate;
                        phase = .down;
                    } else {
                        try validateShape(blocks);
                        passes += 1;
                        phase = .norm;
                    }
                },
                .down => {
                    if (instruction.op != .down) return error.InvalidSequence;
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
    ffn_blocks: ?u16 = null,
    program: Program = .{},
    used: u8 = 0,

    pub fn init(blocks: u16) Error!Recorder {
        try validateShape(blocks);
        return .{ .blocks = blocks };
    }

    pub fn initFfn(blocks: u16, ffn_blocks: u16) Error!Recorder {
        try validateFfnShape(blocks, ffn_blocks);
        return .{ .blocks = blocks, .ffn_blocks = ffn_blocks };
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
        try validateShape(self.blocks);
        try validateQ8(input, self.blocks);
        try self.append(.project, .{ .row_base = 0 }, input);
    }

    /// Gate and Up projection, activation, and Q8 packing stay fused. Input
    /// remains live until this command finishes, so its output cannot overlap.
    pub fn gateUp(self: *Recorder, input: Q8Scratch, intermediate: Q8Scratch) Error!void {
        const intermediate_blocks = self.ffn_blocks orelse return error.UnsupportedShape;
        try validateGateUp(input, self.blocks, intermediate, intermediate_blocks);
        try self.appendWord(@as(u32, @intFromEnum(Op.gate_up)) |
            (@as(u32, intermediate.block_base) << 3) |
            (@as(u32, input.block_base) << 15));
    }

    pub fn down(self: *Recorder, input: Q8Scratch) Error!void {
        const intermediate_blocks = self.ffn_blocks orelse return error.UnsupportedShape;
        try validateQ8(input, intermediate_blocks);
        try self.append(.down, .{ .row_base = 0 }, input);
    }

    /// END and all unused slots are zero from initialization.
    pub fn finish(self: *const Recorder) Error!Program {
        if (self.ffn_blocks) |ffn_blocks|
            try self.program.validateFfn(self.blocks, ffn_blocks)
        else
            try self.program.validate(self.blocks);
        return self.program;
    }

    fn append(self: *Recorder, op: Op, temporary: Fp32Scratch, q8: Q8Scratch) Error!void {
        try self.appendWord(@as(u32, @intFromEnum(op)) |
            (@as(u32, temporary.row_base) << 3) |
            (@as(u32, q8.block_base) << 15));
    }

    fn appendWord(self: *Recorder, word: u32) Error!void {
        if (self.used >= word_count - 1) return error.ProgramFull;
        self.program.words[self.used] = word;
        self.used += 1;
    }
};

fn validateShape(blocks: u16) Error!void {
    // O projection's 16 or 32 attention heads match these two hidden widths.
    if (blocks != 64 and blocks != 128) return error.UnsupportedShape;
}

fn validateFfnShape(blocks: u16, ffn_blocks: u16) Error!void {
    if (blocks != 64 and blocks != 80 and blocks != 128) return error.UnsupportedShape;
    if (ffn_blocks != 192 and ffn_blocks != 304 and ffn_blocks != 384)
        return error.UnsupportedShape;
}

fn validateGateUp(input: Q8Scratch, blocks: u16, intermediate: Q8Scratch, ffn_blocks: u16) Error!void {
    try validateQ8(input, blocks);
    try validateQ8(intermediate, ffn_blocks);
    if (@as(u32, input.block_base) < @as(u32, intermediate.block_base) + ffn_blocks and
        @as(u32, intermediate.block_base) < @as(u32, input.block_base) + blocks)
        return error.ScratchOverlap;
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
    try std.testing.expectError(error.InvalidOpcode, decode(7));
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

test "FFN spans fit both dimensions and cannot overlap while GateUp reads input" {
    for ([_]u16{ 64, 80, 128 }, [_]u16{ 192, 304, 384 }) |blocks, ffn_blocks| {
        var recorder = try Recorder.initFfn(blocks, ffn_blocks);
        for ([_]Q8Scratch{ .{ .block_base = 0 }, .{ .block_base = 384 } }, [_]Q8Scratch{ .{ .block_base = 128 }, .{ .block_base = 0 } }) |input, intermediate| {
            try recorder.normQ8(input);
            try recorder.gateUp(input, intermediate);
            try recorder.down(intermediate);
        }
        const valid = try recorder.finish();
        try valid.validateFfn(blocks, ffn_blocks);
        try std.testing.expectError(error.UnsupportedShape, valid.validate(blocks));
        try std.testing.expectError(error.ScratchOverlap, recorder.gateUp(.{ .block_base = 0 }, .{ .block_base = blocks - 1 }));
        try std.testing.expectError(error.ScratchOverlap, recorder.gateUp(.{ .block_base = ffn_blocks - 1 }, .{ .block_base = 0 }));
        try std.testing.expectError(error.ScratchOutOfBounds, recorder.gateUp(.{ .block_base = 0 }, .{ .block_base = 513 - ffn_blocks }));
        try std.testing.expectError(error.ScratchOutOfBounds, recorder.gateUp(.{ .block_base = 513 - blocks }, .{ .block_base = 0 }));
        try std.testing.expectError(error.ScratchOutOfBounds, recorder.down(.{ .block_base = 65535 }));
    }
    try std.testing.expectError(error.UnsupportedShape, Recorder.initFfn(63, 192));
    try std.testing.expectError(error.UnsupportedShape, Recorder.initFfn(64, 193));
    var eighty = try Recorder.initFfn(80, 304);
    try std.testing.expectError(error.UnsupportedShape, eighty.project(.{ .block_base = 0 }));
    const o_program: Program = .{ .words = .{ 1, 4 } ++ .{0} ** 14 };
    try std.testing.expectError(error.UnsupportedShape, o_program.validateFfn(80, 304));
}

test "FFN rejects missing stages, stale later-pass input, overlap, and malformed fields" {
    var recorder = try Recorder.initFfn(64, 192);
    for (0..2) |_| {
        try recorder.normQ8(.{ .block_base = 0 });
        try recorder.gateUp(.{ .block_base = 0 }, .{ .block_base = 320 });
        try recorder.down(.{ .block_base = 320 });
    }
    const valid = try recorder.finish();
    try std.testing.expectEqualSlices(u32, &.{ 1, 0x0000_0a05, 0x00a0_0006 }, valid.words[0..3]);
    const gate = try decode(valid.words[1]);
    try std.testing.expectEqual(@as(u16, 320), gate.intermediate.block_base);
    try std.testing.expectEqual(@as(u16, 0), gate.temporary.row_base);
    var invalid = valid;
    invalid.words[4] |= 1 << 15;
    try std.testing.expectError(error.UninitializedQ8, invalid.validateFfn(64, 192));
    invalid = valid;
    invalid.words[5] = 6;
    try std.testing.expectError(error.UninitializedQ8, invalid.validateFfn(64, 192));
    invalid = valid;
    invalid.words[4] = 5 | (63 << 3);
    try std.testing.expectError(error.ScratchOverlap, invalid.validateFfn(64, 192));
    invalid = valid;
    invalid.words[4] = 5 | (321 << 3);
    try std.testing.expectError(error.ScratchOutOfBounds, invalid.validateFfn(64, 192));
    for ([_]usize{ 1, 2, 4, 5 }) |index| {
        invalid = valid;
        invalid.words[index] = 0;
        try std.testing.expectError(error.InvalidSequence, invalid.validateFfn(64, 192));
    }
    invalid = valid;
    invalid.words[2] = 1;
    try std.testing.expectError(error.InvalidSequence, invalid.validateFfn(64, 192));
    invalid = valid;
    invalid.words[15] = 5;
    try std.testing.expectError(error.InvalidSequence, invalid.validateFfn(64, 192));
    for (12..15) |bit|
        try std.testing.expectError(error.InvalidReserved, decode(5 | (@as(u32, 1) << @intCast(bit))));
    try std.testing.expectError(error.InvalidOperands, decode(6 | 8));
    try std.testing.expectError(error.InvalidReserved, decode(6 | (1 << 24)));
}

test "FFN serial recorder reserves END for five fused or three split passes" {
    var fused = try Recorder.initFfn(128, 384);
    for (0..5) |_| {
        try fused.normQ8(.{ .block_base = 384 });
        try fused.gateUp(.{ .block_base = 384 }, .{ .block_base = 0 });
        try fused.down(.{ .block_base = 0 });
    }
    _ = try fused.finish();
    try std.testing.expectError(error.ProgramFull, fused.normQ8(.{ .block_base = 384 }));
    fused.program.words[15] = 1;
    try std.testing.expectError(error.MissingEnd, fused.program.validateFfn(128, 384));
    var split = try Recorder.initFfn(64, 192);
    for (0..3) |_| {
        try split.normF32(.{ .row_base = 2048 });
        try split.packQ8(.{ .row_base = 2048 }, .{ .block_base = 448 });
        try split.gateUp(.{ .block_base = 448 }, .{ .block_base = 256 });
        try split.down(.{ .block_base = 256 });
    }
    _ = try split.finish();
    try split.normF32(.{ .row_base = 2048 });
    try split.packQ8(.{ .row_base = 2048 }, .{ .block_base = 448 });
    try split.gateUp(.{ .block_base = 448 }, .{ .block_base = 256 });
    try std.testing.expectError(error.ProgramFull, split.down(.{ .block_base = 256 }));
    try std.testing.expectError(error.InvalidSequence, split.finish());
}
