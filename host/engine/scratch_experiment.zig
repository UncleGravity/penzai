//! Standalone scratch/fusion experiment; not the installed model-program ABI.
//!
//! A handwritten recipe selects either R -> Q8 or R -> Query -> Q8. R always
//! starts at row zero and remains unchanged. Query offsets count FP32 rows;
//! Q8 offsets count 32-value blocks. Shape and token mask are launch inputs.
//! The four encoded words are consumed directly by the experimental RTL.

const std = @import("std");

pub const word_count = 4;
pub const query_rows = 4096;
pub const q8_blocks = 512;

pub const Fp32Scratch = struct {
    row_base: u16,
};

pub const Q8Scratch = struct {
    block_base: u16,
};

pub const Op = enum(u3) {
    end = 0,
    norm_q8 = 1,
    norm_f32 = 2,
    pack_q8 = 3,
};

pub const Error = error{
    UnsupportedShape,
    ScratchOutOfBounds,
    InvalidReserved,
    InvalidOpcode,
    InvalidOperands,
    InvalidSequence,
    UninitializedTemporary,
    ProgramFull,
};

pub const Instruction = struct {
    op: Op,
    temporary: Fp32Scratch,
    output: Q8Scratch,
};

pub fn decode(word: u32) Error!Instruction {
    if (word & 0xff00_0000 != 0) return error.InvalidReserved;
    const op = std.enums.fromInt(Op, @as(u3, @truncate(word))) orelse
        return error.InvalidOpcode;
    const temporary: Fp32Scratch = .{ .row_base = @intCast((word >> 3) & 0xfff) };
    const output: Q8Scratch = .{ .block_base = @intCast((word >> 15) & 0x1ff) };
    switch (op) {
        .end => if (word != 0) return error.InvalidOperands,
        .norm_q8 => if (temporary.row_base != 0) return error.InvalidOperands,
        .norm_f32 => if (output.block_base != 0) return error.InvalidOperands,
        .pack_q8 => {},
    }
    return .{ .op = op, .temporary = temporary, .output = output };
}

pub const Program = struct {
    words: [word_count]u32 = @splat(0),

    /// Checks a schedule supplied by its author; never allocates or schedules.
    pub fn validate(self: Program, blocks: u16) Error!void {
        try validateShape(blocks);
        var instructions: [word_count]Instruction = undefined;
        for (self.words, &instructions) |word, *instruction|
            instruction.* = try decode(word);

        switch (instructions[0].op) {
            .norm_q8 => {
                try validateQ8(instructions[0].output, blocks);
                for (instructions[1..]) |instruction|
                    if (instruction.op != .end) return error.InvalidSequence;
            },
            .norm_f32 => {
                try validateFp32(instructions[0].temporary, blocks);
                if (instructions[1].op != .pack_q8)
                    return error.InvalidSequence;
                if (instructions[1].temporary.row_base != instructions[0].temporary.row_base)
                    return error.UninitializedTemporary;
                try validateQ8(instructions[1].output, blocks);
                for (instructions[2..]) |instruction|
                    if (instruction.op != .end) return error.InvalidSequence;
            },
            .pack_q8 => return error.UninitializedTemporary,
            .end => return error.InvalidSequence,
        }
    }
};

pub const Recorder = struct {
    blocks: u16,
    program: Program = .{},
    used: u3 = 0,

    pub fn init(blocks: u16) Error!Recorder {
        try validateShape(blocks);
        return .{ .blocks = blocks };
    }

    /// Existing fused arithmetic: residual row zero directly to Q8 scratch.
    pub fn normQ8(self: *Recorder, output: Q8Scratch) Error!void {
        try validateQ8(output, self.blocks);
        try self.append(.norm_q8, .{ .row_base = 0 }, output);
    }

    /// Materialize the normalized FP32 values in Query scratch.
    pub fn normF32(self: *Recorder, temporary: Fp32Scratch) Error!void {
        try validateFp32(temporary, self.blocks);
        try self.append(.norm_f32, temporary, .{ .block_base = 0 });
    }

    pub fn packQ8(self: *Recorder, temporary: Fp32Scratch, output: Q8Scratch) Error!void {
        try validateFp32(temporary, self.blocks);
        try validateQ8(output, self.blocks);
        try self.append(.pack_q8, temporary, output);
    }

    /// END and trailing padding stay zero; callers need not record them.
    pub fn finish(self: *const Recorder) Error!Program {
        try self.program.validate(self.blocks);
        return self.program;
    }

    fn append(self: *Recorder, op: Op, temporary: Fp32Scratch, output: Q8Scratch) Error!void {
        // The experiment permits at most two compute commands plus END.
        if (self.used >= 2) return error.ProgramFull;
        self.program.words[self.used] = @as(u32, @intFromEnum(op)) |
            (@as(u32, temporary.row_base) << 3) |
            (@as(u32, output.block_base) << 15);
        self.used += 1;
    }
};

fn validateShape(blocks: u16) Error!void {
    if (blocks != 64 and blocks != 80 and blocks != 128)
        return error.UnsupportedShape;
}

fn validateFp32(view: Fp32Scratch, blocks: u16) Error!void {
    if (@as(u32, view.row_base) + @as(u32, blocks) * 32 > query_rows)
        return error.ScratchOutOfBounds;
}

fn validateQ8(view: Q8Scratch, blocks: u16) Error!void {
    if (@as(u32, view.block_base) + blocks > q8_blocks)
        return error.ScratchOutOfBounds;
}

test "handwritten fused and split recipes encode selected scratch offsets" {
    var fused = try Recorder.init(128);
    try fused.normQ8(.{ .block_base = 256 });
    const fused_program = try fused.finish();
    try std.testing.expectEqualSlices(u32, &.{ 0x0080_0001, 0, 0, 0 }, &fused_program.words);

    var split = try Recorder.init(64);
    const temporary: Fp32Scratch = .{ .row_base = 2048 };
    try split.normF32(temporary);
    try split.packQ8(temporary, .{ .block_base = 256 });
    const split_program = try split.finish();
    try std.testing.expectEqualSlices(u32, &.{ 0x0000_4002, 0x0080_4003, 0, 0 }, &split_program.words);
    try std.testing.expectError(error.ScratchOutOfBounds, split_program.validate(80));
    try std.testing.expectError(error.ScratchOutOfBounds, split_program.validate(128));
}

test "recorder rejects unsupported shapes and out-of-bounds scratch without advancing" {
    for ([_]u16{ 0, 63, 65, 129, 65535 }) |blocks|
        try std.testing.expectError(error.UnsupportedShape, Recorder.init(blocks));
    var recorder = try Recorder.init(64);
    try std.testing.expectError(error.ScratchOutOfBounds, recorder.normF32(.{ .row_base = 2049 }));
    try std.testing.expectError(error.ScratchOutOfBounds, recorder.normF32(.{ .row_base = 65535 }));
    try std.testing.expectError(error.ScratchOutOfBounds, recorder.normQ8(.{ .block_base = 449 }));
    try std.testing.expectError(error.ScratchOutOfBounds, recorder.normQ8(.{ .block_base = 65535 }));
    try std.testing.expectEqual(@as(u3, 0), recorder.used);
    try recorder.normQ8(.{ .block_base = 448 });
    _ = try recorder.finish();
}

test "wire recipes reject reserved bits unknown opcodes and noncanonical operands" {
    for ([_]u32{ 1 << 24, 1 << 31 }) |word|
        try std.testing.expectError(error.InvalidReserved, decode(word));
    for (4..8) |op|
        try std.testing.expectError(error.InvalidOpcode, decode(@intCast(op)));
    for ([_]u32{ 8, 0x8000, 9, 0x8002 }) |word|
        try std.testing.expectError(error.InvalidOperands, decode(word));
    const last_nonzero: Program = .{ .words = .{ 1, 0, 0, 0x0100_0000 } };
    try std.testing.expectError(error.InvalidReserved, last_nonzero.validate(64));
}

test "recipes reject uninitialized scratch missing operations and commands after END" {
    for ([_]Program{
        .{},
        .{ .words = .{ 2, 0, 0, 0 } },
        .{ .words = .{ 1, 3, 0, 0 } },
        .{ .words = .{ 1, 0, 1, 0 } },
        .{ .words = .{ 2, 3, 0, 1 } },
    }) |program| try std.testing.expectError(error.InvalidSequence, program.validate(64));
    for ([_]Program{
        .{ .words = .{ 3, 0, 0, 0 } },
        .{ .words = .{ 2, 11, 0, 0 } },
    }) |program| try std.testing.expectError(error.UninitializedTemporary, program.validate(64));
    var recorder = try Recorder.init(64);
    try recorder.normF32(.{ .row_base = 0 });
    try recorder.packQ8(.{ .row_base = 0 }, .{ .block_base = 0 });
    try std.testing.expectError(error.ProgramFull, recorder.normQ8(.{ .block_base = 0 }));
    _ = try recorder.finish();
}

test "decoded recipes check exact FP32 and Q8 arena extents" {
    const q8_last: Program = .{ .words = .{ (384 << 15) | 1, 0, 0, 0 } };
    try q8_last.validate(128);
    const q8_overflow: Program = .{ .words = .{ (385 << 15) | 1, 0, 0, 0 } };
    try std.testing.expectError(error.ScratchOutOfBounds, q8_overflow.validate(128));
    const query_overflow: Program = .{ .words = .{ (2049 << 3) | 2, (2049 << 3) | 3, 0, 0 } };
    try std.testing.expectError(error.ScratchOutOfBounds, query_overflow.validate(64));
}
