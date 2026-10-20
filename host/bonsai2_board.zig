//! Progressive board qualification through the public opt-in transport only.
//! Synthetic arithmetic has explicit small oracles; this is not model quality.
const std = @import("std");
const shared = @import("shared");
const links = @import("link");
const rpc = shared.bonsai2;
const Range = shared.wire.TensorRange;
fn require(ok: bool) !void {
    if (!ok) return error.QualificationFailed;
}
fn view(region: u32, offset: u32) u32 {
    return region << 17 | offset;
}
fn record(op: u8, columns: u32, tokens: u32) rpc.Record {
    var r: rpc.Record = @splat(0);
    r[0] = 0x10000 | @as(u32, op);
    r[2] = columns << 16 | tokens;
    if (op == 3) r[11] = 16;
    return r;
}
fn sub(r: Range, offset: u64, bytes: u64) Range {
    return .{ .handle = r.handle, .offset = r.offset + offset, .nbytes = bytes };
}
fn bits(x: f32) u32 {
    return @bitCast(x);
}
fn value(b: []const u8, o: usize) f32 {
    return @bitCast(rpc.get32(b, o));
}
fn floats(b: []u8, o: usize, n: usize, x: f32) void {
    for (0..n) |i| rpc.put32(b, o + i * 4, bits(x));
}
const Plan = struct {
    words: [96]rpc.Record = undefined,
    relocations: [96]rpc.Relocation = undefined,
    n: usize = 0,
    nr: usize = 0,
    fn add(p: *Plan, r: rpc.Record) void {
        std.debug.assert(p.n < p.words.len);
        p.words[p.n] = r;
        p.n += 1;
    }
    fn bind(p: *Plan, slot: u32, r: Range) void {
        std.debug.assert(p.nr < p.relocations.len and p.n > 0);
        p.relocations[p.nr] = .{ .record_index = @intCast(p.n - 1), .address_slot = slot, .range = r };
        p.nr += 1;
    }
    fn dma(p: *Plan, store: bool, region: u32, offset: u32, r: Range) void {
        var cmd = record(if (store) 5 else 4, 0, 0);
        cmd[3] = @intCast(r.nbytes);
        cmd[if (store) 4 else 5] = view(region, offset);
        p.add(cmd);
        p.bind(0, r);
    }
};
const Diagnostic = struct {
    allocator: std.mem.Allocator,
    link: *links.TcpLink,
    out: *std.Io.Writer,
    session: u64 = 0,
    epoch: u32 = 0,
    position: u32 = 0,
    tag: u32 = 1,
    stages: u32 = 0,
    cycles: u64 = 0,
    fn header(d: *Diagnostic) rpc.Header {
        return .{ .session = d.session, .epoch = d.epoch };
    }
    fn call(d: *Diagnostic, action: rpc.Action, h: rpc.Header, body: []const u8) !rpc.Result {
        const b = try d.allocator.alloc(u8, rpc.header_len + body.len);
        defer d.allocator.free(b);
        try rpc.encodeHeader(h, b);
        @memcpy(b[rpc.header_len..], body);
        var reply = try d.link.bonsai2(action, b);
        defer reply.deinit(d.allocator);
        return rpc.decodeResult(reply.payload);
    }
    fn install(d: *Diagnostic, bindings: []const rpc.Binding) !void {
        const b = try d.allocator.alloc(u8, bindings.len * rpc.binding_len);
        defer d.allocator.free(b);
        for (bindings, 0..) |v, i| try rpc.encodeBinding(b[i * rpc.binding_len ..][0..rpc.binding_len], v);
        const r = try d.call(.install, .{ .epoch = 1, .binding_count = @intCast(bindings.len) }, b);
        d.session = r.session;
        d.epoch = r.epoch;
        d.position = r.committed_tokens;
        try require(r.status == 0 and !r.poisoned and d.session != 0 and d.epoch == 1 and d.position == 0);
    }
    fn execute(d: *Diagnostic, p: *Plan) !rpc.Result {
        const b = try d.allocator.alloc(u8, p.n * rpc.record_len + p.nr * rpc.relocation_len);
        defer d.allocator.free(b);
        for (p.words[0..p.n], 0..) |*v, i| {
            v[1] = d.tag;
            d.tag += 1;
            try rpc.encodeRecord(v.*, b[i * rpc.record_len ..][0..rpc.record_len]);
        }
        for (p.relocations[0..p.nr], 0..) |v, i| try rpc.encodeRelocation(b[p.n * rpc.record_len + i * rpc.relocation_len ..][0..rpc.relocation_len], v);
        var h = d.header();
        h.first_position = d.position;
        h.token_count = 1;
        h.record_count = @intCast(p.n);
        h.relocation_count = @intCast(p.nr);
        const r = try d.call(.execute, h, b);
        try require(r.session == d.session and r.epoch == d.epoch);
        if (r.status == 0) {
            try require(!r.poisoned and !r.quarantined and r.completed_records == p.n and r.failed_record == 0xffffffff and r.committed_tokens == d.position + 1);
            d.position = r.committed_tokens;
        } else try require(r.poisoned and r.committed_tokens == d.position);
        d.cycles += r.cycles;
        return r;
    }
    fn pass(d: *Diagnostic, name: []const u8, r: rpc.Result) !void {
        try require(r.status == 0);
        d.stages += 1;
        try d.out.print("{{\"stage\":\"{s}\",\"status\":\"PASS\",\"records\":{d},\"cycles\":{d},\"position\":{d}}}\n", .{ name, r.completed_records, r.cycles, d.position });
        try d.out.flush();
    }
    fn read(d: *Diagnostic, r: Range) ![]u8 {
        var b: [rpc.header_len + 24]u8 = undefined;
        try rpc.encodeHeader(d.header(), &b);
        rpc.putRange(&b, rpc.header_len, r);
        var reply = try d.link.bonsai2(.download, &b);
        defer reply.deinit(d.allocator);
        try require(reply.payload.len == r.nbytes);
        return d.allocator.dupe(u8, reply.payload);
    }
    fn reset(d: *Diagnostic) !void {
        var h = d.header();
        h.epoch += 1;
        const r = try d.call(.reset, h, &.{});
        try require(r.status == 0 and !r.poisoned and !r.quarantined and r.committed_tokens == 0 and r.epoch == h.epoch);
        d.epoch = r.epoch;
        d.position = 0;
    }
    fn close(d: *Diagnostic) !void {
        _ = try d.call(.close, d.header(), &.{});
        d.session = 0;
        d.epoch = 0;
        d.position = 0;
    }
};
fn syntheticWeights(out: []u8, bad: bool) void {
    // Four port-major streams, each144x16B. Every row selects just x[0],
    // alternating +1/-1. Q2 code1 is zero; scales are exact binary16 one.
    std.debug.assert(out.len == 9216);
    for (0..4) |port| for (0..144) |beat| for (0..4) |lane| {
        const row = port * 4 + lane;
        var word: u32 = if (beat % 9 == 0) 0x3c003c00 else 0x55555555;
        if (beat == 1) word = (word & ~@as(u32, 3)) | @as(u32, if (row % 2 == 0) 2 else 0);
        if (bad and port == 0 and beat == 1 and lane == 0) word |= 3;
        rpc.put32(out, port * 144 * 16 + beat * 16 + lane * 4, word);
    };
}
const grouped_rows: u32 = 48;
const grouped_stride: u32 = 256;
const grouped_output_base: u32 = 32768;
const grouped_seed_offset: u64 = 65536;
const grouped_result_offset: u64 = 131072;
fn groupedWeightBytes(columns: u32) usize {
    return @as(usize, columns / 128) * 9 * 64 * (grouped_rows / 16);
}
fn groupedSpan(tokens: u32) usize {
    return @as(usize, tokens) * grouped_stride + 32;
}
fn groupedHalf(tile: usize, group: usize, half: usize) u16 {
    return switch ((tile + group + half) % 3) {
        0 => 0x3800, // .5
        1 => 0x3c00, // 1
        else => 0x4000, // 2
    };
}
fn groupedWeights(out: []u8, columns: u32) void {
    // Three M16 tiles, each four port-major streams. Every 64-column
    // subgroup selects row+1 inputs, with alternating signed rows. Distinct
    // scales in the two halves exercise scale, port and tile ordering.
    std.debug.assert(out.len == groupedWeightBytes(columns));
    const beats: usize = @as(usize, columns / 128) * 9;
    for (0..grouped_rows) |row| for (0..beats) |beat| {
        const tile = row / 16;
        var word: u32 = 0;
        if (beat % 9 == 0) {
            word = @as(u32, groupedHalf(tile, beat / 9, 0)) | (@as(u32, groupedHalf(tile, beat / 9, 1)) << 16);
        } else for (0..16) |q| {
            const col = ((beat % 9 - 1) * 16 + q) % 64;
            const code: u32 = if (col >= row + 1) 1 else if (row % 2 == 0) 2 else 0;
            word |= code << @intCast(q * 2);
        }
        const offset = ((tile * 4 + row % 16 / 4) * beats + beat) * 16 + row % 4 * 4;
        rpc.put32(out, offset, word);
    };
}
fn groupedExpected(columns: u32, row: usize, token: usize) f32 {
    var scale_sum: f32 = 0;
    for (0..columns / 128) |g| for (0..2) |half| {
        const scale: f16 = @bitCast(groupedHalf(row / 16, g, half));
        scale_sum += @as(f32, scale);
    };
    const magnitude = @as(f32, @floatFromInt((row + 1) * 127 * (token + 1))) * scale_sum;
    return if (row % 2 == 0) magnitude else -magnitude;
}
fn groupedPlan(columns: u32, tokens: u32, q8_region: u32, work: Range, weights: Range) Plan {
    std.debug.assert(weights.nbytes == groupedWeightBytes(columns));
    var p: Plan = .{};
    p.dma(false, 1, 0, sub(work, 0, @as(u64, columns) * tokens * 4));
    p.dma(false, 0, grouped_output_base - 16, sub(work, grouped_seed_offset, groupedSpan(tokens)));
    var r = record(2, columns, tokens);
    r[4] = view(1, 0);
    r[5] = view(q8_region, 0);
    p.add(r);
    r = record(3, columns, tokens);
    r[4] = view(q8_region, 0);
    r[5] = view(0, grouped_output_base);
    r[10] = grouped_stride;
    r[11] = grouped_rows;
    p.add(r);
    p.bind(0, weights);
    p.dma(true, 0, grouped_output_base - 16, sub(work, grouped_result_offset, groupedSpan(tokens)));
    return p;
}
fn checkGroupedOutput(actual: []const u8, seed: []const u8, columns: u32, tokens: u32) !void {
    try require(actual.len == groupedSpan(tokens) and seed.len >= actual.len);
    for (actual, 0..) |byte, i| {
        var expected = seed[i];
        if (i >= 16 and i - 16 < @as(usize, tokens) * grouped_stride) {
            const token = (i - 16) / grouped_stride;
            const within = (i - 16) % grouped_stride;
            if (within < grouped_rows * 4) expected = @truncate(bits(groupedExpected(columns, within / 4, token)) >> @as(u5, @intCast(within % 4 * 8)));
        }
        try require(byte == expected);
    }
}
fn groupedProjection(d: *Diagnostic, data: []u8, work: Range, weights: Range, columns: u32, tokens: u32, q8_region: u32) !void {
    // Every block quantizes exactly to code127 and half scale(token+1),
    // including all eight token lanes. No floating tolerance is needed.
    for (0..tokens) |token| floats(data, token * columns * 4, columns, @floatFromInt(127 * (token + 1)));
    _ = try d.link.upload(work, data);
    var p = groupedPlan(columns, tokens, q8_region, work, weights);
    const done = try d.execute(&p);
    const span = groupedSpan(tokens);
    const actual = try d.read(sub(work, grouped_result_offset - 16, span + 32));
    defer d.allocator.free(actual);
    try require(std.mem.eql(u8, actual[0..16], data[grouped_result_offset - 16 ..][0..16]) and
        std.mem.eql(u8, actual[16 + span ..], data[grouped_result_offset + span ..][0..16]));
    try checkGroupedOutput(actual[16..][0..span], data[grouped_seed_offset..][0..span], columns, tokens);
    try d.pass(if (columns == 2048) "projection-rows48-k2048-tokens8" else "projection-rows48-k6144-token1", done);
}
fn run(allocator: std.mem.Allocator, link: *links.TcpLink, out: *std.Io.Writer) !void {
    const inspected = try link.bonsai2Inspect();
    try require(inspected.state.session == 0 and !inspected.state.quarantined);
    try out.print("{{\"stage\":\"identity\",\"status\":\"PASS\",\"identity\":\"0x{x}\",\"layout\":\"0x{x}\",\"scratch\":2}}\n", .{ rpc.identity, rpc.layout });
    try out.flush();
    var allocations: std.ArrayList(Range) = .empty;
    defer allocations.deinit(allocator);
    var d = Diagnostic{ .allocator = allocator, .link = link, .out = out };
    defer {
        if (d.session != 0) d.close() catch {};
        for (allocations.items) |r| {
            _ = link.free(r) catch continue;
        }
    }
    for ([_]u64{ 262144, 8192, 9216, 9216, groupedWeightBytes(2048), groupedWeightBytes(6144) }) |n| {
        const r = try link.alloc(n, 64);
        try allocations.append(allocator, r.range);
    }
    const work = allocations.items[0];
    const state = allocations.items[1];
    const weights = allocations.items[2];
    const invalid_weights = allocations.items[3];
    const grouped_short = allocations.items[4];
    const grouped_wide = allocations.items[5];
    const data = try allocator.alloc(u8, @intCast(work.nbytes));
    defer allocator.free(data);
    for (data, 0..) |*v, i| v.* = @truncate(i * 37 + (i >> 8) * 11 + 0x59);
    _ = try link.upload(work, data);
    var w: [9216]u8 = undefined;
    syntheticWeights(&w, false);
    _ = try link.upload(weights, &w);
    syntheticWeights(&w, true);
    _ = try link.upload(invalid_weights, &w);
    const multi_weights = try allocator.alloc(u8, groupedWeightBytes(6144));
    defer allocator.free(multi_weights);
    groupedWeights(multi_weights[0..groupedWeightBytes(2048)], 2048);
    _ = try link.upload(grouped_short, multi_weights[0..groupedWeightBytes(2048)]);
    groupedWeights(multi_weights, 6144);
    _ = try link.upload(grouped_wide, multi_weights);
    const bindings = [_]rpc.Binding{ .{ .range = work, .kind = .work }, .{ .range = state, .kind = .state }, .{ .range = weights, .kind = .immutable }, .{ .range = invalid_weights, .kind = .immutable }, .{ .range = grouped_short, .kind = .immutable }, .{ .range = grouped_wide, .kind = .immutable } };
    try d.install(&bindings);
    // Full capacities and both native raw banks; arbitrary nonzero bytes also
    // cover the final physical rows rather than only initialized activations.
    for (0..2) |region| {
        const n: usize = if (region == 0) 98304 else 65536;
        var p: Plan = .{};
        p.dma(false, @intCast(region), 0, sub(work, 0, n));
        p.dma(true, @intCast(region), 0, sub(work, 131072, n));
        const r = try d.execute(&p);
        const actual = try d.read(sub(work, 131056, n + 32));
        defer allocator.free(actual);
        try require(std.mem.eql(u8, actual[16..][0..n], data[0..n]) and std.mem.eql(u8, actual[0..16], data[131056..131072]) and std.mem.eql(u8, actual[16 + n ..], data[131072 + n ..][0..16]));
        try d.pass(if (region == 0) "dma-query-full" else "dma-residual-full", r);
        // Restore DDR canaries so the next independent extent uses the same oracle.
        _ = try link.upload(work, data);
    }
    // Full chain with an analytically simple constant vector. Only four DC
    // coefficients survive signedFWHT512; projection reads residentQ8 twice.
    floats(data, 0, 2048, 1);
    floats(data, 8192, 2048, 1);
    floats(data, 16384, 512, 1);
    _ = try link.upload(work, data);
    var p: Plan = .{};
    p.dma(false, 1, 0, sub(work, 0, 8192));
    p.dma(false, 0, 80000, sub(work, 8192, 8192));
    p.dma(false, 0, 90000, sub(work, 16384, 2048));
    var r = record(0, 2048, 1);
    r[4] = view(1, 0);
    r[5] = view(0, 0);
    r[6] = view(0, 80000);
    r[10] = bits(1e-6);
    p.add(r);
    for (0..4) |g| {
        r = record(1, 512, 1);
        r[4] = view(0, @intCast(g * 2048));
        r[5] = r[4];
        r[6] = view(0, 90000);
        p.add(r);
    }
    r = record(2, 2048, 1);
    r[4] = view(0, 0);
    r[5] = view(2, 0);
    p.add(r);
    r = record(3, 2048, 1);
    r[4] = view(2, 0);
    r[5] = view(0, 16384);
    r[10] = 64;
    p.add(r);
    p.bind(0, weights);
    r = record(2, 2048, 1);
    r[4] = view(0, 0);
    r[5] = view(3, 0);
    p.add(r);
    r = record(3, 2048, 1);
    r[4] = view(3, 0);
    r[5] = view(0, 16448);
    r[10] = 64;
    p.add(r);
    p.bind(0, weights);
    p.dma(true, 0, 0, sub(work, 131072, 8192));
    p.dma(true, 0, 16384, sub(work, 139264, 128));
    const compute = try d.execute(&p);
    const actual = try d.read(sub(work, 131072, 8320));
    defer allocator.free(actual);
    const expected_dc: f32 = @sqrt(@as(f32, 512)) / @sqrt(@as(f32, 1.000001));
    for (0..2048) |i| {
        const x = value(actual, i * 4);
        try require(std.math.isFinite(x));
        if (i % 512 == 0) try require(@abs(x - expected_dc) < 0.0002) else try require(x == 0);
    }
    const scale: f32 = @floatCast(@as(f16, @floatCast(value(actual, 0) / 127)));
    const expected_projection = scale * 127;
    for (0..32) |i| try require(rpc.get32(actual, 8192 + i * 4) == bits(if (i % 2 == 0) expected_projection else -expected_projection));
    try d.pass("norm-fwht-pack-two-q8-projections", compute);
    try groupedProjection(&d, data, work, grouped_short, 2048, 8, 2);
    try groupedProjection(&d, data, work, grouped_wide, 6144, 1, 3);
    // Stateful GDN with a single nonzero key. The persistent encoded state is
    // exactly .5 then .625; the emitted F32 attention precedes F16 persistence.
    for (0..2) |iteration| {
        floats(data, 0, 128, 0);
        rpc.put32(data, 0, bits(1));
        floats(data, 512, 128, 0);
        rpc.put32(data, 512, bits(1));
        floats(data, 1024, 16, 1);
        floats(data, 4096, 32, 0.5);
        _ = try link.upload(work, data);
        p = .{};
        p.dma(false, 0, 0, sub(work, 0, 512));
        p.dma(false, 0, 512, sub(work, 512, 512));
        p.dma(false, 0, 1024, sub(work, 1024, 64));
        p.dma(false, 0, 4096, sub(work, 4096, 128));
        p.dma(false, 0, 8192, sub(state, 0, 4096));
        r = record(7, 0, 1);
        r[4] = view(0, 0);
        r[5] = view(0, 512);
        r[6] = view(0, 1024);
        r[7] = view(0, 8192);
        r[8] = view(0, 12288);
        r[9] = view(0, 4096);
        r[10] = 15;
        p.add(r);
        p.dma(true, 0, 8192, sub(state, 0, 4096));
        p.dma(true, 0, 12288, sub(work, 131072, 64));
        const done = try d.execute(&p);
        const packed_state = try d.read(sub(state, 0, 4096));
        defer allocator.free(packed_state);
        const attention = try d.read(sub(work, 131072, 64));
        defer allocator.free(attention);
        const expected: f32 = if (iteration == 0) 0.5 else 0.625;
        const half: u16 = @bitCast(@as(f16, @floatCast(expected)));
        for (0..2048) |i| try require(std.mem.readInt(u16, packed_state[i * 2 ..][0..2], .little) == (if (i % 128 == 0) half else 0));
        for (0..16) |i| try require(@abs(value(attention, i * 4) - expected / @sqrt(@as(f32, 128))) < 1e-6);
        try d.pass(if (iteration == 0) "gdn-state-first" else "gdn-state-reuse", done);
    }
    // Convolution history is channel-major/oldest-first, persisted separately.
    for (0..2) |iteration| {
        floats(data, 0, 4, @floatFromInt(iteration + 1));
        floats(data, 64, 16, 1);
        _ = try link.upload(work, data);
        p = .{};
        p.dma(false, 0, 0, sub(state, 4096, 48));
        p.dma(false, 0, 256, sub(work, 0, 16));
        p.dma(false, 0, 512, sub(work, 64, 64));
        r = record(6, 4, 1);
        r[4] = view(0, 0);
        r[5] = view(0, 256);
        r[6] = view(0, 512);
        r[8] = view(0, 768);
        p.add(r);
        p.dma(true, 0, 0, sub(state, 4096, 48));
        p.dma(true, 0, 768, sub(work, 131072, 16));
        const done = try d.execute(&p);
        const result = try d.read(sub(work, 131072, 16));
        defer allocator.free(result);
        for (0..4) |i| try require(value(result, i * 4) == (if (iteration == 0) @as(f32, 1) else 3));
        const history = try d.read(sub(state, 4096, 48));
        defer allocator.free(history);
        for (0..4) |i| {
            try require(value(history, i * 12) == 0);
            try require(value(history, i * 12 + 4) == @as(f32, @floatFromInt(iteration)));
            try require(value(history, i * 12 + 8) == @as(f32, @floatFromInt(iteration + 1)));
        }
        try d.pass(if (iteration == 0) "conv-state-first" else "conv-state-reuse", done);
    }
    // Whole-batch preflight rejects a malformed later record without advancing
    // the logical position. No CPU fallback or automatic retry is permitted.
    p = .{};
    p.dma(false, 0, 0, sub(work, 0, 16));
    r = record(12, 8, 1);
    r[5] = view(1, 0);
    r[31] = 1;
    p.add(r);
    if (d.execute(&p)) |_| {
        return error.InvalidBatchAccepted;
    } else |err| {
        if (err != error.RemoteInvalidRequest) return err;
    }
    const before = d.position;
    const after = try link.bonsai2Inspect();
    try require(after.state.committed_tokens == before and !after.state.poisoned);
    try out.writeAll("{\"stage\":\"late-record-preflight\",\"status\":\"PASS\"}\n");
    // Malformed immutable weight payload fails in RTL after admission. The
    // drained session remains poisoned until explicit reset/reseed.
    p = .{};
    r = record(3, 2048, 1);
    r[4] = view(2, 0);
    r[5] = view(0, 16384);
    r[10] = 64;
    p.add(r);
    p.bind(0, invalid_weights);
    const failed = try d.execute(&p);
    try require(failed.status == 4 and failed.failed_record == 0 and failed.completed_records == 0 and failed.poisoned and !failed.quarantined);
    if (d.execute(&p)) |_| {
        return error.PoisonedRetryAccepted;
    } else |err| {
        if (err != error.RemoteInvalidRequest) return err;
    }
    try out.print("{{\"stage\":\"weight-fault-poison\",\"status\":\"PASS\",\"rtl_status\":{d},\"committed\":{d}}}\n", .{ failed.status, d.position });
    try d.reset();
    const reset_state = try d.read(state);
    defer allocator.free(reset_state);
    try require(rpc.zero(reset_state));
    p = .{};
    p.dma(false, 0, 0, sub(work, 0, 16));
    p.dma(true, 0, 0, sub(work, 131072, 16));
    try d.pass("reset-recovery", try d.execute(&p));
    const recovered = try d.read(sub(work, 131072, 16));
    defer allocator.free(recovered);
    try require(std.mem.eql(u8, recovered, data[0..16]));
    const old_session = d.session;
    try d.close();
    try d.install(&bindings);
    try require(d.session != old_session);
    try d.pass("reinstall-recovery", try d.execute(&p));
    const reinstalled = try d.read(sub(work, 131072, 16));
    defer allocator.free(reinstalled);
    try require(std.mem.eql(u8, reinstalled, data[0..16]));
    try d.close();
    try out.print("{{\"status\":\"PASS\",\"stages\":{d},\"device_cycles\":{d},\"model_quality_test\":false}}\n", .{ d.stages + 3, d.cycles });
}
pub fn main(init: std.process.Init) !void {
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer args.deinit();
    _ = args.next();
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 29092;
    var help = false;
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help")) help = true else if (std.mem.eql(u8, arg, "--host")) host = args.next() orelse return error.MissingHost else if (std.mem.eql(u8, arg, "--port")) port = try std.fmt.parseInt(u16, args.next() orelse return error.MissingPort, 10) else return error.UnknownOption;
    }
    var buffer: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    defer writer.interface.flush() catch {};
    if (help) {
        try writer.interface.writeAll("usage: penzai-bonsai2-board [--host HOST] [--port PORT]\nRequires the separately loaded Bonsai2 command image and daemon; no model files.\n");
        return;
    }
    var link = try links.TcpLink.connect(init.gpa, init.io, .{ .host = host, .port = port });
    defer link.deinit();
    run(init.gpa, &link, &writer.interface) catch |err| {
        try writer.interface.print("{{\"status\":\"FAIL\",\"error\":\"{s}\"}}\n", .{@errorName(err)});
        try writer.interface.flush();
        return err;
    };
}
test "synthetic projection images obey scale/code framing and plan schemas" {
    var w: [9216]u8 = undefined;
    syntheticWeights(&w, false);
    for (0..4) |p| for (0..144) |b| for (0..4) |l| {
        const x = rpc.get32(&w, p * 2304 + b * 16 + l * 4);
        if (b % 9 == 0) try std.testing.expectEqual(@as(u32, 0x3c003c00), x) else for (0..16) |i| try std.testing.expect((x >> @intCast(i * 2)) & 3 != 3);
    };
    var p: Plan = .{};
    p.dma(false, 0, 0, .{ .handle = 1, .offset = 0, .nbytes = 16 });
    p.dma(true, 1, 65520, .{ .handle = 2, .offset = 0, .nbytes = 16 });
    for (p.words[0..p.n]) |r| try rpc.validateRecord(r);
}
test "grouped projection plans bind complete images and preserve stride canaries" {
    const allocator = std.testing.allocator;
    const work: Range = .{ .handle = 1, .offset = 64, .nbytes = 262144 };
    for ([_]struct { columns: u32, tokens: u32, region: u32 }{
        .{ .columns = 2048, .tokens = 8, .region = 2 },
        .{ .columns = 6144, .tokens = 1, .region = 3 },
    }) |shape| {
        const weights: Range = .{ .handle = 2, .offset = 128, .nbytes = groupedWeightBytes(shape.columns) };
        const plan = groupedPlan(shape.columns, shape.tokens, shape.region, work, weights);
        try std.testing.expectEqual(@as(usize, 5), plan.n);
        try std.testing.expectEqual(@as(usize, 4), plan.nr);
        for (plan.words[0..plan.n]) |cmd| try rpc.validateRecord(cmd);
        for (plan.relocations[0..plan.nr]) |reloc| {
            try std.testing.expectEqual(try rpc.addressBytes(plan.words[reloc.record_index], reloc.address_slot), reloc.range.nbytes);
        }
        try std.testing.expectEqual(grouped_rows, plan.words[3][11]);
        try std.testing.expectEqual(grouped_stride, plan.words[3][10]);
        try std.testing.expectEqual(view(shape.region, 0), plan.words[3][4]);
        try std.testing.expectEqual(weights, plan.relocations[2].range);
        try std.testing.expect(rpc.immutableAddress(plan.words[3], 0));
        const image = try allocator.alloc(u8, @intCast(weights.nbytes));
        defer allocator.free(image);
        groupedWeights(image, shape.columns);
        const span = groupedSpan(shape.tokens);
        const seed = try allocator.alloc(u8, span);
        defer allocator.free(seed);
        const actual = try allocator.alloc(u8, span);
        defer allocator.free(actual);
        for (seed, 0..) |*v, i| v.* = @truncate(i * 71 + 0x39);
        @memcpy(actual, seed);
        const beats: usize = shape.columns / 128 * 9;
        var row_sums: [grouped_rows]f32 = undefined;
        // Decode by logical matrix coordinates, independently of the image
        // writer's beat loop. Both64-wide scales and all three tiles contribute.
        for (0..grouped_rows) |row| {
            var sum: f32 = 0;
            const row_start = (row / 16 * 4 + row % 16 / 4) * beats * 16 + row % 4 * 4;
            for (0..shape.columns) |column| {
                const group = column / 128;
                const half = (column % 128) / 64;
                const h = std.mem.readInt(u16, image[row_start + group * 9 * 16 + half * 2 ..][0..2], .little);
                const scale_value: f16 = @bitCast(h);
                try std.testing.expect(std.math.isFinite(scale_value));
                const encoded = rpc.get32(image, row_start + (group * 9 + 1 + column % 128 / 16) * 16);
                const code = (encoded >> @as(u5, @intCast(column % 16 * 2))) & 3;
                try std.testing.expect(code != 3);
                sum += @as(f32, @floatFromInt(@as(i32, @intCast(code)) - 1)) * @as(f32, scale_value);
            }
            row_sums[row] = sum;
            for (0..shape.tokens) |token| {
                const x: f32 = @floatFromInt(127 * (token + 1));
                const expected = sum * x;
                try std.testing.expectEqual(bits(expected), bits(groupedExpected(shape.columns, row, token)));
                const quant_scale: f16 = @floatCast(x / 127);
                try std.testing.expectEqual(@as(f32, @floatFromInt(token + 1)), @as(f32, quant_scale));
                rpc.put32(actual, 16 + token * grouped_stride + row * 4, bits(expected));
            }
        }
        for (row_sums, 0..) |a, i| for (row_sums[i + 1 ..]) |b| try std.testing.expect(a != b);
        try checkGroupedOutput(actual, seed, shape.columns, shape.tokens);
        // Corrupt a numerical word, stride hole, prefix and trailing canary.
        for ([_]usize{ 16, 16 + grouped_rows * 4, 0, span - 1 }) |offset| {
            actual[offset] ^= 1;
            try std.testing.expectError(error.QualificationFailed, checkGroupedOutput(actual, seed, shape.columns, shape.tokens));
            actual[offset] ^= 1;
        }
    }
}
