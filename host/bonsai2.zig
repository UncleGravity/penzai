//! Explicit opt-in Bonsai2-2B runner. The patched Prism context constructs and
//! validates graphs; device recipes execute every model operation. Host work is
//! setup, tokenization and winner-only greedy sampling, with no CPU fallback.
const std = @import("std");
const c = @import("c");
const shared = @import("shared");
const cli = @import("cli/args.zig");
const link_mod = @import("link");
const Bridge = @import("llama/bonsai2_bridge.zig").Bridge(link_mod.TcpLink);

pub fn main(init: std.process.Init) !void {
    var buffer: [4096]u8 = undefined;
    var output = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    run(init, &output.interface) catch |err| {
        try output.interface.print("\nbonsai2_run=failed error={s}\n", .{@errorName(err)});
        try output.interface.flush();
        std.process.exit(1);
    };
    try output.interface.flush();
}
fn quiet(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(.c) void {}
fn cpuEval(_: ?*c.struct_ggml_tensor, ask: bool, user: ?*anyopaque) callconv(.c) bool {
    if (ask) @as(*u64, @ptrCast(@alignCast(user.?))).* += 1;
    return false;
}
fn run(init: std.process.Init, writer: *std.Io.Writer) !void {
    var iterator = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer iterator.deinit();
    _ = iterator.next();
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(init.gpa);
    try args.appendSlice(init.gpa, &.{ "run", "--context", "512", "--batch", "8", "--ubatch", "8", "--raw-prompt" });
    var supplied = false;
    var verify_reference = false;
    var profile = false;
    var transport_cache = true;
    var resident_plans = true;
    var cache_flags: u32 = 0;
    var staging_mode: ?shared.bonsai2.StagingMode = .dirty;
    var prefill_text: ?[]const u8 = null;
    while (iterator.next()) |arg| {
        supplied = true;
        if (std.mem.eql(u8, arg, "--full-staging")) {
            staging_mode = .full;
            resident_plans = false;
            continue;
        }
        if (std.mem.eql(u8, arg, "--legacy-dispatch")) {
            staging_mode = null;
            resident_plans = false;
            continue;
        }
        if (std.mem.eql(u8, arg, "--cpu-dispatch")) {
            resident_plans = false;
            continue;
        }
        if (std.mem.eql(u8, arg, "--profile")) {
            profile = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--disable-transport-cache")) {
            transport_cache = false;
            resident_plans = false;
            continue;
        }
        if (std.mem.eql(u8, arg, "--disable-graph-cache")) {
            cache_flags |= c.PENZAI_BONSAI2_DISABLE_GRAPH_CACHE;
            continue;
        }
        if (std.mem.eql(u8, arg, "--disable-plan-cache")) {
            cache_flags |= c.PENZAI_BONSAI2_DISABLE_PLAN_CACHE;
            resident_plans = false;
            continue;
        }
        if (std.mem.eql(u8, arg, "--verify-reference")) {
            verify_reference = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--prefill-batches")) {
            if (prefill_text != null) return error.DuplicatePrefillBatches;
            prefill_text = iterator.next() orelse return error.MissingPrefillBatches;
            continue;
        }
        try args.append(init.gpa, arg);
    }
    if (!supplied) try args.append(init.gpa, "--help");
    const parsed = try cli.parse(args.items);
    if (parsed == .help) {
        try writer.writeAll("usage: penzai-bonsai2 -m MODEL --device tcp:HOST:PORT --prompt TEXT [--max-tokens N] [--context 512] [--batch 8] [--prefill-batches 8,1,8] [--token-ids] [--verify-reference]\n" ++
            "Experimental Bonsai2-2B Q2_0 only; requires matching opt-in bitstream/daemon and Prism llama build. Raw text, one sequence, context<=512, batch1..8, greedy winner only. No CPU model fallback.\n" ++
            "--prefill-batches sets only prompt chunks: each must be 1..batch and their sum must equal the prompt token count (e.g. --prompt-tokens 17). Decoding uses one token per batch.\n" ++
            "--profile reports request phase timings and cache reuse. --disable-graph-cache and --disable-plan-cache retain full validation for performance comparisons.\n" ++
            "--disable-transport-cache sends complete command lists instead of changed words; daemon validation is identical in both modes.\n" ++
            "Default execution installs a bounded plan once and runs it on the FPGA. --cpu-dispatch uses per-command daemon dispatch; --full-staging and --legacy-dispatch also select that diagnostic path.\n");
        return;
    }
    const options = parsed.run;
    if (!options.raw_prompt or options.thinking or options.context == 0 or options.context > 512 or options.batch == 0 or options.batch > 8 or options.ubatch < options.batch or options.max_tokens == 0 or options.metrics == .full) return error.UnsupportedRequest;
    const prefill_batches: []const u8 = if (prefill_text) |text| try parsePrefillBatches(init.gpa, text, options.batch) else &.{};
    defer if (prefill_text != null) init.gpa.free(prefill_batches);
    if (options.prompt_tokens) |n| try validatePrefillTotal(prefill_batches, n);
    var link = try link_mod.TcpLink.connect(init.gpa, init.io, .{ .host = options.endpoint.host, .port = options.endpoint.port });
    defer link.deinit();
    const inspection = try link.bonsai2Inspect();
    if (inspection.state.session != 0 or inspection.state.poisoned or inspection.state.quarantined) return error.DeviceSessionAlreadyOwned;
    var bridge = Bridge.init(init.gpa, &link);
    bridge.io = init.io;
    bridge.staging_mode = staging_mode;
    bridge.transport_cache = transport_cache;
    bridge.resident_plans = resident_plans;
    bridge.preserve_readback = verify_reference;
    defer bridge.deinit();
    c.llama_backend_init();
    defer c.llama_backend_free();
    c.llama_log_set(quiet, null);
    const path = try init.gpa.dupeZ(u8, options.model.?);
    defer init.gpa.free(path);
    var mp = c.llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    var devices = [_]c.ggml_backend_dev_t{null};
    mp.devices = &devices;
    const model = c.llama_model_load_from_file(path, mp) orelse return error.ModelLoadFailed;
    defer c.llama_model_free(model);
    const vocab = c.llama_model_get_vocab(model) orelse return error.InvalidModel;
    var callbacks = bridge.callbacks();
    var create_error: [512]u8 = @splat(0);
    const session = c.penzai_bonsai2_create(path, &callbacks, &create_error, create_error.len) orelse {
        std.debug.print("bonsai2: {s}\n", .{std.mem.sliceTo(&create_error, 0)});
        return error.SessionCreateFailed;
    };
    defer c.penzai_bonsai2_destroy(session);
    const session_options: c.struct_penzai_bonsai2_options = .{
        .struct_size = @sizeOf(c.struct_penzai_bonsai2_options),
        .version = c.PENZAI_BONSAI2_OPTIONS_VERSION,
        .flags = cache_flags,
        .reserved = 0,
    };
    if (!c.penzai_bonsai2_set_options(session, &session_options)) return error.InvalidSessionOptions;
    var cpu_calls: u64 = 0;
    var cp = c.llama_context_default_params();
    cp.n_ctx = options.context;
    cp.n_batch = options.batch;
    cp.n_ubatch = options.batch;
    cp.n_seq_max = 1;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.n_rs_seq = 0;
    cp.flash_attn_type = c.LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.op_offload = false;
    cp.cb_eval = cpuEval;
    cp.cb_eval_user_data = &cpu_calls;
    const ctx = c.llama_init_from_model(model, cp) orelse return error.ContextInitFailed;
    defer c.llama_free(ctx);
    if (!c.penzai_bonsai2_attach(session, ctx, options.context)) return error.HookAttachFailed;
    // This independent context is an explicit measurement oracle. It receives
    // the device's token stream and cannot supply a failed device operation.
    var reference: ?*c.struct_llama_context = null;
    if (verify_reference) {
        cp.cb_eval = null;
        cp.cb_eval_user_data = null;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        reference = c.llama_init_from_model(model, cp) orelse return error.ReferenceContextInitFailed;
    }
    defer if (reference) |r| c.llama_free(r);
    const needed_raw = c.llama_tokenize(vocab, options.prompt.ptr, @intCast(options.prompt.len), null, 0, true, false);
    if (needed_raw >= 0) return error.TokenizeFailed;
    const needed: usize = @intCast(-needed_raw);
    const prompt_len: usize = options.prompt_tokens orelse @as(u32, @intCast(needed));
    if (prompt_len == 0 or prompt_len + options.max_tokens > options.context) return error.ContextExceeded;
    try validatePrefillTotal(prefill_batches, prompt_len);
    const tokens = try init.gpa.alloc(i32, @max(needed, prompt_len) + options.max_tokens);
    defer init.gpa.free(tokens);
    if (c.llama_tokenize(vocab, options.prompt.ptr, @intCast(options.prompt.len), tokens.ptr, @intCast(needed), true, false) != -needed_raw) return error.TokenizeFailed;
    if (prompt_len > needed) {
        const start: usize = if (needed > 1) 1 else 0;
        for (needed..prompt_len) |i| tokens[i] = tokens[start + (i - needed) % (needed - start)];
    }
    var position: usize = 0;
    var prefill_index: usize = 0;
    var generated: usize = 0;
    var comparisons: usize = 0;
    var matching_winners: usize = 0;
    var maximum_relative_l2: f64 = 0;
    var maximum_absolute: f64 = 0;
    while (generated < options.max_tokens) {
        const is_prefill = position < prompt_len;
        const count = try selectBatch(position, prompt_len, options.batch, prefill_batches, prefill_index);
        const emit = position + count >= prompt_len;
        var batch = c.llama_batch_init(@intCast(count), 0, 1);
        defer c.llama_batch_free(batch);
        batch.n_tokens = @intCast(count);
        for (0..count) |i| {
            batch.token[i] = tokens[position + i];
            batch.pos[i] = @intCast(position + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = @intFromBool(emit and i + 1 == count);
        }
        const before_cycles = bridge.device_cycles;
        const before_bridge = bridge.metrics;
        const before_host = if (profile) try modelStats(session) else std.mem.zeroes(c.struct_penzai_bonsai2_stats);
        const start_ns = shared.timing.nowNs(init.io);
        if (c.llama_decode(ctx, batch) != 0) {
            std.debug.print("bonsai2: {s}; bridge={s}\n", .{ c.penzai_bonsai2_error(session), if (bridge.last_error) |err| @errorName(err) else "none" });
            return error.DeviceGraphFailed;
        }
        const wall_ns = shared.timing.elapsed(start_ns, shared.timing.nowNs(init.io));
        const after_host = if (profile) try modelStats(session) else before_host;
        if (reference) |r| {
            if (c.llama_decode(r, batch) != 0) return error.ReferenceDecodeFailed;
        }
        if (verify_reference or profile or options.metrics != .none) try writer.print("\nbonsai2_batch position={d} tokens={d} emit={d} wall_ns={d} device_cycles={d} includes_install={d}\n", .{ position, count, @intFromBool(emit), wall_ns, bridge.device_cycles - before_cycles, @intFromBool(position == 0) });
        if (profile) {
            try writer.print("bonsai2_profile position={d} tokens={d}", .{ position, count });
            try writeMetricDelta(writer, "host_", before_host, after_host);
            try writeMetricDelta(writer, "bridge_", before_bridge, bridge.metrics);
            try writer.writeByte('\n');
            if (bridge.last_device_metrics) |measured| {
                try writer.print("bonsai2_device_profile position={d} staging={s}", .{ position, @tagName(measured.staging_mode) });
                try writeMetricDelta(writer, "", std.mem.zeroes(shared.bonsai2.Metrics), measured);
                try writer.writeByte('\n');
                for (measured.opcodes, 0..) |op, i| {
                    if (op.count != 0) try writer.print("bonsai2_op_profile position={d} opcode={d} count={d} cycles={d}\n", .{ position, i, op.count, op.cycles });
                }
            }
        }
        if (verify_reference or profile or options.metrics != .none) try writer.flush();
        position += count;
        if (is_prefill and prefill_batches.len != 0) prefill_index += 1;
        if (cpu_calls != 0 or c.penzai_bonsai2_position(session) != position) return error.ExecutionContract;
        if (!emit) continue;
        var result: c.struct_penzai_graph_result = std.mem.zeroes(c.struct_penzai_graph_result);
        result.struct_size = @sizeOf(c.struct_penzai_graph_result);
        if (!c.penzai_llama_get_graph_result(ctx, &result)) return error.MissingWinner;
        if (reference) |r| {
            const expected = c.llama_get_logits_ith(r, -1);
            if (expected == null or bridge.readback.items.len != 248320 * 4) return error.InvalidReferenceLogits;
            const comparison = try compareLogits(bridge.readback.items, expected[0..248320]);
            comparisons += 1;
            matching_winners += @intFromBool(comparison.winner == result.token);
            maximum_relative_l2 = @max(maximum_relative_l2, comparison.relative_l2);
            maximum_absolute = @max(maximum_absolute, comparison.max_absolute);
            try writer.print("bonsai2_reference position={d} relative_l2={e} max_absolute={e} reference_rms={e} device_token={d} reference_token={d} top1_match={d}\n", .{ position, comparison.relative_l2, comparison.max_absolute, comparison.reference_rms, result.token, comparison.winner, @intFromBool(comparison.winner == result.token) });
        }
        tokens[prompt_len + generated] = result.token;
        generated += 1;
        if (options.token_ids) try writer.print("{d}\n", .{result.token}) else {
            var piece: [256]u8 = undefined;
            const n = c.llama_token_to_piece(vocab, result.token, &piece, piece.len, 0, false);
            if (n < 0) return error.TokenPieceTooLarge;
            try writer.writeAll(piece[0..@intCast(n)]);
        }
        try writer.flush();
        if (!options.exact_tokens and c.llama_vocab_is_eog(vocab, result.token)) break;
    }
    try writer.print("\nbonsai2_run=passed generated={d} committed={d} requests={d} device_cycles={d} cpu_graph_calls={d}\n", .{ generated, position, bridge.executions, bridge.device_cycles, cpu_calls });
    if (verify_reference) try writer.print("bonsai2_reference_summary comparisons={d} matching_winners={d} max_relative_l2={e} max_absolute={e} quality_threshold=unset\n", .{ comparisons, matching_winners, maximum_relative_l2, maximum_absolute });
}

fn modelStats(session: ?*c.struct_penzai_bonsai2_session) !c.struct_penzai_bonsai2_stats {
    var stats = std.mem.zeroes(c.struct_penzai_bonsai2_stats);
    stats.struct_size = @sizeOf(c.struct_penzai_bonsai2_stats);
    stats.version = c.PENZAI_BONSAI2_STATS_VERSION;
    if (!c.penzai_bonsai2_get_stats(session, &stats)) return error.InvalidSessionStats;
    return stats;
}

fn writeMetricDelta(writer: *std.Io.Writer, comptime prefix: []const u8, before: anytype, after: @TypeOf(before)) !void {
    inline for (@typeInfo(@TypeOf(before)).@"struct".fields) |field| {
        if (field.type == u64) try writer.print(" " ++ prefix ++ field.name ++ "={d}", .{@field(after, field.name) -| @field(before, field.name)});
    }
}

// Qualification-only request shaping. This does not change graph lowering or
// execution: each selected chunk still passes through the same model session.
fn parsePrefillBatches(allocator: std.mem.Allocator, text: []const u8, batch_limit: u32) ![]u8 {
    if (text.len == 0 or batch_limit == 0 or batch_limit > 8) return error.InvalidPrefillBatches;
    var chunks: std.ArrayList(u8) = .empty;
    errdefer chunks.deinit(allocator);
    var total: u32 = 0;
    var parts = std.mem.splitScalar(u8, text, ',');
    while (parts.next()) |part| {
        if (part.len == 0) return error.InvalidPrefillBatches;
        for (part) |ch| if (ch < '0' or ch > '9') return error.InvalidPrefillBatches;
        const n = std.fmt.parseInt(u32, part, 10) catch return error.InvalidPrefillBatches;
        if (n == 0 or n > batch_limit or n > 512 - total) return error.InvalidPrefillBatches;
        total += n;
        try chunks.append(allocator, @intCast(n));
    }
    return chunks.toOwnedSlice(allocator);
}
fn validatePrefillTotal(chunks: []const u8, prompt_len: usize) !void {
    if (chunks.len == 0) return;
    var total: usize = 0;
    for (chunks) |n| total += n;
    if (total != prompt_len) return error.PrefillBatchTotalMismatch;
}
fn selectBatch(position: usize, prompt_len: usize, batch_limit: u32, chunks: []const u8, index: usize) !usize {
    if (position >= prompt_len) {
        if (chunks.len != 0 and index != chunks.len) return error.IncompletePrefillBatches;
        return 1;
    }
    if (chunks.len == 0) return @min(batch_limit, prompt_len - position);
    if (index >= chunks.len) return error.IncompletePrefillBatches;
    const n = chunks[index];
    if (n == 0 or n > batch_limit or n > prompt_len - position) return error.InvalidPrefillBatches;
    return n;
}

const Comparison = struct { relative_l2: f64, max_absolute: f64, reference_rms: f64, winner: i32 };
fn compareLogits(actual: []const u8, expected: []const f32) !Comparison {
    if (actual.len != expected.len * 4 or expected.len == 0) return error.InvalidReferenceLogits;
    var squared_error: f64 = 0;
    var squared_reference: f64 = 0;
    var maximum: f64 = 0;
    var winner: usize = 0;
    for (expected, 0..) |reference, i| {
        const device: f32 = @bitCast(std.mem.readInt(u32, actual[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(reference) or !std.math.isFinite(device)) return error.NonfiniteLogits;
        const error_value = @as(f64, device) - reference;
        squared_error += error_value * error_value;
        squared_reference += @as(f64, reference) * reference;
        maximum = @max(maximum, @abs(error_value));
        if (reference > expected[winner]) winner = i;
    }
    return .{ .relative_l2 = @sqrt(squared_error / @max(squared_reference, 1e-300)), .max_absolute = maximum, .reference_rms = @sqrt(squared_reference / @as(f64, @floatFromInt(expected.len))), .winner = @intCast(winner) };
}

test "logit comparison measures full vector and uses lowest-ID ties" {
    var bytes: [16]u8 = undefined;
    const values = [_]f32{ 1, 3, 3, -2 };
    for (values, 0..) |v, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little);
    const exact = try compareLogits(&bytes, &values);
    try std.testing.expectEqual(@as(i32, 1), exact.winner);
    try std.testing.expectEqual(@as(f64, 0), exact.relative_l2);
    std.mem.writeInt(u32, bytes[12..16], @bitCast(@as(f32, -1)), .little);
    const changed = try compareLogits(&bytes, &values);
    try std.testing.expectEqual(@as(f64, 1), changed.max_absolute);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 1) / 23), changed.relative_l2, 1e-15);
    std.mem.writeInt(u32, bytes[0..4], 0x7fc00000, .little);
    try std.testing.expectError(error.NonfiniteLogits, compareLogits(&bytes, &values));
}

test "prefill pattern bounds and exact prompt length" {
    const a = std.testing.allocator;
    const pattern = try parsePrefillBatches(a, "8,1,8", 8);
    defer a.free(pattern);
    try std.testing.expectEqualSlices(u8, &.{ 8, 1, 8 }, pattern);
    try validatePrefillTotal(pattern, 17);
    try std.testing.expectError(error.PrefillBatchTotalMismatch, validatePrefillTotal(pattern, 16));
    try std.testing.expectError(error.PrefillBatchTotalMismatch, validatePrefillTotal(pattern, 18));
    for ([_][]const u8{ "", ",1", "1,", "1,,1", "0", "9", "1,9", "-1", "+1", "1 2", " 1", "1_0", "999999999999999999999" }) |text|
        try std.testing.expectError(error.InvalidPrefillBatches, parsePrefillBatches(a, text, 8));
    try std.testing.expectError(error.InvalidPrefillBatches, parsePrefillBatches(a, "4,5", 4));
    try std.testing.expectError(error.InvalidPrefillBatches, parsePrefillBatches(a, "1", 0));
    try std.testing.expectError(error.InvalidPrefillBatches, parsePrefillBatches(a, "1", 9));
    const maximum = try parsePrefillBatches(a, ("8," ** 63) ++ "8", 8);
    defer a.free(maximum);
    try validatePrefillTotal(maximum, 512);
    try std.testing.expectError(error.InvalidPrefillBatches, parsePrefillBatches(a, ("8," ** 64) ++ "8", 8));
}

test "prefill pattern is exhausted before single-token decoding" {
    const pattern = [_]u8{ 8, 1, 8 };
    var position: usize = 0;
    for (pattern, 0..) |expected, index| {
        const count = try selectBatch(position, 17, 8, &pattern, index);
        try std.testing.expectEqual(@as(usize, expected), count);
        try std.testing.expectEqual(index == 2, position + count >= 17);
        position += count;
    }
    try std.testing.expectEqual(@as(usize, 1), try selectBatch(17, 17, 8, &pattern, 3));
    try std.testing.expectEqual(@as(usize, 1), try selectBatch(18, 17, 8, &pattern, 3));
    try std.testing.expectError(error.IncompletePrefillBatches, selectBatch(17, 17, 8, &pattern, 2));
    try std.testing.expectError(error.IncompletePrefillBatches, selectBatch(9, 17, 8, &pattern, 3));
    try std.testing.expectError(error.InvalidPrefillBatches, selectBatch(10, 17, 8, &pattern, 2));
    // Omitting the option keeps the existing largest-tile prefill policy.
    try validatePrefillTotal(&.{}, 17);
    try std.testing.expectEqual(@as(usize, 8), try selectBatch(0, 17, 8, &.{}, 0));
    try std.testing.expectEqual(@as(usize, 8), try selectBatch(8, 17, 8, &.{}, 0));
    try std.testing.expectEqual(@as(usize, 1), try selectBatch(16, 17, 8, &.{}, 0));
    try std.testing.expectEqual(@as(usize, 1), try selectBatch(17, 17, 8, &.{}, 0));
}

test {
    _ = @import("llama/bonsai2_bridge.zig");
}
