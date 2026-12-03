# Sampling implementation skeletons

Design sketch only. These fragments are not compiled or drop-in patches. New
types, register names, modules, and helper functions below are proposed interfaces;
existing error recovery, validation, and ABI bookkeeping still apply.

## Recommended boundary

The FPGA calculates raw token scores and retains them in DDR. Host llama.cpp owns
temperature, top-k, top-p, penalties, grammar, and random sampling. Do not implement
those policies in RTL for the first version.

```text
LM head -> logits_sink -> existing raw argmax result
                      -> new logits_capture -> existing AXI writer -> board DDR
                                                                       |
                                  host llama.cpp sampler <- read_logits RPC
```

First implement eager retrieval of real FP32 logits on every output-producing
decode. This removes the sampling restriction that caused the reported Zed error.
It is not a promise of complete Zed compatibility: replay the actual chat/tool
requests, and retain unrelated model, context, and sequence restrictions.

Keep retained-output references in the interface from the beginning. A later
optimization can accept an eligible raw greedy winner without transferring the
scores, fetching the same retained output only when necessary. That optimization
must not rerun inference.

## 1. Versioned inference interface

Extend the whole-model provider contract rather than removing it. A new
`penzai.inference.v2` symbol makes this an explicit capability negotiation, not a
silent change to v1's winner-only semantics. Existing model loading, session
ownership, timings, and status definitions are omitted here for readability.

Target: `host/llama/inference.h` and the matching header in the llama.cpp patch.

```c
enum penzai_execute_flags_v2 {
    PENZAI_EMIT_WINNER   = 1u << 0,
    PENZAI_RETAIN_LOGITS = 1u << 1,
};

struct penzai_output_ref_v2 {
    uint64_t id;
    uint32_t epoch;
    uint32_t n_vocab;
};

struct penzai_execute_result_v2 {
    uint32_t struct_size;
    uint32_t committed_tokens;
    uint64_t flags;  /* HAS_WINNER and HAS_RETAINED_LOGITS. */
    uint32_t token_id;
    float winning_logit;
    struct penzai_output_ref_v2 output;
    /* Existing timing fields follow. */
};

/* New entry in the v2 function table. Destination belongs to the caller. */
int32_t (*read_logits)(
    void * session,
    const struct penzai_output_ref_v2 * output,
    float * destination,
    uint32_t capacity_floats,
    uint32_t * written_floats);
```

`RETAIN_LOGITS` requests full capture and implies computing the output head and
raw winner. Prefill tiles that need no output request neither flag. Initially the
llama bridge always requests retention for its output tile and immediately reads
it. Winner-only execution can remain available to explicitly compatible callers.

Contract details:

- One retained output per live session; a new execution invalidates it before
  hardware may overwrite the storage. Reset, close, and failure invalidate it too.
- IDs are nonzero and never reused during a daemon lifetime; reject counter wrap.
  Bind references to the owning live session and epoch. Old connection/session
  handles cannot survive daemon restart. Epoch alone does not prevent slot reuse.
- Reads validate capacity, count, reference, and ownership. A failed or partial
  read does not publish a valid host output. Repeated successful reads are allowed.
- Reading never advances KV state or executes the model. After a transport failure,
  do not retry execute as though the already-committed token had not happened.

## 2. RTL: capture, not sampling

Targets: `fpga/rtl/projection/logits_sink.v`, `fpga/rtl/engine/datapath.v`, and
`fpga/rtl/io/penzai_top.v`. `logits_sink` already forwards ordered FP32 scores with
backpressure while computing argmax. Production currently disables that stream
and treats any full-logit output as an error.

```verilog
// New command fields, latched before execution starts.
input wire        cmd_capture_logits;
input wire [63:0] cmd_logits_addr;
input wire [31:0] cmd_logits_capacity_bytes;

// Change the existing projection connection from a compile-time constant:
// .cmd_emit_full_logits(capture_logits_q)

// Proposed adapter: row validation, four-word packing, and DMA lifecycle.
logits_capture u_capture (
    .clk(clk), .rst_n(rst_n),
    .clear(clear_capture_q), .abort_run(capture_abort),
    .start_valid(capture_start_valid),
    .start_ready(capture_start_ready),
    .dst_addr(logits_addr_q),
    .capacity_bytes(logits_capacity_bytes_q),
    .vocab_rows(vocab_rows_q),
    .in_valid(logits_valid), .in_ready(logits_ready),
    .in_row(logits_row), .in_data(logits_data), .in_last(logits_last),

    .wr_cmd_valid(capture_wr_cmd_valid),
    .wr_cmd_ready(capture_wr_cmd_ready),
    .wr_cmd_addr(capture_wr_addr),
    .wr_cmd_segment_beats(capture_wr_beats),
    .wr_data(capture_wr_data),
    .wr_valid(capture_wr_valid), .wr_ready(capture_wr_ready),
    .wr_last(capture_wr_last), .wr_error(capture_wr_error),
    .wr_done_valid(capture_wr_done_valid),
    .wr_done_ready(capture_wr_done_ready),
    .wr_done_error(capture_wr_done_error),

    .done_valid(capture_done_valid), .done_ready(capture_done_ready),
    .done_error(capture_done_error)
);

// Independently latch completion handshakes; pulses need not coincide.
assign lm_head_success = projection_done_seen &&
    (!capture_enabled_q || capture_done_seen) &&
    !projection_failed && !capture_failed;
```

Use the existing `axi_write128` through a latched KV/logits ownership mux. The
owner routes commands, data, ready, and completion, and remains fixed until the
transaction completes or abort drains. Do not connect a second independent writer
to the same AXI signals. Current KV append and LM-head stages are sequential.

The adapter's writer command is `segment_beats = (n_vocab + 3) / 4`, `repeats = 1`,
`stride_bytes = 0`. Pack rows 0..3 into successive low-to-high 32-bit lanes of the
first beat. Hold a pending beat unchanged under backpressure. Zero-pad the final
beat because this writer normally uses a full 16-byte write strobe. Validate
ordered rows, exactly `n_vocab` accepted values, final `last`, destination alignment,
capacity, and address arithmetic before declaring success.

For Bonsai, 151,669 floats occupy 606,676 bytes. The writer needs at least 606,688
bytes of dedicated storage; only the first 606,676 bytes are exposed as scores.
Allocation must also respect the platform's DMA/cache alignment requirements.

The completion join belongs before the core reports successful LM-head completion
and commits the command. Capture completion means the final AXI write response
arrived, not merely that the last float entered the packer. A writer failure must
abort the projection as well: otherwise it can remain blocked forever on ready.
Preserve existing AXI abort/drain/quarantine behavior and extend `runtime_all_idle`
and clear completion to include capture and writer ownership.

Replace the top-level unconditional full-logit error and tied-high ready with
capture-aware routing/validation. Do not merely enable full emission and leave
those signals unchanged.

## 3. Driver and retained-buffer ownership

Targets: `device/engine/driver.zig`, `device/daemon/scheduler.zig`, and session
allocation/free in `device/engine/manager.zig`. Use the existing XRT heap rather
than introducing another DMA allocator. Allocate dedicated output storage per
session, either on open or on first capture, before starting hardware.

```zig
const RetainedOutput = struct {
    id: u64,
    epoch: u32,
    n_vocab: u32,
    storage: wire.TensorRange,
};

// Proposed driver configuration, in addition to today's KV/token registers.
fn configureCapture(self: *Driver, heap: *Heap, dst: wire.TensorRange) !void {
    const address = try heap.deviceAddress(dst);
    try validateCaptureRange(address, dst.nbytes);
    self.write64(.CMD_LOGITS_BASE_LO, address);
    self.write32(.CMD_LOGITS_CAPACITY_BYTES, try checkedU32(dst.nbytes));
    // Set a new capture bit in the command shape before starting execution.
}

// Insert into scheduler.execute; keep its existing lease/recovery machinery.
// Perform validation/allocation and reserve the ID before touching hardware.
const output_id = if (capture) try self.nextOutputId() else 0;
session.retained_output = null;
const completion = try hardware.execute(request, lease, model, capture_config);
// Successful completion now includes the logits DMA fence when requested.
const snapshot = try manager.commit(commit_request);
lease_active = false;
if (capture) {
    session.retained_output = .{
        .id = output_id,
        .epoch = snapshot.epoch,
        .n_vocab = model.spec().vocab_size,
        .storage = session.logits_storage,
    };
}
```

Physical addresses come from validated daemon-owned allocations, never directly
from a network client's numeric address. Include the new capture configuration
and completion guarantees in the hardware capability/register version handshake;
an old bitstream must fail capability negotiation, not silently discard logits.

```zig
// Conceptual read handler; hold the session/output lease through serialization.
fn readLogits(self: *Scheduler, request: ReadLogits) ![]const u8 {
    const session = try self.requireLiveSession(request.session_slot);
    const output = session.retained_output orelse return error.StaleOutput;
    try validateOutputReference(session, output, request.output);
    const nbytes = try checkedLogitBytes(output.n_vocab);
    const range = try logicalSubrange(output.storage, nbytes);
    try self.heap.syncFromDevice(range);
    return try self.heap.read(range);
}
```

The returned bytes are a borrowed view, not a permanent snapshot. No execute,
reset, close, or buffer reuse may race serialization; serialize under ownership or
copy to response-owned storage first. Do not free a buffer while an aborted DMA
may still access it. Preserve quarantine when hardware cannot drain.

## 4. Wire and host bridge

Targets: `shared/engine/command.zig`, `shared/engine/rpc.zig`,
`host/backend/registry.zig`, and the daemon's typed RPC dispatch.

```zig
const OutputRef = struct { id: u64, epoch: u32, n_vocab: u32 };
const ReadLogits = struct { session_slot: u16, output: OutputRef };

// Extend ExecuteResult with an optional OutputRef and a result flag.
// Add read_logits to the typed action/reply unions.
// Reply: validated reference/count, then exactly n_vocab FP32 bit patterns.
```

Version the relevant command/RPC records and encode fields explicitly with the
existing little-endian codecs. C ABI structs and Zig layouts are not wire formats.
Validate lengths before allocation/copy, check response reference and count, and
set `written_floats` only after complete decoding into the caller's buffer.

The simplest baseline is execute followed by read, which adds one round trip.
An eager-output option can later include the same dense payload in the execute
reply to avoid that extra round trip, while retaining the standalone read action
for lazy access. Measure transfer, capture, and sampling separately; these sketches
do not establish a TPS estimate.

## 5. llama.cpp: real logits, ordinary sampling

Target: `patches/llama-inference-v1.patch`, particularly the direct decode path
and common sampler initialization guard. Preserve the whole-model loader/session
integration; remove its greedy-only sampling restriction only for the new dense
capability. Backend GGML sampler registration remains unsupported.

```cpp
// Inside the tile loop, immediately after the output-producing execute.
if (emit_output) {
    uint32_t written = 0;
    check(api->read_logits(session, &result.output,
                          inference_logits.data(),
                          uint32_t(inference_logits.size()), &written));
    require(written == model.vocab.n_tokens());

    logits = {inference_logits.data(), inference_logits.size()};
    inference_winning_token = LLAMA_TOKEN_NULL;
    sampling.sampled = {};       // No already-sampled-token shortcut.
    sampling.candidates = {};    // No synthetic singleton candidate.
    sampling.logits = {};        // Not a backend-sampling output buffer.
    sampling.logits_count[0] = 0;
    sampling.probs_count[0] = 0;
    sampling.candidates_count[0] = 0;
    // Preserve ordinary output_ids / n_outputs bookkeeping.
}

// Existing server flow remains responsible for these calls:
const llama_token token = common_sampler_sample(sampler, ctx, output_index);
common_sampler_accept(sampler, token, /* accept_grammar = */ true);
```

The current bridge permits its single output in the middle of a batch, then
executes subsequent tiles. Therefore read inside the tile loop, before another
execute invalidates the retained reference. On failure, follow the existing
fail/reset path; never expose a partly filled vector as usable logits.

Do not leave the old synthetic vector (winner plus negative infinity everywhere
else), and do not leave the final `candidates_count = 1` assignment. With real
ordinary logits and no preselected token, existing host samplers can operate.
This does not add multiple sequences, multiple output rows per batch, or backend
sampler graphs.

## 6. Optional second stage: avoid unnecessary transfers

Only after the eager path passes compatibility tests, add an explicitly qualified
compact-winner path in `common_sampler_sample` before it materializes logits:

```cpp
// Proposed helpers; not existing llama.cpp entry points.
if (output.has_retained_logits() && eligible_raw_greedy(params, sampler)) {
    if (grammar_allows_without_accepting(sampler, output.raw_winner())) {
        return output.raw_winner();
    }
}
materialize_logits_for_this_output(ctx);  // read_logits, never execute.
return existing_dense_sampling_path(sampler, ctx, output_index);
```

Eligibility requires the effective sampler to reduce to unmodified greedy,
matching tie/nonfinite behavior, and no need for full probability output or
unsupported reasoning controls. Temperature zero alone is insufficient. Validate
the candidate using the existing grammar behavior, including lazy activation,
without advancing grammar state. Keep final acceptance in the existing caller,
exactly once, and test sampler/RNG state as well as returned tokens.

For a middle-of-batch output, materialize eagerly before subsequent tiles. All
`llama_get_logits*` accessors must materialize genuine scores or report failure;
they must never expose the old synthetic winner-only row. Do not generalize the
greedy shortcut to stochastic sampling without preserving the actual sampler
ordering and distribution.

## Verification before rollout

- RTL: exact float capture under randomized backpressure; row/last validation;
  vocabularies with all four tail sizes; 4 KiB AXI boundaries; padded writes stay
  in bounds; delayed/failing B responses; abort drains; commit waits for capture.
- Lifecycle: reset/new execute/close-reopen invalidate references; partial DMA
  never publishes; repeated reads leave KV untouched; insufficient host capacity
  and malformed wire lengths fail; no serialization/buffer-reuse races.
- Host: real logits are visible to ordinary accessors; middle-of-batch output is
  correct; fixed input logits produce the same host sampler behavior for seeds,
  temperature, filters, penalties, logit bias, grammar, and requested logprobs.
- Integration: replay the actual Zed payload, including streaming and tool grammar;
  compare eager versus compact-eligible behavior; record capture, network, host
  sampling, and total token latency separately on the actual board.
