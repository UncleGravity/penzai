# Formal verification

These SymbiYosys suites target RTL admitted by the production source manifest.
Formal checks complement simulation and routed implementation. They do not replace
numeric reference tests or timing sign-off.

## Commands

Run all suites from the repository root, or select a single suite after
configuration. The development shell includes Yosys, SymbiYosys and Boolector.

```sh
nix develop -c make rtl-formal
nix develop -c ctest --test-dir build/dev -R '^rtl_formal_attention_flash_kernel$' --output-on-failure
```

CTest writes each task under `<build directory>/sby/`. For a quick controller
check, run just the short bounded task from the repository root.

```sh
nix develop -c sby -f -d build/dev/sby/flash_quick fpga/verify/formal/attention/flash_kernel/flash_kernel.sby bmc
```

## Current suites

- `attention/flash_kernel` checks controller accounting, ordering, barriers,
  framing, bounded completion, and slot mapping with arithmetic leaves abstracted.
- `math/ternary_select` exhaustively checks every two-bit weight selector code.
- `math/rms_inverse` checks inverse-RMS control, framing, failures, abort, and
  restart with latency-faithful arithmetic stubs.
- `math/swiglu` checks stream credits, backpressure, output stability, abort,
  and restart with latency-faithful arithmetic stubs.
- `engine/metrics` checks recorder lifecycle, exact controller/stage accounting,
  saturation, overflow reporting, and frozen snapshot behavior.

The Flash controller proof runs one command with two queries, two heads,
two KV positions, and two beats per head. Inputs are always available. All
16 mask combinations are possible. Safety checks allow arbitrary output
stalls. The completion and liveness checks enforce a 256-cycle limit when
the consumer stalls for at most two consecutive valid cycles. A separate
directed trace covers prefetch and skipped work. The arithmetic stubs use
shorter fixed delays, so the 256-cycle bound applies only to this harness.
Use the RTL simulations for production pipeline latency and numerical checks.

The slot proofs check the 4×16 and 2×32 layouts and the deployed 8×8 layout.
The 8×8 check follows every accepted query beat in head/beat/token order,
including stalls, and verifies its even/odd bank and address. This checks
query loading at full size. The arithmetic and full-size scheduler still
depend on the simulation suites.

## Next proofs

Priorities are the AXI readers and writers, shared-reader arbitration, command
lifecycle, clear/restart behavior, ownership, and the projection queues.
