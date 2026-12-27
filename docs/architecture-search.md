# Compare architectures before training

Use this when a researcher asks which layers to try on Shohin. Keep model
definitions, search rules and ranking in the research project. Penzai measures
one independent matrix multiplication at a time.

## Reproduce the 20-candidate sweep

[Build the native tools](../README.md#run-one-tile) with a sibling
[penzai-silicon checkout](https://github.com/UncleGravity/penzai-silicon/tree/a2ead43ae4b5fec66944528ecd454c12192cba16).
Confirm that `./penzai info` lists `asic-sim`. From the Penzai root, run

```sh
python3 examples/measure.py > build/ffn-sweep.csv
```

The [example](../examples/measure.py) needs only the standard library and the
built simulator. Each candidate has 28 frames after subsampling, 11 layers and
two feed-forward blocks per layer. Each block expands the width, then contracts
it. Simulate those two projections once each and count each result 22 times.

| Width → hidden → width | FFN weights | Tiles | Wire bytes | Cycles | At 25 MHz |
|---|---:|---:|---:|---:|---:|
| 176 → 704 → 176 | 5,451,776 | 1,518 | 7,020,112 | 15,864,200 | 634.568 ms |
| 192 → 640 → 192 | 5,406,720 | 1,452 | 7,291,328 | 14,938,374 | 597.535 ms |
| 160 → 768 → 160 | 5,406,720 | 1,584 | 7,315,462 | 16,424,540 | 656.982 ms |

The last two have equal FFN weight counts. Different tiling makes one about 9%
quicker on these projections. Changing encoder width also changes host work.

## Adapt the experiment

1. **Start with the baseline.** Trace representative input lengths through the
   model. For a linear layer taking `[B,T,K]` to `[B,T,N]`, use `M = B × T`
   only if the runtime actually flattens those rows together. Count each call
   separately when execution is per sequence. Record the number of calls.
2. **Identify what runs on Shohin.** Send only the supported projections to
   [batch matmul](cli.md#batch-measurements). Use logical dimensions and the
   intended weight format. Leave padding, tile selection and transfers to Penzai.
   Measure host operators separately. Reject invalid candidates such as widths
   incompatible with the head count before simulation.
3. **Reuse independent measurements.** Deduplicate identical `(M,N,K,format)`
   requests within one run. For persistent results also key by schema, backend,
   worker hash, device profile/revision and build inputs. Save the command and
   both repository revisions. Recheck if scales, scheduling or hardware change.
   Fusion, overlap, or data kept resident between calls require an actual run
   of that sequence.
4. **Report the tradeoffs.** Sum cycles and both byte directions with their
   call counts. At 25 MHz divide cycles by 25,000 for milliseconds. Keep host
   costs and unknowns visible. A projection time under budget still leaves
   preprocessing, attention, convolutions and the classifier to account for.
5. **Validate before ranking.** For a compatible exported model, compare the
   baseline with `./penzai run MODEL CLIP.wav --backend asic-sim --profile --json`.
   Check each shape, tile count, cycles and bytes. Resolve discrepancies before
   extrapolating. Test accuracy and false triggers on trained candidates.

Synthetic inputs cannot establish model quality, power, or physical link latency.
See [measurement boundaries](metrics.md) before reporting end-to-end numbers.
