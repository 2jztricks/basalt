# Nano peer mode on two unequal GPUs

[PR #5652](https://github.com/jesdga95/basalt/pull/5652) · [Review request](https://github.com/jesdga95/basalt/pull/5652#issuecomment-8270635008) · [Updated comparison](new/) · [Reviewed revision](old/) · [Console settings](config.json) · [File checksums](../SHA256SUMS)

Each directory contains two comparisons in A–B–B–A order. A is unmodified upstream. B is the exact PR revision in the table. The first pair answers the request for results on the previously reviewed head. The second pair includes the merge of upstream changes, the performance work and the diagnostic fixes. Compare within each pair. The two A revisions differ.

| Test | A | B | What to read |
|---|---|---|---|
| [Original review](old/) | `eda2743a19` | `503c7994ae` | [Controlled](old/bench.csv) · [Console](old/native.csv) · [Slots](old/slots.csv) |
| [Updated review](new/) | `5ef5ffc6ff` | `90b814de60` | [Controlled](new/bench.csv) · [Console](new/native.csv) · [Slots](new/slots.csv) |

![Comparison of automatic and controlled placement](new/before-after.png)

## Test system

- RTX 5080 primary and RTX 5060 Ti helper, both 16 GB. Factory clocks, 360 W and 180 W limits. Linux, Ryzen 9 7950X3D, 125 GB usable RAM. Mapped transfers on this pair. No direct CUDA peer access required.
- Local BreadChonk v4 conversion, `BreadChonk-Nano-95B-A7B-v4-MXFP4-MTP.basalt`. SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. Weights are not distributed here. The exact conversion, vocabulary, GPU order and free memory matter.
- INT8 KV, MTP width four, two serving slots, no route pruning. All ten selected target experts contribute. “Stock” in this report means an unmodified upstream executable using the same peer settings as the PR. The tests do not compare a default one-GPU launch with a tuned two-GPU launch.
- One pair of GPUs and two cold processes per arm give limited evidence about variance and portability. The two-GPU allocation is chosen at runtime. The first GPU remains the primary.

## Reproduce

Build each revision from a clean checkout with the same compiler, toolkit and release options. These tests used Linux x86-64 binaries, the Mistral 5 model family and SM 120. The following example assumes a compatible Python environment and CUDA runtime already installed. Use the same shipped fixtures, profile and draft vocabulary on both sides. Set `PACK` to the absolute path of the model.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DBASALT_MODELS=mistral5 \
  -DBASALT_BUILD_BENCH=ON -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build --target basalt basalt-bench basalt-device basalt-vision
sha256sum "$PACK" bin/basalt bin/basalt-bench
common=(--gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --max-running 2 --kv int8 --pool-workers 11)
held=(--max-context 65536 --diag-tier-frozen --expert-cache 2600 --expert-profile data/profiles/mistral5-72x512.prof)
mobile=(--max-context 1048576 --vram-reserve-mib 512 --ram-reserve-mib 8192 --kv-pool on)
```

### 1. Hold expert placement constant

Run A1, B1, B2, A2. Start a new process and use an empty log directory on every leg. Check both device counts, host residency and spill before comparing. The primary cache request rounds down to the actual count shown in the tier logs. The PR still calibrates projection shares. Freezing the expert tier suppresses promotions and some of the automatic fast paths.

```bash
bin/basalt-bench --model "$PACK" --fixtures data/bench/mistral5 \
  "${common[@]}" --spec 4 "${held[@]}" -t conv,struct,prose -r 1 \
  --seed 897 -o json --logs "$(mktemp -d)"
```

### 2. Run the entire Basalt console benchmark

Copy [config.json](config.json) into a temporary directory, supply the model path and set the conversation directory to a fresh empty directory for each run. Keep both GPUs otherwise idle. Start each revision with its own server code.

```bash
bin/basalt serve --python .venv/bin/python --config "$CONFIG"
```

Run the console benchmark once, save all four rows and the Share PNG, then shut down the process. Repeat in A–B–B–A order. The per-leg PNGs are Basalt downloads. Each before/after graphic is a comparison made from the JSON, with arithmetic means and relative differences computed before rounding. The native Console uses its own sampling and request lengths. The 1,048,576 number is a context ceiling. The 16K prefill row reports input throughput. Neither describes a million-token generation run.

### 3. Check slot rotation and the verifier independently

Use the updated PR's `tools/greedy_identity.py` and `tools/batch_identity.py` on all executables. They drive the serving protocol externally. For the direct diagnostic use each revision's own executable. The two frozen settings test shared work with placement held constant. The automatic settings allow moves between CPU and GPU. Keep failures in the report.

```bash
check_slots() {
  python3 tools/greedy_identity.py --slots bin/basalt --model "$PACK" \
    --tokens 160 -- "${common[@]}" "$@"
}
check_windows() {
  bin/basalt --model "$PACK" --tokens-file data/bench/mistral5/conv.ids \
    --max-new 8 --diag-batch-check "${common[@]}" --spec 4 "$@"
}
check_slots --spec 4 "${held[@]}"
check_slots --spec 4 "${mobile[@]}" --diag-tier-frozen
check_slots --spec 4 "${mobile[@]}"
check_slots --spec 0 "${mobile[@]}"
check_windows "${held[@]}"
check_windows "${mobile[@]}" --diag-tier-frozen
check_windows "${mobile[@]}"
```

The previous revision pair ran the first three slot checks. The updated pair ran all seven. A slot comparison checks one response. A verifier window covers several rows. Treat the two counts separately. See [the updated results](new/) for solo repeatability controls and the session copy check.

## Correctness checks

[Hardware and source checks](checks.txt) · [Independent Conversation requests and full probability rows](new/quality.md) · [Replay helper](repeat_scores.py)

- Both native expert checks, the projection planner, the CPU worker stress and sharing tests, sparse attention and the model kernel suite passed. The compiler resource check inspected 2,408 kernels against the project's stack-frame baseline.
- The synthetic head screen reported 23/24 matching picks against the full head. The assertion in that test checks the bits of the evaluated rows. This count is neither an end-to-end accuracy score nor a comparison between revisions.
- The architecture check scopes the guarded vocabulary dependency to Nano calibration. Its device check runs before the helper receives a suffix. We have no older helper or direct-link hardware result.
- Two-slot checks cover three fixtures and a separate forced-input verifier diagnostic. Mobile placement can change output even on a repeated solo request. Use the fixed-tier controls when isolating scheduling differences.

### Additional service checks

The updated head accepted two dynamic image inputs and completed two separate text sessions with two requests observed running together. The two responses retained their respective markers.

A synthetic input of 262,148 tokens retrieved all five requested codes. After unloading and loading the model, a follow-up retrieved all five again. Server counters showed one disk restore and 262,147 cached tokens. The original turn took 23.36 s and the continuation took 1.05 s, excluding the intervening unload and load. This checks one long conversation at a 1,048,576-token ceiling. The full ceiling was not exercised in this test.

## Changes under review

The performance measurements apply to the combined implementation. These changes interact, so the numbers cannot be divided into independent percentages for each item.

1. **Placement and projection calibration.** Measure local and mapped peer products separately for plain projections, routed projections and the dense MLP. Check the chosen result against the primary. Respect the reserve and available space.
2. **Live scheduling.** Time completed verification windows at matching shapes. Try up to four profiles including one that keeps routed projections on the primary while still sharing other work. Require repeat wins before switching. The peer can continue running experts in every profile.
3. **CPU experts.** Group MXFP4 down tiles, prefetch active rows, separate worker notifications and overlap dispatch with peer work. Keep the selected expert set intact.
4. **GPU experts.** Reuse sparse activation data and masks, vectorize mapped replies, combine the results in the original order and send changed slot entries when possible. Keep the full transfer fallback.
5. **Verification.** Reuse intermediate values for short residual and normalization operations, prefetch local projection data within the calibrated bound and avoid redundant short attention index work when the full key set already fits.
6. **Drafting.** Reuse the solo graph, reduce staging and start independent work earlier. Omit a late proposal only when it would be outside the next verification window. Preserve the separate batched layout and clean up interrupted captures.
7. **Vocabulary and sampling.** Time a helper suffix of the verification proxy on supported devices. Check scores and cutoffs, keep final rescoring on the primary and compile compact sampling separately. Unsupported helpers retain the local vocabulary path.
8. **Slots and reads.** Let one eligible decoder use the wider lookup path. Restore the shared limit when another slot is active or being admitted. Pipeline eligible text reads in token order with fallback for images and unsupported shapes.
9. **Diagnostics.** Respect the configured slots, rotate all fixture pairs, require concurrent batch output, reject empty verification plans and exercise two four-row windows in both orders where supported.

For eligibility, thresholds and fallbacks see [the engine guide](https://github.com/2jztricks/basalt/blob/90b814de608abacc505804e3db03b34d5a856c1a/docs/architecture/mistral5-peer-projections.md). At the default 600 MiB reserve, projection sharing is off. Larger reserves can displace useful experts. Test on the intended hardware before choosing a value.
