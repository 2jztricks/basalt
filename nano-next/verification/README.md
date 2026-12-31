# Tracing the BreadChonk v4 conversation peak

[Starting point](../review/) · [Pack and conversion](../../mapped-window/#pack) · [Service configuration](../combined/two-card.json) · [Checksums](../SHA256SUMS)

**[Review the two changes](https://github.com/2jztricks/basalt/pull/3) · [Get the complete source](https://github.com/2jztricks/basalt/tree/a320c2e44decbcbd5fe64b5e47db36857bf3fa75) · [Download the full patch](https://raw.githubusercontent.com/2jztricks/basalt/evidence/two-card/nano-next/verification/proposal.diff.gz) · [Best card for the proposal](proposal-run3.png)**

The proposed integration on 7b156b7cd reached a conversation median of 257.0 tokens/s and a peak of 263.8 across three runs. Compared with the previous three-card integration series, median conversation rose 4.1%, JSON 21.6% and prose 3.8%. Both the engine changes and the newer upstream base differ across those series. They do not measure the isolated effect of a kernel. The best individual result across the separate experiments was 277.6. None reproduced the historical peak.

The three full patches also [apply cleanly on af3b3e117](newer.txt). Each applied tree matched an independent Git merge. The intervening upstream commit changes Qwen. No benchmark here is attributed to that later revision.

## What reproduced

The [archived console series](../../page/tuned-two-cards.json) reached [288.8 tokens/s](../../cards/tuned-two-cards.png) once in five runs. The median was 271.7. That was a different build based on Nano.3. We also ran the original executable again with two fixed seeds. Conversation reached 255.7 and 286.0. No row below uses the old card as a result for a new build.

The [previous integration](https://github.com/2jztricks/basalt/pull/2) is the baseline. Its tree is identical to the measured source at [51bd13e2f3](https://github.com/2jztricks/basalt/tree/51bd13e2f326789cfd81bfca4aef732bb47b7d12). The two common changes are listed below.

1. [bc55c8619](https://github.com/2jztricks/basalt/commit/bc55c8619) gives one eligible greedy text request up to 32 rows of independent verification space. The segmented batch keeps its existing bound. Admission, a second active or partial slot, constraints, images and adapters exclude the wider copy path. This helps long predictable spans.
2. [051ba64ae](https://github.com/2jztricks/basalt/commit/051ba64ae) checks placement on both GPUs and in RAM. When backing stays stable it only looks up changed slots. Backing changes keep the full rebuild.

We also tried [repacking the resident weights](https://github.com/2jztricks/basalt/commit/ae2fe9f9e) for 64 outputs and writing coalesced results directly to mapped rows on the helper. It recovered a lot of JSON throughput with dynamic placement but slowed all three fixtures with frozen placement. That experiment is available separately. The CPU path keeps the reduction order of the reference. We did not port the old approximate activation function or add expert skipping.

### Reviewing individual commits

To review changes in isolation, begin at 8d27c6f71 and apply [lookup](lookup.diff.gz), then [placement](placement.diff.gz). Stop here for the two common changes. Optionally add either [coalesced](coalesced.diff.gz) for a 32-output gather or [alternate](alternate.diff.gz) for the 64-output trial. The latter two replace the same code. Every step has a verified [input and output tree](apply.txt). The full patches in the reproduction section do not require these individual patches.

## Fixed requests with adaptive placement

[Timings, output hashes, usage and binary hashes](screen.json). Each executable started cold and ran conversation, structured JSON and prose in order twice. The server used the linked two-slot config with a 1,048,576-token limit. These were short prompts. For each fixture the rate is total predicted tokens divided by total predicted seconds. This is a screening run with only two seeds.

| Source in order of addition | Conversation | JSON | Prose |
| --- | ---: | ---: | ---: |
| Archived Nano.3 executable | 270.0 | 1,077.8 | 270.2 |
| Previous integration | 256.4 | 853.9 | 252.3 |
| Wider lone copy | 260.5 | 1,021.3 | 247.7 |
| Plus incremental placement tables | 264.0 | 1,036.8 | 251.1 |
| Plus 64-output layout | 264.1 | 1,088.8 | 251.9 |

The three intermediate candidates have the same six text hashes. The archived and previous builds produce different texts. For conversation on the second seed, the original got 2.105 output tokens per window at 7.361 ms, versus 2.012 at 7.438 ms for the 64-output variant. This is a difference in work per window as well as time per window. It does not isolate a kernel effect or establish equal model quality.

To reconstruct the requests, load the repository's `serve/web/bench.js`, call `benchBody` for `conv`, `struct` and `prose` with the served alias, set `seed` to 897 and then 898, and use `round00` and `round01` for the nonce. Timings use `predicted_n` and `predicted_ms`. The console below runs its own standard benchmark separately.

## Native Basalt console

Each cell is the median across all cards in that series. The last column links to the complete card with the highest conversation rate. Each series starts a fresh service, including cold prefill in its first run. Generated lengths and acceptance vary. These small series indicate the spread and do not establish a guaranteed rate.

| Source | Cards | Conversation | JSON | Prose | Prefill | Peak conversation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Previous integration](../review/complete/results.json) | 3 | 246.9 | 845.6 | 240.0 | 7,379.2 | [268.0](../review/complete/run2.png) |
| [64 outputs, ae2fe9f9eb](results.json) | 5 | 261.0 | 1,061.4 | 244.5 | 7,366.0 | [277.6](run4.png) |
| [64 outputs on updated main, 8ec86701f9](main-results.json) | 5 | 252.8 | 1,066.2 | 247.2 | 7,366.8 | [264.3](main-run3.png) |
| [32-output gather, dc3265fa1a](gather-results.json) | 5 | 261.4 | 1,045.8 | 251.8 | 7,373.0 | [273.0](gather-run2.png) |
| [Two changes on updated main, a320c2e44d](proposal-results.json) | 3 | 257.0 | 1,028.0 | 249.0 | 7,373.0 | [263.8](proposal-run3.png) |

### Why one card is faster

[Per-run acceptance and inferred time per pass](conversation.csv) use the console's reported tokens per pass divided by its displayed tokens/s. These are estimates from rounded rates. For example, on ae2fe9f9eb, run 4 generated 2.151 tokens per pass at about 7.75 ms. Run 3 had a slightly faster pass at 7.65 ms but only 1.996 tokens per pass. The former reached 277.6 tokens/s and the latter 261.0. Holding one factor fixed, matching 288.8 from run 4 would require about 2.24 tokens per pass or a reduction in pass time to 7.45 ms. This arithmetic describes the gap. It is not a forecast.

## Frozen placement

The command below fixes the expert profile, disables adaptive tier changes and starts one fresh process per run. Each comparison uses A B B A order. Each run has 2,581 primary and 4,292 helper slots, 33,739 MiB in RAM and zero spill. The recorded lossy flags list is empty. The setting is intentionally different from the interactive console. JSON, for example, verifies about 12.48 tokens per window here. The frozen-tier flag explicitly disables the wider greedy lookup. This comparison checks the other paths for regressions. Percentages use the means of each arm.

[One earlier control](short-control.json) and [the two common commits](short-two.json) gave 171.1 versus 171.5 in conversation, 291.5 versus 290.4 in JSON and 218.4 in both prose runs. This single pair cannot establish a speed gain. The intermediate tree differs from the published two-commit change only in the slot-guard test.

### 64-output experiment

[A](1-A.json) · [B](2-B.json) · [B](3-B.json) · [A](4-A.json). A is 51bd13e2f3 and B is ae2fe9f9eb.

| Fixture | ms/window | passes/s | tokens/s | Change |
| --- | --- | --- | --- | ---: |
| Conversation | 12.229, 13.079, 13.075, 12.222 | 81.77, 76.46, 76.48, 81.82 | 171.3, 160.1, 160.2, 171.3 | -6.51% |
| JSON | 42.686, 48.545, 48.518, 42.562 | 23.43, 20.60, 20.61, 23.49 | 292.4, 257.1, 257.3, 293.3 | -12.17% |
| Prose | 8.131, 8.334, 8.336, 8.119 | 122.98, 119.99, 119.96, 123.17 | 218.2, 212.9, 212.8, 218.6 | -2.52% |

The warm resident DOWN microbench against row-major also regressed. Two rows took 7.488 versus 5.511 µs per call (669.5 versus 909.7 logical GB/s). Three rows took 9.024 versus 6.696 µs (555.6 versus 748.7 GB/s). The microbench uses a different reference from the system benchmark.

### 32-output gather

[A](f1-A.json) · [C](f2-C.json) · [C](f3-C.json) · [A](f4-A.json). A is 51bd13e2f3 and C is [dc3265fa1a](https://github.com/2jztricks/basalt/commit/dc3265fa1a0e14f6aecf3c16e8564a0bba7e5ce9). C retains the original weight layout and its reduction order. It collects 32 output lanes before the mapped return. Calls with adapters retain the compact buffer and scatter.

| Fixture | ms/window | passes/s | tokens/s | Change |
| --- | --- | --- | --- | ---: |
| Conversation | 12.229, 12.200, 12.201, 12.251 | 81.77, 81.96, 81.96, 81.62 | 171.3, 171.7, 171.6, 170.9 | +0.32% |
| JSON | 42.458, 43.390, 42.798, 42.637 | 23.55, 23.05, 23.37, 23.45 | 294.0, 287.7, 291.6, 292.7 | -1.26% |
| Prose | 8.115, 8.108, 8.103, 8.134 | 123.23, 123.33, 123.40, 122.93 | 218.7, 218.8, 219.0, 218.1 | +0.23% |

In the [warm microbench](gather-parity.txt), two rows took 4.480 µs versus 5.567 for row-major, or 1,119.1 versus 900.6 logical GB/s. Three rows took 6.848 versus 6.592 µs (732.1 versus 760.5 GB/s). The two-row improvement did not translate proportionally to full-model throughput. The [build checks](gather-checks.txt) and [all 2,100 frozen greedy IDs](gather-identity.txt) passed. The resident path passed the same bitwise width and rollback checks with the same maximum errors against FP64.

## Correctness and limitations

- [Build checks](checks.txt), [batch planning](planning.txt) and [GPU and CPU tests](parity.txt) passed. The 64-output sector path matched row-major exactly at widths 1, 2, 3, 4, 8, 16 and 32 and on rollback. Maximum error against FP64 was 1.621e-5 absolute and 2.967e-3 relative for nonzero values. The CPU sector test reported 5.972e-6 absolute and 1.190e-4 relative.
- [All 2,100 greedy output IDs](id-full32.txt) matched the previous integration on three fixtures, 700 each, with frozen placement. [Two-slot testing](dual31.txt) matched all eight interleavings against solo with speculation off and frozen placement.
- With a 1M limit, speculation set to four and no explicit profile, [all eight interleavings differed from solo](dual32.txt). The separate [adaptive prompt comparison](auto-eos32.txt) matched only one of three outputs between builds. The first two inputs were 523 and 1,691 tokens. The matching input was 4,107 tokens. The cap was 96 generated tokens. These results rule out a blanket claim of identical output. No comparison to an unquantized reference was run.
- [Repeated slot comparison](latest-seats33.txt) used the same two prompts alone and in both orders, 160 tokens each. The prior build (fullmain31), 64-output trial (review64) and its updated integration (latest64) each differed from their own solo sequence on 8/8 batch calls. Between fullmain31 and review64, 0/10 output hashes matched including the two solo prompts. Between review64 and latest64, 8/10 matched. No numerical equivalence claim is made for dynamic placement.
- [Frozen 1M-limit replay](fixed-prompt.txt) used the same three actual input sizes (523, 1,691 and 4,107) and a 96-token cap. A 2,600-slot request exceeded the primary memory budget at this limit, so all four builds used 841 primary slots and 4,292 helper slots, the same profile, INT8 KV and spec 4. All three generated sequences matched across the baseline (reference), 32-output gather (gather), 64-output trial on updated main (current) and initial 64-output trial (candidate). This check does not cover a full million-token prompt or establish why dynamic runs differed.

## Reproduce

Use the [pack source and conversion](../../mapped-window/#pack). The pack is 59,214,119,824 bytes, SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. The machine has a Ryzen 9 7950X3D, 128 GB RAM, RTX 5080 16 GB (360 W) first and RTX 5060 Ti 16 GB (180 W) second. Both links are PCIe 5.0 x8. The engine reports no direct peer reachability. It uses mapped host transfers. Linux x64, CUDA 13.0.88, driver 620.70.06, Release, SM 120.

Clone the PR branch below, or use one of the tested patch applications. For a clean upstream checkout at 7b156b7cdb8b24eec616fb03c2b778f2baf03c58, [proposal.diff.gz](proposal.diff.gz) includes the rest of the two-card work and the host KV bound. Use [proposal-review.diff.gz](proposal-review.diff.gz) only on the previous fork integration 8d27c6f71. In either checkout, run `gzip -dc FILE.diff.gz | git apply --index -` then compare `git write-tree` to [apply.txt](apply.txt). An application check only verifies the source tree. Results above always name the exact executable tested.

```sh
git clone --branch nano-verification https://github.com/2jztricks/basalt.git
cd basalt
git checkout --detach 051ba64ae133928e71cd029fa354b5a58af88d53
export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real -DBASALT_MODELS=mistral5 -DBASALT_BUILD_BENCH=ON -DBUILD_TESTING=ON
cmake --build build --parallel 12 --target basalt basalt-bench basalt-device basalt-vision python_env mistral5_kernels_parity native_expert_parity moe_mxfp8_test mxfp4_cpu_rows_test mistral5_residency_test
```

[Use the same config](../combined/two-card.json) on each checkout. Set the path to the model and a separate empty private restore directory for each arm. The configuration listens on loopback and writes up to 32 GiB of conversation data to disk. Run the Share benchmark from the Basalt console. For the CLI test, set PACK to the model and REF to the absolute path of the baseline executable. Stop the service and run each arm separately with a fresh log directory.

```sh
bin/basalt serve --python .venv/bin/python --config two-card.json

bin/basalt-bench --model "$PACK" --fixtures data/bench/mistral5 --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 -t conv,struct,prose -r 1 --seed 897 -o json --logs "$(mktemp -d)" --kv int8 --pool-workers 11 --expert-cache 2600 --max-context 65536 --max-running 2 --diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof

.venv/bin/python tools/greedy_identity.py "$REF" bin/basalt --model "$PACK" --tokens 700 -- --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 4 --max-context 65536 --max-running 2 --kv int8 --pool-workers 11 --expert-cache 2600 --diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof
```

[Download replay.py](replay.py) and run `python3 replay.py > run.json` in the selected checkout with Node.js available and the local console running. It sends six requests on loopback and retains only timings, usage and hashes. To check a published rate offline, put [screen.json](screen.json) alongside the script and run `python3 replay.py --archive tables`.

For the two common changes on the updated base use [a320c2e44d](https://github.com/2jztricks/basalt/tree/a320c2e44decbcbd5fe64b5e47db36857bf3fa75) ([checks](proposal-main-checks.txt)). To test only the same changes plus the 32-output gather, [cb0f37a46d](https://github.com/2jztricks/basalt/tree/cb0f37a46d2b3efc7d85c34287f8b0479bde0b4f) has [build checks](gather-main-checks.txt) and [gather.diff.gz](gather.diff.gz) on 7b156b7cd. The corresponding [gather-review.diff.gz](gather-review.diff.gz) starts from 8d27c6f71.

For the 64-output experiment alone, [ae2fe9f9eb](https://github.com/2jztricks/basalt/tree/ae2fe9f9ebcbfd1e41a0e296e1af23dbe80edf06) corresponds to [all.diff.gz](all.diff.gz) on ef94da16e or [increment.diff.gz](increment.diff.gz) on 8d27c6f71. The [7b156b7cd integration](https://github.com/2jztricks/basalt/tree/8ec86701f9e125e65a7814c4baab6786453388ff) has its own [latest.diff.gz](latest.diff.gz) and [build checks](latest-checks.txt). It preserves the upstream bound on host KV staging independently of the prompt length used to schedule overlapping prefill. Each patch is standalone. Use only one patch for the selected base. [Applied tree IDs](apply.txt) have been verified with a clean index.
