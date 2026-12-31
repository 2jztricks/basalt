# BreadChonk v4 on two unequal GPUs

[Basalt PR #5652](https://github.com/jesdga95/basalt/pull/5652) · [Build hashes](builds.md) · [What we tried](screens.md) · [Settings](settings.json)

This is the incremental comparison against the previous PR revision. [The earlier comparison with unmodified main](../one-pr/) used a separate set of runs.

- Revision B reached **268.87 tokens/s on Conversation (+1.35%)** and **262.33 on Prose (+1.62%)** on six seeded requests per fixture. Each of the 12 text hashes matched the previous PR.
- On 16 unseeded Conversation requests, revision B had a median of **272.00** and a peak of **281.7 tokens/s**. 0 of 16 reached 290. [All 28 requests in order](head28.jsonl).
- The first port hit 295.1 tokens/s once. It generated 1,172 tokens in 3,971.9 ms, 530 windows and 2.211 tokens per window. It accepted 642 of 1,177 draft tokens. [All four unseeded requests and the 12 preceding seeded requests](first.jsonl). This was a standalone Conversation fixture on a warm service.

### Current PR head

- G adds [capture cleanup](https://github.com/2jztricks/basalt/compare/7e63222b03954be253ab70e710da027cce99f2f2...503c7994aeae122fc664effb0b987401eae7f94f) to B. If recording the draft throws, the engine discards unfinished work and propagates the failure. No performance change is attributed to this fix.
- G reached **272.25 tokens/s** across 32 additional seeded Conversation requests. The median was 273.80 and the peak was 281.3. 32/32 text hashes matched A. See the [complete series and selected repeats](#additional-conversation-test).
- [Source checks](current-build.txt) passed. The host test first failed on the old exception path. The [device test](capture-test.txt) threw after recording a memset and verified that a new graph captured and replayed on the same stream on each GPU. Invoke `capture_or_direct_test --device` on each device. This injects an exception without inducing a driver fault. Against A, all 4,200 greedy IDs also matched with placement pinned across [forward](guard-forward-identity.txt) and [reverse](guard-reverse-identity.txt) orders.

### Dynamic placement in the serving runs

These sessions used normal automatic placement throughout. On [the second block](live-919.plan) the helper initially received 4,096 of the 18,432 projection output rows in routed layers for width four. During generation the controller reduced the count to 2,560. That is a change from 22.2% to 13.9% of those projection rows. It says nothing about the percentage of experts or total GPU work. The CLI diagnostic controls later on this page freeze expert placement separately.

The [console trace](live-console.plan) also shows the controller switching back. In this example the three numbers are median times in milliseconds for the startup plan, a lighter helper share and primary-only projections. Expert work can continue on the helper throughout.

| Width | Startup | Lighter | Primary only | Decision |
| --- | ---: | ---: | ---: | --- |
| 4 | 7.239 | 7.218 | 6.802 | All projections on the primary |
| 4 | 6.222 | 6.297 | 6.654 | Restore 4,608 plain and 4,096 routed rows on the helper |

Filtered startup and runtime logs for [903–918](live-903.plan), [919–934](live-919.plan), [selected repeats](live-repeat.plan), [full console](live-console.plan) and [the final API run](live-unseeded.plan). Only allocation and timing lines are retained. The [runtime selection rules](https://github.com/2jztricks/basalt/blob/503c7994aeae122fc664effb0b987401eae7f94f/docs/architecture/mistral5-peer-projections.md) explain the policy, including when a sample is omitted.

### Repeating the original standalone request

G used the same setup as P. Its first twelve seeded responses matched A on 12/12 hashes. We then let the server choose the sampling seed on sixteen consecutive runs. The benchmark sets temperature to 0.6. The original 295.1 result did not have a recorded sampling seed. The source of that run is the [first verification commit](https://github.com/2jztricks/basalt/commit/ffe2b3824679f5f01dc9116f1b6e503b2f2cb3ad) in this PR. Its tested tree matches exactly as recorded in [the build table](builds.md).

| Build | Runs | Aggregate t/s | Median t/s | Best t/s | ms/window | Tokens/window | Acceptance | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 16 | 270.72 | 272.00 | 281.7 | 7.484 | 2.026 | 49.47% | 17460 |
| G | 16 | 272.00 | 271.00 | 285.4 | 7.486 | 2.036 | 49.18% | 17219 |

0/16 G samples reached 290 tokens/s. The single 295.1 sample on P averaged 7.494 ms/window and 2.211 tokens/window. At G's observed 2.036 tokens/window, averaging 290 would require 7.022 ms/window. At the observed 7.486 ms/window it would require 2.171 tokens/window. These are arithmetic thresholds. The two quantities can change together.

## Automatic placement and sampling

[A, P, B and G](builds.md) denote the previous PR, the first port, the performance changes and the same changes with the capture exception fix. G is the PR head. Each started with an empty restore directory. One request ran at a time. The server allowed two slots. The 1,048,576-token limit is capacity. Conversation used a 39-token prompt. Generation speed is the sum of generated tokens divided by the sum of reported generation time. The median weights each request equally.

| Build and fixture | Runs | Aggregate t/s | Median t/s | Best t/s | ms/window | Tokens/window | Acceptance | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · conversation | 6 | 265.29 | 266.35 | 272.0 | 7.675 | 2.036 | 49.80% | 6919 |
| P · conversation | 6 | 268.29 | 269.45 | 274.8 | 7.590 | 2.036 | 49.80% | 6919 |
| B · conversation | 6 | 268.87 | 270.20 | 274.7 | 7.573 | 2.036 | 49.80% | 6919 |
| G · conversation | 6 | 268.77 | 269.90 | 275.2 | 7.576 | 2.036 | 49.80% | 6919 |
| A · prose | 6 | 258.14 | 257.25 | 267.9 | 7.022 | 1.813 | 46.49% | 5759 |
| P · prose | 6 | 261.31 | 260.65 | 271.2 | 6.937 | 1.813 | 46.49% | 5759 |
| B · prose | 6 | 262.33 | 261.55 | 272.2 | 6.910 | 1.813 | 46.49% | 5759 |
| G · prose | 6 | 262.04 | 261.35 | 271.8 | 6.918 | 1.813 | 46.49% | 5759 |
| A · unseeded conversation | 4 | 274.07 | 274.35 | 283.5 | 7.585 | 2.079 | 51.73% | 4345 |
| P · unseeded conversation | 4 | 274.57 | 269.70 | 295.1 | 7.397 | 2.031 | 50.32% | 4478 |
| B · unseeded conversation | 4 | 270.94 | 272.65 | 281.7 | 7.487 | 2.029 | 49.40% | 4408 |
| G · unseeded conversation | 4 | 281.58 | 281.50 | 285.4 | 7.407 | 2.086 | 51.18% | 4553 |

The unseeded rows compare the first four unseeded requests of every session. B and G each continued with twelve more for a total of 16. The four response sets are [A](before.jsonl), [P](first.jsonl), [B](head28.jsonl) and [G](current28.jsonl). Speed changes with answer length and how well the drafts predict the next tokens. Full console cards run a different sequence.

## Basalt console

Each row gives the median of the listed cards. Every card is an original Basalt Share download from one complete four-fixture run. Cold first runs are included.

| Build | Conversation | JSON | Prose | Prefill 16K | Full cards in run order |
| --- | ---: | ---: | ---: | ---: | --- |
| [Stock](../one-pr/main.json) | 209.0 | 795.4 | 193.0 | 7,311.5 | [1](../one-pr/main-1.png) · [2](../one-pr/main-2.png) · [3](../one-pr/main-3.png) |
| [A](before.json) | 257.1 | 996.8 | 245.9 | 7,369.9 | [1](before-1.png) · [2](before-2.png) · [3](before-3.png) |
| [P](first.json) | 257.1 | 1,034.7 | 248.1 | 7,369.1 | [1](first-1.png) · [2](first-2.png) · [3](first-3.png) |
| [B](head.json) | 261.4 | 1,023.2 | 253.7 | 7,406.0 | [1](head-1.png) · [2](head-2.png) · [3](head-3.png) · [4](head-4.png) · [5](head-5.png) |
| [G](guard.json) | 255.9 | 1,035.7 | 251.2 | 7,369.1 | [1](guard-1.png) · [2](guard-2.png) · [3](guard-3.png) |

Stock is the earlier main run. The model configuration and the stock engine digest were checked against this comparison. With automatic allocation, G vs Stock changed Conversation by +22.4%, JSON by +30.2%, Prose by +30.2% and 16K prefill by +0.8%. Each has three complete cards. The sessions ran at different times with independent random sampling.

Best G Conversation card in this series, 278.8 tokens/s.

![Complete card](guard-3.png)

## Additional Conversation test

We chose the next 32 consecutive seeds, 903 through 934, after publishing the timing changes, before testing the capture cleanup. The standalone requests use the same Conversation fixture as above. Each 16-request block began with a fresh process. The order was A and G on seeds 903–918, then G and A on 919–934. This tests more samples of one prompt. It does not measure a broader task mix.

| Build | Runs | Aggregate t/s | Median t/s | Best t/s | ms/window | Tokens/window | Acceptance | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [A](series-A.jsonl) | 32 | 268.14 | 269.65 | 276.9 | 7.581 | 2.033 | 49.25% | 36076 |
| [G](series-G.jsonl) | 32 | 272.25 | 273.80 | 281.3 | 7.467 | 2.033 | 49.25% | 36076 |

G changed aggregate generation speed by +1.53% and was faster on 32/32 requests. 32/32 text hashes matched. 0/32 G requests reached 290 tokens/s.

All pairs matched on the generated token count, decode windows and accepted and proposed drafts. Each revision generated 36,076 tokens over 17,747 windows and accepted 18,318 of 37,192 proposals. The difference in aggregate rate came from window time. Holding the observed 2.033 tokens/window constant, 290 tokens/s requires about 7.01 ms/window. That is about 6.1% less than G's 7.467 ms. This arithmetic isolates the remaining gap on the 32 samples.

We took the three fastest G results in that series and ran those seeds twice more after a restart, first in speed order and then in reverse. This is a repeatability check on selected peaks. It is excluded from all overall rates. None of the six replays matched the individual text hash from the 32-sample test. Restarting and changing the request sequence also changed the preceding workload and the state of the cache and expert tier. A seed alone did not reproduce a given response here. This test does not isolate a cause or measure answer quality.

| Seed | A | G | G replay 1 | G replay 2 | G replays with same text |
| --- | ---: | ---: | ---: | ---: | ---: |
| 905 | 276.9 | 281.3 | 254.5 | 274.3 | 0/2 |
| 922 | 276.4 | 280.6 | 274.4 | 270.1 | 0/2 |
| 910 | 275.5 | 280.1 | 266.3 | 272.9 | 0/2 |

Run [series.py](series.py) with the same arguments as replay.py below, adding `--start 903` or `--start 919`. Concatenate the two G outputs in ascending seed order and pass the combined file with `--repeat` on a fresh process to repeat the peak check. [Replay data](series-repeat.jsonl).

## Longer inputs and two active requests

The longer greedy checks compare A with B at a 1,048,576-token limit. The actual inputs are 523, 1,691 and 4,107 tokens with up to 96 extra tokens each. The command uses the same prefix construction as the [earlier controls](../one-pr/). The frozen test uses the same built-in expert profile. Both use a 512 MiB VRAM reserve and an 8,192 MiB RAM reserve.

- [Frozen placement](frozen-identity.txt) matched on 3/3 inputs.
- [Automatic placement](automatic-identity.txt) matched on 3/3 inputs.

We also sent [three pairs of simultaneous requests](two-slot.json) with temperature zero and thinking off. All six completed in each session. Client request times overlap within each pair. The two B sessions followed different preceding workloads. A vs B matched 0/6 text hashes. B vs B after the console matched 0/6. A vs G after the console matched 1/6. Timing, batching and expert residency were unconstrained here. These are service checks only. The concurrency test cannot establish deterministic equivalence or isolate the cause of a difference.

### Rotating the slots

The [two-slot test](slot_check.py) uses the engine protocol directly. It runs the Conversation and Prose token fixtures solo, each alone in both slots and then together under both slot orders with 160 tokens per response. Each result compares a build with itself across batch schedules. A different token ends exact agreement. The controls compare neither accuracy nor output quality.

| Mode | Stock | Previous PR | Current PR |
| --- | ---: | ---: | ---: |
| Automatic placement, MTP window 4, 1M ceiling | [0/8](stock-slots.txt) | [0/8](previous-slots.txt) | [0/8](slot-rotation.txt) |
| Diagnostic fixed placement, no drafts, 64K ceiling | — | [8/8](../one-pr/dual.txt) | [8/8](guard-control.txt) |

The two rows change several settings at once. They cannot identify which one caused the differences. No guarantee of identical text across slot schedules follows from the same-sequence agreement above. For the first row run `python3 "$EVIDENCE/slot_check.py" "$PACK" "$LOGS"` at the matching checkout with an empty logs directory. Pass `--control` for the diagnostic row. The original slot helper sets the model-specific flags for the supported architecture. The prompt cache and conversation cache are disabled in this test.


## Fixed placement

Stock is upstream [eda2743a19](https://github.com/2jztricks/basalt/commit/eda2743a19e2c23dd099f1cde03c21f45be0235c). Its engine SHA-256 is `db72543413c839ce20fdf9aef97be62822b003880c1d6a2de0a630bf261eac99`. A is the previous PR revision and B is the revision with the performance changes. This test preceded the error-path cleanup in G. We started fresh processes in the order Stock, A, B, B, A, Stock for each primary. Comparing either control with B gives A B B A order within one session. We requested 2,600 primary slots and checked the actual tier counts on every run. No experts spilled to disk. The linked JSON preserves the measured values. The local pack and draft log paths were shortened to their filenames. The 5080 power limit was 360 W and the 5060 Ti limit was 180 W throughout.

| Primary | Fixture | Stock → B window ms | Stock → B t/s | Change | A → B t/s | Change |
| --- | --- | --- | --- | ---: | --- | ---: |
| 5080 | conv | 13.016 → 12.303 | 144.74 → 170.22 | +17.61% | 172.00 → 170.22 | -1.03% |
| 5080 | prose | 9.124 → 8.128 | 183.37 → 218.29 | +19.05% | 218.55 → 218.29 | -0.12% |
| 5060 Ti | conv | 17.663 → 15.118 | 106.49 → 127.00 | +19.27% | 127.40 → 127.00 | -0.31% |
| 5060 Ti | prose | 15.964 → 13.232 | 113.10 → 136.72 | +20.88% | 136.50 → 136.72 | +0.16% |

The changes use the unrounded arithmetic means of each pair. The fixed control suppresses automatic placement and the widened two-slot greedy lookup. Its throughput differs from that of the console.

| Primary | Fixture | Metric | Stock | A | B | B | A | Stock |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5080 | conv | ms/window | 13.018 | 12.183 | 12.302 | 12.304 | 12.169 | 13.014 |
| 5080 | conv | passes/s | 76.818 | 82.081 | 81.287 | 81.277 | 82.175 | 76.842 |
| 5080 | conv | tokens/s | 144.713 | 171.898 | 170.234 | 170.213 | 172.095 | 144.758 |
| 5080 | prose | ms/window | 9.129 | 8.130 | 8.116 | 8.140 | 8.107 | 9.119 |
| 5080 | prose | passes/s | 109.546 | 122.994 | 123.211 | 122.850 | 123.356 | 109.663 |
| 5080 | prose | tokens/s | 183.272 | 218.230 | 218.615 | 217.974 | 218.872 | 183.467 |
| 5060 Ti | conv | ms/window | 17.657 | 15.067 | 15.119 | 15.117 | 15.075 | 17.669 |
| 5060 Ti | conv | passes/s | 56.633 | 66.371 | 66.144 | 66.153 | 66.337 | 56.597 |
| 5060 Ti | conv | tokens/s | 106.354 | 127.433 | 126.996 | 127.014 | 127.367 | 106.618 |
| 5060 Ti | prose | ms/window | 15.954 | 13.255 | 13.233 | 13.230 | 13.251 | 15.974 |
| 5060 Ti | prose | passes/s | 62.678 | 75.445 | 75.567 | 75.586 | 75.466 | 62.603 |
| 5060 Ti | prose | tokens/s | 112.961 | 136.479 | 136.699 | 136.734 | 136.518 | 113.247 |

- 5080 primary with 2,581 primary and 4,292 helper expert slots and 33,739 MiB in RAM. Runs in order [1](forward-0.json) · [2](forward-1.json) · [3](forward-2.json) · [4](forward-3.json) · [5](forward-4.json) · [6](forward-5.json)
- 5060 Ti primary with 2,581 primary and 4,437 helper expert slots and 33,277 MiB in RAM. Runs in order [1](reverse-0.json) · [2](reverse-1.json) · [3](reverse-2.json) · [4](reverse-3.json) · [5](reverse-4.json) · [6](reverse-5.json)

## What changed

- The draft graph transfers the positions and anchor, reads the saved state directly, and returns the selected tokens with one score per pick. Batched scores retain the draft head's source stride.
- Short windows reuse router inputs, specialize residual updates and share sparse activation loads across two output tiles. Small candidate sets are distributed across the GPU for vocabulary rescoring. The scan falls back when it cannot cover every row in one pass.
- The CPU can quantize independent blocks and reuse sector loads. Supported peer kernels can write final rows directly to the mapped result. CPU and peer slots remain disjoint. Both producers must finish before the primary consumes the results.
- The measured warm peer DOWN microbenchmark for three experts took 4.672 versus 5.664 microseconds at two rows and 5.376 versus 6.424 at three. Each comparison includes delivery to the same pinned destination. These timings cover just that operation.

## Verification

[Build and static checks](build.txt) · [CUDA and CPU tests](kernels.txt) · [Vocabulary tests](vocabulary-final.txt) · [Tier and policy tests](tier-and-policy.txt) · [5080 primary](forward-identity.txt) · [5060 Ti primary](reverse-identity.txt)

The two fixed-placement comparisons cover three greedy continuations of 700 tokens in each order. The 12 seeded checks hash the reasoning and answer fields returned by the API. Neither check measures KL to the original unquantized checkpoint or proves equivalence for every prompt. Automatic placement can change where arithmetic runs. The earlier upstream comparison included differing automatic-placement completions. Hardware coverage here is limited to this pair on Linux.

## Reproduce

Use the [same pack](../../mapped-window/#pack) on both builds. SHA-256 of the measured file is `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. The host used an RTX 5080 and RTX 5060 Ti 16 GB, both PCIe 5.0 x8, a Ryzen 9 7950X3D, 128 GB RAM, driver 620.70.06 and CUDA 13.0.88. The builds used Release mode for SM 12.0, with Mistral 5, tests and basalt-bench enabled. Both card orders used mapped host memory for peer transfers.

Build the [selected revision](builds.md) using the [project build instructions](https://github.com/jesdga95/basalt/blob/eda2743a19e2c23dd099f1cde03c21f45be0235c/docs/building.md). Put the pack path in [settings.json](settings.json) and use a separate empty restore directory for each run. The two-slot configuration uses `--gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --max-running 2 --spec 4 --kv int8 --pool-workers 11`. Leave expert placement automatic for the console and API series. The first GPU remains primary. The engine selects projection shares at runtime. A direct peer link or insufficient headroom can disable projection sharing.

Run the server from the checkout. The client needs Python 3 and Node.js. Choose the 16-request script for the short comparison or the 28-request script on a fresh process for the extended series. For console cards open Share and run Benchmark after restarting with a fresh cache.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bin/basalt serve --python .venv/bin/python --config "$EVIDENCE/settings.json"
```

```bash
python3 "$EVIDENCE/replay.py" --checkout . --port 18097 --output short.jsonl
python3 "$EVIDENCE/replay28.py" --checkout . --port 18097 --output extended.jsonl
```

The [fixed placement and greedy identity commands](../one-pr/#reproduce) use the built-in profile, a 65,536-token limit and seed 897 for the speed test. Set the reference executable to A and the candidate to B.
