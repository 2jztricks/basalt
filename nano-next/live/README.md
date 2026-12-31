# Balancing Nano verification between two GPUs

[Upstream PR](https://github.com/jesdga95/basalt/pull/5652) · [Runtime design](https://github.com/2jztricks/basalt/blob/d63f47379a92eb523cee3d15156a56b4a20b7b0a/docs/architecture/mistral5-peer-projections.md) · [Previous startup-only tests](../calibration/) · [Pack and conversion](../../mapped-window/README.md#pack)

**Historical measurements.** For the complete implementation see the [current PR results](../one-pr/). The patches here reproduce earlier versions only. The current PR already contains the engine changes.

| Scope | Patch | Tested base | Measured source |
| --- | --- | --- | --- |
| Projection PR only | [projections.diff.gz](projections.diff.gz) | 484581ba804 | [d63f47379](https://github.com/2jztricks/basalt/commit/d63f47379a92eb523cee3d15156a56b4a20b7b0a) |
| Full experimental stack | [integrated.diff.gz](integrated.diff.gz) | 6ab0e3061 | [c1e3b4bca](https://github.com/2jztricks/basalt/commit/c1e3b4bca1768ff17e37dda8be733ee3b1666090) |

Run these commands from a clean checkout of the chosen base. Use the normal Basalt build for your cards.

```sh
gzip -dc integrated.diff.gz | git apply --check -
gzip -dc integrated.diff.gz | git apply -
```

[Applied tree IDs](apply.txt) match the tested commits. The [newer-main check](newer.txt) compares applying the patch to an independent Git merge. The timings are for the revisions in the table.

## Picking an order and memory budget

The first GPU remains the primary for the life of a loaded model. [choose_pair.py](../dynamic/choose_pair.py) runs the installed CLI twice in each order at each budget and reverses the order on alternate rounds. Use it at the repo root while the cards are free. The first two arguments are the benchmark executable and model file. Change the indices to the two CUDA devices you want to test. Change workers, context and candidate budgets to suit the machine.

```sh
python3 choose_pair.py bin/basalt-bench "$PACK" --gpu 0,1 --workers 11 --reserve 600 945 1280
```

This optional utility prints suggestions. It leaves service settings untouched. It measures the standard conversation and prose fixtures with adaptive placement, two slots, INT8 KV and speculation set to four. It sorts by median estimated seconds for 1,000 output tokens of each fixture. Lower is faster. Inspect the individual timings and slot counts. An order that fails to load, has missing runs, reports disk spill or lists lossy flags cannot win. A change in model, KV, seed, context or a length difference over 1% aborts ranking. Repeat close results. The [offline tests](../dynamic/test_choose_pair.py) exercise the ranking with the previous frozen-placement series. Those records do not substitute for running the automatic sweep on each system. Sampling can change the text, so check the intended workload before switching.

Use `--gpu-mode peer` and the selected order and reserve. The reserve sets a ceiling, not the share of work. The smallest projection needs 945 MiB. All six sizes fit at 1,192 MiB if free VRAM allows. A bigger reserve can displace useful experts. In the complete stack the two-slot extended solo lookup window also requires at least 1,280 MiB. A budget sweep of the full stack therefore measures more than projection size.

## What changes during generation

One active Nano decoder can move projection work between two cards. The runtime first measures local and shared products for each width from one to four. The peer can take a suffix of the 18,432 DeltaProduct output rows and a dense subtree. The loader checks candidate results against local output for one sample. During generation, full graph replays are compared at the same width, including contention with routed work. Separate graph keys keep each shape stable. A smaller routed share or a local product can win. The controller checks again periodically even after settling. Seven paired observations, a win count and a median margin prevent switching on one noisy window. A change of context bucket, head path or residency discards the partial comparison. Each candidate must meet its own margin before the fastest one is chosen. Embedding windows restore the startup plan. The first four lines of each plan file show startup choices. Subsequent lines record the medians and the selected shares. Zero in the third timing column initially means the local alternative has not been measured.

Primary selection, the memory ceiling and GPU membership stay fixed until reload. Projection balancing does not migrate model weights, change the route count or replace the engine's expert cache. The existing peer mode still handles expert placement. The complete stack includes separate placement and verification changes. Direct CUDA peer access, more than two GPUs, adapters, reproducible execution and unsupported shapes keep ordinary projections. Tested on a 5080 and 5060 Ti in both orders. With PEER_ADA or PEER_AMPERE the helper kernels also compile for SM 89, 86 and 80. The primary must support the full model. No physical older helper was available.

## Standalone change

Each row lists fresh processes in A B B A order. A is the parent and B is the projection PR. Percentages use unrounded means. All eight logs report zero disk spill and no lossy flags. Per-order control and candidate have the same expert placement. Results across orders have different residency and are not matched controls.

| Primary | Fixture | Window ms, ABBA | Change | Passes/s, ABBA | Tokens/s, ABBA | Change |
| --- | --- | --- | ---: | --- | --- | ---: |
| 5080 | Conversation | 13.077, 12.667, 12.630, 13.048 | -3.2% | 76.5, 78.9, 79.2, 76.6 | 144.5, 147.6, 147.1, 144.4 | +2.0% |
| 5080 | Prose | 9.107, 8.679, 8.610, 9.168 | -5.4% | 109.8, 115.2, 116.1, 109.1 | 183.7, 191.4, 192.3, 183.4 | +4.5% |
| 5060 Ti | Conversation | 17.663, 16.262, 16.279, 17.679 | -7.9% | 56.6, 61.5, 61.4, 56.6 | 106.7, 113.7, 114.1, 106.6 | +6.8% |
| 5060 Ti | Prose | 15.971, 14.397, 14.346, 15.963 | -10.0% | 62.6, 69.5, 69.7, 62.6 | 113.3, 124.0, 123.6, 113.3 | +9.3% |

Use [compare.py](../calibration/compare.py) from a Basalt checkout with the native fixtures and profile. It refuses to summarize a change in expert placement within each order.

```sh
python3 compare.py /path/to/parent/basalt-bench /path/to/candidate/basalt-bench "$PACK" \
    --gpu 0,1 --reserve 1280 --cache 2600 --workers 11 --slots 2
```

BreadChonk v4 MXFP4 MTP, seed 897, 65,536 context limit, two slots, INT8 KV, frozen tier with the packaged profile, 11 pool workers, Linux x64 Release, CUDA 13.0.88, driver 620.70.06. Ryzen 9 7950X3D, 128 GB RAM, 5080 at 360 W and 5060 Ti 16 GB at 180 W, PCIe 5.0 x8 each. No direct peer access. Both orders held 2,581 primary slots. With the 5080 first, there were 4,292 helper slots and 33,739 MiB in RAM. With the 5060 Ti first, 4,437 helper slots and 33,277 MiB in RAM. Check actual PCI bus order in each log. Visible GPU indices in the child process may be remapped.

[Kernel parity](parity-pr.txt) passed. The [forward](id-pr-forward.txt) and [reverse](id-pr-reverse.txt) checks against the parent each matched 2,100 greedy IDs across three requests at 700 tokens each. The [checks](checks.txt) include stack, PDL, target images and separate nvcc timings in an emulated build environment. The timed CUDA sources are unchanged from the [first live controller](../dynamic/).

The full PR includes startup calibration and live adjustment. [Previous startup-only tests](../calibration/) on this pair were close. An [earlier fixed-cut test](../context-check/) found divergent greedy sequences when placement was free to change. Identity under frozen placement does not guarantee identical outputs for every workload or device.

## Full integration

The [complete stack](https://github.com/2jztricks/basalt/tree/c1e3b4bca1768ff17e37dda8be733ee3b1666090) includes additional changes to the CPU, expert placement, peer paths and draft verification. It is separate from the upstream projection PR. The extra CPU prefetch experiment is outside the complete stack. [Forward](flex04-fx-id-forward.txt) and [reverse](flex04-fx-id-reverse.txt) frozen comparisons against the startup integration matched all 4,200 IDs. [Binaries](binaries.txt) list parent, standalone, startup integration, full integration and prefetch experiment in that order.

[Five native console runs](cards.json) · [Run 1](run1.png) · [Run 2](run2.png) · [Run 3](run3.png) · [Run 4](run4.png) · [Run 5](run5.png) · [Allocation trace](cards.plan)

The console table shows median rates and a separate conversation peak. Stock and startup-only series have three samples each. Each subsequent series has five. The services start fresh with the [same configuration](../combined/two-card.json), a dynamic 1,048,576-token limit, INT8 KV, speculation four, dynamic vision and two slots. Short generation and 16K prefill include the first cold run. The native console samples conversation and prose at temperature 0.6. Earlier stock, startup and first controller series were recorded at different times. Treat these comparisons as descriptive.

The replay table uses the same generation bodies and seeds 897 to 900 in order on a fresh service per series. Conversation, JSON and prose each receive the same seed in each round. Divide total generated tokens by total decode time. The window columns refer to conversation. Hashes cover the reasoning and response strings. Different texts from sampling do not establish an accuracy change. Recompute both tables with [summarize.py](summarize.py) and [the recorded data](fixed.json).

| Console series | Conversation | JSON | Prose | Prefill | Peak conversation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 214.1 | 774.5 | 198.8 | 7314.5 | 223.9 |
| Startup only | 258.5 | 1009.4 | 249.8 | 7401.7 | 273.6 |
| First live controller | 261.6 | 1016.0 | 248.9 | 7400.2 | 268.4 |
| Matched shapes | 257.8 | 1013.3 | 246.1 | 7369.5 | 266.4 |

| Replay | Conversation | JSON | Prose | Tokens/window | ms/window | Matching texts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| startup | 265.1 | 1026.7 | 252.9 | 2.025 | 7.638 | 12/12 |
| live | 265.1 | 1028.6 | 252.2 | 2.025 | 7.640 | 12/12 |
| timing | 266.3 | 1016.7 | 248.7 | 1.993 | 7.484 | 2/12 |
| 1192 | 265.0 | 849.4 | 248.6 | 2.015 | 7.605 | 1/12 |
| 994 | 264.1 | 845.4 | 248.7 | 2.025 | 7.670 | 3/12 |
| final | 264.1 | 1025.7 | 251.4 | 2.025 | 7.668 | 12/12 |
| prefetch | 265.3 | 1026.8 | 252.1 | 2.025 | 7.634 | 12/12 |

The [earlier series](../dynamic/#four-round-controls) describes startup, live, timing and both alternate reserves. The [matched-shape trace](final.plan) shows the width-four routed projection moving from 4,096 rows on the helper to 2,560 and back to 4,096 during generation. At width two the helper went from 3,584 to 2,048. At width three it stayed at 4,096. This is projection work only. The additional [CPU prefetch trial](prefetch.plan) changes only the sparse down loop. The [isolated patch](prefetch-only.diff.gz) applies on top of the complete integration. It adapts the active-pair hint from 114dc145d to this layout. A [frozen check](pf04-fx-pf-control.txt) against the full build matched 2,100 IDs on the 5080-first pair. These short trials cannot establish a universal speedup.

[Archived console scores](../../page/tuned-two-cards.json) show 288.8 peak and 271.7 median. Their saved data lacks window traces. The separate archive replay only has two seeds and is excluded from the comparison. No run used an expert-skip option.
