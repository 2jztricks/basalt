# Balancing Nano verification between two GPUs

[Upstream PR](https://github.com/jesdga95/basalt/pull/5652) · [Runtime design](https://github.com/2jztricks/basalt/blob/36ec3ba69733c5be15fed266a22de0bec3818fcf/docs/architecture/mistral5-peer-projections.md) · [Previous startup-only tests](../calibration/) · [Pack and conversion](../../mapped-window/README.md#pack)

Start with one of these two patches. The complete integration includes the first patch.

| Scope | Patch | Tested base | Measured source |
| --- | --- | --- | --- |
| Projection PR only | [projections.diff.gz](projections.diff.gz) | 484581ba804 | [36ec3ba69](https://github.com/2jztricks/basalt/commit/36ec3ba69733c5be15fed266a22de0bec3818fcf) |
| Full experimental stack | [integrated.diff.gz](integrated.diff.gz) | 6ab0e3061 | [c595b3dfb](https://github.com/2jztricks/basalt/commit/c595b3dfb32d5718310533bd9551ea4ce8dbd595) |

Run these commands from a clean checkout of the chosen base. Use the normal Basalt build for your cards.

```sh
gzip -dc integrated.diff.gz | git apply --check -
gzip -dc integrated.diff.gz | git apply -
```

[Applied tree IDs](apply.txt) match the tested commits. The [newer-main check](newer.txt) compares applying the patch to an independent Git merge. The timings are for the revisions in the table.

## Picking an order and memory budget

The first GPU remains the primary for the life of a loaded model. [choose_pair.py](choose_pair.py) runs the installed CLI twice in each order at each budget and reverses the order on alternate rounds. Use it at the repo root while the cards are free. The first two arguments are the benchmark executable and model file. Change the indices to the two CUDA devices you want to test. Change workers, context and candidate budgets to suit the machine.

```sh
python3 choose_pair.py bin/basalt-bench "$PACK" --gpu 0,1 --workers 11 --reserve 600 945 1280
```

This optional utility prints suggestions. It leaves service settings untouched. It measures the standard conversation and prose fixtures with adaptive placement, two slots, INT8 KV and speculation set to four. It sorts by median estimated seconds for 1,000 output tokens of each fixture. Lower is faster. Inspect the individual timings and slot counts. An order that fails to load, has missing runs, reports disk spill or lists lossy flags cannot win. A change in model, KV, seed, context or a length difference over 1% aborts ranking. Repeat close results. The [offline tests](test_choose_pair.py) exercise the ranking with the actual frozen-placement JSON below. Those records do not substitute for running the automatic sweep on each system. Sampling can change the text, so check the intended workload before switching.

Use `--gpu-mode peer` and the selected order and reserve. The reserve sets a ceiling, not the share of work. The smallest projection needs 945 MiB. All six sizes fit at 1,192 MiB if free VRAM allows. A bigger reserve can displace useful experts. In the complete stack the two-slot extended solo lookup window also requires at least 1,280 MiB. A budget sweep of the full stack therefore measures more than projection size.

## What changes during generation

One active Nano decoder can move projection work between two cards. The runtime first measures local and shared products for each width from one to four. The peer can take a suffix of the 18,432 DeltaProduct output rows and a dense subtree. The loader checks candidate results against local output for one sample. During generation, full graph replays are compared at the same width, including contention with routed work. Separate graph keys keep each shape stable. A smaller routed share or a local product can win. The controller checks again periodically even after settling. Seven paired observations, a win count and a median margin prevent switching on one noisy window. The first four lines of each plan file show startup choices. Subsequent lines record the medians and the selected shares. Zero in the third timing column initially means the local alternative has not been measured.

Primary selection, the memory ceiling and GPU membership stay fixed until reload. Projection balancing does not migrate model weights, change the route count or replace the engine's expert cache. The existing peer mode still handles expert placement. The complete stack includes separate placement and verification changes. Direct CUDA peer access, more than two GPUs, adapters, reproducible execution and unsupported shapes keep ordinary projections. Tested on a 5080 and 5060 Ti in both orders. With PEER_ADA or PEER_AMPERE the helper kernels also compile for SM 89, 86 and 80. The primary must support the full model. No physical older helper was available.

## Standalone change

Each row lists fresh processes in A B B A order. A is the parent and B is the projection PR. Percentages use unrounded means. All eight logs report zero disk spill and no lossy flags. Per-order control and candidate have the same expert placement. Results across orders have different residency and are not matched controls.

| Primary | Fixture | Window ms, ABBA | Change | Passes/s, ABBA | Tokens/s, ABBA | Change |
| --- | --- | --- | ---: | --- | --- | ---: |
| 5080 | Conversation | 13.067, 12.621, 12.677, 13.059 | -3.2% | 76.5, 79.2, 78.9, 76.6 | 144.6, 147.2, 147.4, 144.7 | +1.8% |
| 5080 | Prose | 9.155, 8.620, 8.621, 9.110 | -5.6% | 109.2, 116.0, 116.0, 109.8 | 183.4, 192.1, 192.1, 183.6 | +4.7% |
| 5060 Ti | Conversation | 17.688, 16.271, 16.256, 17.670 | -8.0% | 56.5, 61.5, 61.5, 56.6 | 106.5, 114.5, 114.1, 106.6 | +7.3% |
| 5060 Ti | Prose | 15.958, 14.381, 14.393, 15.963 | -9.9% | 62.7, 69.5, 69.5, 62.6 | 113.4, 123.9, 123.8, 113.3 | +9.3% |

Reproduce using the [two-binary comparison](../calibration/compare.py) in a Basalt checkout with the native fixtures and profile. It refuses to summarize a change in expert placement within each order.

```sh
python3 compare.py /path/to/parent/basalt-bench /path/to/candidate/basalt-bench "$PACK" \
    --gpu 0,1 --reserve 1280 --cache 2600 --workers 11 --slots 2
```

BreadChonk v4 MXFP4 MTP, seed 897, 65,536 context limit, two slots, INT8 KV, frozen tier with the packaged profile, 11 pool workers, Linux x64 Release, CUDA 13.0.88, driver 620.70.06. Ryzen 9 7950X3D, 128 GB RAM, 5080 at 360 W and 5060 Ti 16 GB at 180 W, PCIe 5.0 x8 each. No direct peer access. The engine reported 10, 11, 11 and 10 seconds to load in each series. Both orders held 2,581 primary slots. With the 5080 first, there were 4,292 helper slots and 33,739 MiB in RAM. With the 5060 Ti first, 4,437 helper slots and 33,277 MiB in RAM. Check the PCI bus addresses in the JSON to see the physical order. The child process can record local GPU indices 0,1 for both orders.

[Kernel parity](parity-pr.txt) passed. The [forward](id-pr-forward.txt) and [reverse](id-pr-reverse.txt) checks against the parent each matched 2,100 greedy IDs across three requests at 700 tokens each. The [build checks](checks.txt) include stack, PDL, target images and separate nvcc timings in an emulated build environment. The ranking tool's five unit tests use the published benchmark records. The estimated time for 1,000 conversation and 1,000 prose tokens is 11.99 s with the 5080 first and 16.82 s in reverse under these frozen conditions.

The end-to-end change includes startup calibration and the live controller. It does not isolate a speed gain from live adjustment. [Previous startup-only tests](../calibration/) on this pair were close. An [earlier fixed-cut test](../context-check/) found divergent greedy sequences when placement was free to change. Results with frozen placement do not guarantee identical outputs for every workload or device.

## Full integration

These are [five native console runs](cards.json) with the 5080 first, compared with two earlier series. [Run 1](run1.png) · [Run 2](run2.png) · [Run 3](run3.png) · [Run 4](run4.png) · [Run 5](run5.png). Each cell uses the median of the displayed rates except the peak column. Stock and startup-only series have three samples each. Each series starts a fresh service. [Configuration](../combined/two-card.json) sets a dynamic 1,048,576-token limit, INT8 KV, speculation four, dynamic vision and two slots. These are short generation tests and 16K prefill. The first run includes cold costs. The native console samples conversation and prose at temperature 0.6.

| Console series | Conversation | JSON | Prose | Prefill | Peak conversation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 214.1 | 774.5 | 198.8 | 7314.5 | 223.9 |
| Startup only | 258.5 | 1009.4 | 249.8 | 7401.7 | 273.6 |
| Live balancing | 261.6 | 1016.0 | 248.9 | 7400.2 | 268.4 |

The controller changed assignments on the fly in the [four-round replay](live.plan). At width four the peer went from 4,096 to 2,560 routed projection rows. At width three it kept 4,096. [Native console log](cards.plan). Two additional [forward](flex03-fx-id-forward.txt) and [reverse](flex03-fx-id-reverse.txt) frozen comparisons against the startup-only integration matched all 4,200 IDs. [Binaries](binaries.txt) list the parent, standalone candidate, startup-only integration, full integration and time-based draft trial in that order.

## Four-round controls

Use [summarize.py](summarize.py) to regenerate both tables. [Records](fixed.json) use the Basalt console generation bodies via the local API, fixed seeds 897 to 900 in order, and one fresh service start per series. The same seed goes to conversation, JSON and prose in each round. Report total generated tokens divided by total decode time. Window columns refer only to conversation. Hashes cover the reasoning and response strings. Different text at nonzero temperature does not establish a quality change.

| Replay | Conversation | JSON | Prose | Tokens/window | ms/window | Matching texts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| startup | 265.1 | 1026.7 | 252.9 | 2.025 | 7.638 | 12/12 |
| live | 265.1 | 1028.6 | 252.2 | 2.025 | 7.640 | 12/12 |
| timing | 266.3 | 1016.7 | 248.7 | 1.993 | 7.484 | 2/12 |
| 1192 | 265.0 | 849.4 | 248.6 | 2.015 | 7.605 | 1/12 |
| 994 | 264.1 | 845.4 | 248.7 | 2.025 | 7.670 | 3/12 |

The startup row uses 41d739b8a, live uses c595b3dfb. The [timing experiment](timing-only.diff.gz) on top of c595b3dfb removes the integrated fixed marginal costs and returns to measured draft costs. [Timing log](timing.plan). The other two rows only change the peer reserve in MiB on the live build. [1,192 log](1192.plan) · [994 log](994.plan). Both also turn off the extended lookup window described above. These alternatives are separate trials. The shipping decision is left to the reader.

The [older five cards](../../page/tuned-two-cards.json) reached 288.8 peak and 271.7 median. Their saved data lacks window traces. The separate archived two-seed replay in fixed.json reached 286.0 at seed 898, 1,200 tokens over 570 windows in 4,195.5 ms. The startup build produced 1,040 over 517 in 3,860.7 ms at the same seed. The two texts differ. The rate gap reflects both tokens per window and window time. This does not isolate a causal change in either sampler or GPU execution.
