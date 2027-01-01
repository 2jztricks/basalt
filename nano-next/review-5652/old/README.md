# Original head from the review

- **A** [eda2743a19e2c23dd099f1cde03c21f45be0235c](https://github.com/jesdga95/basalt/commit/eda2743a19e2c23dd099f1cde03c21f45be0235c)
- **B** [503c7994aeae122fc664effb0b987401eae7f94f](https://github.com/2jztricks/basalt/commit/503c7994aeae122fc664effb0b987401eae7f94f)

![Before and after](before-after.png)

[Builds and binary digests](binaries.json) · [Fixed-placement measurements](bench.csv) · [Native console measurements](native.csv) · [Slot comparisons](slots.csv)

## Cold A–B–B–A runs

One fresh process and one pass per leg. Two runs per arm. Means below use the displayed speeds for the console and unrounded JSON for the CLI. Each comparison used both GPUs at factory clocks with power limits of 360 W and 180 W.

### Fixed expert placement, basalt-bench

Both arms used 2,581 primary copies, 4,292 peer experts and 33,739 MiB in RAM. No experts spilled. The 65,536 context cap and frozen tier keep the wider automatic path off. This is the controlled comparison.

| Tokens/s | A1 | B1 | B2 | A2 | A mean | B mean | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conversation | 144.21 | 170.55 | 170.59 | 144.07 | 144.14 | 170.57 | +18.3% |
| Structured JSON | 254.13 | 293.06 | 290.89 | 253.96 | 254.05 | 291.98 | +14.9% |
| Prose | 183.50 | 217.85 | 218.54 | 183.62 | 183.56 | 218.19 | +18.9% |

| Workload | ms/window A → B | passes/s A → B |
|---|---:|---:|
| conv | 13.090 → 12.278 | 76.393 → 81.446 |
| struct | 47.889 → 42.749 | 20.882 → 23.393 |
| prose | 9.250 → 8.132 | 108.106 → 122.974 |

[A1 JSON](A1-bench.json) [A1 tier](A1-tier.txt) · [B1 JSON](B1-bench.json) [B1 tier](B1-tier.txt) · [B2 JSON](B2-bench.json) [B2 tier](B2-tier.txt) · [A2 JSON](A2-bench.json) [A2 tier](A2-tier.txt)

### Automatic placement, native console

Each fresh server ran the complete built-in benchmark. The configured ceiling was 1,048,576 positions. The Conversation fixture starts at 39 tokens. The model chose its own placement in each leg. Primary copies were 2755, 2726, 2726, 2755 in run order. Helper counts were 4292, 4292, 4292, 4292. These runs describe the user-facing result and allow allocation and request length to vary.

| Tokens/s | A1 | B1 | B2 | A2 | A mean | B mean | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conversation | 204.40 | 245.30 | 243.60 | 201.50 | 202.95 | 244.45 | +20.4% |
| Structured JSON | 771.50 | 1,050.70 | 1,035.70 | 804.70 | 788.10 | 1,043.20 | +32.4% |
| Prose | 197.30 | 258.40 | 250.60 | 196.10 | 196.70 | 254.50 | +29.4% |
| Prefill (16K, input) | 3,205.70 | 3,181.00 | 3,167.00 | 3,155.10 | 3,180.40 | 3,174.00 | -0.2% |

[A1 PNG](A1-native.png) [A1 JSON](A1-native.json) [A1 plan](A1-plan.txt) · [B1 PNG](B1-native.png) [B1 JSON](B1-native.json) [B1 plan](B1-plan.txt) · [B2 PNG](B2-native.png) [B2 JSON](B2-native.json) [B2 plan](B2-plan.txt) · [A2 PNG](A2-native.png) [A2 JSON](A2-native.json) [A2 plan](A2-plan.txt)

## Greedy slot tests

Three shipped fixtures, 160 tokens each. All six individual slot assignments plus all three pairs in both orders, checking each output against its own solo run. Each pair must have both requests live and producing batch tokens. This exercises the serving protocol. The separate model diagnostic directly schedules grouped verifier calls.

| Context limit | MTP | Expert placement | A matches | B matches |
|---|---:|---|---:|---:|
| 65,536 | 4 | Pinned and frozen | [18/18](A-slotheld.txt) | [18/18](B-slotheld.txt) |
| 1,048,576 | 4 | Auto-sized, then frozen | [18/18](A-slothold.txt) | [18/18](B-slothold.txt) |
| 1,048,576 | 4 | Automatic, mobile | [3/18](A-slotmoved.txt) | [2/18](B-slotmoved.txt) |

The frozen runs compare schedules at controlled placement. The automatic tier can move an expert between CPU and GPU as the request history changes. Its arithmetic can differ by device. Freezing also disables some fast paths, so the control alone cannot identify the precise cause of each different token. The results above include all observed mismatches.

[Reproduction commands and scope](../README.md)
