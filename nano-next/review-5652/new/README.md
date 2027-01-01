# Updated head on upstream main

- **A** [5ef5ffc6ffc6e995b01bf9cbd7e6fc84ebad571d](https://github.com/jesdga95/basalt/commit/5ef5ffc6ffc6e995b01bf9cbd7e6fc84ebad571d)
- **B** [90b814de608abacc505804e3db03b34d5a856c1a](https://github.com/2jztricks/basalt/commit/90b814de608abacc505804e3db03b34d5a856c1a)

![Before and after](before-after.png)

[Seeded speed and score comparisons](quality.md) · [Builds and binary digests](binaries.json) · [Fixed-placement measurements](bench.csv) · [Native console measurements](native.csv) · [Slot comparisons](slots.csv)

## Cold A–B–B–A runs

One fresh process and one pass per leg. Two runs per arm. Means below use the displayed speeds for the console and unrounded JSON for the CLI. Each comparison used both GPUs at factory clocks with power limits of 360 W and 180 W.

### Fixed expert placement, basalt-bench

Both arms used 2,581 primary copies, 4,292 peer experts and 33,739 MiB in RAM. No experts spilled. The 65,536 context cap and frozen tier keep the wider automatic path off. This is the controlled comparison.

| Tokens/s | A1 | B1 | B2 | A2 | A mean | B mean | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conversation | 145.54 | 182.90 | 183.65 | 145.78 | 145.66 | 183.28 | +25.8% |
| Structured JSON | 254.55 | 308.83 | 310.82 | 254.60 | 254.58 | 309.83 | +21.7% |
| Prose | 185.76 | 231.47 | 230.82 | 185.81 | 185.78 | 231.15 | +24.4% |

| Workload | ms/window A → B | passes/s A → B |
|---|---:|---:|
| conv | 12.943 → 11.427 | 77.260 → 87.514 |
| struct | 47.575 → 40.286 | 21.020 → 24.823 |
| prose | 9.140 → 7.676 | 109.415 → 130.274 |

[A1 JSON](A1-bench.json) [A1 tier](A1-tier.txt) · [B1 JSON](B1-bench.json) [B1 tier](B1-tier.txt) · [B2 JSON](B2-bench.json) [B2 tier](B2-tier.txt) · [A2 JSON](A2-bench.json) [A2 tier](A2-tier.txt)

### Automatic placement, native console

Each fresh server ran the complete built-in benchmark. The configured ceiling was 1,048,576 positions. The Conversation fixture starts at 39 tokens. The model chose its own placement in each leg. Primary copies were 2755, 2726, 2726, 2755 in run order. Helper counts were 4292, 4292, 4292, 4292. These runs describe the user-facing result and allow allocation and request length to vary.

| Tokens/s | A1 | B1 | B2 | A2 | A mean | B mean | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conversation | 205.00 | 281.30 | 282.50 | 209.40 | 207.20 | 281.90 | +36.1% |
| Structured JSON | 788.30 | 1,006.80 | 1,006.50 | 792.50 | 790.40 | 1,006.65 | +27.4% |
| Prose | 196.10 | 263.40 | 266.40 | 192.70 | 194.40 | 264.90 | +36.3% |
| Prefill (16K, input) | 3,159.10 | 3,169.70 | 3,167.80 | 3,146.00 | 3,152.55 | 3,168.75 | +0.5% |

[A1 PNG](A1-native.png) [A1 JSON](A1-native.json) [A1 plan](A1-plan.txt) · [B1 PNG](B1-native.png) [B1 JSON](B1-native.json) [B1 plan](B1-plan.txt) · [B2 PNG](B2-native.png) [B2 JSON](B2-native.json) [B2 plan](B2-plan.txt) · [A2 PNG](A2-native.png) [A2 JSON](A2-native.json) [A2 plan](A2-plan.txt)

## Greedy slot tests

Three shipped fixtures, 160 tokens each. All six individual slot assignments plus all three pairs in both orders, checking each output against its own solo run. Each pair must have both requests live and producing batch tokens. This exercises the serving protocol. The separate model diagnostic directly schedules grouped verifier calls.

| Context limit | MTP | Expert placement | A matches | B matches |
|---|---:|---|---:|---:|
| 65,536 | 4 | Pinned and frozen | [18/18](A-slotheld.txt) | [18/18](B-slotheld.txt) |
| 1,048,576 | 4 | Auto-sized, then frozen | [18/18](A-slothold.txt) | [18/18](B-slothold.txt) |
| 1,048,576 | 4 | Automatic, mobile | [4/18](A-slotmoved.txt) | [1/18](B-slotmoved.txt) |
| 1,048,576 | 0 | Automatic, mobile | [4/18](A-slotnoch.txt) | [3/18](B-slotnoch.txt) |

The frozen runs compare schedules at controlled placement. The automatic tier can move an expert between CPU and GPU as the request history changes. Its arithmetic can differ by device. Freezing also disables some fast paths, so the control alone cannot identify the precise cause of each different token. The results above include all observed mismatches.

### Direct verifier diagnostics

This fixed-input check compares picks and window digests. Both tests used MTP 4 in the settings. The diagnostic drives verification directly without running the drafter. B also tries 4 + 4 rows in both leader orders when the batch has room. A uses the original diagnostic. There is no staged pipeline in peer mode.

| Tier | Arm | Windows | Different | Also unstable solo | Session copy rows matched |
|---|---|---:|---:|---:|---:|
| 64K frozen | [A](A-diagheld.txt) | 48 | 0 | 0 | 16 |
| 64K frozen | [B](B-diagheld.txt) | 52 | 0 | 0 | 16 |
| 1M frozen | [A](A-diaghold.txt) | 48 | 0 | 0 | 16 |
| 1M frozen | [B](B-diaghold.txt) | 52 | 0 | 0 | 16 |
| 1M mobile | [A](A-diagmoved.txt) | 48 | 48 | 48 | Not reached |
| 1M mobile | [B](B-diagmoved.txt) | 52 | 52 | 52 | Not reached |

Both builds show solo drift with a moving tier. This prevents a clean attribution of automatic-mode differences to the batch scheduler. A frozen tier isolates the scheduler and keeps expert placement unchanged for these comparisons.

[Reproduction commands and scope](../README.md)
