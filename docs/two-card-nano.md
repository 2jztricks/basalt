# Mistral 5 Nano on two different cards

This branch holds the engine source and the launch settings behind the tuned two-card results below. The faster card runs the
model. The slower one holds experts and also computes part of the dense projections, so both cards work in every
verification pass.

It starts from slow4cyl's [Nano 0.12.0.3](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.3),
which is built on Basalt 0.12.0. That release is imported here as one commit, without its release workflow.

## Before and after

One PC, one model pack, and the benchmark on Basalt's own page. Each cell is the median of five runs, with the lowest and
highest in brackets. The first prefill of a default start is slower (about 3,170 tokens/s) because its kernels load then.

| Setup | Conversation | Structured JSON | Prose | Prefill (16K) |
| --- | ---: | ---: | ---: | ---: |
| Basalt main `c3500f6960`, default start, which uses one card | 178.2 (171.8 to 181.2) | 714.5 (704.4 to 722.6) | 184.0 (178.2 to 189.0) | 7,397 (3,177 to 7,398) |
| Basalt main `c3500f6960`, `--gpu 0,1 --gpu-mode peer` | 224.9 (211.9 to 233.6) | 934.5 (907.6 to 939.2) | 205.1 (194.8 to 207.8) | 7,359 (3,162 to 7,361) |
| This branch with the settings below | 271.7 (263.5 to 288.8) | 1,087.1 (1,023.9 to 1,097.0) | 269.6 (266.7 to 273.5) | 7,113 (6,587 to 7,116) |

- **Hardware.** RTX 5080 at 360 W and RTX 5060 Ti 16 GB at 180 W, both on PCIe 5.0 x8, a Ryzen 9 7950X3D and 128 GB of RAM.
- **Model.** [BreadChonk v4](https://huggingface.co/chleba/breadchonk-nano-95b/tree/784bd1c54195feecb2a77a936db8fa1d108db0be),
  a Mistral 5 Nano tune, converted to an MXFP4 pack with its MTP drafter.
- **Context.** All three starts used `--max-context 1048576`. The page's JSON test needs more than the default 8,192 positions.
- **KV cache.** Basalt main ran with its default FP8 rows. This branch ran with INT8 rows, as its settings say.

The cards and raw results are on the [evidence branch](https://github.com/2jztricks/basalt/tree/evidence/two-card).

## Quality

The smoke slice of the quality suite on the published `Mistral-5-Nano-Preview-MXFP4.basalt`, 26,133 scored positions in 21
conversations, both starts on both cards.

| Setup | Mean KLD | Top-1 agreement (%) | PPL ratio |
| --- | ---: | ---: | ---: |
| Basalt main `c3500f6960`, FP8 KV | 0.00532 ± 0.00043 | 97.33 ± 0.22 | 1.0047 ± 0.0008 |
| This branch, INT8 KV | 0.00484 ± 0.00040 | 97.33 ± 0.21 | 1.0043 ± 0.0006 |

## What each group of settings adds

Tokens per second over four rounds of the page's requests with fixed seeds (897 to 900). The rows that start with "..." each
turn one more group off in the build of the second row. Differences under 1% are within the spread of repeated runs.

| Settings | Conversation | Structured JSON | Prose |
| --- | ---: | ---: | ---: |
| Everything on | 272.5 | 1,091.0 | 270.8 |
| Split projections off | 267.4 | 1,090.2 | 261.9 |
| ... and the fused expert merge off | 260.2 | 1,081.1 | 256.2 |
| ... and 32-row pieces for the CPU's down products | 262.5 | 1,091.0 | 259.5 |
| ... and the shared input codes and joined replies of the second card off | 263.6 | 1,071.0 | 260.2 |
| ... and the early merge off | 267.2 | 1,087.6 | 261.6 |
| ... and the L2 warm-up of the latent projection off | 266.9 | 1,090.2 | 261.5 |
| ... and the two-slot router kernel off | 266.3 | 1,096.0 | 260.7 |
| ... and the fixed draft price off | 267.9 | 1,092.0 | 260.8 |
| Every `NS_` setting off | 244.7 | 1,069.0 | 236.4 |

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DBASALT_MODELS=mistral5 -DBASALT_G2_WIDE_FALLBACK=ON
ninja -C build basalt
```

## Start

Card 0 must be the main card and card 1 the helper. Set the pack's path in [config.json](two-card-nano/config.json), then

```sh
set -a; . docs/two-card-nano/settings.env; set +a
bin/basalt serve --config docs/two-card-nano/config.json
```

| Settings | What they do |
| --- | --- |
| `NS_ASYM*`, `NS_JOINT*`, `NS_GRID`, `NS_VECTOR`, `NS_FOUR`, `NS_SINGLE_MASK`, `NS_MIRROR_PACK`, `NS_FOLD_BACK`, `NS_WIDTH_PLAN` | Split the DeltaProduct input projection by rows. The helper computes 4,608 of 18,432 rows, or 3,072 in the 20 blocks that also run experts |
| `NS_BRANCH` | The helper computes a quarter of the hidden units of the four dense MLPs |
| `NS_MK_MASK`, `NS_EARLY_RMS` | Merge the experts' rows, their weighted sum and its norm in one kernel, started as soon as the rows arrive |
| `NS_PEER_PIPE` | Hand the helper the input's 8-bit codes and take its experts' rows back in one block |
| `NS_GRAIN` | Cut the CPU's down products into 64-row pieces for 12 threads |
| `NS_ROUTER_FAST`, `NS_WARM_NEXT` | Use the one-slot router kernel on a two-slot start, and read the latent projection into L2 while the merge waits |
| `NS_LAYER_COUNTS`, `NS_ADMIT`, `NS_HEAT_HALF` | Set how many expert copies each layer keeps on the main card, and how quickly the choice follows use |
| `NS_DRAFT_MARGINAL` | Choose the draft length from a fixed price per row |
| `NS_PEER_READ` | Let the helper compute its own experts while a prompt of up to 14,000 new tokens is read |

## Limits

- The settings were chosen for this pair of cards, 12 CPU threads and at most two slots. The start stops with an error on a
  shape it does not support.
- `NS_LAYER_COUNTS` sets each layer's share of the main card's expert copies. Its 29 values must add up to 2,929.
- Basalt does not take environment settings, so this branch is a reference. The parts that hold up on current Basalt are proposed
  there as separate changes.
- Quality was checked on the smoke slice of the quality suite only.

## Credits

The base and most of the Nano work are by [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano), with the credits listed
in [its own page](mistral5-nano-5090/credits.md). Reading prompts on both cards is adapted from
[whos-json/basalt-dual5080](https://github.com/whos-json/basalt-dual5080), and the fast router from
[bdice/basalt](https://github.com/bdice/basalt/commit/0849850c82). The source also holds code that these settings leave off, from
[7catdev/BasaltTP](https://github.com/7catdev/BasaltTP), [TraceofLight](https://github.com/jesdga95/basalt/pull/5465) and
[M4trixm4n/basalt](https://github.com/M4trixm4n/basalt).
