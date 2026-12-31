# Reproduce the BreadChonk v4 two-GPU run

[Download the tuned source](https://github.com/2jztricks/basalt/archive/cd096eab3f50c2d115021750a49080679c10d222.zip) · [Review the tuning diff](https://github.com/2jztricks/basalt/pull/1/files) · [Configuration](config.json) · [Tuned environment](settings.env) · [Dynamic upstream proposal](https://github.com/jesdga95/basalt/pull/5652)

The tuned Nano.3 executable peaked at **294.7 tokens/s** on the standalone Conversation request. Its aggregate over 16 unseeded requests was **284.44 tokens/s**. Seed 901 gave 293.8 and 293.6 tokens/s on separate starts. Both seed 901 answers reached the 1,200-token cap with matching text hashes. The four-fixture console peaked at [288.8](../../cards/tuned-two-cards.png) in the original series and [287.4](cards/old-4.png) in the repeat.

This page distinguishes the tuned fork from the automatic implementation in upstream PR #5652. The fork uses a hardware-specific projection schedule, an experimental CPU activation approximation and a different base. Its settings target an RTX 5080 with an RTX 5060 Ti 16 GB. For other pairs, start with the [automatic implementation and its hardware checks](../one-pr/). The upstream PR stands alone. The rates above belong to the fork.

[Clean build results and cards](#clean-build-check) · [Compare the two implementations](#review-the-port)

## Build the tuned source

The Linux x86-64 test machine used an RTX 5080 first (360 W limit), an RTX 5060 Ti 16 GB second (180 W limit), PCIe 5.0 x8 on both, a Ryzen 9 7950X3D, 128 GB RAM, NVIDIA driver 620.70.06 and CUDA 13.0.88. Basalt's peer mode used mapped host memory for transfers. The helper also computed parts of the projections. See [build prerequisites](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/docs/building.md). The commands assume Bash and a fresh working directory.

```bash
git clone --depth=1 --branch two-card-nano --single-branch https://github.com/2jztricks/basalt.git nano-replay
cd nano-replay
git checkout --detach cd096eab3f50c2d115021750a49080679c10d222
git fetch --depth=1 origin refs/heads/evidence/two-card
git archive FETCH_HEAD nano-next/legacy-replay | tar -xf -
R="$PWD/nano-next/legacy-replay"
(cd "$R" && sha256sum -c SHA256SUMS)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DBASALT_MODELS=mistral5 \
  -DBASALT_G2_WIDE_FALLBACK=ON -DBASALT_NVTX=OFF \
  -DBASALT_M5_ANCHOR_TRIAL=0 -DBASALT_NANO_HEAVY_QUEUE=OFF \
  -DBASALT_PYTHON_ENV=OFF
cmake --build build --parallel 10 --target basalt basalt-device basalt-vision
uv sync --locked
```

The measured binaries were cross-compiled for Linux x86-64 with GCC 13.3 and stripped. [Source tree ID and rebuild checksums](build.txt). These native build instructions select the same model and relevant options. A different toolchain can produce a different file hash.

## Use one pack

If you have the MXFP4 BreadChonk v4 Nano 95B A7B pack with the MTP drafter, set `PACK` to its absolute path. Otherwise, use the [checkpoint](https://huggingface.co/chleba/breadchonk-nano-95b/tree/784bd1c54195feecb2a77a936db8fa1d108db0be) and the converter in this checkout.

```bash
hf download chleba/breadchonk-nano-95b --revision 784bd1c54195feecb2a77a936db8fa1d108db0be --local-dir ./bread-v4
PACK="$PWD/BreadChonk-Nano-95B-A7B-v4-MXFP4-MTP.basalt"
.venv/bin/python tools/convert/convert.py --checkpoint ./bread-v4 --out "$PACK" --workers 16
```

The measured conversion used a streaming converter and produced 59,214,119,824 bytes, SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. A new conversion may have different metadata. Use the same pack file for both engines. [Conversion notes and source checksums](../../mapped-window/#pack).

## Start the tuned engine

Review [start.sh](start.sh) and [settings.env](settings.env) before launching. The sample listens on loopback and saves conversation data to disk. The launcher creates a fresh private directory and prints its path. You can remove that directory after shutdown. Confirm GPU order before serving. Use a new shell for the other build.

```bash
bash "$R/start.sh" "$PACK"
```

Check the log for `NS_WIDTH_PLAN plan=2`, `NS_ASYM plan layers=32/32` and, during generation, `NS peer shared=1 coalesced=1`. This launcher sets all 38 recorded NS controls, including the zero-valued ones. Compared with the shorter example in the source checkout, it explicitly sets ten zero-valued controls and `NS_STAGE=2`. This [check for stage 1](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/models/mistral5/session_forward.cpp#L1382) is false for both an unset value and 2. The 1,048,576-token limit is the configured maximum. The Conversation fixture overrides the configured temperature with 0.6. It had 39 prompt tokens and a limit of 1,200 generated tokens, with one active request and two available slots. Neither engine used expert skipping.

## Review the port

The PR targets Basalt main. The fork starts from [slow4cyl Nano.3](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.3). The table points to the implementations at the exact revisions tested. Names in the middle column apply only to the tuned fork. Basalt's [contribution guide](https://github.com/jesdga95/basalt/blob/eda2743a19e2c23dd099f1cde03c21f45be0235c/CONTRIBUTING.md#L16) requires CLI or config controls.

| Work | Tuned fork | Dynamic PR |
| --- | --- | --- |
| Projection rows and dense branches | [Width schedule](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/models/mistral5/stripe.hpp#L117), [branch](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/models/mistral5/stripe.hpp#L234) | [Calibrate the resident pair](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/models/mistral5/peer_calibrate.cpp) and [time alternatives under load](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/models/mistral5/peer_balance.hpp). |
| Expert placement | [NS_LAYER_COUNTS](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/models/mistral5/model.cpp#L833) | [The same 29 relative weights and heat half-life](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/models/mistral5/model.cpp#L716-L723), subject to the available byte budget. The weight vector is fixed. The resulting slot counts and projection shares can change. |
| Expert transfer and merge | [NS_PEER_PIPE](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/models/mistral5/experts.cpp#L282), [NS_MK_MASK](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/models/mistral5/session_forward.cpp#L97) | [Mapped replies](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/core/peer_experts_run.cpp) and [merge with prefetch](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/models/mistral5/kernels/ops.cu#L191). These paths differ from the old combined transfer. |
| CPU work | [NS_GRAIN](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/kernels/cpu/pool.cpp#L539) | [Scheduling](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/kernels/cpu/pool.cpp) and [down products](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/kernels/cpu/sectors/down.hpp). The PR leaves the upstream CPU activation in place. |
| Draft length | [NS_DRAFT_MARGINAL](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/spec/draft_policy.cpp#L71) | [Session costs](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/program/serve/session_engine.cpp#L40) feed the [row price policy](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/spec/draft_policy.cpp). |
| Prompt reads | [NS_PEER_READ](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/models/mistral5/peer_read.cpp#L105) | [Peer read path](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/src/models/mistral5/peer_read.cpp) subject to the hardware and prompt-size checks. |

See the [eligibility and fallback rules](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/docs/architecture/mistral5-peer-projections.md) before comparing different GPUs. Only the 5080 and 5060 Ti pair was tested here.

## Where the time went

The historical split used 13,824 primary and 4,608 helper projection rows on ordinary layers. On 20 routed layers, the helper took 2,048–4,096 rows according to layer and width. It also ran four dense MLP branches. The peer path could send a Q8 input with the plan and write the result into the destination slots in mapped memory. [Archived runtime](tuned-runtime.txt) · [Clean build runtime](rebuilt-runtime.txt) · [Expert placements](placements.csv)

On the tuned build, removing the shared transfer path reduced the seeded four-request aggregate from 272.47 to 268.73 tokens/s. Removing the per-layer expert counts gave 268.23. Removing the dense branch alone gave 272.94. These effects overlap. The [four-seed runs](ablations.csv) come from an earlier session.

Changing the CPU activation alone in a test build on the new base changed all 12 seeded outputs and took Conversation from 265.33 to 263.81 tokens/s. Changing the cache size or the old projection schedule alone also failed to recover the full gap. See [controlled changes](controls.csv), where `activation-fair32` and `activation-trace-tanh` are the activation pair. The old build's peak has no proven single cause.

## Two different tests

1. **Console.** With a fresh start, visit `http://127.0.0.1:18097/` on the host. Run Bench five times. Each pass runs Conversation, Structured JSON, Prose and Prefill in order. The draft policy carries state between requests. Include the cold pass. [Cards and raw console results](cards/).
2. **Replay.** Restart with a fresh cache. In a second terminal at the checkout root, run the following command using Python 3 and Node.js. This sends six pairs of Conversation and Prose with seeds 897 to 902, then eight unseeded Conversation requests. No private prompts or responses are saved. The script records timing, token counts, stop reason and hashes of the answer and reasoning text.

```bash
python3 nano-next/legacy-replay/replay.py --checkout . --port 18097 --output replay-1.jsonl
python3 nano-next/legacy-replay/summarize.py --compare replay-1.jsonl
```

The summary prints the published groups first and the new run under `local`. Check the model, prompt sizes, cache behavior and stop reasons when comparing.

For the automatic implementation, keep `R` pointing to the same absolute recipe directory. Build [a5f227fa9](https://github.com/2jztricks/basalt/tree/a5f227fa9c03695126cc118eb9202e5ef03827fd) in a second checkout as [described here](../one-pr/#reproduce). From the root of that checkout, run the launcher with `--dynamic`. This uses the same config and GPU order, and clears all NS settings. Both commits have identical `serve/web/bench.js` files. In the other terminal, run the same replay from that checkout with a new output filename.

```bash
bash "$R/start.sh" --dynamic "$PACK"
```

## Measured results

The archived fork executable A and upstream proposal B ran in A B B A order. Each process had a fresh cache. Both used INT8 KV, dynamic vision, `spec=4`, 11 pool workers, automatic expert placement, 512 MiB of primary reserve and 1,280 MiB of helper reserve. The helper held 148 experts per layer, RAM held 364 and the primary held 2,755 cache copies on A and 2,726 on B. No file spill. This comparison measures two whole systems with different generated text. [Controlled results against upstream with placement frozen](../one-pr/).

| Replay | Requests per engine | Tuned A | Dynamic B | A / B ms per window | A / B tokens per window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conversation, no seed | 16 | 284.44 | 267.64 | 7.326 / 7.620 | 2.084 / 2.039 |
| Conversation, seeded | 12 | 278.95 | 265.33 | 7.405 / 7.674 | 2.066 / 2.036 |
| Prose, seeded | 12 | 274.72 | 258.13 | 6.769 / 7.022 | 1.860 / 1.813 |

Rates divide emitted tokens by total decode seconds. Each process paid for the first full prompt of each kind. Later requests in the original comparison reused 38 of 39 Conversation tokens or 21 of 22 Prose tokens. Prompt processing time is excluded from decode throughput. [Explicit seeds disable stochastic draft draws](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/src/program/serve/request_prefill.cpp#L60), so the two groups are reported separately. Both engines repeated their own 12 seeded outputs. Cross-engine hashes matched on 0 of 12. An output hash measures repeatability. Assessing quality requires a separate evaluation. CPU activation, placement, kernels and scheduling all differ.

| Full console | Conversation median | Conversation peak | JSON median | Prose median | Prefill median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuned A, five runs | 277.0 | [287.4](cards/old-4.png) | 1,081.8 | 265.2 | 7,094.5 |
| Dynamic B, five runs | 256.7 | [265.9](cards/new-2.png) | 1,015.0 | 242.6 | 7,405.6 |

[All 80 timing records](paired.csv) · [Original JSON lines](runs/) · [Console results](console.csv) · [Earlier four-seed ablations](ablations.csv)

Run `python3 nano-next/legacy-replay/summarize.py` to recalculate the tables from the supplied data.

## Clean build check

The original A cards display `ed63c28c0d-dirty`. To test what another builder can obtain, I compiled the public [cd096eab3 tree](https://github.com/2jztricks/basalt/tree/cd096eab3f50c2d115021750a49080679c10d222) with a clean checkout and verified the source tree ID against a separate public clone. The new console reports `v0.12.0 · cd096eab3f`. This was a separate run with the same model file and launch settings.

Of the 12 seeded outputs, **12/12** matched the archived executable's text hashes. Conversation at seed 901 emitted **1,200 tokens** at **293.5 tokens/s**. Text hashes cover both answer and reasoning and exclude timings.

| Fresh build | Aggregate tokens/s | Peak tokens/s |
| --- | ---: | ---: |
| Conversation, 8 unseeded | 283.52 | 291.6 |
| Conversation, 6 seeded | 278.81 | 293.5 |
| Prose, 6 seeded | 274.75 | 282.9 |

| Five full console runs | Median tokens/s | Peak tokens/s |
| --- | ---: | ---: |
| Conversation | 279.7 | [285.2](cards/rebuilt-4.png) |
| Structured JSON | 1,073.3 | 1,088.7 |
| Prose | 266.0 | 274.9 |
| Prefill | 7,090.9 | 7,097.7 |

[20 fresh requests](runs/rebuilt.jsonl) · [Five full console results](cards/rebuilt.json) · [All cards](cards/) · [Checksums](SHA256SUMS)

![Clean build console run with highest Conversation rate](cards/rebuilt-4.png)

| Engine | Stripped executable SHA-256 |
| --- | --- |
| Archived A | `decc37fb341102b0addb56a7b6e04251e6951367c81cbd8dd52b7b89036a0fa9` |
| Dynamic B | `743a957b1f48224ae1dfb25750363e79c1646f154693c66ac1dbbef6e2715c4b` |
| Clean fork | `a12c41abc6309acc1f53489372b39db1729ff6bf69b2507724e644028bd4c550` |
