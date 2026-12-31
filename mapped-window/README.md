# Mistral 5 Nano on two different GPUs

The [combined branch](https://github.com/2jztricks/basalt/tree/260aada98ebbf3d0e247e56f8ceb3e3a88904435)
puts all three changes on Basalt main `938e7c391`. It includes the [expert layout](https://github.com/jesdga95/basalt/pull/5638),
[lone request](https://github.com/jesdga95/basalt/pull/5639) and [mapped reply](https://github.com/2jztricks/basalt/commit/1d4927d99011a6741ee507579ee06b9833bac326)
changes. The last one handles the return path when the main GPU reads the helper's results through mapped host memory.
Nothing needs enabling beyond the normal peer setup. The helper does expert work. This is peer mode with host staging.

## Get the code

```sh
git clone --branch nano-three-main https://github.com/2jztricks/basalt.git
cd basalt
git checkout --detach 260aada98ebbf3d0e247e56f8ceb3e3a88904435
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DBASALT_MODELS=mistral5 \
  -DBASALT_BUILD_BENCH=ON -DBUILD_TESTING=ON
cmake --build build --parallel 12 --target basalt basalt-bench basalt-device basalt-vision python_env mistral5_kernels_parity
build/mistral5_kernels_parity
```

See [build prerequisites](https://github.com/2jztricks/basalt/blob/260aada98ebbf3d0e247e56f8ceb3e3a88904435/docs/building.md).
The test builds used Linux x64 Release targets, CUDA 13.0.88, driver 620.70.06. The RTX 5080 (360 W limit)
was GPU 0 and the RTX 5060 Ti 16 GB (180 W limit) was GPU 1. Both had PCIe 5.0 x8, without direct peer access.
The host had a Ryzen 9 7950X3D and 128 GB RAM.

## Pack

All rows here use [BreadChonk v4](https://huggingface.co/chleba/breadchonk-nano-95b/tree/784bd1c54195feecb2a77a936db8fa1d108db0be),
MXFP4 with MTP and vision. [Source checksums](source-sha256.txt) pin all ten files. The tested pack was
59,214,119,824 bytes, SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`.
It used a streaming conversion based on Basalt `d2028fcb863f09a668ece90dad193a2fd0f1f2c4`.
For a local conversion use the [Nano converter](https://github.com/2jztricks/basalt/blob/260aada98ebbf3d0e247e56f8ceb3e3a88904435/docs/models/mistral5.md#pack)
with the pinned checkpoint. Its metadata and file hash can differ. Use one file for both sides.

```sh
hf download chleba/breadchonk-nano-95b --revision 784bd1c54195feecb2a77a936db8fa1d108db0be --local-dir ./bread-v4
PACK="$PWD/BreadChonk-Nano-95B-A7B-v4-MXFP4-MTP.basalt"
.venv/bin/python tools/convert/convert.py --checkpoint ./bread-v4 --out "$PACK" --workers 16
```

## Try the combined engine

If you already have a compatible Nano pack, skip conversion and use its absolute path for `PACK`.
For an ordinary two-card start, leave expert placement on automatic. The sample config listens on loopback.
It enables conversation caching on disk. Set a private cache directory, or disable disk caching if you prefer.
Run these commands from the fresh clone above with `PACK` set. They create a new `nano-console.json`.

```sh
git show origin/evidence/two-card:mapped-window/console.json | \
  .venv/bin/python -c 'import json,sys
cfg=json.load(sys.stdin)
cfg["models"][0]["model"]=sys.argv[1]
with open("nano-console.json","x") as f:
    json.dump(cfg,f,indent=2)' "$PACK"
bin/basalt config check nano-console.json
bin/basalt serve --config nano-console.json
```

Open `http://127.0.0.1:8080/` on the same host. Stop the server before running standalone benchmarks.
The freeze and profile options below are only for controlled tests. They hold placement fixed and can lower throughput.

## Reproduce the comparisons

Build each listed revision in its own checkout. For each comparison, run A, B, B, A on the same host.
Start each run with a fresh process. Placement was 2,581 primary and 4,524 peer copies, 33,000 MiB in RAM and zero disk spill. Keep the fixture order, CUDA device order and profile unchanged.
The first two comparisons use one repetition per launch. The companion comparison uses `-r 2`.
Use `REF` for the absolute path to the A build's `bin/basalt` when running the identity check from B.

```sh
bin/basalt-bench --model "$PACK" --fixtures data/bench/mistral5 \
  --gpu 0,1 --gpu-mode peer -t conv,struct,prose -r 1 --seed 897 -o json \
  --kv int8 --pool-workers 11 --expert-cache 2600 --max-context 65536 \
  --max-running 2 --diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof

.venv/bin/python tools/greedy_identity.py "$REF" bin/basalt --model "$PACK" --tokens 700 -- \
  --gpu 0,1 --gpu-mode peer --spec 4 --max-context 65536 --max-running 2 \
  --kv int8 --pool-workers 11 --expert-cache 2600 --diag-tier-frozen \
  --expert-profile data/profiles/mistral5-72x512.prof
```

Run numbers are in file names. Absolute model and log paths are shortened. Each cell below shows the four
cold launches. Percentages use the unrounded mean of B divided by the unrounded mean of A, minus one.
Small differences can be noise. The checks compare generated tokens with the baseline and kernel outputs
with the prior implementation. They do not measure quality against the full-precision model.

### All three changes against main

[Results](combined/) for A `938e7c391287420485452794b800b3a8ae0010f6` and B `260aada98ebbf3d0e247e56f8ceb3e3a88904435`.

The JSON fixture contains repeated text. A lone request can now verify longer copies. Each JSON window takes longer but yields many more tokens. The conversation and prose tests gain mainly from shorter windows. The greedy check returned the same 2,100 tokens in three requests.

| Fixture | Mean tok/s A → B | Tokens per window A → B | Mean ms per window A → B |
| --- | ---: | ---: | ---: |
| Conversation | 153.4 → 173.6 | 1.85 → 1.90 | 12.07 → 10.91 |
| Structured JSON | 155.0 → 295.5 | 3.30 → 12.38 | 21.29 → 41.89 |
| Prose | 179.0 → 199.3 | 1.60 → 1.65 | 8.91 → 8.30 |

| Fixture | ms per window, A B B A | Change | passes/s, A B B A | tok/s, A B B A | Change |
| --- | --- | ---: | --- | --- | ---: |
| Conversation | 12.066, 10.927, 10.902, 12.079 | -9.6% | 82.9, 91.5, 91.7, 82.8 | 153.5, 173.6, 173.6, 153.3 | +13.2% |
| Structured JSON | 21.313, 42.183, 41.601, 21.272 | +96.7% | 46.9, 23.7, 24.0, 47.0 | 155.2, 294.8, 296.2, 154.8 | +90.7% |
| Prose | 8.915, 8.313, 8.283, 8.905 | -6.9% | 112.2, 120.3, 120.7, 112.3 | 179.2, 198.8, 199.8, 178.8 | +11.3% |

### Mapped replies alone against main

[Results](standalone/) for A `938e7c391287420485452794b800b3a8ae0010f6` and B `1d4927d99011a6741ee507579ee06b9833bac326`.

| Fixture | ms per window, A B B A | Change | passes/s, A B B A | tok/s, A B B A | Change |
| --- | --- | ---: | --- | --- | ---: |
| Conversation | 12.153, 11.890, 11.921, 12.058 | -1.7% | 82.3, 84.1, 83.9, 82.9 | 153.1, 155.2, 154.8, 153.6 | +1.1% |
| Structured JSON | 21.332, 21.031, 21.306, 21.410 | -0.9% | 46.9, 47.5, 46.9, 46.7 | 154.8, 157.0, 157.6, 155.0 | +1.6% |
| Prose | 8.896, 8.788, 8.859, 8.892 | -0.8% | 112.4, 113.8, 112.9, 112.5 | 178.7, 179.1, 180.1, 178.5 | +0.6% |

### Added to both companion changes

A `617d791858743e3f6da09cc7d2c68bb677590518` and B `3be085beecebd2da3216d8e9fe7209346d4e706e`
use the earlier base `6588fb7aa7071528a1cc42cf235b0b4b8098f577`. Both commits are in the combined branch's history.
The mapped reply diff has the same stable patch ID on both bases, `b1434f8a2de92cbcf57641fae75ba29599d8bb2a`.
See `1-base.json` through `4-base.json` here. Each cell averages two repetitions per launch.

| Fixture | ms per window, A B B A | Change | passes/s, A B B A | tok/s, A B B A | Change |
| --- | --- | ---: | --- | --- | ---: |
| Conversation | 10.622, 10.495, 10.511, 10.616 | -1.1% | 94.3, 95.4, 95.3, 94.3 | 177.5, 179.8, 179.4, 177.5 | +1.2% |
| Structured JSON | 42.474, 42.207, 42.274, 42.466 | -0.5% | 23.5, 23.7, 23.7, 23.6 | 295.6, 297.2, 296.7, 295.7 | +0.5% |
| Prose | 8.349, 8.283, 8.293, 8.342 | -0.7% | 119.8, 120.7, 120.6, 119.9 | 199.1, 201.2, 200.5, 198.9 | +0.9% |

## Console and the separate tuned build

The five [console runs](page.json) and cards `run1.png` through `run5.png` are from `3be085beec` with
automatic placement. The [example configuration](console.json) has a 1,048,576-token limit, two slots,
INT8 KV and dynamic vision. Use the console's benchmark with the configuration above. A configured limit is different from the number of prompt tokens in a fixture.

| Test (tok/s) | Median | Range |
| --- | ---: | ---: |
| Conversation | 226.0 | 218.4 to 243.1 |
| Structured JSON | 877.9 | 843.8 to 884.5 |
| Prose | 217.8 | 207.4 to 221.0 |
| Prefill (16K fixture) | 7,319.9 | 3,215.8 to 7,339.0 |

The [earlier tuned build](https://github.com/2jztricks/basalt/blob/cd096eab3f50c2d115021750a49080679c10d222/docs/two-card-nano.md)
has its own source, config and settings. It reached 288.8 tok/s peak and 271.7 median in conversation.
It also splits selected projections, changes CPU work partitioning, controls expert placement per layer
and sets a draft cost for this hardware. Those settings are specific to the fork. The three upstream changes
alone did not reproduce that speed. Compare like workloads within each table.

[SHA-256 checksums](SHA256SUMS) cover these artifacts.
