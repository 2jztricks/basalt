# BreadChonk v4 on two unequal GPUs

[Basalt #5652](https://github.com/jesdga95/basalt/pull/5652) contains the entire implementation. Build the PR once. No other PR, external patch or tuning script is required. After merge, use the normal upstream build. [Design and eligibility](https://github.com/2jztricks/basalt/blob/a5f227fa9c03695126cc118eb9202e5ef03827fd/docs/architecture/mistral5-peer-projections.md) · [Pack and conversion](../../mapped-window/README.md#pack) · [Checksums](../SHA256SUMS)

| Build | Source |
| --- | --- |
| A | [Upstream eda2743a1](https://github.com/jesdga95/basalt/commit/eda2743a19e2c23dd099f1cde03c21f45be0235c) |
| B | [PR a5f227fa9](https://github.com/2jztricks/basalt/commit/a5f227fa9c03695126cc118eb9202e5ef03827fd) |

[Installed binary hashes](binaries.txt) · [Kernel tests](parity-pr.txt) · [Build checks](checks.txt) · [Source verification](equivalence.txt)

## Automatic expert placement

Each row gives the median of three Basalt Share runs in tokens/s. Open each JSON file for the raw readings. Both builds used the [same two-slot configuration](../combined/two-card.json), one active client and the 5080 first. Each service started fresh and handled all three runs. The first run includes cold prefill. The dynamic context limit was 1,048,576 tokens. The prefill workload was 16K. Output lengths and draft acceptance vary between requests.

| Build | Conversation | JSON | Prose | Prefill 16K |
| --- | ---: | ---: | ---: | ---: |
| [Upstream](main.json) | 209.0 | 795.4 | 193.0 | 7,311.5 |
| [PR](pr.json) | 262.3 | 1,012.0 | 246.6 | 7,370.2 |
| Change | +25.5% | +27.2% | +27.8% | +0.8% |

| Cards | First | Second | Third |
| --- | --- | --- | --- |
| Upstream | [A1](main-1.png) | [A2](main-2.png) | [A3](main-3.png) |
| PR | [B1](pr-1.png) | [B2](pr-2.png) | [B3](pr-3.png) |

![Best conversation run in this PR series, all metrics from the same run](pr-2.png)

## Fixed placement

This comparison controls the expert counts and uses a separate CLI workload. It disables adaptive placement and the widened two-slot greedy lookup. For each primary, the four fresh processes ran in order A B B A. Changes compare each build's mean from the unrounded JSON. Engine readiness in seconds, rounded by the harness, was 10, 12, 12 and 10 in each order. Use the same order within a comparison. The allocation of projection rows can change during generation even when expert placement is frozen.

| Primary | Fixture | Window ms, ABBA | Change | Passes/s, ABBA | Tokens/s, ABBA | Change |
| --- | --- | --- | ---: | --- | --- | ---: |
| 5080 | Conversation | 13.060, 12.201, 12.180, 13.063 | -6.7% | 76.6, 82.0, 82.1, 76.6 | 144.7, 171.6, 171.9, 144.7 | +18.7% |
| 5080 | Prose | 9.103, 8.125, 8.129, 9.158 | -11.0% | 109.9, 123.1, 123.0, 109.2 | 183.8, 218.4, 218.3, 183.6 | +18.8% |
| 5060 Ti | Conversation | 17.668, 15.081, 15.032, 17.685 | -14.8% | 56.6, 66.3, 66.5, 56.5 | 106.6, 127.3, 127.7, 106.7 | +19.6% |
| 5060 Ti | Prose | 15.966, 13.222, 13.223, 15.972 | -17.2% | 62.6, 75.6, 75.6, 62.6 | 113.3, 136.8, 136.8, 113.3 | +20.8% |

With the 5080 first, 2,581 primary and 4,292 helper slots, 33,739 MiB in RAM. With the 5060 Ti first, 2,581 primary and 4,437 helper slots, 33,277 MiB in RAM. No disk spill.

- 5080 first — [A1](pr-forward-1-stockone.json), [B1](pr-forward-2-graphone.json), [B2](pr-forward-3-graphone.json), [A2](pr-forward-4-stockone.json), [plan 1](pr-forward-2-graphone.plan), [plan 2](pr-forward-3-graphone.plan).
- 5060 Ti first — [A1](pr-reverse-1-stockone.json), [B1](pr-reverse-2-graphone.json), [B2](pr-reverse-3-graphone.json), [A2](pr-reverse-4-stockone.json), [plan 1](pr-reverse-2-graphone.plan), [plan 2](pr-reverse-3-graphone.plan).

On the 5080-first conversation fixture mean time per verification window fell from 13.061 to 12.191 ms. Output per window rose from 1.891 to 2.096 tokens. Accepted/proposed counts in A B B A order were 566/906, 628/1274, 628/1274, 566/906. The longer drafts accepted more tokens per window despite the lower acceptance percentage.

In the [first 5080-first candidate run](pr-forward-2-graphone.plan), the routed projection at width two moved from 4,096 to 2,560 helper rows as the controller measured the work. [Console allocation trace](console.plan).

## Cold start

The [earlier revision](https://github.com/2jztricks/basalt/commit/323375bb97392215e7b6bf75297c3811c58a11e2) stalled at the first decode token after a 523-token request, with [fixed](before-frozen.txt) and [automatic](before-auto.txt) placement. The issue also appeared with a [65,536-token ceiling](before-64k.txt). Short identity fixtures missed it.

The stall was intermittent. A [repeat at the 1M ceiling](before-cold.txt) asking for 16 tokens in a fresh process succeeded on the earlier revision. [Eager CUDA module loading](before-eager.txt), [a shorter input](before-small.txt), [one preceding short request](before-warm.txt) and [600 MiB reserve](before-off.txt) each avoided the stall here. These controls narrow down the cause but cannot identify which CUDA call blocked.

The PR now keeps the projection local during uncaptured launches, including a direct fallback on graph memory pressure. A captured window can share it. [Cold replay](cold.txt), three additional 65,536-limit cold starts ([first](repeat64-1.txt), [second](repeat64-2.txt), [third](repeat64-3.txt)) and the two 1M comparisons below use default CUDA loading. The short probes used a 19-second stall timer and generated 16 tokens. The full comparisons used the default 60 seconds.

## Output checks

All 4,200 greedy token IDs matched upstream with placement frozen across both orders. At a 1M limit, 3/3 longer-input completions matched with placement frozen and 1/3 with automatic placement. Eight interleaved runs matched solo with speculation off. The two builds can produce different text.

With automatic placement, the 523- and 1,691-token inputs first diverged at generated token indices 35 and 11 (zero based). The 4,107-token input matched completely. These are output differences. We did not measure relative quality against a BF16 teacher. With the same placement frozen, all 288 generated IDs matched.

For the longer inputs, start with the first line of `data/bench/mistral5/prefill.ids` and repeat the next line, cut to 512, 1,680 or 4,096 tokens, then append the last line. Send the three requests to each fresh process in order with greedy sampling, speculation four and a 96-token cap. Use a 1,048,576-token limit, pooled KV and 512/8,192 MiB VRAM/RAM reserves. For the 1M frozen check use `--diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof --expert-cache 841`. The 2,600-slot request used for 65,536 tokens did not fit the upstream engine at this higher limit. Both arms use the smaller setting here. The logs show the actual generated counts and SHA-256 of each token list serialized with Python `str`.

[Fixed placement](read-pinned.txt) · [Automatic placement](read-auto.txt) · [Two active slots](dual.txt) · [5080 first](id-pr-forward.txt) · [5060 Ti first](id-pr-reverse.txt)

These comparisons use the same packed weights. They cover a finite set of outputs and do not estimate divergence from the original unquantized model.

## Reproduce

BreadChonk v4 MXFP4 MTP, 59,214,119,824 bytes, SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. Ryzen 9 7950X3D, 128 GB RAM, Linux x64, CUDA 13.0.88, driver 620.70.06. RTX 5080 (360 W) and RTX 5060 Ti 16 GB (180 W), each on PCIe 5.0 x8 without direct peer access.

```sh
git clone https://github.com/jesdga95/basalt.git
cd basalt
git fetch origin pull/5652/head
git checkout --detach a5f227fa9c03695126cc118eb9202e5ef03827fd
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DBASALT_MODELS=mistral5 \
  -DBASALT_BUILD_BENCH=ON -DBUILD_TESTING=ON
cmake --build build --parallel 12 --target basalt basalt-bench basalt-device basalt-vision python_env mistral5_kernels_parity
build/mistral5_kernels_parity
```

Build A in a separate directory at `eda2743a19e2c23dd099f1cde03c21f45be0235c` with the same options. Select the CUDA architectures for your cards when building on other systems. Set `PACK` to the model path and `REF` to the absolute path of A's `bin/basalt`. For the console, edit the paths in [two-card.json](../combined/two-card.json). It binds to loopback and stores conversation data in a disk cache of up to 32 GiB. Use a fresh private cache directory per build. Run `bin/basalt serve --python .venv/bin/python --config two-card.json` and use Share in the console.

For fixed placement run the CLI as follows. Repeat with `--gpu 1,0` for the second order.

```sh
bin/basalt-bench --model "$PACK" --fixtures data/bench/mistral5 \
  --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 -t conv,prose -r 1 --seed 897 -o json \
  --kv int8 --pool-workers 11 --expert-cache 2600 --max-context 65536 \
  --max-running 2 --diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof

.venv/bin/python tools/greedy_identity.py "$REF" bin/basalt --model "$PACK" --tokens 700 -- \
  --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 4 --max-context 65536 --max-running 2 \
  --kv int8 --pool-workers 11 --expert-cache 2600 --diag-tier-frozen \
  --expert-profile data/profiles/mistral5-72x512.prof
```
