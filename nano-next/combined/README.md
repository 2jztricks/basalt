# BreadChonk v4 on two different GPUs

[Additional 1M-limit check](../context-check/) compares automatic and frozen placement. Some automatic runs differ from upstream.


[Engine source at the tested commit](https://github.com/2jztricks/basalt/tree/a4d98d6dd78dac9d45a0a6f54270654eee5785dc) · [Settings](two-card.json) · [Single patch](combined.patch.gz) · [Checksums](../SHA256SUMS)

## Basalt console

Each cell gives the median of the displayed tokens/s across all runs. The last column links to the fastest conversation run, with all four scores from that run. Open a row for the full series. The first prefill includes cold kernel startup. Each arm started a fresh service, then reused it for the remaining runs. Conversation and prose can end at different lengths. The console varies its requests. Treat these numbers as a system comparison.

| Basalt console | Runs | Conversation | JSON | Prose | Prefill | Best conversation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Main, automatic GPU choice](default/results.json) | 3 | 180.8 | 715.4 | 190.9 | 7,393.2 | [181.9](default/run1.png) |
| [Main, two cards](main-peer/results.json) | 3 | 213.5 | 777.6 | 196.5 | 7,344.4 | [216.4](main-peer/run2.png) |
| [Combined, two cards](combined-peer/results.json) | 5 | 251.9 | 848.6 | 249.4 | 7,411.1 | [263.9](combined-peer/run2.png) |
| Combined vs main, same settings | | +18.0% | +9.1% | +26.9% | +0.9% | |

The stock start used GPU 0. For the other two rows only the engine changed. Both used the same two-slot [configuration](two-card.json) with dynamic placement, INT8 KV and a 1,048,576-token limit. The limit is a capacity setting. The page labels its prefill fixture 16K. This test does not measure throughput at one million occupied tokens or simultaneous throughput from two clients.

![Fastest combined conversation, original Basalt card](combined-peer/run2.png)

The historical [Nano.3 build](https://github.com/2jztricks/basalt/pull/1) reached 288.8 tokens/s once, with a five-run median of 271.7. That was a different engine. These results fall short of that number.

## Controlled comparison

A = upstream [484581ba80](https://github.com/jesdga95/basalt/commit/484581ba80416626fa91bac819d785dc4f96441c), which already includes [#5639](https://github.com/jesdga95/basalt/pull/5639). B = [a4d98d6dd7](https://github.com/2jztricks/basalt/commit/a4d98d6dd78dac9d45a0a6f54270654eee5785dc). The order was [A](1-control31.json), [B](2-pair31.json), [B](3-pair31.json), [A](4-control31.json). Every invocation starts a new process. Percentages compare means. All four runs used the same expert profile, 2,581 primary and 4,292 helper slots, 33,739 MiB in RAM and zero disk spill. Freezing placement disables the adaptive layer budget and promotions.

| Fixture | ms per window, A B B A | Change | passes/s, A B B A | tok/s, A B B A | Change |
| --- | --- | ---: | --- | --- | ---: |
| Conversation | 13.002, 12.221, 12.203, 13.016 | -6.1% | 76.9, 81.8, 81.9, 76.8 | 144.9, 171.4, 171.6, 144.7 | +18.4% |
| Structured JSON | 47.936, 42.671, 42.763, 47.850 | -10.8% | 20.9, 23.4, 23.4, 20.9 | 253.8, 292.5, 291.9, 254.3 | +15.0% |
| Prose | 9.227, 8.125, 8.114, 9.237 | -12.0% | 108.4, 123.1, 123.2, 108.3 | 184.2, 218.4, 218.7, 184.0 | +18.7% |

### Correctness checks

- [GPU parity](parity.txt) and [repository checks](checks.txt) passed. The baseline and candidate produced all [2,100 greedy IDs](identity.txt) in the same order across three fixtures. Both used the same INT8 KV choice.
- [Longer input check](prompt.txt) matched 96 generated tokens after each 523- and 4,107-token input. Both prompts use the prefill fixture's first line, its repeat line truncated to a total of 512 or 4,096 tokens, then its final line. Timing here is one observation per input. The logs do not establish which prefill subpath ran.
- [Two slots](slots.txt) compared each of two prompts alone with eight interleaved runs at 160 greedy tokens per request, speculation disabled.

These are checks against the same packed model, with finite coverage. They do not measure quality against an unquantized reference. The reported throughput does not depend on skipping expert contributions.

## Reproduce

Use the [pack source, exact revision, ten hashes and conversion command](../../mapped-window/README.md#pack). The measured pack is 59,214,119,824 bytes, SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. Use the same pack for both arms. The tested host was a Ryzen 9 7950X3D, 128 GB RAM, Linux x64 and CUDA 13.0.88 with driver 620.70.06. The RTX 5080 (360 W) was device 0 and the RTX 5060 Ti 16 GB (180 W) device 1. Both used PCIe 5.0 x8, without direct peer access. See the [build requirements](https://github.com/2jztricks/basalt/blob/a4d98d6dd78dac9d45a0a6f54270654eee5785dc/docs/building.md).

```sh
git clone --branch nano-next https://github.com/2jztricks/basalt.git
cd basalt
git checkout --detach a4d98d6dd78dac9d45a0a6f54270654eee5785dc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120-real -DBASALT_MODELS=mistral5 \
  -DBASALT_BUILD_BENCH=ON -DBUILD_TESTING=ON
cmake --build build --parallel 12 --target basalt basalt-bench basalt-device basalt-vision python_env mistral5_kernels_parity
build/mistral5_kernels_parity
```

To build A, use a second checkout at 484581ba80416626fa91bac819d785dc4f96441c. For a local patch instead of a branch, download [combined.patch.gz](combined.patch.gz) and apply it once with `gzip -dc combined.patch.gz | git apply --index -` in a clean checkout of A. The resulting tree must be `cbd5d760c84c62d342a1b8703068ac978bda775a`. [Git application checks](apply.txt) also cover 41cc3c990, a subsequent grammar update. Only A and B have timing results here.

Set `PACK` to the model and `REF` to the absolute path of A's `bin/basalt`. For the console, run the first command on A only, then use the second separately with both A and B. Put [two-card.json](two-card.json) next to the model or edit the model path. Use separate empty, private directories for the restore cache. This config writes conversation data to disk, can consume up to 32 GiB of disk cache, and listens on loopback. Open Basalt's console and run the benchmark from Share.

```sh
bin/basalt serve "$PACK" --python .venv/bin/python --port 18097 --max-context 1048576
bin/basalt serve --python .venv/bin/python --config two-card.json
```

For the controlled trials, run the first command in A, B, B, A order and the second from B. Use fresh logs per invocation.

```sh
bin/basalt-bench --model "$PACK" --fixtures data/bench/mistral5 \
  --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 -t conv,struct,prose -r 1 --seed 897 -o json \
  --kv int8 --pool-workers 11 --expert-cache 2600 --max-context 65536 \
  --max-running 2 --diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof

.venv/bin/python tools/greedy_identity.py "$REF" bin/basalt --model "$PACK" --tokens 700 -- \
  --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 4 --max-context 65536 --max-running 2 \
  --kv int8 --pool-workers 11 --expert-cache 2600 --diag-tier-frozen \
  --expert-profile data/profiles/mistral5-72x512.prof
```

## Source map and limits

- [Layout](https://github.com/jesdga95/basalt/pull/5638), [lone request](https://github.com/jesdga95/basalt/pull/5639), [mapped reduction](https://github.com/jesdga95/basalt/pull/5644), [CPU tiles](https://github.com/jesdga95/basalt/pull/5645), [router](https://github.com/jesdga95/basalt/pull/5646). The CPU pool and router have their own [separate measurements](../).
- `src/models/mistral5/peer_projection.hpp` schedules a helper suffix of 2,048 to 4,608 out of 18,432 DeltaProduct outputs, depending on the routed block and window width. The four dense MLPs give the helper every fourth group of 32 hidden values. Warmup, mirrored Q8 inputs, split products, stream events, folded convolution and early normalization target a lone request with one to four verification rows. The mode stays `peer`. Cross-device transfers use host mappings. This is asynchronous work sharing, with no requirement for CUDA peer access.
- The projection path requires the matching layout, two slots, two cards, no adapters, no direct link in either direction, at least 1,280 MiB of configured helper reserve and sufficient headroom on a cooperative SM 12.0 helper. Look for `peer projections active` in the engine log. The cuts depend on the machine. They are static per width and block.
- The automatic placement policy redistributes a 29-layer budget, ages heat and changes admission for CPU bursts. Draft scheduling prices the first four rows and extended rows separately. The text prefill path credits [whos-json's work](https://github.com/jesdga95/basalt/pull/3245). It has separate geometry, workspace and staging requirements. No isolated speedup is attributed to it.
- Earlier [work on Nano.3](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.3) used a different weight layout. This port uses main's 16-output paired layout and keeps its working mapped dispatch. Writing expert output directly into host memory regressed in a trial. Reusing the GPU's activation codes on the CPU changed one greedy sequence, so the combined build excludes that variant. The blend of these changes has only been measured on the hardware above.
