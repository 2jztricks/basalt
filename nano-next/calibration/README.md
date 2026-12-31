# Calibrating Nano projections on an unequal pair

[Upstream PR](https://github.com/jesdga95/basalt/pull/5652) · [Planner](https://github.com/2jztricks/basalt/blob/d2c1d98f6159264d378eca10f8ee6d1b9415307f/docs/architecture/mistral5-peer-projections.md) · [Previous fixed cuts](../projections/) · [Complete configuration example](../combined/two-card.json)

A mapped peer can run part of the DeltaProduct input projection and a paired MLP subtree. The new loader times the actual link, compares the chosen cuts with local samples and records one decision per width before graph capture. During decoding the same plan is reused. An operation stays on the primary if there is no clear winner, if a sampled result differs or if the available budget is too small. The guard checks one sampled product per winning cut. It cannot certify every request.

## Standalone change

A is [484581ba80](https://github.com/jesdga95/basalt/commit/484581ba80416626fa91bac819d785dc4f96441c). B is [d2c1d98f61](https://github.com/2jztricks/basalt/commit/d2c1d98f6159264d378eca10f8ee6d1b9415307f). The only changes between A and B are those in the upstream projection PR. Each row lists two runs per build in A B B A order. Each run starts a fresh process. Percentages use the unrounded means of the two runs per build.

| Primary | Fixture | Window ms, ABBA | Change | Passes/s, ABBA | Tokens/s, ABBA | Change |
| --- | --- | --- | ---: | --- | --- | ---: |
| 5080 | Conversation | 13.055, 12.766, 12.800, 13.046 | -2.1% | 76.6, 78.3, 78.1, 76.7 | 144.8, 148.5, 147.9, 144.4 | +2.5% |
| 5080 | Prose | 9.106, 8.638, 8.660, 9.145 | -5.2% | 109.8, 115.8, 115.5, 109.3 | 183.7, 192.0, 191.9, 183.6 | +4.5% |
| 5060 Ti | Conversation | 17.694, 16.234, 16.225, 17.664 | -8.2% | 56.5, 61.6, 61.6, 56.6 | 106.5, 113.9, 114.5, 106.6 | +7.2% |
| 5060 Ti | Prose | 15.966, 14.335, 14.336, 15.963 | -10.2% | 62.6, 69.8, 69.8, 62.6 | 113.3, 123.6, 123.9, 113.3 | +9.2% |

[5080 first, A](forward-1-control31.json) · [B](forward-2-pairfit.json) · [B](forward-3-pairfit.json) · [A](forward-4-control31.json) · [Plan 1](forward-2-pairfit.plan) · [Plan 2](forward-3-pairfit.plan)

[5060 Ti first, A](reverse-1-control31.json) · [B](reverse-2-pairfit.json) · [B](reverse-3-pairfit.json) · [A](reverse-4-control31.json) · [Plan 1](reverse-2-pairfit.plan) · [Plan 2](reverse-3-pairfit.plan)

Both orders had 2,581 primary slots. With the 5080 first, placement used 4,292 helper slots and 33,739 MiB in RAM. The opposite order used 4,437 helper slots and 33,277 MiB in RAM. None spilled to disk. The harness reported 10, 11, 11 and 10 seconds to engine readiness, rounded to seconds in each series. Conversation generated 1,200 tokens in every run. Prose generated 967 with the 5080 first and 966 in the reverse order.

Both 5080-first candidate runs assigned 4,608 plain rows and 4,096 routed rows at all four widths. With the 5060 Ti first the planner assigned 4,608 rows on both paths except for one three-row routed decision of 4,096. All four candidate starts selected dense sharing. Close timings may move the boundary between loads.

For context, a separate one-run check of the previous fixed table at [3498a3597](https://github.com/2jztricks/basalt/commit/3498a3597be2acb57f49f04e3c29a749ca31c6cd) gave [147.7 conversation and 192.2 prose](forward-ref.json) with the 5080 first and [114.1 and 122.7](reverse-ref.json) with the 5060 Ti first. These are close to the adaptive results. There is no clear incremental speedup over the old hand-picked table on this pair. The reason to calibrate is to avoid assuming those same choices will work on another machine.

These are two orders of one physical pair. The two orders have different memory budgets for experts. Compare A to B **within** an order. The card order is fixed by the caller. The planner selects the projection cut and does not choose which card should lead.

## Reproduce the comparison

Use an idle machine with no other workload on the two GPUs. Build the two revisions in separate directories with the same compiler, architectures and release options. From a Basalt source directory, run the supplied [comparison script](compare.py) with the two binaries and the same model pack. This runs eight fresh processes and prints throughput, latency, GPU bus order and placement details. It neither stops a running server nor changes clocks.

```sh
python3 compare.py path/to/A/bin/basalt-bench path/to/B/bin/basalt-bench "$PACK" \
    --gpu 0,1 --reserve 1280 --cache 2600 --workers 11 --slots 2
```

The example values reproduce this comparison. Size the cache to fit both primary GPUs and the reserve to fit the smaller peer. Use the same values for both binaries. Raising the reserve can evict experts. Check the log for actual helper allocation and spill. A 600 MiB reserve keeps sharing disabled. The smallest eligible cut needs 945 MiB of configured and free memory. At 1,192 MiB all six cuts fit the planner's budget. More memory never forces a cut to win.

The individual invocation is below. Reverse the device indices for the second order.

```sh
bin/basalt-bench --model "$PACK" --fixtures data/bench/mistral5 \
  --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 -t conv,prose -r 1 \
  --seed 897 -o json --kv int8 --pool-workers 11 --expert-cache 2600 \
  --max-context 65536 --max-running 2 --diag-tier-frozen \
  --expert-profile data/profiles/mistral5-72x512.prof
```

For greedy replay, run from the candidate directory with the reference and candidate engine binaries.

```sh
python3 tools/greedy_identity.py path/to/A/bin/basalt bin/basalt --model "$PACK" --tokens 700 -- \
  --gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 4 --max-context 65536 \
  --max-running 2 --kv int8 --pool-workers 11 --expert-cache 2600 --diag-tier-frozen \
  --expert-profile data/profiles/mistral5-72x512.prof
```

## Validation and limits

[5080 first](id-forward.txt) and [5060 Ti first](id-reverse.txt) matched their respective baselines at all 2,100 greedy positions each. Both used the same three fixtures, so this is not six independent prompts. The comparison pins expert placement. It says nothing about identity across different placements. See the [earlier adaptive replay](../context-check/) for a case in which two of three outputs differed.

The [kernel suite](parity.txt) compares every supported cut at widths one through four. The [build checks](checks.txt) cover the standalone and combined branches. The host test checks the memory limits, invalid and noisy timings, marginal improvements, dense selection and all candidate boundaries. The same test also ran with AddressSanitizer and UndefinedBehaviorSanitizer on the host. The address sanitizers do not check CUDA device memory.

Additional starts on the same pair with the 5080 first used the individual benchmark above, changing only the indicated settings. The three short greedy checks used 160 tokens per fixture. They reuse the same prompts. The different reserves change expert placement and generated lengths, so these one-off trials are compatibility checks. Do not rank the reserves by their raw token rates.

| Start | Observed selection | Evidence |
| --- | --- | --- |
| 600 MiB reserve | Projection sharing off | [Benchmark](bench-off.json), [480 matching IDs](id-off.txt) |
| 945 MiB | Cap 2,048 rows. Only the dense subtree won. The return buffer must still accommodate 3,072 outputs. | [Plan](bench-small.plan), [benchmark](bench-small.json), [480 matching IDs](id-small.txt) |
| 994 MiB | Cap 2,560 rows. Both the dense subtree and the projection ran on the peer. | [Plan](bench-medium.plan), [benchmark](bench-medium.json) |
| 1,280 MiB, one slot | Sharing active | [Plan](bench-solo.plan), [benchmark](bench-solo.json), [480 matching IDs](id-solo.txt) |
| 1,280 MiB, four slots | Ordinary peer execution | [Benchmark](bench-four.json) |
| 1,280 MiB, reproducible | Ordinary peer execution | [Benchmark](bench-repeat.json) |

The two-slot [interleaving check](dual.txt) compared 160 conversation and 160 prose tokens against eight batch runs with speculation and caches disabled. All matched. Direct peer access, more than one helper and other GPU generations still need independent hardware coverage. The additions do not enable new CUDA architectures.

## Full integration

[Upstream 6ab0e3061](https://github.com/jesdga95/basalt/tree/6ab0e3061998572bfe786ad57686a4bc427536e8) and [integrated 41d739b8a](https://github.com/2jztricks/basalt/tree/41d739b8a5234838d75760826251c74798d14c97) each ran three consecutive Basalt console benchmarks on the same pair with the 5080 first. Each series started a fresh service with the [same two-slot configuration](../combined/two-card.json), a dynamic 1,048,576-token limit, INT8 KV, speculation set to four and adaptive placement. The console uses its standard prompts. These are short generation tests and 16K prefill, not generation after a million-token prompt.

| Build | Conversation | JSON | Prose | Prefill | Peak conversation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Upstream](stock.json) | 214.1 | 774.5 | 198.8 | 7,314.5 | [223.9](stock-run2.png) |
| [Combined](all.json) | 258.5 | 1,009.4 | 249.8 | 7,401.7 | [273.6](all-run2.png) |
| Median change | +20.7% | +30.3% | +25.7% | +1.2% | |

Values are separate medians in tokens/s. The final column links to a single unmodified card per series. The [baseline cards](stock.json) are [1](stock-run1.png), [2](stock-run2.png), [3](stock-run3.png). The [integration cards](all.json) are [1](all-run1.png), [2](all-run2.png), [3](all-run3.png).

This comparison includes the [other engine changes](https://github.com/2jztricks/basalt/pull/2) and the [verification follow-up](https://github.com/2jztricks/basalt/pull/3). It cannot isolate projection sharing. The console series vary with output lengths, acceptance and placement. The [earlier 288.8 peak](../verification/) came from another build.

## Artifacts and machine

[Pack and conversion](../../mapped-window/#pack) · [Executable checksums](binaries.txt) · [Artifact checksums](../SHA256SUMS)

BreadChonk v4 MXFP4 MTP, 59,214,119,824 bytes, SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. Ryzen 9 7950X3D, 128 GB RAM, GeForce RTX 5080 at 360 W and RTX 5060 Ti 16 GB at 180 W. Both on PCIe 5.0 x8, mapped host exchange, no direct peer access. Linux x64 Release, CUDA 13.0.88, driver 620.70.06. The benchmark files omit machine paths and service-control messages.

For the projection change alone apply [projections.diff.gz](projections.diff.gz) to 484581ba80. For the entire integration apply [integrated.diff.gz](integrated.diff.gz) to 6ab0e3061. The integration already includes the projection change. Apply only one patch.

```sh
gzip -dc integrated.diff.gz | git apply --check -
gzip -dc integrated.diff.gz | git apply -
```

The published [standalone tip](https://github.com/2jztricks/basalt/commit/c8b5861c87c6ea78070ff08fbf12b99885df1c1f) and [integrated tip](https://github.com/2jztricks/basalt/commit/42c6455de860323a5e182ce2c20f339d08dea2c8) differ from the measured revisions only in `tools/check_peer_archs.py`. The checker records where the engine excludes older helpers before launching these kernels. Removing each entry individually reproduced the corresponding error in the object audit. No engine file changed after timing.

Each patch reproduced its [expected source tree](apply.txt). [A subsequent application test](newer.txt) compares a newer upstream revision against a Git merge. The timings above refer only to the measured commits.
