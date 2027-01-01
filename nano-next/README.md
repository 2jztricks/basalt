# Mistral 5 Nano on two GPUs

**[Complete implementation in upstream PR #5652](https://github.com/jesdga95/basalt/pull/5652)** · [Latest before/after, slot checks and reproduction](review-5652/) · [Previous verification results and cards](verification-update/) · [Earlier measurements against upstream](one-pr/) · [Checksums](SHA256SUMS)

Build the PR once. Its implementation includes projection balancing, expert and CPU work, draft verification, prompt reads and prefetch. The earlier patches below are historical records. Applying them to the PR would duplicate changes.

## Reproduce the tuned fork

[Build the Nano.3 fork and replay the earlier 290+ Conversation result](legacy-replay/) · [Compare the two implementations](legacy-replay/#review-the-port) · [Clean build cards and results](legacy-replay/#clean-build-check)

The archived tuning targets a specific pair of GPUs. The upstream PR measures the pair at runtime. Each has a separate benchmark series.

## Previous measurements

- [Projection-only PR and earlier console comparison](live/)
- [Runtime balancing and device-order experiments](dynamic/)
- [Startup calibration](calibration/)
- [Verification changes and analysis of the earlier 288.8 peak](verification/)
- [Earlier integration](review/)
- [Context capacity check](context-check/)
- [Earlier combined build and test config](combined/) · [Projections alone](projections/)

## Isolated router and CPU measurements

These are separate, ordered A B B A comparisons. Each invocation starts a new process.
The tables use the mean of the two runs for each arm. The two comparisons have different baselines.

- [Router](router). A is upstream 286d074751. B is 975b189626. Only the dispatch condition for the existing narrow router changes.
- [CPU scheduling](scheduler). A is 689fc2b7fb. B is 53ad60f651. This uses the peer layout from #5638, the lone-slot work from #5639, the merge from #5644 and the router change in both arms. The only A to B difference is the four-line work split in pool.cpp. The standalone CPU patch is a7fe5e7195. It applies without the other patches. To exercise it on this particular two-card placement the peer layout is required.

All runs use the same [BreadChonk v4 checkpoint and conversion](../mapped-window/README.md#pack).
The pack is 59,214,119,824 bytes, SHA-256 `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`.
The RTX 5080 (360 W) and RTX 5060 Ti 16 GB (180 W) use PCIe 5.0 x8 each, with no direct peer access.
The CPU is a Ryzen 9 7950X3D with 128 GB RAM. Linux x64, CUDA 13.0.88, driver 620.70.06, sm_120 Release.
Both builds of each pair use two slots, 65,536 positions, 2,581 primary and 4,524 peer copies, 33,000 MiB in RAM and zero on disk.
The check uses three requests of 700 greedy tokens each with placement frozen. Equality on this sample does not establish identity for every prompt, placement or sampling mode.
Raw benchmark output retains the original numbers. Machine paths and service-control messages are removed.

## Reproduce

Build the two revisions under comparison separately. Use the same pack and profile throughout.
Set `PACK` to the pack file and `REF` to the absolute path of the first build's `bin/basalt`.
Run the identity check from B and the benchmark from A, B, B, A.
Do not compare the absolute numbers here to a warm console with dynamic placement.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DBASALT_MODELS=mistral5 -DBASALT_BUILD_BENCH=ON
ninja -C build basalt basalt-bench

bin/basalt-bench --model "$PACK" --fixtures data/bench/mistral5 \
  --gpu 0,1 --gpu-mode peer -t conv,prose -r 1 --seed 897 -o json \
  --kv int8 --pool-workers 11 --expert-cache 2600 --max-context 65536 \
  --max-running 2 --diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof

.venv/bin/python tools/greedy_identity.py "$REF" bin/basalt --model "$PACK" --tokens 700 -- \
  --gpu 0,1 --gpu-mode peer --spec 4 --max-context 65536 --max-running 2 \
  --kv int8 --pool-workers 11 --expert-cache 2600 --diag-tier-frozen \
  --expert-profile data/profiles/mistral5-72x512.prof
```
