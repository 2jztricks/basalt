# Context capacity and expert placement

All runs used a **1,048,576-token limit**. Actual prompts contained 523, 1,691 and 4,107 tokens. The same three prompts were sent, in order, to each fresh engine process, with greedy decoding and a cap of 96 generated tokens. Some completions end earlier. The tables give actual counts and whether the entire sequence matched upstream (✓) or differed (≠). A count alone does not establish equality. Each link gives the hashes and engine timings for that run.

## Automatic placement

| Build | 523 | 1,691 | 4,107 | Prompt ms for each input |
| --- | ---: | ---: | ---: | --- |
| [Upstream](automatic-control.txt) | 89 ✓ | 96 ✓ | 94 ✓ | 5004 / 1595 / 1645 |
| [Combined, peer read disabled](automatic-no-read.txt) | 96 ≠ | 96 ✓ | 94 ✓ | 1785 / 1612 / 1655 |
| [Combined](automatic-combined.txt) | 96 ≠ | 96 ✓ | 94 ✓ | 636 / 672 / 929 |
| [Projections alone](automatic-projections.txt) | 89 ✓ | 96 ≠ | 96 ≠ | 1706 / 1596 / 1646 |
| [Combined, upstream admission and layer budget](automatic-placement.txt) | 88 ≠ | 96 ≠ | 96 ≠ | 3956 / 663 / 917 |

The first different output ID between the combined engine and upstream on the first input was at zero-based index 19. The other two matched. Disabling only the peer prefill path on the combined build preserved all three outputs. In this run the read times on the two larger inputs fell from 1,612 and 1,655 ms to 672 and 929 ms when enabled. These are individual timings. The first input includes cold startup. On the projection-only build, differences started at indices 13 and 28 on the second and third inputs. Reverting the combined build's adaptive placement changes alone did not recover upstream's output. No single cause for all differences is established.

## Placement frozen with the same profile

In this experiment all three engines seeded 783 primary slots and used 4,292 helper slots. Both candidates matched all 288 generated IDs against upstream. This changes placement as well as preventing further swaps. The automatic series seeded 2,755 primary slots. Do not compare output across tables as if only the engine had changed.

| Build | 523 | 1,691 | 4,107 | Prompt ms for each input |
| --- | ---: | ---: | ---: | --- |
| [Upstream](frozen-control.txt) | 96 ✓ | 96 ✓ | 96 ✓ | 4940 / 1598 / 1613 |
| [Combined](frozen-combined.txt) | 96 ✓ | 96 ✓ | 96 ✓ | 612 / 617 / 818 |
| [Projections alone](frozen-projections.txt) | 96 ✓ | 96 ✓ | 96 ✓ | 1709 / 1598 / 1614 |

These checks compare greedy sequences. They cannot establish general quality or divergence from the original full-precision model.

## Reproduce

Use the [same pack, builds and machine](../combined/) and the [standalone projection revision](../projections/). For the two local controls, apply [the prefill ablation](noread.patch.gz) or [the placement ablation](mainheat.patch.gz) separately to a fresh copy of the combined source with `gzip -dc FILE | git apply -`. They are diagnostic changes only.

Start each engine with `bin/basalt --serve --model "$PACK"` and these arguments.

```
--gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 4 --max-context 1048576 --max-running 2 --kv int8 --pool-workers 11 --vram-reserve-mib 512 --ram-reserve-mib 8192 --kv-pool on
```

For frozen placement append these arguments.

```
--diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof
```

The test uses `tools/greedy_identity.py`'s `run` function with the specified flags, no extras, a fresh log directory and 96 tokens. It issues `GEN 96 temperature=0` for each ID list. To reproduce the prompts and hashes in Python, from the source directory:

```python
from pathlib import Path
from hashlib import sha256
seq = Path('data/bench/mistral5/prefill.ids').read_text().splitlines()
ids = seq[0].split(',') + seq[1].split(',') * 1024
prompts = [','.join(ids[:k] + seq[-1].split(',')) for k in (512, 1680, 4096)]
# For each generated list of integer IDs
def digest(tokens):
    return sha256(str(tokens).encode()).hexdigest()
```
