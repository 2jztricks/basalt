# Two-card projections alone

[Additional 1M-limit check](../context-check/) compares automatic and frozen placement. Some automatic runs differ from upstream.


[A, main](https://github.com/jesdga95/basalt/commit/484581ba80416626fa91bac819d785dc4f96441c) and
[B, projections](https://github.com/2jztricks/basalt/commit/af10b8d6e94d5f100477a1cef03d1c23d7cdddd7)
differ only in the Nano projection work. The [last commit](https://github.com/2jztricks/basalt/commit/3498a3597be2acb57f49f04e3c29a749ca31c6cd)
adds another test and corrects a duplicate output label. It touches only the parity executable.
The measurements compare [A](1-control31.json), [B](2-projfull31.json), [B](3-projfull31.json), [A](4-control31.json) in that order.
Percentages compare the two means. One new process per invocation, 2,581 primary and 4,292 helper slots, no spill to disk.

| Fixture | ms per window, A B B A | Change | passes/s, A B B A | tok/s, A B B A | Change |
| --- | --- | ---: | --- | --- | ---: |
| Conversation | 13.063, 12.793, 12.791, 13.001 | -1.8% | 76.5, 78.2, 78.2, 76.9 | 144.4, 147.7, 147.5, 144.9 | +2.0% |
| Prose | 9.124, 8.682, 8.646, 9.116 | -5.0% | 109.6, 115.2, 115.7, 109.7 | 183.4, 192.0, 191.5, 183.5 | +4.5% |

Use the [same pack, host and build instructions](../combined/#reproduce) but check out each of the two revisions above.
Run the benchmark once per process in the stated order. Run the identity check from B, pointing REF to A's engine.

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

The [greedy output](identity.txt) matched on 2,100 tokens. The [timed build's GPU suite](parity.txt) and
[expanded final suite](final-parity.txt) passed. The added test uses independently packed signed values with dyadic scales,
all 24 combinations of four widths and six cuts, and a double precision reference. The MLP test uses random signed unit
weights in both products with a single active element in each weight row. It checks indexing and exact output on that
input distribution. The suffix test checks history, gates, convolution rows and coefficients with poisoned local columns.
For a one-row window it also checks the next recurrent state and Q8 output.

The isolated microbench calls both sides separately on GPU 0. Logical GB/s uses the uncompressed work of each
call and includes cache hits. These are local kernel measurements. Only the end-to-end trials include the
second GPU, link traffic and concurrent execution.
[CUDA compile times](nvcc.txt), [checks on B](checks.txt), [final checks](final-build.txt).
