# Repeatability and independent Conversation runs

[Raw seed measurements](seeded.csv) · [Aggregates](seeded.json) · [Frozen scores](quality-held.json) · [Automatic scores](quality-mobile.json) · [All native cards](README.md)

A and B refer to the unmodified upstream build and the PR in [the build manifest](binaries.json). Both use the same local MXFP4 model file. These checks measure changes relative to the upstream engine on that file. They do not measure divergence from a full-precision model or general task accuracy.

## Independent seeded requests

We replayed the native Conversation request via the chat API, in two fresh sessions of 16 requests per build. Seeds 44001–44016 were used on A1 and B1, then 44017–44032 on B2 and A2. Both arms used automatic placement. Two other controls ran between A1 and B1, and in reverse order between B2 and A2. Neither contributes samples to the A vs B results. The native timing runs in the main report were consecutive A–B–B–A.

| Build | Requests | Output tokens | Decode seconds | Tokens/s | Median | Peak | ms/window | Tokens/window | Draft acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 32 | 35,195 | 152.747 | 230.41 | 230.75 | 241.80 | 8.529 | 1.965 | 54.15% |
| B | 32 | 36,117 | 123.168 | 293.23 | 294.35 | 311.10 | 6.947 | 2.037 | 49.52% |

**+27.26%** by total generated tokens divided by total decode time. A paired bootstrap over seeds gives a descriptive 95% interval of +25.52% to +29.09%. Each of 10,000 resamples draws 32 seed indices with replacement, with Python random seed 274087. This conditions on the measured sessions and one prompt. It does not account for run-to-run hardware variation.

**0/32** matched on text hash, finish reason and output length. The hash is SHA-256 over Python’s UTF-8 JSON serialization of the reasoning field and the answer as a two-element list, with `ensure_ascii=False`. The token-ID check below measures a separate set of requests.

To repeat, use [the server settings](../config.json) and each build’s `serve/web/bench.js`. Take `benchBody("conv", model, "round00")`, set `seed` on each request and send it to `/v1/chat/completions`. Use `timings.predicted_n` and `timings.predicted_ms`. No request is discarded. The series includes the first request after loading.

### Previous PR vs updated PR on the same seeds

![Same Conversation requests on both PR revisions](previous-pr.png)

The old PR `503c7994ae` also ran all 32 seeds under the same settings. It reached 273.70 tokens/s, compared with 293.23 on the new PR (+7.14%, paired 95% interval +6.80% to +7.60%). Mean window time changed from 7.4421 to 6.9465 ms. Tokens per window changed from 2.0369 to 2.0369. 32/32 replies matched on hash, finish and length. This comparison includes upstream changes between the heads. [Per-request measurements](previous-pr.csv) · [Aggregates](previous-pr.json).

## Fixed-input full-vocabulary checks

For each setting, run A1, B1, B2, A2. Compare 11 free continuations by token ID and finish reason. Eight use greedy decoding. Three use temperature 0.6 with fixed seeds. The prompt set includes Conversation, Structured JSON, Prose and prefill lengths 2,045, 2,047, 2,048, 2,049 and 4,107. The reference supplies the first 16 continuation tokens for each of the eight greedy prompts. Score all continuations under teacher forcing at width 4. Repeat the 2,045-token case at widths 1, 2 and 3. This gives **176 rows × 262,144 FP32 log probabilities** per leg. Some prefixes are repeated across widths.

| Placement | Comparison | Exact replies | Byte-identical rows | Same top token | Mean KL (nats) | Max KL (nats) |
|---|---|---:|---:|---:|---:|---:|
| Frozen | A1 → B1 | 11/11 | 176/176 | 176/176 | 0 | 0 |
| Frozen | A1 → B2 | 11/11 | 176/176 | 176/176 | 0 | 0 |
| Frozen | B1 → B2 | 11/11 | 176/176 | 176/176 | 0 | 0 |
| Frozen | A1 → A2 | 11/11 | 176/176 | 176/176 | 0 | 0 |
| Automatic | A1 → B1 | 2/11 | 5/176 | 174/176 | 0.0003819989 | 0.005833634 |
| Automatic | A1 → B2 | 2/11 | 5/176 | 174/176 | 0.0003819989 | 0.005833634 |
| Automatic | B1 → B2 | 11/11 | 176/176 | 176/176 | 0 | 0 |
| Automatic | A1 → A2 | 3/11 | 4/176 | 173/176 | 0.0004083288 | 0.00807196 |

KL uses the first arm as reference. Each row is normalized in float64 before summing over the entire vocabulary. The mean is unweighted over rows. The A1–A2 and B1–B2 pairs show within-build repeatability. Do not interpret text mismatch counts as an accuracy score. A different first choice can change the remainder of an otherwise valid continuation.

At fixed placement, all four legs agreed exactly. In automatic mode A had 2,755 primary copies and B had 2,726. Each had 4,292 helper experts. A1 and A2 disagreed on eight free continuations despite equal initial counts. B1 and B2 agreed on all 11 free continuations and all teacher-forced rows. Each check here uses one active decoder. The concurrent checks are separate.

The score reproduction helper expects the PR checkout with the PR executable at `bin/basalt` and unmodified upstream at `reference/basalt`. It follows the same protocol as the measured client and omits the machine-specific PCI address assertion. The original client used the solo reader from `503c7994ae`. Launch it from the checkout root with two new output directories. Each check needs roughly 710 MiB for raw scores. Exit 1 indicates an observed difference, including a change in placement counts. Exit 2 indicates an invalid run.

```bash
python3 "$EVIDENCE/repeat_scores.py" qfrozen "$PACK" outputs-held
python3 "$EVIDENCE/repeat_scores.py" qauto "$PACK" outputs-mobile
```
