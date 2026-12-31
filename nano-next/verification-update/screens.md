# Choosing the changes

Each row aggregates generated tokens divided by reported generation time on the same Conversation and Prose fixtures. A row with 8 comparisons uses the first four seeds per fixture. A row with 12 uses all six. Results come from single exploratory sessions with automatic placement. The comparison column checks hashes of the combined reasoning and answer against the earlier PR.

| Experiment | Conversation | Prose | Matching hashes vs A |
| --- | ---: | ---: | ---: |
| A · previous PR | 265.29 | 258.14 | 12/12 |
| P · mapped replies, CPU blocks, draft copies, routing and head | 268.29 | 261.31 | 12/12 |
| P + tier scheduling | 268.38 | 260.19 | 8/8 |
| P + Q8 input and latent warmup | 266.13 | 257.05 | 4/12 |
| P + Q8, warmup, layer timing, tier scheduling and draft pricing | 265.38 | 259.57 | 0/8 |
| All of the above + residual and paired product kernels | 268.73 | 259.22 | 0/12 |
| P + Q8, warmup, residual and paired product kernels | 267.29 | 261.26 | 12/12 |
| P + residual and paired product kernels | 268.62 | 262.30 | 12/12 |

The two runs that added timing-based draft prices alongside a finer projection schedule changed every seeded sample. The consumer of random draws can change with draft length. The measurements neither isolate a single cause nor show that the different answers have worse quality. These variants did not meet the output agreement criterion.

With the residual and paired product kernels held constant, adding the packed Q8 handoff and extra warmup cut Conversation from 268.62 to 267.29 and Prose from 262.30 to 261.26. The simpler return path stayed. The separate tier scheduling trial changed throughput on the four matched seeds by 0.1% for Conversation and 0.2% for Prose relative to P. That did not justify changing global slot lifetimes.

The retained path uses the existing runtime GPU calibration with its graph replay checks. It adds no per-board row table, clock changes, expert dropping, different activation polynomial or timing-based change to draft prices. The separate tests of the published changes are in the [main report](README.md).
