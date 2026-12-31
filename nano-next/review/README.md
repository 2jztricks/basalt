# After the upstream PRs

[Complete source](https://github.com/2jztricks/basalt/tree/51bd13e2f326789cfd81bfca4aef732bb47b7d12) · [Settings](../combined/two-card.json) · [Hardware and build instructions](../combined/#reproduce) · [Pack and conversion](../../mapped-window/#pack) · [Checksums](../SHA256SUMS)

Start at [upstream ef94da16e](https://github.com/jesdga95/basalt/commit/ef94da16e637d61eb825de0651acf3e62465d504), which already includes [#5639](https://github.com/jesdga95/basalt/pull/5639). [#5638](https://github.com/jesdga95/basalt/pull/5638), [#5644](https://github.com/jesdga95/basalt/pull/5644), [#5645](https://github.com/jesdga95/basalt/pull/5645), [#5646](https://github.com/jesdga95/basalt/pull/5646) and [#5652](https://github.com/jesdga95/basalt/pull/5652) merged into a [local test branch](https://github.com/2jztricks/basalt/tree/afb836d9bc6eaac03c9d264d20c0d106416307fb) in that order without conflicts. This records a compatibility test. Each upstream PR still has its own review status.

## What remains after those five

[Review just the remaining changes](https://github.com/2jztricks/basalt/compare/afb836d9bc6eaac03c9d264d20c0d106416307fb...51bd13e2f326789cfd81bfca4aef732bb47b7d12). The four commits are ordered for cherry-picking.

1. [9d4563ae3](https://github.com/2jztricks/basalt/commit/9d4563ae3) redistributes expert capacity across layers and adjusts promotion for bursts of CPU work.
2. [df2e3c79e](https://github.com/2jztricks/basalt/commit/df2e3c79e) prices wide verification windows separately from short ones when projections overlap.
3. [86a1001d5](https://github.com/2jztricks/basalt/commit/86a1001d5) starts latent normalization and prefetch earlier.
4. [51bd13e2f](https://github.com/2jztricks/basalt/commit/51bd13e2f) overlaps bounded text prefill with the second card. Based on [whos-json's work](https://github.com/jesdga95/basalt/pull/3245).

## Get the complete source

```sh
git clone --branch nano-main-integration https://github.com/2jztricks/basalt.git
cd basalt
git checkout --detach 51bd13e2f326789cfd81bfca4aef732bb47b7d12
```

For an existing checkout, choose **one** patch in a clean tree. Download [all.diff.gz](all.diff.gz) on ef94da16e, or [follow-ups.diff.gz](follow-ups.diff.gz) on afb836d9b after the five PRs. Verify the file against [SHA256SUMS](../SHA256SUMS). Applying a patch on top of the combined branch would duplicate changes.

```sh
# Set PATCH to the matching downloaded file.
gzip -dc "$PATCH" | git apply --index -
git write-tree
```

Both [application checks](apply.txt) produced the identical tree `cd557c1ccf9736bb8b752c48c2c54ad4001bef9d`, also the tree of the [fork PR](https://github.com/2jztricks/basalt/pull/2). The build instructions in the link above use an earlier commit for their comparisons. Keep the checkout selected here when building this revision.

## Fresh console runs

The full version had higher conversation and prose medians. The five-PR version had a 38.7 tokens/s lead in structured JSON. The conversation difference is small relative to the spread of these runs.

These medians are from three consecutive calls to the Basalt page on each build with identical settings, full branch first. The first call of each series includes cold prefill. The best column links to a single original card. Each series has a separate JSON file. This is a short console comparison with adaptive placement and variable generated lengths. Do not infer the independent value of each commit from these medians.

| Code | Conversation | JSON | Prose | Prefill | Peak conversation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Five upstream PRs](five/results.json) | 243.3 | 884.3 | 229.4 | 7,317.6 | [249.6](five/run3.png) |
| [All four additions on top](complete/results.json) | 246.9 | 845.6 | 240.0 | 7,379.2 | [268.0](complete/run2.png) |
| Median change | +1.5% | -4.4% | +4.6% | +0.8% | |

![Complete source, fastest conversation in this comparison](complete/run2.png)

The complete branch passed [kernel parity](complete/parity.txt), the [build checks](complete/checks.txt) and a [2,100-token identity comparison](complete/test.id.txt) against the earlier upstream 484581ba80 at 65,536 positions using the same profile and frozen settings as the [controlled trials](../combined/). The five-PR checkout passed its own [build checks](five/checks.txt). The separate [1M capacity checks](../context-check/) on the earlier port cover the difference between automatic and frozen placement. Matching the frozen samples does not establish universal identity.
