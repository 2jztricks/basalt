# Adaptive peer lookup

[A](https://github.com/2jztricks/basalt/commit/10f5cc69fd71911fdae1b19bd2d643b9cb30632e) is the previous history PR, including upstream #5984. [B](https://github.com/2jztricks/basalt/commit/cecb9eb53d32f13237466b91d18302a0fe9be9b5) adds the prompt-reuse decision. Both use the same ten target experts, no skipping, spec 4, two slots and the same sampling guard for drawn drafts.

The [commands, model digest, build and server configuration](https://github.com/2jztricks/basalt/tree/b669e4ca4a2bfd01fb2a9e42b4abaa3c2d5879c1/nano-next/peer-verification) apply here. Both revisions ran on the same RTX 5080 and RTX 5060 Ti at stock limits of 360 W and 180 W with BreadChonk v4 MXFP4 MTP. Automatic placement uses a 1,048,576-token limit, pooled INT8 KV and dynamic vision. The short Conversation fixture has 39 input tokens. A large context limit does not fill the context.

## Conversation

| Build | Tokens | Tokens/s | Drafts accepted | ms/window |
| --- | ---: | ---: | ---: | ---: |
| A | 35,136 | 300.237 | 49.213% | 6.7292 |
| B | 36,103 | 303.288 | 50.094% | 6.7299 |

The [seeded console protocol](https://github.com/2jztricks/basalt/tree/b669e4ca4a2bfd01fb2a9e42b4abaa3c2d5879c1/nano-next/peer-verification#console-and-seeded-requests) uses seeds 93001–93032. Each group of 16 starts with a fresh process. A ran before B. The change in aggregate rate is +1.02% with a paired bootstrap interval of -0.25% to +2.26% (95%, 20,000 draws over paired seeds, NumPy seed 6927). The interval covers sampling variation on this prompt. It does not account for thermal drift or generalize to other prompts. 0/32 output digests and 18/32 stop reasons matched. Changing the draft path can change seeded continuations.

On the standard 1,200-token request the generation limit ended 9/32 replies on A and 15/32 on B. In a separate check, replaying the union of the 19 affected seeds with a 2,048-token limit gave 19/19 natural stops on A and 19/19 on B. These requests ran B then A, in ascending seed order on a fresh process for each build. They do not contribute to any of the rates above.

## Native console

| Build | Conversation | Structured JSON | Prose | 16K prefill |
| --- | ---: | ---: | ---: | ---: |
| A | 295.21 | 1053.64 | 276.24 | 7404.5 |
| B | 296.39 | 1051.07 | 280.12 | 7420.1 |

Tokens/s over six complete passes per build, three in each fresh process. Decode rows pool tokens and time. Prefill is the median displayed rate. Standard console sampling, A before B. Individual rows and timing counters are in the native JSON files.

## Coding

| Task | A valid | B valid | Same answer and finish | A tokens/s | B tokens/s | A wall s | B wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text | 4/4 | 4/4 | 4/4 | 732.32 | 732.58 | 21.696 | 21.632 |
| copy | 0/4 | 0/4 | 4/4 | 570.97 | 571.38 | 21.209 | 21.171 |
| rewrite | 0/4 | 0/4 | 4/4 | 579.69 | 580.47 | 9.744 | 9.716 |
| tests | 0/4 | 0/4 | 4/4 | 362.8 | 363.26 | 4.742 | 4.697 |

Four observations per row are two seeds repeated on fresh processes, in A/B/B/A order with other probes between legs. Only exact successes count as useful work. Rates pool all attempts, including failures. Wall seconds include client and transport. Output hashes cover the finish reason, visible content and tool names and arguments, excluding call IDs and private reasoning.

[Requests](coding-requests.json) use temperature 1, low reasoning and 64 thinking tokens. Expand the placeholders with UTF-8 repository text. Preserve whitespace.

- EXCERPT takes the first 10,500 characters of serve/service_think.py at cf348b6e5b7e2227c167affbb8c117ef9f261984. Its SHA-256 is f8d397b90a7c5eafa8c4d72e3dc9183ad0ad831585bf193861e786bd4130d101.
- PREFIX ends just before class ServiceThink in that excerpt. PHASE begins with def phase_sampling and ends just before class ThinkWatch, preserving the preceding line breaks.
- PARKING takes all of serve/parking.py at 10f5cc69fd71911fdae1b19bd2d643b9cb30632e.
- For each body replace the entire placeholder including both angle brackets on each side. Hash the resulting request with sorted keys, compact JSON separators and unescaped UTF-8. Send the eight regular bodies in order. A valid text copy preserves the excerpt after the added line, trimming the very end. A valid write_file call must preserve all whitespace including the final twelve spaces. The rewrite must preserve executable syntax and add every required annotation and docstring. Generated tests must have exactly the requested import, four distinct test functions and the four literal assertions.

The held-out block covers a whole-file rename as text and as a tool call, a new clamp function and a Greek caption tool. A passed 8/8, B passed 8/8. The [eight separate tool cases](https://github.com/2jztricks/basalt/tree/b669e4ca4a2bfd01fb2a9e42b4abaa3c2d5879c1/nano-next/peer-verification#score-and-tool-checks) use temperature zero. Both passed 7/8. 8/8 names, raw arguments, call counts and finishes agreed.

The test-generation task uses the first tests body with only the seed changed. Seeds 33001–33016 followed the held-out and tool cases. A passed 6/16 and B passed 6/16. After the patch was frozen, seeds 73400–73431 ran on fresh processes. A passed 6/32 and B passed 6/32. 32/32 answers and finishes matched. These are additional samples of the same task.

## Command-line controls

[Commands and placement](https://github.com/2jztricks/basalt/tree/b669e4ca4a2bfd01fb2a9e42b4abaa3c2d5879c1/nano-next/peer-verification). Each command starts a new process. The fixed control requests 2,600 primary slots at a 65,536-token limit, giving 2,581 primary and 4,292 peer slots. It disables wide lookup and automatic tier moves. The automatic run uses the normal serving limit and placement. These rates are distinct from the console.

| Fixed | A1 tokens/s | B1 | B2 | A2 | A ms/window | B ms/window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tg conv | 181.34 | 184.73 | 185.53 | 181.20 | 11.414 | 11.312 |
| tg struct | 306.00 | 304.43 | 311.12 | 308.77 | 40.607 | 40.559 |
| tg prose | 233.76 | 234.25 | 234.25 | 233.89 | 7.588 | 7.574 |

| Automatic | A1 tokens/s | B1 | B2 | A2 | A ms/window | B ms/window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tg conv | 273.22 | 281.94 | 281.88 | 272.89 | 7.134 | 7.118 |
| tg struct | 1067.98 | 1058.78 | 1071.13 | 1067.57 | 18.457 | 18.452 |
| tg prose | 292.28 | 289.27 | 289.14 | 292.22 | 6.102 | 6.160 |

## Session checks

Both builds matched their 480 solo tokens over 18 two-slot runs and passed 52 scheduler windows. Two session copies per build matched on 16 score rows with zero maximum log-probability difference. With frozen placement the lookup probe followed by two concurrent requests returned the same 448 IDs and length stops.

[Service checks on B](B-service.json) covered two images loaded on demand, two overlapping sessions and a long conversation restored after unloading. The 262,148-token read returned the right answer. The engine read 262,147 tokens back from disk in 1.073 seconds and answered the follow-up correctly. The restore time excludes model loading.

## Score checks

Each check used four fresh processes in A/B/B/A order and the [same score fixtures](https://github.com/2jztricks/basalt/tree/b669e4ca4a2bfd01fb2a9e42b4abaa3c2d5879c1/nano-next/peer-verification#score-and-tool-checks). The eight greedy continuations supplied the same target IDs on both builds. Score 16 positions per case under teacher forcing, including widths one through four for the 2,045-token input. Each row covers 262,144 FP32 log probabilities. Renormalize each row in FP64 and take KL(A ‖ B) in nats. The macro column averages widths within each prompt and then weights the eight prompts equally.

| Placement and requests before scoring | Different rows | Mean KL | Macro KL | Top token agrees |
| --- | ---: | ---: | ---: | ---: |
| Automatic, eight greedy and three sampled | 154 | 0.00047715 | 0.00037193 | 175/176 |
| Fixed, eight greedy and three sampled | 0 | 0.00000000 | 0.00000000 | 176/176 |
| Automatic, eight greedy only | 0 | 0.00000000 | 0.00000000 | 176/176 |

The automatic warm run had different prior continuations on all three sampled requests. Both processes started with 2,726 primary slots and 4,292 peer slots. Across the entire first pair of runs, A recorded 31,104 promotions and 17,626 peer moves. B recorded 29,764 promotions and 16,666 moves. The one top-token change occurred at position 2,057 in the width-four check on the 2,045-token prompt. Both builds reproduced their own score files on the repeat.

With placement fixed, each leg generated the same 5,832 token IDs and had identical stops. The fixed run holds expert placement still. The matched automatic run omits only the three sampled requests, so it reaches the scoring step with identical previous requests and replies. The cases measure the lookup change on one pack. They cannot establish its distance from unquantized weights.
