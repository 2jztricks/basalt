# Nano verification on unequal GPUs

| Revision | Meaning |
| --- | --- |
| U | Basalt main `7d256eb0481d2a60e9e82fa441555c8729fff51d` |
| V | [#5652](https://github.com/jesdga95/basalt/pull/5652) at `9befa5872e2f16931d08c2bc8c79a76dd27bca80` |
| W | [#4](https://github.com/2jztricks/basalt/pull/4) at `10f5cc69fd71911fdae1b19bd2d643b9cb30632e` |

The pack SHA-256 is `a1b1737fc839e2a9aa9d710d4903e599a4015523087c51f57a59caedd4704670`. One Linux host, stock power limits, CUDA 13, sm_120. All ten target experts were used. The runs measure this pair of GPUs.

## Reading the results

- The CLI ran U1, V1, W1, W2, V2, U2. Compare U1/V1/V2/U2 for the initial PR and V1/W1/W2/V2 for the follow-up. Each build ran the same frozen placement, automatic placement and overlapping requests in separate processes. Suffix 3 marks the separate frozen lookup and slot checks.
- `held` fixes placement for a controlled comparison. `mobile` exercises automatic placement, including the peer retention path on W. The fixed run also disables wider lookup.
- `native` contains the four console benchmark rows plus timing counters. Two fresh processes per build ran three consecutive complete passes each. V ran before W in the first block and after W in the second. These requests use the console's normal sampling. A longer answer can change the speed. Pool Conversation by summing generated tokens and dividing by total decode seconds.
- `a` and `b` are separate runs of Conversation with fixed seeds, 16 per process, in ascending order from 93001 through 93032. Compare output digests and stop reasons before comparing decode time. This test ran V then W. The seeds measure prompt sampling variation and do not control for clock drift.
- `V1-parity.txt` and `W1-parity.txt` cover both kernel suites. `W1-tier.txt` tests RAM ownership. The paired recurrence matched the reference GPU bytes. Its warm isolated benchmark was slower for widths 2–4. The end-to-end comparison measures all changes together.

## Reproduce

BreadChonk Nano v4 MXFP4 MTP. Release, sm_120. GPU 0 is an RTX 5080 (360 W), GPU 1 an RTX 5060 Ti (180 W). The cards exchanged data through host memory. Each run used a fresh process. The JSON omits machine paths, bus IDs and CPU topology. The log excerpts contain placement and move counts.

From the checkout root in Bash, set `PACK` to the pack filename and put the build on `PATH`. Repeat the pair of commands in revision order. The held runs use the same expert profile. The mobile runs allow tier changes, so token counts can differ.

```bash
export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
common=(--gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --max-running 2 --kv int8 --pool-workers 11)
held=(--max-context 65536 --diag-tier-frozen --expert-cache 2600 --expert-profile data/profiles/mistral5-72x512.prof)
mobile=(--max-context 1048576 --vram-reserve-mib 512 --ram-reserve-mib 8192 --kv-pool on)
for tier in held mobile; do
  work=$(mktemp -d)
  if [[ $tier == held ]]; then placement=("${held[@]}"); else placement=("${mobile[@]}"); fi
  basalt-bench --model "$PACK" --fixtures data/bench/mistral5 "${common[@]}" --spec 4 "${placement[@]}" -t conv,struct,prose -r 1 --seed 897 -o json --logs "$work/logs"
done
```

## Slot checks

Use the same tools/greedy_identity.py and tools/batch_identity.py from V for all three binaries. These drivers check the stop reason and rotate three prompts over two slots.

```bash
python tools/greedy_identity.py --slots "$(command -v basalt)" --model "$PACK" --tokens 160 -- "${common[@]}" --spec 4 "${held[@]}"
basalt --model "$PACK" --tokens-file data/bench/mistral5/conv.ids --max-new 8 --diag-batch-check "${common[@]}" --spec 4 "${held[@]}"
```

## Lookup and readmission

The first request repeats a list 18 times. Read the initial T token and every ID after the slot number on BT lines. The first field after W is the verifier width. For the fixed control replace the mobile array with the held array. Move counters cover the whole process.

```bash
work=$(mktemp -d)
prefix=1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,16237,15473,1327,6417,12933,5574,6702,32052,1717,96791,1058,1638
repeat=$(printf '1049,1044,1050,1044,1051,1044,1052,1044,1053,1044,1054,1044,1055,1044,1056,1044,%.0s' {1..18})
printf 'BGEN 0 256 temperature=0 %s,%s1093,4,34,35,1091
' "$prefix" "$repeat" >"$work/input"
coproc PROBE { exec basalt --serve --model "$PACK" "${common[@]}" "${mobile[@]}" --spec 4 --prompt-cache 0 --conversation-cache-mib 0 --draft-log "$work/windows"; }
pid=$PROBE_PID
exec 8>&${PROBE[1]} 9<&${PROBE[0]}
readto(){
 local msg
 while IFS= read -rt 135 msg <&9;do
   printf '%s\n' "$msg"
   case "$msg" in ERR*|FATAL*) exit 12;; "$1"*) return 0;; esac
 done
 exit 13
}
readto READY
cat "$work/input" >&8
readto 'BDONE 0 '
echo PAIR
echo "BGEN 0 96 temperature=0 more=1 $(cat data/bench/mistral5/conv.ids)" >&8
readto 'BADM 0 '
echo "BGEN 1 96 temperature=0 $(cat data/bench/mistral5/prose.ids)" >&8
readto 'BADM 1 '
readto 'BDONE '
readto 'BDONE '
echo QUIT >&8
wait "$pid"
cat "$work/windows"
```

## Console and seeded requests

Use the same model entry on V and W. Replace the pack and cache paths. Start with an empty cache directory for each process.

```json
{
  "version": 2,
  "server": {},
  "models": [
    {
      "model": "PACK.basalt",
      "alias": "breadchonk-v4",
      "gpu": "0,1",
      "vision": "dynamic",
      "max-context": 1048576,
      "kv": "int8",
      "spec": 4,
      "vram-reserve-mib": 512,
      "ram-reserve-mib": 8192,
      "pool-workers": 11,
      "idle-unload": 1800,
      "reasoning-effort": "low",
      "temperature": 0,
      "gpu-mode": "peer",
      "peer-reserve-mib": 1280,
      "max-running": 2,
      "answer-room": 0,
      "kv-pool": true,
      "fit-max-tokens": true,
      "prompt-cache": 6,
      "checkpoint-pool-mib": 2048,
      "conversation-cache-mib": 4096,
      "conversation-cache-slots": 12,
      "conversation-cache-min-free-mib": 8192,
      "conversation-cache-min-tokens": 512,
      "conversation-cache-eviction": "value",
      "conversation-cache-disk-mib": 32768,
      "conversation-cache-disk-min-tokens": 512,
      "conversation-cache-disk-queue-mib": 8192,
      "conversation-cache-dir": "CACHE_DIRECTORY"
    }
  ]
}
```

Open the local console and run the complete benchmark three times. For the seed check use a fresh server at the beginning of each block of 16. In the corresponding checkout, generate each request with the shipped console code.

```sh
node -e 'const b=require("./serve/web/bench.js");console.log(JSON.stringify({...b.benchBody("conv","breadchonk-v4","round00"),seed:Number(process.argv[1])}))' 93001
```

Post each body to `/v1/chat/completions`. The output digest is SHA-256 of UTF-8 bytes from Python's `json.dumps([message.get("reasoning_content"), message.get("content")], ensure_ascii=False)`. Timings use `predicted_n` and `predicted_ms`. The 1,048,576-token limit is the ceiling. The Conversation prompt has 39 tokens.

## Score and tool checks

`score-parity.json` records four fresh CLI processes in V/W/W/V order. Use the same common and mobile options above, with `--serve --spec 4 --ppl-out "$work/scores.bin" --draft-log "$work/draft"`. Each process handled the same ordered list.

1. Run the three `data/bench/mistral5` decode fixtures at temperature zero with a limit of 700. Build five further prompts from the three lines of `prefill.ids` by taking the first N minus suffix-length IDs of the combined first two lines and appending the full third line. Use 2,045, 2,047, 2,048, 2,049 and 4,107 tokens with a limit of 96.
2. Run Conversation twice at seeds 13841 and 15227 and Prose once at 15569, temperature 0.6, limit 1,200. Use `GEN <limit> temperature=<temperature> [seed=<seed>] <comma-separated IDs>`. Hash each reply's token IDs as little-endian int32 values.
3. For each of the eight greedy prompts append its first 16 generated IDs from the first V process. Run `GEN 1 temperature=0 score=<prompt length minus one> score_top=0 ppl_t=<width> <prompt and target IDs>`. Use widths 1–4 at 2,045 and width 4 elsewhere. Compare all 176 rows of 262,144 FP32 log probabilities. The digest covers the complete output file including position and target headers.

Each process generated 5,990 free tokens. The scores matched byte for byte. This compares W to V on these fixtures. It does not measure divergence from the original unquantized weights.

`tool-calls.json` contains the synthetic requests, function names, argument digests, stop reasons and grades. Run them in order on fresh V/W/W/V processes. A pass requires one call with the correct name, a tool-call stop and exactly the requested parsed JSON. Seven of eight passed on each run. All four reached the token limit on the 128-element list. In a separate attempt after the console runs, W returned 168 entries and V reached the limit. Both failed that case.
