## Run order

- A1, B1, B2, A2. A is upstream `ef2fb87aa2f6c0720c6c359e3a82bc58c5f5d4be`. B is `cef1199464564829689bed39393e19bb6378b801`.
- A1 and B1 end after the 256-token lookup. A2 and B2 follow it with two 96-token requests on the same engine. A3 repeats A2 and D1 repeats B2. FA and FB run the same sequence under frozen placement.
- The 256 IDs match across A1/B1/B2/A2. Both follow-up requests emitted tokens before either finished. With automatic placement, each build repeated its own output. Slot 0 first differed between builds at token 26. Slot 1 matched. FA and FB matched for both slots. The frozen control changes cache capacity and disables wide lookup, so it cannot isolate the cause.
- Each slots file uses the two-slot driver from the candidate. The original stock driver attempted a third slot and stopped with a slot error.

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

Use the Python drivers from cef1199464 for both engines. The stock driver requests slot 2 on a two-slot engine.

```bash
python tools/greedy_identity.py --slots "$(command -v basalt)" --model "$PACK" --tokens 160 -- "${common[@]}" --spec 4 "${held[@]}"
basalt --model "$PACK" --tokens-file data/bench/mistral5/conv.ids --max-new 8 --diag-batch-check "${common[@]}" --spec 4 "${held[@]}"
```

## Lookup and readmission

The first request repeats a list 18 times. Read the initial T token and every ID after the slot number on BT lines. The first field after W is the verifier width. For the lookup-only control, omit the block from `echo PAIR` through the second `readto 'BDONE '`. For the fixed control replace the mobile array with the held array. Move counters cover the whole process.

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
