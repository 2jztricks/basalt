#!/usr/bin/env python3
"""Measure both orders of a CUDA pair. Print advice only. Run at the root of a Basalt checkout."""
import argparse
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile


def rank(samples, expected):
    scores, ids = [], {}
    signature = None
    lengths = None
    for (order, budget), runs in samples.items():
        if len(runs) != expected:
            continue
        seconds, slots, tokens = [], [], []
        for j in runs:
            flags = shlex.split(j["engine_args"])
            info = j["engine_info"]
            # Basalt can remap CUDA_VISIBLE_DEVICES and report local indices 0,1. Check PCI order below.
            if flags[flags.index("--gpu") + 1] not in (order, "0,1") or int(flags[flags.index("--peer-reserve-mib") + 1]) != budget:
                raise ValueError("requested and reported order or budget differ")
            if j["lossy"] or int(info["spill_experts"]) or int(info["spill_bytes"]):
                break
            bus = info["gpus"].split(",")
            if len(set(bus)) != 2 or len(bus) != 2:
                raise ValueError("expected two distinct devices")
            for number, device in zip(order.split(","), bus):
                if ids.setdefault(number, device) != device:
                    raise ValueError("device order changed between trials")
            rows = [[r for r in j["results"] if r["test"] == key] for key in ("tg conv", "tg prose")]
            if any(len(row) != 1 for row in rows):
                raise ValueError("expected one measurement per fixture")
            a, b = [row[0] for row in rows]
            sig = (j["model"], j["commit"], j["seed"], info["batch_slots"], info["spec"],
                   info["kv"], info["context"])
            if signature is not None and sig != signature:
                raise ValueError("different builds, models, seeds or inference settings")
            signature = sig
            counts = a["tokens"], b["tokens"]
            if lengths is None:
                lengths = counts
            if any(n <= 0 or abs(n - ref) > 0.01 * ref for n, ref in zip(counts, lengths)):
                raise ValueError("fixture lengths differ by more than 1%, inspect output")
            tokens.append(counts)
            rates = (a["tok_s"], b["tok_s"])
            if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
                raise ValueError("invalid throughput")
            seconds.append(sum(1000 / rate for rate in rates))
            slots.append((int(info["expert_slots_primary"]), int(info["expert_slots"])))
        else:
            scores.append(dict(gpu=order, reserve_mib=budget, seconds=seconds, median=statistics.median(seconds),
                               primary_total_slots=slots, tokens=tokens))
    if not scores:
        raise ValueError("no complete series without lossy flags or spill")
    return sorted(scores, key=lambda x: x["median"])


def measure(args, order, budget):
    with tempfile.TemporaryDirectory(prefix="pair-") as logs:
        cmd = [args.binary, "--model", args.pack, "--fixtures", "data/bench/mistral5",
               "--gpu", order, "--gpu-mode", "peer", "--peer-reserve-mib", str(budget),
               "-t", "conv,prose", "-r", "1", "--seed", "897", "-o", "json", "--logs", logs,
               "--kv", "int8", "--pool-workers", str(args.workers), "--max-context", str(args.context),
               "--max-running", "2", "--spec", "4"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        lines = [s for s in proc.stdout.splitlines() if s.startswith('{"engine_version"')]
        if len(lines) != 1:
            raise ValueError("expected a single basalt-bench JSON record")
        return json.loads(lines[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--gpu", default="0,1", help="two visible CUDA indices")
    parser.add_argument("--reserve", type=int, nargs="+", default=[600, 945, 1280], help="budgets to measure, MiB")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    ids = args.gpu.split(",")
    if len(ids) != 2 or not all(i.isdecimal() for i in ids) or int(ids[0]) == int(ids[1]):
        parser.error("supply two different CUDA indices")
    if args.rounds < 2 or min(args.workers, args.context, *args.reserve) < 1:
        parser.error("at least two rounds and positive sizes required")
    args.binary, args.pack = (p.resolve(strict=True) for p in (args.binary, args.pack))
    ids = [str(int(i)) for i in ids]
    samples = {(",".join(o), b): [] for b in args.reserve for o in (ids, ids[::-1])}
    for i in range(args.rounds):
        for order, b in (samples if i % 2 == 0 else reversed(samples)):
            runs = samples[order, b]
            if len(runs) != i:
                continue
            print(f"trial {i+1}, GPU {order}, reserve {b} MiB", file=sys.stderr)
            try:
                runs.append(measure(args, order, b))
            except subprocess.CalledProcessError as e:
                print(f"skipping this combination after exit {e.returncode}", file=sys.stderr)
    print(json.dumps(rank(samples, args.rounds), indent=2))


if __name__ == "__main__":
    main()
