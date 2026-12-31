#!/usr/bin/env python3
"""Compare two local basalt-bench binaries in both GPU orders. No server, network or system changes."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

FIXTURES = ("tg conv", "tg prose")
FIELDS = ("gpus", "kv", "context", "spec", "batch_slots", "expert_slots_primary",
          "expert_slots", "ram_experts_mib", "spill_experts")
PLAN = re.compile(r"peer plan rows=\d+ plain=\d+ routed=\d+ dense=\d+ cap=\d+")


def trial(binary, order, args):
    with tempfile.TemporaryDirectory(prefix="peer-bench-") as tmp:
        cmd = [binary, "--model", args.pack, "--fixtures", "data/bench/mistral5",
               "--gpu", order, "--gpu-mode", "peer", "--peer-reserve-mib", str(args.reserve),
               "-t", "conv,prose", "-r", "1", "--seed", "897", "-o", "json", "--logs", tmp,
               "--kv", "int8", "--pool-workers", str(args.workers), "--expert-cache", str(args.cache),
               "--max-context", "65536", "--max-running", str(args.slots), "--diag-tier-frozen",
               "--expert-profile", "data/profiles/mistral5-72x512.prof"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        try:
            result = json.loads(proc.stdout)
        except json.JSONDecodeError:
            lines = [line for line in proc.stdout.splitlines() if line.startswith('{"engine_version"')]
            if len(lines) != 1:
                raise
            result = json.loads(lines[0])
        plans = set(PLAN.findall(proc.stdout))
        for log in Path(tmp).rglob("*"):
            if log.is_file() and log.suffix in (".log", ".err", ".txt"):
                plans.update(PLAN.findall(log.read_text(errors="replace")))
        return result, sorted(plans)


def compare(runs):
    if len(runs) != 4:
        raise ValueError("need A B B A results")
    first = runs[0]["engine_info"]
    if any(not first.get(k) and first.get(k) != 0 for k in FIELDS):
        raise ValueError("incomplete engine or placement information")
    for result in runs:
        if result.get("lossy") or any(result["engine_info"].get(k) != first[k] for k in FIELDS):
            raise ValueError("lossy mode or a placement, context, KV, draft or slot mismatch")
    print("  GPU bus order", first["gpus"], "primary / total expert slots",
          first["expert_slots_primary"], "/", first["expert_slots"], "spill", first["spill_experts"])
    rows = []
    for name in FIXTURES:
        samples = []
        for run in runs:
            hits = [x for x in run["results"] if x["test"] == name]
            if len(hits) != 1 or (samples and hits[0]["tokens"] != samples[0]["tokens"]):
                raise ValueError("missing, duplicate or unequal-length fixture")
            samples.append(hits[0])
        for key in ("tok_s", "ms_per_window", "passes_per_s"):
            seq = [s[key] for s in samples]
            a, b = statistics.mean(seq[::3]), statistics.mean(seq[1:3])
            if any(not math.isfinite(x) or x <= 0 for x in seq):
                raise ValueError("invalid measurement")
            print(f"  {name:8} {key:14} {a:8.3f} -> {b:8.3f}  {100*(b/a-1):+5.1f}%")
            rows.append((name, key, seq))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--gpu", default="0,1")
    parser.add_argument("--reserve", type=int, required=True, help="peer reserve in MiB")
    parser.add_argument("--cache", type=int, required=True, help="primary expert cache count")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--slots", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    ids = args.gpu.split(",")
    if len(ids) != 2 or not all(i.isdecimal() for i in ids) or int(ids[0]) == int(ids[1]):
        parser.error("supply two different comma-separated GPU indices")
    if min(args.reserve, args.cache, args.workers) < 1:
        parser.error("reserve, cache and workers must be positive")
    a, b = args.baseline.resolve(strict=True), args.candidate.resolve(strict=True)
    if a.samefile(b):
        parser.error("supply different binaries")
    args.pack = args.pack.resolve(strict=True)
    prior = None
    for order in (args.gpu, ",".join(reversed(ids))):
        runs = []
        for arm, binary in zip("ABBA", (a, b, b, a)):
            print(order, arm, flush=True)
            result, plans = trial(binary, order, args)
            print("  revision", result["commit"], *plans, sep=" ", flush=True)
            runs.append(result)
        buses = runs[0]["engine_info"]["gpus"].split(",")
        if len(buses) != 2 or (prior is not None and prior != buses[::-1]):
            raise ValueError("the engine did not report two devices in opposite orders")
        prior = buses
        compare(runs)


if __name__ == "__main__":
    main()
