#!/usr/bin/env python3
"""Replay the two seeded passes against the local Basalt instance, or check an archived run."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time

TASKS = ("conv", "struct", "prose")
SEEDS = (897, 898)


def call(port, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        connection.request("POST" if body else "GET", path,
                           json.dumps(body) if body else None, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} for {path}")
        return json.load(response)
    finally:
        connection.close()


def payloads(source):
    js = """const {benchBody}=require(process.argv[1]);
const tasks=['conv','struct','prose'];
const rows=[897,898].flatMap((seed,i)=>tasks.map(task=>
    [task,{...benchBody(task,'model','round0'+i),seed}]));
console.log(JSON.stringify(rows));"""
    return json.loads(subprocess.check_output(["node", "-e", js, str(source.resolve())]))


def replay(port, source):
    plans = payloads(source)
    model = call(port, "/v1/models")["data"][0]["id"]
    for task, body in plans:
        body["model"] = model
        start = time.monotonic()
        result = call(port, "/v1/chat/completions", body)
        elapsed = time.monotonic() - start
        choice = result["choices"][0]
        msg = choice["message"]
        text = json.dumps([msg.get("reasoning_content"), msg.get("content")], ensure_ascii=False)
        yield dict(model=model, task=task, seed=body["seed"], timings=result["timings"],
                   usage=result.get("usage"), wall=elapsed, finish=choice["finish_reason"],
                   text_sha=hashlib.sha256(text.encode()).hexdigest())


def summarize(rows):
    if [(r["task"], r["seed"]) for r in rows] != [(t, s) for s in SEEDS for t in TASKS]:
        raise ValueError("expected six fixtures in order with seeds 897 and 898")
    for task in TASKS:
        t = [r["timings"] for r in rows if r["task"] == task]
        n = sum(q["predicted_n"] for q in t)
        ms = sum(q["predicted_ms"] for q in t)
        print(f"{task:8} {1000*n/ms:7.1f} tok/s  ({n} tokens, {ms:.1f} ms)", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("serve/web/bench.js"))
    parser.add_argument("--port", type=int, default=18097)
    parser.add_argument("--archive", choices=["original", "previous", "wide", "tables", "coordinates"])
    args = parser.parse_args()
    if args.archive:
        archive = Path(__file__).with_name("screen.json")
        rows = [r for r in json.loads(archive.read_text()) if r["tag"] == args.archive]
    else:
        rows = list(replay(args.port, args.source))
    summarize(rows)
    print(json.dumps(rows, indent=2))
