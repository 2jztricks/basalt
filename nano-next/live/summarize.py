"""Recompute the console summaries and fixed-seed comparisons from the recorded data."""
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
KEYS = ("conv", "struct", "prose", "prefill")


def cards(path, n):
    runs = json.loads(path.read_text())
    if len(runs) != n:
        raise ValueError(f"{path} expected {n} cards")
    rates = {k: [] for k in KEYS}
    for item in runs:
        result = item["result"]
        for k, values in rates.items():
            row = result["rows"][k]
            if row.get("est") or row["tps"] <= 0:
                raise ValueError("estimated or missing measurement")
            values.append(row["tps"])
    return [median(v) for v in rates.values()], max(rates["conv"])


def fixed(records, reference):
    seen = set()
    sums = {}
    matches = 0
    for row in records:
        key = (row["task"], row["seed"])
        if key in seen or key not in reference:
            raise ValueError("duplicate or unmatched workload")
        seen.add(key)
        matches += row["text_sha"] == reference[key]
        group = sums.setdefault(row["task"], [0, 0, 0])
        group[0] += row["predicted_n"]
        group[1] += row["predicted_ms"]
        group[2] += row["decode_windows"]
    if len(seen) != len(reference):
        raise ValueError("unbalanced comparison")
    n, ms, w = sums["conv"]
    rates = [1000 * sums[k][0] / sums[k][1] for k in KEYS[:3]]
    return rates, n / w, ms / w, matches


def main():
    print("| Console series | Conversation | JSON | Prose | Prefill | Peak conversation |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, src, count in (("Stock", "../calibration/stock.json", 3),
                              ("Startup only", "../calibration/all.json", 3),
                              ("First live controller", "../dynamic/cards.json", 5), ("Matched shapes", "cards.json", 5)):
        rates, peak = cards(HERE / src, count)
        print(f"| {label} |", " | ".join(f"{r:.1f}" for r in rates + [peak]), "|")
    trials = json.loads((HERE / "fixed.json").read_text())
    baseline = {(r["task"], r["seed"]): r["text_sha"] for r in trials["startup"]}
    if len(baseline) != 12:
        raise ValueError("expected four full rounds")
    print()
    print("| Replay | Conversation | JSON | Prose | Tokens/window | ms/window | Matching texts |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, run in trials.items():
        if name == "archive":
            continue  # only two seeds, distinct build and text
        rates, length, ms, n = fixed(run, baseline)
        print(f"| {name} |", " | ".join(f"{r:.1f}" for r in rates), f"| {length:.3f} | {ms:.3f} | {n}/12 |")


if __name__ == "__main__":
    main()
