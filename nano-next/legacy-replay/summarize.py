"""Recompute the replay and console results. Use Python 3.9 or later."""
import argparse
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(name):
    path = name if isinstance(name, Path) else HERE / 'runs' / (name + '.jsonl')
    lines = path.read_text().splitlines()
    data = [json.loads(s) for s in lines]
    expected = [(k, seed) for seed in range(897, 903) for k in ('conv', 'prose')]
    expected += [('conv', None)] * 8
    if [(d['task'], d['seed']) for d in data] != expected:
        raise ValueError(f'{name} has a different request order')
    return data


def describe(rows):
    timings = [r['timings'] for r in rows]
    rates = [t['predicted_per_second'] for t in timings]
    tokens = sum(t['predicted_n'] for t in timings)
    windows = sum(t['decode_windows'] for t in timings)
    emitted = sum(t['decode_window_tokens'] for t in timings)
    ms = sum(t['predicted_ms'] for t in timings)
    acc = sum(t['draft_n_accepted'] for t in timings) / sum(t['draft_n'] for t in timings)
    return (f'{len(rows):2d} requests  {1000*tokens/ms:6.2f} tok/s  peak {max(rates):5.1f}  '
            f'{ms/windows:.3f} ms/window  {emitted/windows:.3f} tokens/window  {acc:.2%} accepted')


def same(a, b):
    return sum(x['text_sha'] == y['text_sha'] for x, y in zip(a[:12], b[:12]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', type=Path, help='one new 20-request replay in JSONL format')
    args = parser.parse_args()
    a, b, c, d = [read(n) for n in ('1-traceold', '2-tracenew', '3-tracenew', '4-traceold')]
    groups = {'old': [a, d], 'new': [b, c]}
    rebuilt = HERE / 'runs/rebuilt.jsonl'
    if rebuilt.exists():
        groups['rebuilt'] = [read('rebuilt')]
    print('Seeded text hashes in common out of 12')
    print(f'old vs old {same(a,d)}, new vs new {same(b,c)}, old vs new {same(a,b)}')
    if 'rebuilt' in groups:
        print('old vs rebuilt', same(a, groups['rebuilt'][0]))
    if args.compare:
        own = read(args.compare)
        groups['local'] = [own]
        print('old vs local', same(a, own), 'new vs local', same(b, own))
    for tag, runs in groups.items():
        print('\n' + tag)
        for task, seeded in [('conv', True), ('prose', True), ('conv', False)]:
            selected = [r for run in runs for r in run if r['task'] == task and (r['seed'] is not None) == seeded]
            print(task, 'seeded' if seeded else 'unseeded', describe(selected))
        print('Conversation seed 901', [r[8]['timings']['predicted_per_second'] for r in runs])
        path = HERE / 'cards' / (tag + '.json')
        if path.exists():
            cards = json.loads(path.read_text())
            for key in ('conv', 'struct', 'prose', 'prefill'):
                rates = [r['result']['rows'][key]['tps'] for r in cards]
                print(f'console {key:8s} median {median(rates):7.1f}  peak {max(rates):7.1f}  {rates}')


if __name__ == '__main__':
    main()
