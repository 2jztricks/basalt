"""Compare an upstream and a PR binary on the shipped Nano fixtures. Run from the engine root."""
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

VOCAB = 262144
HEADER = struct.Struct('<qi')
MODES = ('qfrozen', 'qauto')
PROFILE = 'data/profiles/mistral5-72x512.prof'
COMMON = '--gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 4 --max-running 2 --kv int8 --pool-workers 11'
PIN = '--max-context 65536 --diag-tier-frozen --expert-cache 2600 --expert-profile ' + PROFILE
AUTO = '--max-context 1048576 --vram-reserve-mib 512 --ram-reserve-mib 8192 --kv-pool on'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def plan(mode, fixtures):
    require(mode in MODES, 'unknown mode')
    def split(line):
        return list(map(int, line.strip().split(',')))
    plain = {k: split((fixtures / (k + '.ids')).read_text()) for k in ('conv', 'struct', 'prose')}
    require(len(plain['conv']) == 39, 'unexpected Conversation fixture')
    start, body, end = map(split, (fixtures / 'prefill.ids').read_text().splitlines())
    for n in (2045, 2047, 2048, 2049, 4107):
        # The suffix counts toward n. Position n-1 predicts the first continuation token.
        plain[str(n)] = (start + body)[:n-len(end)] + end
        require(len(plain[str(n)]) == n, 'short prefill fixture')
    free = [(k, p, 96 if k.isdigit() else 700, 0) for k, p in plain.items()]
    free += [(f'{k}-{s}', plain[k], 1200, s) for k, s in
             [('conv', 13841), ('conv', 15227), ('prose', 15569)]]
    scores = [(k, p, t) for k, p in plain.items()
              for t in ((1, 2, 3, 4) if k == '2045' else (4,))]
    return free, scores


def placement(info, log, frozen, tag):
    expected = dict(context='65536' if frozen else '1048576', logit_bias=str(VOCAB), spec='4',
                    batch_slots='2', quant='MXFP4', kv='int8', spill_experts='0', spill_bytes='0')
    for key, v in expected.items():
        require(info.get(key) == v, f'bad {key}: {info.get(key)}')
    require(not info.get('lossy') and 'probe mismatch' not in log, 'lossy flag or failed projection probe')
    peers = re.findall(r'peer GPU 1: (\d+) experts', log)
    require(len(peers) == 1 and int(peers[0]) > 0, 'missing or ambiguous peer tier')
    require('draft head: the whole vocabulary' not in log, 'missing MTP vocabulary')
    require(('peer projections active' in log) == tag.startswith('B'), 'unexpected projection mode')
    primary, total, ram = (int(info[k]) for k in ('expert_slots_primary', 'expert_slots', 'ram_experts_mib'))
    require(0 < primary < total and total - primary == int(peers[0]) and ram > 0, 'inconsistent placement')
    if frozen:
        require(primary == 2581 and int(peers[0]) == 4292, 'outside tested frozen placement')
    return dict(primary=primary, peer=int(peers[0]), ram_mib=ram)


def drafts(path, requests):
    blocks = []
    for line in path.read_text().splitlines():
        f = line.split()
        if f[0] == 'K':  # A lookup skipped a drafter launch. No window here.
            require(blocks and len(f) == 4 and all(v.isdigit() for v in f[1:]), 'bad lookup record')
            continue
        if f[0] == 'R':
            require(f[-1] == 'S=4', 'wrong draft depth')
            blocks.append((float(f[1].split('=')[1]), []))
        else:
            require(f[0] == 'W' and len(f) >= 7 and blocks, 'invalid draft window')
            width, accepted, lookup = map(int, f[1:4])
            require(0 <= accepted < width and lookup in (0, 1), 'invalid draft counts')
            blocks[-1][1].append((width, accepted, lookup, len(f) > 7))
    require(len(blocks) == len(requests), 'missing draft block')
    for (temp, rows), req in zip(blocks, requests):
        key = req['case']
        require(temp == req['temperature'] and len(rows) == req['windows'], key + ' draft log mismatch')
        if req['width']:
            t = req['width']
            require([r[0] for r in rows] == [min(t, req['tokens']-i) for i in range(0, req['tokens'], t)],
                    key + ' wrong forced window widths')
            continue
        neural = [w for w, _, lookup, confidence in rows[1:] if w > 1 and not lookup and confidence]
        require(neural and req['offered'] > 0, key + ' no neural drafting')
        require(sum(r[0]-1 for r in rows[1:]) == req['offered'], key + ' offer mismatch')
        require(sum(r[1] for r in rows[1:]) == req['accepted'], key + ' acceptance mismatch')
        req['mtp_windows'] = len(neural)
        req['mtp_widths'] = sorted(set(neural))


def score_check(path, expected, ref=None, vocab=VOCAB):
    stride = HEADER.size + vocab * 4
    require(expected and path.stat().st_size == len(expected) * stride, 'missing, truncated or extra scores')
    first = None
    diff = 0
    digest = hashlib.sha256()
    if ref:
        require(ref.stat().st_size == path.stat().st_size, 'wrong reference file size')
    with path.open('rb') as current, (ref or path).open('rb') as original:
        for key, pos, target in expected:
            row = current.read(stride)
            require(HEADER.unpack_from(row) == (pos, target), f'{key} wrong score header at {pos}')
            require(all(map(math.isfinite, memoryview(row)[12:].cast('f'))), f'{key} nonfinite at {pos}')
            digest.update(row)
            other = original.read(stride)
            if other != row:
                diff += 1
                if first is None:
                    byte = next(i for i, (x, y) in enumerate(zip(other, row)) if x != y)
                    first = dict(case=key, pos=pos, row_byte=byte, vocab_id=(byte-12)//4)
        require(not original.read(1), 'extra reference scores')
    return dict(rows=len(expected), sha256=digest.hexdigest(), differing_rows=diff, first=first)


def ask(gi, eng, log, key, prompt, limit, seed=0, width=0, targets=()):
    temp = 0.6 if seed else 0
    opts = f'temperature={temp}' + (f' seed={seed}' if seed else '')
    if width:
        opts += f' score={len(prompt)-1} score_top=0 ppl_t={width}'
    cmd = f'GEN {1 if width else limit} {opts} ' + ','.join(map(str, [*prompt, *targets]))
    log.write('> ' + cmd + '\n')
    eng.send(cmd)
    done = []
    def reply():
        while True:
            line = eng.read()
            log.write(line)
            if line.startswith('DONE '):
                done.extend(line.split())
            yield line
    ids = gi.solo_reply(reply(), limit)
    require(len(done) >= 18 and int(done[2]) == len(prompt), key + ' bad DONE or wrong prompt length')
    require(all(i < VOCAB for i in ids) and (done[5] == 'stop' or len(ids) == limit), key + ' bad IDs or short reply')
    if width:
        require(ids == targets, key + ' forced tokens differ')
    return ids, dict(case=key, prompt=len(prompt), tokens=len(ids), seed=seed, temperature=temp, width=width,
                     finish=done[5], accepted=int(done[6]), offered=int(done[7]), reused=int(done[8]),
                     windows=int(done[16]))


def session(gi, tag, binary, pack, work, mode, free, scores, targets):
    root = work / tag
    root.mkdir()
    flags = (COMMON + ' ' + (PIN if mode == 'qfrozen' else AUTO)).split()
    args = ['--model', pack, *flags, '--draft-log', str(root/'draft')]
    if scores:
        args += ['--ppl-out', str(root/'scores.bin')]
    info, requests, expected = {}, [], []
    eng = gi.Engine('engine', binary, args, root)
    try:
        with (root/'protocol').open('x') as log:
            while True:
                line = eng.read()
                log.write(line)
                if line.startswith('INFO '):
                    info.update(x.split('=', 1) for x in line.split()[1:] if '=' in x)
                if line.startswith('READY '):
                    break
            for key, p, cap, seed in free:
                ids, req = ask(gi, eng, log, key, p, cap, seed)
                raw = struct.pack(f'<{len(ids)}i', *ids)
                (root/(key+'.ids')).write_bytes(raw)
                req['sha256'] = hashlib.sha256(raw).hexdigest()
                requests.append(req)
                if tag == 'A1' and scores and not seed:
                    require(len(ids) >= 16, key + ' insufficient reference continuation')
                    targets[key] = ids[:16]
            for key, p, t in scores:
                case = f'{key}-t{t}'
                ids = targets[key]
                _, req = ask(gi, eng, log, case, p, len(ids), width=t, targets=ids)
                requests.append(req)
                expected.extend((case, len(p)-1+i, tok) for i, tok in enumerate(ids))
    finally:
        eng.close()
    require(eng.proc.returncode == 0, tag + ' engine failed')
    err = (root/'engine.err').read_text(errors='replace')
    require('error:' not in err, tag + ' engine error')
    tiers = placement(info, err, mode == 'qfrozen', tag)
    drafts(root/'draft', requests)
    result = dict(tag=tag, command=[binary, '--serve', *args], info=info, placement=tiers, requests=requests,
                  plans=[line for line in err.splitlines() if 'peer plan rows=' in line])
    if scores:
        ref = None if tag == 'A1' else work/'A1/scores.bin'
        result['scores'] = score_check(root/'scores.bin', expected, ref)
    (root/'result.json').write_text(json.dumps(result, indent=2))
    return result


def compare(work, a, b):
    mismatches = []
    require(len(a['requests']) == len(b['requests']), 'request count changed')
    for x, y in zip(a['requests'], b['requests']):
        key = x['case']
        require(key == y['case'], 'request order changed')
        if x['width']:
            continue
        old, new = [(work/r['tag']/(key+'.ids')).read_bytes() for r in (a, b)]
        if old != new or x['finish'] != y['finish']:
            offset = next((i for i, pair in enumerate(zip(old, new)) if pair[0] != pair[1]), min(len(old), len(new)))
            mismatches.append(dict(case=key, first_token=offset//4, finishes=[x['finish'], y['finish']]))
    score_diff = b.get('scores', {}).get('differing_rows')
    if a['tag'] != 'A1' and score_diff is not None:
        stride = HEADER.size + VOCAB * 4
        with (work/a['tag']/'scores.bin').open('rb') as left, (work/b['tag']/'scores.bin').open('rb') as right:
            score_diff = sum(left.read(stride) != right.read(stride) for _ in range(a['scores']['rows']))
    return dict(pair=[a['tag'], b['tag']], placement_equal=a['placement'] == b['placement'],
                token_differences=mismatches, score_differences=score_diff)


def run(mode, pack, work):
    sys.path.insert(0, str(Path('tools').resolve()))
    import greedy_identity as gi
    free, scores = plan(mode, Path('data/bench/mistral5'))
    work.mkdir(parents=True, exist_ok=False)
    builds = {key: hashlib.sha256(Path(key).read_bytes()).hexdigest()
              for key in ('reference/basalt', 'bin/basalt')}
    require(len(set(builds.values())) == 2, 'expected different binaries')
    print(json.dumps(builds))
    results, checks, targets = [], [], {}
    for tag in ('A1', 'B1', 'B2', 'A2'):
        binary = 'reference/basalt' if tag.startswith('A') else 'bin/basalt'
        result = session(gi, tag, binary, pack, work, mode, free, scores, targets)
        print(tag, json.dumps(result['placement']), json.dumps(result.get('scores')))
        if results:
            checks.append(compare(work, results[0], result))
            print(json.dumps(checks[-1]))
        if tag == 'B2':
            checks.append(compare(work, results[-1], result))
            print(json.dumps(checks[-1]))
        results.append(result)
    valid = all(c['placement_equal'] and not c['token_differences'] and not c['score_differences'] for c in checks)
    summary = dict(mode=mode, builds=builds, runs=results, checks=checks, passed=valid)
    (work/'summary.json').write_text(json.dumps(summary, indent=2))
    print(mode, 'PASS' if valid else 'DIFFERENCE', 'ids only' if not scores else 'ids and full scores')
    return 0 if valid else 1


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit('usage: repeat_scores.py qfrozen|qauto PACK NEW_OUTPUT_DIRECTORY')
    try:
        sys.exit(run(sys.argv[1], sys.argv[2], Path(sys.argv[3])))
    except Exception as exc:
        print('INVALID', repr(exc), file=sys.stderr)
        sys.exit(2)
