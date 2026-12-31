"""Replay 20 fixed benchmark requests on an idle Basalt loopback server.

Start the model from a fresh process. Use the console Bench to generate its four-fixture cards.
Example command from a Basalt checkout:
    python3 /path/to/replay.py --checkout . --port 18097 --output run1.jsonl
The model ID and fixtures come from the server and its matching bench.js. Only hashes, counts and timings are stored.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import time


def request(port, route, payload=None):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
    try:
        body = None if payload is None else json.dumps(payload)
        connection.request('GET' if payload is None else 'POST', route, body, {'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f'{route} returned HTTP {response.status}')
        return json.load(response)
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, default=Path.cwd())
    parser.add_argument('--port', type=int, default=18097)
    parser.add_argument('--model')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fixture = (args.checkout / 'serve/web/bench.js').resolve(strict=True)
    js = """const b = require(process.argv[1]);
    console.log(JSON.stringify(Object.fromEntries(['conv','prose'].map(
        name => [name, b.benchBody(name,'model','round00')]))));"""
    bodies = json.loads(subprocess.check_output(['node', '-e', js, str(fixture)]))
    plan = [(task, seed) for seed in range(897, 903) for task in ('conv', 'prose')]
    plan += [('conv', None)] * 8
    model = args.model
    if not model:
        names = [obj['id'] for obj in request(args.port, '/v1/models')['data']]
        if len(names) != 1:
            parser.error('Supply --model when the server lists multiple models')
        model = names[0]
    with args.output.open('x') as out:
        for task, seed in plan:
            body = {**bodies[task], 'model': model}
            body.pop('seed', None)
            if seed is not None:
                body['seed'] = seed
            start = time.monotonic()
            result = request(args.port, '/v1/chat/completions', body)
            wall = time.monotonic() - start
            choice = result['choices'][0]
            m = choice['message']
            text = json.dumps([m.get('reasoning_content'), m.get('content')], ensure_ascii=False)
            t = result['timings']
            record = dict(model=model, task=task, seed=seed, timings=t,
                          usage=result.get('usage'), wall=wall, finish=choice['finish_reason'],
                          text_sha=hashlib.sha256(text.encode()).hexdigest())
            print(json.dumps(record), file=out, flush=True)
            print(task, seed, t['predicted_per_second'], t['predicted_n'], record['text_sha'][:12], flush=True)


if __name__ == '__main__':
    main()
