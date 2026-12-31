#!/usr/bin/env bash
# Run from the root of either built checkout. A new cache is created at each start.
set -euo pipefail
umask 077
rev=cd096eab3f50c2d115021750a49080679c10d222
dynamic=0
if [[ ${1:-} == --dynamic ]]; then
    dynamic=1
    rev=a5f227fa9c03695126cc118eb9202e5ef03827fd
    shift
fi
if [[ $# != 1 || ! -f "$1" ]]; then
    echo "Usage: bash $0 [--dynamic] /path/to/BreadChonk-v4.basalt" >&2
    exit 2
fi
recipe=$(cd "$(dirname "$0")" && pwd)
if [[ ! -x bin/basalt || ! -x .venv/bin/python ]]; then
    echo "Run from the root of the built checkout, after uv sync." >&2
    exit 2
fi
if [[ -d .git || -f .git ]]; then
    if [[ $(git rev-parse HEAD) != "$rev" ]]; then
        echo "Expected $rev. See README.md for the two checkouts." >&2
        exit 2
    fi
fi
run=$(mktemp -d "$PWD/nano-trial.XXXXXXXX")
.venv/bin/python - "$recipe/config.json" "$1" "$run" <<'PY'
import json
from pathlib import Path
import sys

cfg, pack, run = map(Path, sys.argv[1:])
data = json.loads(cfg.read_text())
data['models'][0].update({'model': str(pack.resolve(strict=True)), 'conversation-cache-dir': str(run/'restore')})
(run/'config.json').write_text(json.dumps(data, indent=2))
PY
# Avoid carrying tuning controls from a previous experiment into this process.
for var in ${!NS_@}; do
    unset "$var"
done
if (( dynamic )); then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
else
    set -a
    . "$recipe/settings.env"
    set +a
fi
echo "Check GPU order (5080, 5060 Ti 16 GB). Config and private cache under $run" >&2
exec bin/basalt serve --python .venv/bin/python --config "$run/config.json"
