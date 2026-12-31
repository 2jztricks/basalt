"""Run from the root of a built Basalt checkout with a model and an empty log directory."""
import sys,pathlib
sys.path.insert(0, str(pathlib.Path.cwd() / 'tools'))
import greedy_identity as gi
gi.SLOTS=2
flags='--gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 4 --max-context 1048576 --max-running 2 --kv int8 --pool-workers 11'.split()
if len(sys.argv) > 3 and sys.argv[3] == '--control':
    flags='--gpu 0,1 --gpu-mode peer --peer-reserve-mib 1280 --spec 0 --max-context 65536 --max-running 2 --kv int8 --pool-workers 11 --expert-cache 2600 --diag-tier-frozen --expert-profile data/profiles/mistral5-72x512.prof'.split()
args=gi.set_args(['--model',sys.argv[1],*gi.for_arch(gi.PINNED+gi.BASE_SLOTS,gi.model_arch(sys.argv[1]))],flags)
names=('conv','prose')
prompts=[pathlib.Path('data/bench/mistral5/'+n+'.ids').read_text().strip() for n in names]
sys.exit(gi.slots_check('bin/basalt',args,names,prompts,160,pathlib.Path(sys.argv[2])))
