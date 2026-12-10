"""Run a plan of training stages on a Ray cluster of GPU nodes, or in-process on one GPU.

Usage: train.py PLAN_JSON

PLAN: {"out": dir,
       "ray": {"address": "auto"} | {"local_gpus": 1, "gpu_per_actor": 0.5} | null (no Ray: workers in this process),
       "base": {"seed": 1, "nworld": 4096, "env": {...}, "ppo": {...}},
       "stages": [...]}
Stage kinds:
  net   {"kind": "net", "nodes": 3}: round trips of a weight-sized and a 32 MB payload to every worker.
  solo  {"kind": "solo", "seeds": [1, 2, 3], "minutes" | "updates": ..}: one independent single-GPU run per seed,
        all at the same time (one per node).
  sync  {"kind": "sync", "mode": "avg" | "grad", "nodes": K, "minutes" | "updates": ..}: one run over K workers.
A solo or sync stage may carry "until_level": L to stop as soon as the mean terrain level reaches L.
Every stage may carry "set": {overrides of base}. A stage whose folder has a done.json is skipped (resume).
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from distributed import Coordinator, Worker  # noqa: E402


def merged(base, override):
    out = dict(base)
    for k, v in override.items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    out = Path(plan['out'])
    out.mkdir(parents=True, exist_ok=True)
    rc = plan.get('ray')
    if rc:
        import ray
        if rc.get('address'):
            ray.init(address=rc['address'], log_to_driver=False)
        else:
            ray.init(num_gpus=rc.get('local_gpus', 1), include_dashboard=False, log_to_driver=False)
        Actor = ray.remote(num_gpus=rc.get('gpu_per_actor', 1), max_restarts=0)(Worker)
        root = rc.get('root', str(HERE))
        print(json.dumps(dict(cluster=ray.cluster_resources(),
                              nodes=[dict(ip=n['NodeManagerAddress'], alive=n['Alive'], resources=n['Resources']) for n in ray.nodes()])), flush=True)

        def start(cfgs):
            hs = [Actor.remote(c, i, root) for i, c in enumerate(cfgs)]
            ray.get([h.info.remote() for h in hs])  # wait for the environments (the first run compiles the Warp kernels)
            return hs

        def caller(hs):
            return lambda method, *a: ray.get([getattr(h, method).remote(*a) for h in hs])

        def echo(h, x):
            return ray.get(h.echo.remote(x))

        def stop(hs):
            for h in hs:
                ray.kill(h)
            time.sleep(3)  # let the GPU memory of the killed actors go
    else:
        def start(cfgs):
            return [Worker(c, i) for i, c in enumerate(cfgs)]

        def caller(hs):
            return lambda method, *a: [getattr(h, method)(*a) for h in hs]

        def echo(h, x):
            return h.echo(x)

        def stop(hs):
            hs.clear()

    for st in plan['stages']:
        sdir = out/st['name']
        if (sdir/'done.json').exists():
            print(json.dumps(dict(stage=st['name'], skipped=True)), flush=True)
            continue
        cfg = merged(plan['base'], st.get('set', {}))
        t0 = time.time()
        hs, done = [], None
        try:
            if st['kind'] == 'net':
                hs = start([cfg]*st['nodes'])
                res = dict(infos=caller(hs)('info'), small=[], large=[])
                for name, size, reps in (('small', 400_000, 20), ('large', 8_000_000, 3)):  # float32 counts: about the weights, and 32 MB
                    x = np.random.default_rng(0).standard_normal(size).astype(np.float32)
                    for h in hs:
                        ts = []
                        for _ in range(reps):
                            t = time.time()
                            echo(h, x)
                            ts.append(time.time()-t)
                        res[name].append(dict(mb=x.nbytes/1e6, median_s=float(np.median(ts)), min_s=float(min(ts)),
                                              round_trip_mb_s=2*x.nbytes/1e6/float(np.median(ts))))
                sdir.mkdir(parents=True, exist_ok=True)
                done = dict(done=True, **res)
            elif st['kind'] == 'solo':
                cfgs = [{**cfg, 'seed': s} for s in st['seeds']]
                hs = start(cfgs)
                cos = [Coordinator(c, caller([h]), 1, 'avg', sdir/f'seed{c["seed"]}') for c, h in zip(cfgs, hs)]
                with ThreadPoolExecutor(len(cos) if rc else 1) as ex:
                    runs = list(ex.map(lambda c: c.run(st.get('minutes'), st.get('updates'), st.get('until_level')), cos))
                done = dict(done=True, runs=runs, workers=[c.infos[0] for c in cos])
            elif st['kind'] == 'sync':
                hs = start([cfg]*st['nodes'])
                done = Coordinator(cfg, caller(hs), st['nodes'], st['mode'], sdir).run(st.get('minutes'), st.get('updates'), st.get('until_level'))
            else:
                raise ValueError(st['kind'])
        except Exception as e:  # a failed stage (for example out of GPU memory) is recorded and the plan goes on
            import traceback
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir/'failed.json').write_text(json.dumps(dict(error=repr(e)[:2000], trace=traceback.format_exc()[-6000:])))
            print(json.dumps(dict(stage=st['name'], failed=repr(e)[:300])), flush=True)
        stop(hs)
        if done is None:
            continue
        done['stage_s'] = round(time.time()-t0, 1)
        (sdir/'done.json').write_text(json.dumps(done, indent=1))
        print(json.dumps(dict(stage=st['name'], stage_s=done['stage_s'])), flush=True)
    print(json.dumps(dict(plan_done=True)), flush=True)


if __name__ == '__main__':
    main()
