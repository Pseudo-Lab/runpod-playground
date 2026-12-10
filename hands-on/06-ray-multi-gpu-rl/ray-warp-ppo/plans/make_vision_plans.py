"""Writes the plan files of the rerun with the height scan into vision/ next to this file.

  vision/oss-ray-warp-ppo-vision-check.json            cluster check: network, 30 updates alone on every node, 20 updates joined
  vision/oss-ray-warp-ppo-vision-solo-{a,b}-node{0,1,2}.json   one GPU alone (no Ray, the driver runs on the node itself): 4,096, 1,024 and 16,384 worlds
  vision/oss-ray-warp-ppo-vision-join-r{1,2,3}.json     three GPUs joined by weight averaging: J1 3 x 4,096 every update, J2 3 x 4,096 every 4th, J3 3 x 1,024 every 4th
  vision/oss-ray-warp-ppo-vision-join4-r{1,2,3}.json    J4 3 x 16,384 every 4th (run only if the condition in runpod/orchestrate.py holds)

Every run stops when the mean terrain level reaches the finish line or at its update limit.
"""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parent/'vision'
LINE = 20
LIMIT = {1024: 3000, 4096: 2000, 16384: 1500}
BASE = dict(seed=1, nworld=4096, env=dict(scan=True), ppo={}, save_every=200)


def write(name, plan):
    path = OUT/f'oss-ray-warp-ppo-vision-{name}.json'
    path.write_text(json.dumps(plan, indent=1)+'\n')
    print(path.name, len(plan['stages']), 'stages')


write('check', dict(out='/workspace/q/v/check', ray=dict(address='auto', root='/root/pkg'), base=BASE, stages=[
    dict(name='net', kind='net', nodes=3),
    dict(name='bench-solo', kind='solo', seeds=[901, 902, 903], updates=30),
    dict(name='bench-avg3', kind='sync', mode='avg', nodes=3, updates=20, set=dict(seed=911)),
    dict(name='bench-avg3-every4', kind='sync', mode='avg', nodes=3, updates=20, set=dict(seed=912, sync_every=4))]))
for p, first in (('a', 100), ('b', 200)):
    for node in range(3):
        stages = [dict(name=f'W{n}', kind='solo', seeds=[first+10*k+node], updates=LIMIT[n], until_level=LINE, set=dict(nworld=n))
                  for k, n in enumerate((4096, 1024, 16384))]
        write(f'solo-{p}-node{node}', dict(out=f'/workspace/q/v/solo-{p}-node{node}', ray=None, base=BASE, stages=stages))
for r in (1, 2, 3):
    arms = (('J1', 4096, 1, 300), ('J2', 4096, 4, 310), ('J3', 1024, 4, 320))
    write(f'join-r{r}', dict(out='/workspace/q/v/join', ray=dict(address='auto', root='/root/pkg'), base=BASE, stages=[
        dict(name=f'{a}-r{r}', kind='sync', mode='avg', nodes=3, updates=LIMIT[n], until_level=LINE, set=dict(nworld=n, sync_every=e, seed=s+r))
        for a, n, e, s in arms]))
    write(f'join4-r{r}', dict(out='/workspace/q/v/join', ray=dict(address='auto', root='/root/pkg'), base=BASE, stages=[
        dict(name=f'J4-r{r}', kind='sync', mode='avg', nodes=3, updates=LIMIT[16384], until_level=LINE, set=dict(nworld=16384, sync_every=4, seed=330+r))]))
