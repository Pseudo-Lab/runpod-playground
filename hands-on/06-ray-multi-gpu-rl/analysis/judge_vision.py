"""Judges the three hypotheses of the rerun with the height scan from the summary that analyze_vision.py writes.

Usage:
  python analysis/judge_vision.py SUMMARY.json JUDGEMENT.json
The criteria were written down before any pod existed:
  HC1  16,384 worlds lower the updates to the finish line by less than 25% against 4,096 worlds
  HC2  the fastest joined setup is at least 1.25 times as fast as the fastest single-GPU setup
  HC3  averaging every 4th update is at least 10% sooner than averaging every update
"""
import json
import statistics
import sys

d = json.load(open(sys.argv[1]))
g = {(r['nodes'], r['worlds_per_node'], r['sync_every']): r for r in d['summary']}
runs = d['runs']
solo = {n: g[(1, n, 1)] for n in (1024, 4096, 16384)}
arms = dict(J1=g[(3, 4096, 1)], J2=g[(3, 4096, 4)], J3=g[(3, 1024, 4)], J4=g[(3, 16384, 4)])
assert all(r['reached'] == r['runs'] for r in g.values())  # no run stopped at its update limit

best_solo = min(solo, key=lambda n: solo[n]['minutes_median'])
best_arm = min(arms, key=lambda a: arms[a]['minutes_median'])
R = solo[best_solo]['minutes_median']/arms[best_arm]['minutes_median']
drop = 1-solo[16384]['updates_median']/solo[4096]['updates_median']
more = solo[1024]['updates_median']/solo[4096]['updates_median']
j2_sooner = 1-arms['J2']['minutes_median']/arms['J1']['minutes_median']


def tps(r, nodes):
    return round(nodes*r['worlds_per_node']*24/r['wall_s'])


by_host = {}
for r in runs:
    if r['nodes'] == 1:
        by_host.setdefault((r['host'], r['worlds_per_node']), []).append(r['wall_s'])
out = dict(
    level=d['level'],
    HC1=dict(updates_median={n: solo[n]['updates_median'] for n in solo}, drop_4096_to_16384=round(drop, 3), criterion='drop < 0.25',
             supported=drop < 0.25, updates_1024_over_4096=round(more, 2), predicted_1024_over_4096='1.1-1.6'),
    HC2=dict(best_single=dict(worlds=best_solo, minutes_median=solo[best_solo]['minutes_median']),
             best_joined=dict(arm=best_arm, minutes_median=arms[best_arm]['minutes_median']), R=round(R, 3), criterion='R >= 1.25',
             supported=R >= 1.25, predicted='0.8-1.2'),
    HC3=dict(J1_minutes_median=arms['J1']['minutes_median'], J2_minutes_median=arms['J2']['minutes_median'], J2_sooner=round(j2_sooner, 3),
             criterion='J2 at least 10% sooner than J1', supported=j2_sooner >= 0.10,
             updates_median=dict(J1=arms['J1']['updates_median'], J2=arms['J2']['updates_median'])),
    R_every_pair={f'{a} vs single {n}': round(solo[n]['minutes_median']/arms[a]['minutes_median'], 3) for a in arms for n in solo},
    same_worlds_per_node={a: dict(worlds_per_node=arms[a]['worlds_per_node'],
                                  updates_joined_over_single=round(arms[a]['updates_median']/solo[arms[a]['worlds_per_node']]['updates_median'], 3),
                                  seconds_per_update_joined_over_single=round(arms[a]['wall_s']/solo[arms[a]['worlds_per_node']]['wall_s'], 3),
                                  minutes_joined_over_single=round(arms[a]['minutes_median']/solo[arms[a]['worlds_per_node']]['minutes_median'], 3))
                          for a in arms},
    transitions_per_second=dict(single={n: tps(solo[n], 1) for n in solo}, joined={a: tps(arms[a], 3) for a in arms}),
    seconds_per_update=dict(single={n: dict(wall=solo[n]['wall_s'], rollout=solo[n]['rollout_s'], ppo=solo[n]['update_s'], exchange=solo[n]['sync_s']) for n in solo},
                            joined={a: dict(wall=arms[a]['wall_s'], rollout=arms[a]['rollout_s'], ppo=arms[a]['update_s'], exchange=arms[a]['sync_s']) for a in arms}),
    single_seconds_per_update_by_host={f'{h} W{n}': sorted(v) for (h, n), v in sorted(by_host.items())},
    nonfinite_episodes=sum(r['nonfinite'] for r in runs),
    minutes_range={k: [min(v['minutes']), max(v['minutes'])] for k, v in {**{f'single {n}': solo[n] for n in solo}, **arms}.items()},
    spread_of_single_4096=round((max(solo[4096]['minutes'])-min(solo[4096]['minutes']))/statistics.median(solo[4096]['minutes']), 3))
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(json.dumps(out, indent=1))
