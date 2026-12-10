"""Summarize the runs of a plan: throughput, time outside the workers, and when the terrain level was reached.

Usage: analyze.py RUN_DIR OUT.json [LEVEL ...]     (levels default to 2 4 6)
A run is any folder under RUN_DIR with a log.jsonl.
"""
import json
import sys
from pathlib import Path


def summarize(path, levels):
    rows = [json.loads(line) for line in open(path/'log.jsonl')]
    info = json.loads((path/'info.json').read_text())
    body = rows[2:] or rows  # the first updates include one-off warm-up
    wall = sum(r['wall_s'] for r in body)
    out = dict(run=path.as_posix(), mode=info['mode'], nodes=info['nodes'], updates=len(rows), minutes=rows[-1]['minutes'],
               transitions=rows[-1]['transitions'], tps=sum(r['tps']*r['wall_s'] for r in body)/wall,
               sync_share=sum(r['sync_s'] for r in body)/wall, sync_s_per_update=sum(r['sync_s'] for r in body)/len(body),
               final_level=sum(r['level_mean'] for r in rows[-10:])/len(rows[-10:]), final_reward=sum(r['reward'] for r in rows[-10:])/len(rows[-10:]),
               nonfinite=sum(r.get('ep_nonfinite', 0) for r in rows), episodes=sum(r.get('episodes', 0) for r in rows))
    for level in levels:
        hit = next((r for r in rows if r['level_mean'] >= level), None)
        out[f'minutes_to_level_{level:g}'] = hit and hit['minutes']
        out[f'transitions_to_level_{level:g}'] = hit and hit['transitions']
    out['curve'] = [dict(minutes=r['minutes'], level=round(r['level_mean'], 3), reward=round(r['reward'], 5)) for r in rows[::max(1, len(rows)//200)]]
    return out


def main():
    root = Path(sys.argv[1])
    levels = [float(v) for v in sys.argv[3:]] or [2., 4., 6.]
    runs = [summarize(p.parent, levels) for p in sorted(root.rglob('log.jsonl'))]
    Path(sys.argv[2]).write_text(json.dumps(dict(levels=levels, runs=runs), indent=1))
    for r in runs:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'curve'}))


if __name__ == '__main__':
    main()
