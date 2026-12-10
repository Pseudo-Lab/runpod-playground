"""Time and updates to the finish line for every run under a folder, grouped by configuration.

Usage:
  python analysis/analyze_vision.py RUN_DIR LEVEL OUT.json     (RUN_DIR: the pulled logs, .state/runs/v)
A group is (scan, nodes, worlds per node, sync_every, mode). A run that did not reach the level counts as not reached; its
group then has no median. Seconds per update are medians over the second half of a run.
"""
import glob
import json
import os
import statistics
import sys

run_dir, level, out_path = sys.argv[1].replace(os.sep, '/'), float(sys.argv[2]), sys.argv[3]
LEVELS = sorted({8.0, 12.0, 16.0, level})
runs = []
for path in sorted(glob.glob(run_dir+'/**/log.jsonl', recursive=True)):
    path = path.replace(os.sep, '/')
    folder = os.path.dirname(path)
    if not os.path.exists(folder+'/info.json'):
        continue
    rows = [json.loads(line) for line in open(path)]
    info = json.load(open(folder+'/info.json'))
    cfg = info['config']
    if len(rows) < 20:
        continue
    late = rows[len(rows)//2:]
    hit = {l: next((r for r in rows if r['level_mean'] >= l), None) for l in LEVELS}
    runs.append(dict(
        run=folder.replace(run_dir+'/', ''), scan=bool(cfg.get('env', {}).get('scan')), mode=info['mode'], nodes=info['nodes'],
        worlds_per_node=cfg['nworld'], sync_every=cfg.get('sync_every', 1), seed=cfg['seed'], host=info['workers'][0]['host'],
        gpu=info['workers'][0].get('gpu'), gpu_used_gib=max(w.get('gpu_used_gib', 0) for w in info['workers']),
        updates_run=len(rows), final_level=round(rows[-1]['level_mean'], 2), max_level=round(max(r['level_mean'] for r in rows), 2),
        nonfinite=sum(r.get('ep_nonfinite', 0) for r in rows),
        updates_to={str(l): hit[l]['update'] if hit[l] else None for l in LEVELS},
        minutes_to={str(l): hit[l]['minutes'] if hit[l] else None for l in LEVELS},
        wall_s=round(statistics.median(r['wall_s'] for r in late), 3),
        rollout_s=round(statistics.median(max(r['rollout_s']) for r in late), 3),
        update_s=round(statistics.median(r['update_inner_s'] for r in late), 3),
        sync_s=round(statistics.mean(r['sync_s'] for r in late), 3),
        tps=round(statistics.median(r['tps'] for r in late))))
groups = {}
for r in runs:
    groups.setdefault((r['scan'], r['nodes'], r['worlds_per_node'], r['sync_every'], r['mode']), []).append(r)
summary = []
key = str(level)
for (scan, nodes, per_node, every, mode), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
    done = [r for r in rs if r['minutes_to'][key] is not None]
    row = dict(scan=scan, nodes=nodes, worlds_per_node=per_node, sync_every=every, mode=mode, runs=len(rs), reached=len(done),
               wall_s=round(statistics.median(r['wall_s'] for r in rs), 3), rollout_s=round(statistics.median(r['rollout_s'] for r in rs), 3),
               update_s=round(statistics.median(r['update_s'] for r in rs), 3), sync_s=round(statistics.median(r['sync_s'] for r in rs), 3),
               gpu_used_gib=max(r['gpu_used_gib'] for r in rs))
    if done:
        row.update(minutes=sorted(round(r['minutes_to'][key], 2) for r in done), updates=sorted(r['updates_to'][key] for r in done))
    if len(done) == len(rs):
        row.update(minutes_median=round(statistics.median(r['minutes_to'][key] for r in rs), 2), updates_median=statistics.median(r['updates_to'][key] for r in rs))
    summary.append(row)
    print(json.dumps(row))
json.dump(dict(level=level, summary=summary, runs=runs), open(out_path, 'w'), indent=1)
