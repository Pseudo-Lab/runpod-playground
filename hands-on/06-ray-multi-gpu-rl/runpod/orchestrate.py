"""Runs the phases of the rerun with the height scan on the three pods (plans: ../ray-warp-ppo/plans/vision/).

Order: check, solo-a (every node alone, at the same time), join round 1, join round 2, solo-b, join round 3. After solo-a the
registered rule decides whether the J4 arm (3 x 16,384 worlds) runs in every join round: it does if the median updates to the
finish line with 16,384 worlds are at most 0.9 times those with 4,096 worlds (a run that did not arrive counts as its limit).

Every remote run is started detached and watched over short SSH calls. Logs (no checkpoints) are pulled to
.state/runs/ after every phase. The pods are not deleted here.

Usage: python runpod/orchestrate.py [FIRST_PHASE [LAST_PHASE]]     phases: check solo-a join1 join2 solo-b join3
"""
import json, statistics, subprocess, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
C = ROOT/'.state'
LOCAL = ROOT/'.state/runs'
SSH = ['ssh', '-F', (C/'ssh/config').as_posix()]
LINE, LIMIT = 20, {1024: 3000, 4096: 2000, 16384: 1500}
PHASES = ['check', 'solo-a', 'join1', 'join2', 'solo-b', 'join3']


def say(*a):
    line = time.strftime('%Y-%m-%d %H:%M:%S ')+' '.join(str(x) for x in a)
    print(line, flush=True)
    with open(C/'orchestrate.log', 'a') as f:
        f.write(line+'\n')


def sh(i, command, timeout=120):
    for attempt in range(5):
        try:
            r = subprocess.run(SSH+[f'node{i}', command], capture_output=True, text=True, timeout=timeout)
            if r.returncode != 255:  # 255: the SSH connection itself failed
                return r.returncode, r.stdout+r.stderr
        except subprocess.TimeoutExpired:
            pass
        time.sleep(10)
    return 255, 'ssh failed five times'


def run_plan(i, plan):
    """Start train.py with a plan on node i, wait until its process is gone."""
    name = plan.replace('.json', '')
    seen = 'train.py /root/plans/[o]'+plan[1:]  # the bracket keeps pgrep from matching the shell that runs this very command
    # the launcher is a script on the node, so the launching shell's own command line never matches the pgrep guard;
    # the guard makes a repeated launch (after an SSH hiccup) harmless
    code, out = sh(i, f'sh /root/launch.sh {plan}')
    say('started', f'node{i}', plan, 'exit', code, out.strip()[-80:])
    t0 = time.time()
    while True:
        time.sleep(20)
        code, out = sh(i, f'pgrep -f "{seen}" >/dev/null && echo running || echo gone')
        if 'gone' in out:
            break
        if code == 255:
            say('cannot reach', f'node{i}', 'while', plan)
    code, out = sh(i, f'tail -c 600 /workspace/q/v/out/{name}.out')
    say('finished', f'node{i}', plan, 'minutes', round((time.time()-t0)/60, 1), '|', ' '.join(out.split())[-300:])


LAUNCHER = """cat > /root/launch.sh <<'LAUNCH'
P="$1"; N="${P%.json}"
if pgrep -f "train.py /root/plans/$P" >/dev/null; then echo already-running; exit 0; fi
cd /root/pkg; mkdir -p /workspace/q/v/out
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nohup python train.py /root/plans/$P > /workspace/q/v/out/$N.out 2>&1 < /dev/null &
sleep 3
pgrep -f "train.py /root/plans/$P" | head -1
LAUNCH
echo launcher-written"""


def pull():
    LOCAL.mkdir(parents=True, exist_ok=True)
    for i in range(3):  # no shared volume: every node keeps its own runs
        p1 = subprocess.Popen(SSH+[f'node{i}', "mkdir -p /workspace/q/v && tar czf - -C /workspace/q --exclude='*.pt' v"], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p1.stdout, mode='r|gz') as tar:
            tar.extractall(LOCAL)
        p1.wait()
        say('pulled logs', f'node{i}', 'ssh exit', p1.returncode)


def decide_j4():
    def median_updates(n):
        got = []
        for node in range(3):
            d = LOCAL/f'v/solo-a-node{node}/W{n}'
            for log in d.glob('seed*/log.jsonl'):
                rows = [json.loads(line) for line in open(log)]
                hit = next((r['update'] for r in rows if r['level_mean'] >= LINE), None)
                got.append(hit if hit else LIMIT[n])
        return statistics.median(got) if len(got) == 3 else None, got
    u4, u16 = median_updates(4096), median_updates(16384)
    run = bool(u4[0] and u16[0] and u16[0] <= 0.9*u4[0])
    decision = dict(rule='run J4 if median updates with 16,384 worlds <= 0.9 x median updates with 4,096 worlds', updates_4096=u4[1], updates_16384=u16[1],
                    median_4096=u4[0], median_16384=u16[0], run_j4=run, t=time.strftime('%Y-%m-%d %H:%M:%S'))
    (C/'j4-decision.json').write_text(json.dumps(decision, indent=1))
    say('J4 decision', json.dumps(decision))
    return run


def solo(letter):
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda i: run_plan(i, f'oss-ray-warp-ppo-vision-solo-{letter}-node{i}.json'), range(3)))


def join(r):
    run_plan(0, f'oss-ray-warp-ppo-vision-join-r{r}.json')
    j4 = C/'j4-decision.json'
    if j4.exists() and json.loads(j4.read_text())['run_j4']:
        run_plan(0, f'oss-ray-warp-ppo-vision-join4-r{r}.json')


def main():
    first = sys.argv[1] if len(sys.argv) > 1 else 'check'
    last = sys.argv[2] if len(sys.argv) > 2 else PHASES[-1]
    for i in range(3):
        say('launcher', f'node{i}', sh(i, LAUNCHER)[1].strip()[-40:])
    for phase in PHASES[PHASES.index(first):PHASES.index(last)+1]:
        say('phase', phase)
        if phase == 'check':
            run_plan(0, 'oss-ray-warp-ppo-vision-check.json')
        elif phase.startswith('solo'):
            solo(phase[-1])
        else:
            join(int(phase[-1]))
        pull()
        if phase == 'solo-a':
            decide_j4()
    say('phases done', first, 'to', last)


if __name__ == '__main__':
    main()
