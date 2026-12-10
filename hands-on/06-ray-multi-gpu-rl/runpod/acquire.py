"""Build the three-pod cluster when stock is short: every GPU type of runpod/budget.json gets `stockMinutes`, in the listed order
(the runs used RTX 3090, then RTX 4090, then RTX 5090), round after round until the time limit. The three pods are one GPU type in one Secure Cloud data center with the private pod network.

No network volume is used here. The first pod may land in any data center that offers
the private network (the create call is the stock test: listed stock was gone within a second in the first two rounds); the other
two are pinned to the data center of the first. A partial cluster that is not complete when the 5 minutes of its type end is
deleted (its cost counts) and the next type is tried.

Usage: python runpod/acquire.py MINUTES     exit 0: three pods running; exit 3: time limit, nothing left running
"""
import io, json, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runpod'))
_argv, sys.argv = sys.argv, ['x', 'status']
import cluster as tool  # noqa: E402
sys.argv = _argv
BUD = ROOT/'runpod/budget.json'
TOOL = str(ROOT/'runpod/cluster.py')


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def gql(q):
    req = urllib.request.Request('https://api.runpod.io/graphql', data=json.dumps(dict(query=q)).encode(),
                                 headers={'Authorization': 'Bearer '+tool.key(), 'Content-Type': 'application/json', 'User-Agent': 'ray-experiment-cli'})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=60).read())
    except Exception as e:
        return dict(error=repr(e)[:300])


def budget():
    return json.load(io.open(BUD, encoding='utf-8'))


def select(option, dcs):
    b = budget()
    b.update(dataCenter=None, gpuOrder=[dict(id=option['id'], usdPerHour=option['usdPerHour'])], maxPodUsdPerHour=option['maxUsdPerHour'],
             hardCapUsd=option['hardCapUsd'], maxClusterHours=option['maxClusterHours'])
    b['selectionLog'].append(dict(t=time.strftime('%Y-%m-%dT%H:%M:%S%z'), gpu=option['id'], dataCenters=len(dcs)))
    io.open(BUD, 'w', encoding='utf-8', newline=chr(10)).write(json.dumps(b, indent=1, ensure_ascii=False)+chr(10))


def run(*a):
    r = subprocess.run([sys.executable, TOOL, *a], capture_output=True, text=True)
    return r.returncode, (r.stdout+r.stderr)[-1500:]


def tail(text, n):
    return ' '.join(text[-n:].split())


def main():
    limit = float(sys.argv[1])*60
    b = budget()
    d = gql('query { dataCenters { id listed globalNetwork } }')
    dcs = [x['id'] for x in d['data']['dataCenters'] if x['listed'] and x['globalNetwork']]
    say('data centers with the private network', dcs)
    start, round_ = time.time(), 0
    while time.time()-start < limit:
        round_ += 1
        for option in b['gpuOptions']:
            t0, short = time.time(), option['id'].replace('NVIDIA GeForce ', '')
            say('try', short, 'round', round_)
            s = tool.state()
            s['dataCenters'] = dcs
            tool.save(s)
            select(option, dcs)
            tries = 0
            while time.time()-t0 < b['stockMinutes']*60:
                code, out = run('up')
                tries += 1
                s = tool.state()
                if s['pods'] or tries % 6 == 1:
                    say('up', short, 'exit', code, 'pods', len(s['pods']), [p.get('dataCenter') for p in s['pods']], tail(out, 140))
                if code == 0 and len(s['pods']) == 3 and all(p.get('ssh') for p in s['pods']):
                    say('cluster-ready', short, s['pods'][0].get('dataCenter'))
                    return 0
                time.sleep(12)
            s = tool.state()
            if s['pods']:
                if len(s['pods']) == 3:  # all three were created inside the window but are not running yet: wait for them
                    code, out = run('up')
                    s = tool.state()
                    if code == 0 and all(p.get('ssh') for p in s['pods']):
                        say('cluster-ready', short)
                        return 0
                code, out = run('down')
                say('down-partial', code, tail(out, 200))
                s = tool.state()
                s.setdefault('discarded', []).extend(s['pods'])
                s['pods'] = []
                s.pop('deadline', None)
                tool.save(s)
    say('time limit')
    return 3


if __name__ == '__main__':
    sys.exit(main())
