"""RunPod cluster control: three single-GPU pods on the private pod network, with a spending deadline.

RunPod REST v2 (https://api.runpod.io/v2), key RUNPOD_API_KEY from ../.env (never printed). Limits and placement rules come from
runpod/budget.json (copy budget.example.json and fill it in); the state (volume, pods, deadline) is kept in .state/cluster.json.
The SSH key pair of the experiment is .state/ssh/id_ed25519(.pub): make it once with
  ssh-keygen -t ed25519 -N "" -f .state/ssh/id_ed25519

  volume-create     10 GB network volume in the configured data center (mounted at /workspace on every pod)
  up                creates exactly `machines` pods, one at a time, GPU types in the configured order (a later pod falls back to the
                    next type only when the preferred one has no capacity); refuses when the account already has pods or the state
                    already lists pods. Waits for RUNNING, then starts the in-pod deadline watchdog on each pod through the exec API.
  status            pod status, SSH endpoint, private address, hourly cost, seconds to the deadline
  exec I CMD...     one command on pod I through the exec API (sh -c, 25 s limit)
  ssh-config        writes .state/ssh/config (hosts node0..) for ssh/scp with the experiment key
  down              deletes every pod of the state and checks that the account has no pods left
  volume-delete     deletes the network volume
  billing           billing records of the pods and the volume (hour buckets) and the account balance
  watchdog          local guard: sleeps to the deadline, then runs `down` (run it in the background on this PC)
"""
import json, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
C = ROOT/'.state'
STATE = C/'cluster.json'
BUDGET = json.loads((ROOT/'runpod/budget.json').read_text(encoding='utf-8'))
API = 'https://api.runpod.io/v2'


def key():
    for line in (ROOT/'.env').read_text(encoding='utf-8').splitlines():
        if line.startswith('RUNPOD_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise SystemExit('RUNPOD_API_KEY missing in .env')


def call(method, path, body=None, ok=(200, 201, 202, 204)):
    req = urllib.request.Request(API+path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer '+key(), 'Content-Type': 'application/json', 'User-Agent': 'ray-experiment-cli'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        raw = e.read().decode('utf-8', 'replace')
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else dict(pods=[])


def save(s):
    C.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1))


def account_pods():
    code, d = call('GET', '/pods')
    assert code == 200, (code, d)
    return d['pods']


def pod_exec(pid, command, timeout=25):
    return call('POST', f'/pods/{pid}/exec', dict(command=['sh', '-c', command], timeoutSeconds=timeout))


def log(event, **kw):
    row = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S%z'), event=event, **kw)
    with open(C/'cluster-events.jsonl', 'a') as f:
        f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def up():
    s = state()
    assert BUDGET['hardCapUsd'] > 0 and BUDGET['maxClusterHours'] > 0, 'fill in runpod/budget.json first'
    # exactly one set of machines per experiment: a rerun only fills the machines that could not be created yet
    assert {p['id'] for p in account_pods()} == {p['id'] for p in s['pods']}, 'the account has pods outside this state'
    retries = int(sys.argv[2]) if len(sys.argv) > 2 else 0  # extra attempts per GPU type, 20 s apart (capacity comes and goes)
    pub = (C/'ssh/id_ed25519.pub').read_text().strip()
    order = list(BUDGET['gpuOrder'])
    for i in range(len(s['pods']), BUDGET['machines']):
        made, tries = None, 0
        while order and made is None:
            g = order[0]
            assert g['usdPerHour'] <= BUDGET['maxPodUsdPerHour']
            # without a volume the first pod may land in any allowed data center; the others follow it
            if s['pods']:
                dcs = [next(p['dataCenter'] for p in s['pods'] if p.get('dataCenter'))]
            else:
                dcs = s.get('dataCenters') or [BUDGET['dataCenter']]
            body = dict(name=f'ray-node-{i}', image=BUDGET['image'], cloud='SECURE', dataCenterIds=dcs,
                        gpu=dict(id=g['id'], count=1), disk=BUDGET['containerDiskGb'], ports=['22/tcp'], globalNetworking=True, env=dict(PUBLIC_KEY=pub))
            volume = s.get('volume')
            if volume and not volume.get('deleted'):
                body['mounts'] = dict(network=[dict(volumeId=volume['id'], path='/workspace')])
            code, d = call('POST', '/pods', body)
            if code in (200, 201) and isinstance(d, dict) and d.get('id'):
                made = dict(index=i, id=d['id'], gpu=g['id'], listUsdPerHour=g['usdPerHour'], cost=d.get('cost'), created=time.time())
                for _ in range(10):  # the data center of the new pod pins the rest of the cluster
                    made['dataCenter'] = d.get('dataCenterId') or (call('GET', f"/pods/{d['id']}")[1] or {}).get('dataCenterId')
                    if made['dataCenter']:
                        break
                    time.sleep(3)
                s['pods'].append(made); save(s)
                log('pod-created', index=i, id=d['id'], gpu=g['id'], cost=d.get('cost'), status=d.get('status'), dataCenter=made.get('dataCenter'))
            else:
                log('pod-create-failed', index=i, gpu=g['id'], code=code, detail=str(d)[:400], attempt=tries)
                tries += 1
                if tries > retries:
                    order.pop(0); tries = 0  # no capacity (or refused): the remaining machines use the next type
                else:
                    time.sleep(20)
        assert made, 'no GPU type left: delete what exists with `down`'
    rate = sum(p['cost'] or p['listUsdPerHour'] for p in s['pods'])
    hours = min(BUDGET['maxClusterHours'], BUDGET['hardCapUsd']/rate)
    s['usdPerHour'], s['deadline'] = rate, min(p['created'] for p in s['pods'])+hours*3600
    save(s); log('deadline', usdPerHour=rate, hours=round(hours, 2), deadline=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(s['deadline'])))
    wait_running(s)
    for p in s['pods']:
        left = int(s['deadline']-time.time())
        cmd = (f"setsid nohup sh -c 'sleep {left}; runpodctl pod delete $RUNPOD_POD_ID || runpodctl remove pod $RUNPOD_POD_ID' "
               ">/tmp/deadline-watchdog.log 2>&1 & echo started")
        code, d = pod_exec(p['id'], cmd)
        log('pod-watchdog', index=p['index'], code=code, out=str(d)[:200])


def wait_running(s, limit=900):
    t0 = time.time()
    while time.time()-t0 < limit:
        sts = []
        for p in s['pods']:
            code, d = call('GET', f"/pods/{p['id']}")
            sts.append(d.get('status') if isinstance(d, dict) else code)
            if isinstance(d, dict) and d.get('status') == 'RUNNING' and (d.get('ssh') or {}).get('direct'):
                p['ssh'] = d['ssh']['direct']; p['net'] = d.get('globalNetworking'); p['cost'] = d.get('cost', p.get('cost')); p['dataCenter'] = d.get('dataCenterId')
        save(s)
        if all(p.get('ssh') for p in s['pods']):
            log('all-running', seconds=round(time.time()-t0)); return
        print(json.dumps(dict(waiting=sts, seconds=round(time.time()-t0))), flush=True)
        time.sleep(15)
    log('not-all-running', statuses=sts)


def status():
    s = state()
    for p in s['pods']:
        code, d = call('GET', f"/pods/{p['id']}")
        if isinstance(d, dict):
            print(json.dumps(dict(index=p['index'], id=p['id'], gpu=p['gpu'], status=d.get('status'), cost=d.get('cost'), ssh=(d.get('ssh') or {}).get('direct'),
                                  net=d.get('globalNetworking'), dc=d.get('dataCenterId'))))
        else:
            print(json.dumps(dict(index=p['index'], id=p['id'], code=code, detail=str(d)[:200])))
    if s.get('deadline'):
        print(json.dumps(dict(usdPerHour=s['usdPerHour'], secondsToDeadline=round(s['deadline']-time.time()),
                              spentEstimateUsd=round(sum((time.time()-p['created'])/3600*(p['cost'] or p['listUsdPerHour']) for p in s['pods']), 3))))


def ssh_config():
    s = state()
    lines = []
    for p in s['pods']:
        lines += [f"Host node{p['index']}", f"  HostName {p['ssh']['host']}", f"  Port {p['ssh']['port']}", '  User root',
                  f"  IdentityFile {(C/'ssh/id_ed25519').as_posix()}", '  IdentitiesOnly yes', '  StrictHostKeyChecking accept-new',
                  f"  UserKnownHostsFile {(C/'ssh/known_hosts').as_posix()}", '  ServerAliveInterval 30', '  ConnectTimeout 20', '']
    (C/'ssh/config').write_text('\n'.join(lines))
    print((C/'ssh/config').as_posix())


def down():
    s = state()
    for p in s['pods']:
        if p.get('deleted'):
            continue
        code, d = call('DELETE', f"/pods/{p['id']}")
        if code in (200, 204, 404):
            p['deleted'] = time.time()
        log('pod-delete', index=p['index'], id=p['id'], code=code, detail=str(d)[:200] if d else None)
        save(s)
    time.sleep(5)
    left = [dict(id=p['id'], name=p.get('name'), status=p.get('status')) for p in account_pods()]
    log('account-pods-after-down', count=len(left), pods=left)
    return len(left)


def main():
    cmd = sys.argv[1]
    if cmd == 'volume-create':
        s = state()
        assert not s.get('volume')
        code, d = call('POST', '/network-volumes', dict(name='ray-quadruped-vision', dataCenter=BUDGET['dataCenter'], size=BUDGET['networkVolumeGb']))
        assert code in (200, 201), (code, d)
        s['volume'] = dict(id=d['id'], dataCenter=d.get('dataCenter'), size=d.get('size'), created=time.time()); save(s)
        log('volume-created', **s['volume'])
    elif cmd == 'up':
        up()
    elif cmd == 'status':
        status()
    elif cmd == 'exec':
        code, d = pod_exec(state()['pods'][int(sys.argv[2])]['id'], ' '.join(sys.argv[3:]))
        print(json.dumps(dict(code=code, result=d))[:4000])
    elif cmd == 'ssh-config':
        ssh_config()
    elif cmd == 'down':
        sys.exit(1 if down() else 0)
    elif cmd == 'volume-delete':
        s = state()
        code, d = call('DELETE', f"/network-volumes/{s['volume']['id']}")
        log('volume-delete', code=code, detail=str(d)[:200] if d else None)
        if code in (200, 204, 404):
            s['volume']['deleted'] = time.time(); save(s)
    elif cmd == 'billing':
        s = state()
        out = {}
        for name, path in (('pods', '/billing/pods?bucketSize=hour&lastN=48'), ('volumes', '/billing/network-volumes?bucketSize=hour&lastN=48')):
            code, d = call('GET', path)
            out[name] = d if code == 200 else dict(code=code, detail=str(d)[:300])
        (C/'billing.json').write_text(json.dumps(out, indent=1))
        ids = {p['id'] for p in s['pods']}
        def rows(d):
            return d if isinstance(d, list) else next((v for v in d.values() if isinstance(v, list)), []) if isinstance(d, dict) else []
        pods = [r for r in rows(out['pods']) if r.get('podId') in ids]
        print(json.dumps(dict(podRecords=len(pods), podTotalUsd=round(sum(float(r.get('amount') or r.get('total') or r.get('totalAmount') or 0) for r in pods), 4),
                              sample=pods[:1], volumeSample=rows(out['volumes'])[:1], meta={k: v for k, v in out['pods'].items() if not isinstance(v, list)} if isinstance(out['pods'], dict) else None))[:3000])
    elif cmd == 'watchdog':
        s = state()
        while time.time() < s['deadline']:
            time.sleep(min(60, max(1, s['deadline']-time.time())))
            s = state()
            if s['pods'] and all(p.get('deleted') for p in s['pods']):
                return
        log('local-watchdog-fired'); down()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
