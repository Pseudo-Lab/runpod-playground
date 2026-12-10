"""Put the package (../ray-warp-ppo) on the three pods and join them with Ray.

  bundle            packs ray-warp-ppo/*.py and the plan files given after it into .state/bundle.tar.gz
                    (pkg/..., plans/...) and writes bundle-manifest.txt (sha256). Nothing else goes in.
  setup             copies the bundle to every node, installs the pinned packages, prints the versions, records the private addresses
  ray               starts Ray on the private addresses (head on node 0) and prints `ray status`
  push FILE...      copies plan files to /root/plans on node 0 .. 2
  sh I CMD          runs a shell command on node I over SSH
  all CMD           runs a shell command on every node

Only SSH (port 22) is used from this PC. Ray listens on the private pod network only.
"""
import hashlib, io, json, subprocess, sys, tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
C = ROOT/'.state'
PKG = ROOT/'ray-warp-ppo'
SSH = ['ssh', '-F', (C/'ssh/config').as_posix()]
NODES = (0, 1, 2)
PINS = 'mujoco==3.14.0 mujoco-warp==3.14.0 warp-lang==1.18.0 ray==2.60.0'
SETUP = f'''set -e
rm -rf /root/pkg /root/plans && tar xzf /root/bundle.tar.gz --no-same-owner -C /root
( pip install --no-cache-dir -q {PINS} 2>&1 || pip install --break-system-packages --no-cache-dir -q {PINS} 2>&1 ) | tail -3
python - <<'PY'
import torch, mujoco, warp, ray, numpy, sys
print('py', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'mujoco', mujoco.__version__, 'warp', warp.__version__, 'ray', ray.__version__, 'numpy', numpy.__version__)
PY
nproc; free -g | sed -n 2p; df -h /workspace | tail -1; hostname -I; ls /root/pkg /root/plans; mkdir -p /workspace/q
'''


def sh(i, command, timeout=900):
    r = subprocess.run(SSH+[f'node{i}', command], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout+r.stderr


def everywhere(command):
    with ThreadPoolExecutor(3) as ex:
        return list(ex.map(lambda i: sh(i, command), NODES))


def bundle(plans):
    out = C/'bundle.tar.gz'
    lines = []
    with tarfile.open(out, 'w:gz') as tar:
        for f in sorted(PKG.glob('*.py')):
            tar.add(f, arcname=f'pkg/{f.name}')
            lines.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()} *pkg/{f.name}')
        for p in plans:
            p = Path(p)
            tar.add(p, arcname=f'plans/{p.name}')
            lines.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()} *plans/{p.name}')
    (C/'bundle-manifest.txt').write_text('\n'.join(lines)+'\n')
    print(out.as_posix(), out.stat().st_size, 'bytes')
    print('\n'.join(lines))


def setup():
    def one(i):
        r = subprocess.run(['scp', '-F', (C/'ssh/config').as_posix(), (C/'bundle.tar.gz').as_posix(), f'node{i}:/root/bundle.tar.gz'], capture_output=True, text=True)
        if r.returncode:
            return r.returncode, r.stderr
        return sh(i, SETUP)
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, NODES))
    ips = []
    for i, (code, out) in enumerate(res):
        (C/f'setup-node{i}.log').write_text(out)
        print(f'--- node{i} exit {code}\n{out[-900:]}')
        ips.append(next((w for line in out.splitlines() for w in line.split() if w.startswith('10.')), None))
    (C/'private-ips.txt').write_text(' '.join(str(ip) for ip in ips))
    print('private', ips)
    return max(code for code, _ in res)


def ray():
    ips = (C/'private-ips.txt').read_text().split()
    common = '--disable-usage-stats --num-gpus=1 --num-cpus=8 --min-worker-port=10002 --max-worker-port=10999'
    print(sh(0, f'ray stop -f >/dev/null 2>&1; ray start --head --node-ip-address={ips[0]} --port=6379 --include-dashboard=false {common} 2>&1 | tail -4')[1])
    for i in (1, 2):
        print(sh(i, f'ray stop -f >/dev/null 2>&1; ray start --address={ips[0]}:6379 --node-ip-address={ips[i]} {common} 2>&1 | tail -4')[1])
    print(sh(0, 'sleep 5; ray status 2>&1 | tail -25')[1])


def main():
    cmd = sys.argv[1]
    if cmd == 'bundle':
        bundle(sys.argv[2:])
    elif cmd == 'setup':
        sys.exit(setup())
    elif cmd == 'ray':
        ray()
    elif cmd == 'push':
        for i in NODES:
            r = subprocess.run(['scp', '-F', (C/'ssh/config').as_posix(), *sys.argv[2:], f'node{i}:/root/plans/'], capture_output=True, text=True)
            print(f'node{i}', r.returncode, r.stderr.strip()[-200:])
    elif cmd == 'sh':
        code, out = sh(int(sys.argv[2]), ' '.join(sys.argv[3:]))
        print(out, end='')
        sys.exit(code)
    elif cmd == 'all':
        for i, (code, out) in enumerate(everywhere(' '.join(sys.argv[2:]))):
            print(f'--- node{i} exit {code}\n{out}', end='')
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
