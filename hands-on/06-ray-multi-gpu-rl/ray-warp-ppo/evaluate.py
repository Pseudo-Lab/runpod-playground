"""Evaluate a checkpoint with the deterministic policy: one episode per world on every terrain level.

Usage: evaluate.py CHECKPOINT.pt OUT.json [NWORLD] [DEVICE] [LEVELS, for example 8,12,16]
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo  # noqa: E402
from quadruped_env import DEFAULTS, QuadrupedEnv  # noqa: E402


def main():
    state = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
    nworld = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    dev = sys.argv[4] if len(sys.argv) > 4 else 'cuda:0'
    cfg = state['config']
    p = {**ppo.DEFAULTS, **cfg.get('ppo', {})}
    env_cfg = {**DEFAULTS, **cfg.get('env', {}), 'curriculum': False}
    rms = state['normalizer']
    mean = torch.as_tensor(rms['mean'], device=dev)
    rstd = torch.sqrt(torch.as_tensor(rms['m2'], device=dev)/max(rms['count'], 1.)+1e-8)
    levels = range(env_cfg['levels'] if env_cfg['terrain'] == 'rough' else 1)
    if len(sys.argv) > 5:
        levels = [int(v) for v in sys.argv[5].split(',')]
    rows = []
    for level in levels:
        env = QuadrupedEnv({**env_cfg, 'start_level': level}, nworld, seed=11, device=dev)
        model = ppo.ActorCritic(env.obs_dim, env.act_dim, p['hidden'], p['init_std']).to(dev)
        model.load_state_dict(state['model'])
        obs = env.observe()
        finished = torch.zeros(nworld, dtype=torch.bool, device=dev)
        for _ in range(env.horizon):  # every world ends its first episode within one horizon
            start = env.start_x.clone()
            x_before = env.qpos[:, 0].clone()
            action = model.act(((obs.double()-mean)/rstd).clamp(-10, 10).float(), deterministic=True)[0]
            obs, _, terminated, timeout = env.step(action)
            done = (terminated | timeout) & ~finished
            if done.any():  # the position right before the reset is gone: use the last one seen (one control step earlier)
                dist = (x_before-start)[done]
                rows.append(dict(level=level, dist=dist.cpu(), fell=terminated[done].cpu()))
            finished |= done
        del env
    out = []
    for level in levels:
        dist = torch.cat([r['dist'] for r in rows if r['level'] == level])
        fell = torch.cat([r['fell'] for r in rows if r['level'] == level])
        goal = env_cfg['command_speed']*env_cfg['episode_s']
        out.append(dict(level=level, episodes=int(len(dist)), dist_mean=float(dist.mean()), fell=float(fell.float().mean()),
                        reached=float(((dist > env_cfg['up']*goal) & ~fell).float().mean())))
        print(json.dumps(out[-1]), flush=True)
    Path(sys.argv[2]).write_text(json.dumps(dict(checkpoint=sys.argv[1], transitions=state.get('transitions'), nworld=nworld, levels=out), indent=1))


if __name__ == '__main__':
    main()
