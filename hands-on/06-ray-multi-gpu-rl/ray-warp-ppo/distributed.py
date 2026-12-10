"""Distributed PPO over GPU nodes: one worker per GPU, one coordinator.

A worker owns a batched environment (thousands of MuJoCo Warp worlds on its GPU), a copy of the policy and the
rollout it collected last. The coordinator keeps the reference weights on the CPU and joins K workers in one of
two ways:

  avg   every worker runs the whole PPO update on its own rollout with its own Adam, then the coordinator
        averages the K weight vectors. One exchange of the weights per update. With K = 1 this is plain PPO.
        With "sync_every": n in the config the weights are averaged only after every n-th update; in between
        every worker goes on from its own weights.
  grad  the coordinator owns the weights and Adam. For every minibatch step each worker returns the gradient of
        its local minibatch and the coordinator applies the mean: PPO with a K times larger minibatch.
        epochs x minibatches exchanges of weights and gradients per update.

Observation statistics (count, mean, sum of squared deviations) are merged exactly over all workers after every
update, so every worker normalizes with the same numbers.

The workers are plain Python objects. train.py runs them as Ray actors (one per node) or in-process.
"""
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch


class Worker:
    def __init__(self, cfg, rank, root=None):
        if root:  # Ray starts the actor in a fresh process on another node: make the package importable there
            sys.path.insert(0, str(root))
        import ppo
        from quadruped_env import QuadrupedEnv
        self.ppo, self.cfg, self.rank = ppo, {**cfg, 'ppo': {**ppo.DEFAULTS, **cfg.get('ppo', {})}}, rank
        self.p = p = self.cfg['ppo']
        self.dev = dev = cfg.get('device', 'cuda:0')
        seed = cfg['seed']+1000*rank
        torch.manual_seed(seed)
        t0 = time.time()
        self.env = QuadrupedEnv(cfg.get('env'), cfg['nworld'], seed=seed, device=dev)
        self.model = ppo.ActorCritic(self.env.obs_dim, self.env.act_dim, p['hidden'], p['init_std']).to(dev)
        self.lr = p['lr']
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # avg mode only
        self.obs = self.env.observe().clone()
        self.batch = None
        self.init_s = time.time()-t0

    def _sync(self):
        if self.dev.startswith('cuda'):
            torch.cuda.synchronize()

    def info(self):
        out = dict(rank=self.rank, host=socket.gethostname(), device=self.dev, obs_dim=self.env.obs_dim, act_dim=self.env.act_dim,
                   init_s=round(self.init_s, 1), nworld=self.env.n)
        if self.dev.startswith('cuda'):
            free, total = torch.cuda.mem_get_info()
            out.update(gpu=torch.cuda.get_device_name(0), gpu_used_gib=round((total-free)/2**30, 2), gpu_total_gib=round(total/2**30, 2))
        return out

    def echo(self, payload):
        return payload

    def _moments(self, x):
        x = x.double()
        mean = x.mean(0)
        return dict(count=float(x.shape[0]), mean=mean.cpu().numpy(), m2=((x-mean)**2).sum(0).cpu().numpy())

    def init_moments(self):
        return self._moments(self.obs)

    def _load(self, weights, rms):
        if weights is not None:
            torch.nn.utils.vector_to_parameters(torch.as_tensor(weights, device=self.dev), self.model.parameters())
        if rms is not None:
            self.mean = torch.as_tensor(rms['mean'], device=self.dev)
            self.rstd = torch.sqrt(torch.as_tensor(rms['m2'], device=self.dev)/max(rms['count'], 1.)+1e-8)

    def _weights(self):
        return torch.nn.utils.parameters_to_vector(self.model.parameters()).detach().cpu().numpy()

    def _normalize(self, x):
        return ((x.double()-self.mean)/self.rstd).clamp(-10, 10).float()

    def rollout(self, weights, rms):
        """Collect `horizon` control steps in every world with the given weights and observation statistics."""
        self._load(weights, rms)
        p, env, model, T = self.p, self.env, self.model, self.p['horizon']
        buf = {k: [] for k in ('raw', 'obs', 'action', 'logp', 'value', 'mean', 'std', 'reward', 'done')}
        obs, reward_sum = self.obs, 0.
        t0 = time.time()
        for _ in range(T):
            nobs = self._normalize(obs)
            action, logp, value, mean, std = model.act(nobs)
            o, r, terminated, timeout = env.step(action)
            reward_sum = reward_sum+r.sum()
            r = r+p['gamma']*value*timeout  # an episode cut by the clock is not a failure: bootstrap from the value
            for k, v in (('raw', obs), ('obs', nobs), ('action', action), ('logp', logp), ('value', value), ('mean', mean), ('std', std),
                         ('reward', r), ('done', terminated | timeout)):
                buf[k].append(v)
            obs = o.clone()
        with torch.no_grad():
            last_value = model.critic(self._normalize(obs)).squeeze(-1)
        self._sync()
        rollout_s = time.time()-t0
        self.obs = obs
        values = torch.stack(buf['value'])
        advantage, returns = self.ppo.gae(torch.stack(buf['reward']), values, last_value, torch.stack(buf['done']), p['gamma'], p['lam'])
        self.batch = dict(advantage=advantage.flatten(), returns=returns.flatten(),
                          **{k: torch.stack(buf[k]).flatten(0, 1) for k in ('obs', 'action', 'logp', 'value', 'mean', 'std')})
        a = self.batch['advantage'].double()
        return dict(rank=self.rank, rollout_s=rollout_s, transitions=env.n*T, reward_sum=float(reward_sum),
                    level_sum=float(env.level.sum()), level_max=int(env.level.max()),
                    adv=dict(count=float(a.numel()), sum=float(a.sum()), sumsq=float((a*a).sum())),
                    moments=self._moments(torch.stack(buf['raw']).flatten(0, 1)), totals=env.pop_totals())

    def steps_per_epoch(self):
        return self.p['minibatches']

    def _minibatches(self):
        size = -(-len(self.batch['logp'])//self.p['minibatches'])
        return list(torch.randperm(len(self.batch['logp']), device=self.dev).split(size))

    def weights_now(self):
        return self._weights()

    def round_avg(self, weights, rms, pull=True):
        """avg mode: a rollout, then the full local PPO update. Returns the new weights if pull is set.

        weights None: go on from this worker's own weights (between two averaging points)."""
        out = self.rollout(weights, rms)
        t0 = time.time()
        p, model, b = self.p, self.model, self.batch
        mean, std = b['advantage'].mean(), b['advantage'].std()
        for _ in range(p['epochs']):
            for idx in self._minibatches():
                loss, kl = self.ppo.loss_and_kl(model, b, idx, mean, std, p)
                if not torch.isfinite(loss):
                    raise FloatingPointError('non-finite PPO loss')
                self.lr = self.ppo.adapt_lr(self.lr, float(kl), p)
                for g in self.opt.param_groups:
                    g['lr'] = self.lr
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), p['max_grad_norm'])
                self.opt.step()
        self._sync()
        out.update(update_s=time.time()-t0, loss=float(loss.detach()), kl=float(kl), lr=self.lr)
        if pull:
            out['weights'] = self._weights()
        return out

    def grad(self, weights, adv_mean, adv_std, new_epoch):
        """grad mode: gradient of the PPO loss on the next local minibatch (the coordinator clips the mean)."""
        t0 = time.time()
        self._load(weights, None)
        if new_epoch:
            self.order, self.cursor = self._minibatches(), 0
        idx = self.order[self.cursor]
        self.cursor += 1
        loss, kl = self.ppo.loss_and_kl(self.model, self.batch, idx, adv_mean, adv_std, self.p)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite PPO loss')
        self.model.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.cat([q.grad.flatten() for q in self.model.parameters()]).cpu().numpy()
        return dict(grad=g, n=int(len(idx)), loss=float(loss.detach()), kl=float(kl), grad_s=time.time()-t0)


def merge_moments(a, b):
    """Exact merge of two (count, mean, sum of squared deviations) summaries."""
    if a is None:
        return dict(count=b['count'], mean=b['mean'].copy(), m2=b['m2'].copy())
    delta, total = b['mean']-a['mean'], a['count']+b['count']
    return dict(count=total, mean=a['mean']+delta*b['count']/total, m2=a['m2']+b['m2']+delta**2*a['count']*b['count']/total)


class Coordinator:
    def __init__(self, cfg, call, K, mode, out):
        """call(method, *args) -> list of K results, one per worker in rank order."""
        import ppo
        self.cfg, self.p, self.call, self.K, self.mode, self.out = cfg, {**ppo.DEFAULTS, **cfg.get('ppo', {})}, call, K, mode, Path(out)
        self.ppo = ppo
        self.out.mkdir(parents=True, exist_ok=True)
        self.infos = call('info')
        torch.manual_seed(cfg['seed'])
        self.model = ppo.ActorCritic(self.infos[0]['obs_dim'], self.infos[0]['act_dim'], self.p['hidden'], self.p['init_std'])  # CPU reference weights
        self.lr = self.p['lr']
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # grad mode only
        self.rms = None
        for m in call('init_moments'):
            self.rms = merge_moments(self.rms, m)
        self.steps = call('steps_per_epoch')[0]
        self.transitions = self.update = 0
        if cfg.get('init'):  # start from a checkpoint (weights and observation statistics, fresh optimizer)
            state = torch.load(cfg['init'], map_location='cpu', weights_only=False)
            self.model.load_state_dict(state['model'])
            self.rms = state['normalizer']

    def weights(self):
        return torch.nn.utils.parameters_to_vector(self.model.parameters()).detach().numpy().copy()

    def save(self, name):
        torch.save(dict(model=self.model.state_dict(), normalizer=self.rms, transitions=self.transitions, config=self.cfg,
                        sync=dict(mode=self.mode, nodes=self.K)), self.out/name)

    def run(self, minutes=None, updates=None, until_level=None):
        """Train until the time limit, the update limit or, if given, until the mean terrain level reaches until_level."""
        cfg, p, K, call = self.cfg, self.p, self.K, self.call
        every = cfg.get('sync_every', 1)  # avg mode: average the weights after every n-th update
        log = open(self.out/'log.jsonl', 'a')
        (self.out/'info.json').write_text(json.dumps(dict(mode=self.mode, nodes=K, workers=self.infos, config=cfg), indent=1))
        t_start = time.time()
        while (minutes is None or time.time()-t_start < minutes*60) and (updates is None or self.update < updates):
            t0 = time.time()
            w, rms = self.weights(), self.rms
            if self.mode == 'avg':
                push, pull = self.update % every == 0, (self.update+1) % every == 0
                res = call('round_avg', w if push else None, rms, pull)
                if pull:
                    new = np.mean([r.pop('weights') for r in res], 0)
                    torch.nn.utils.vector_to_parameters(torch.as_tensor(new), self.model.parameters())
                loss, kl, lr = (float(np.mean([r[k] for r in res])) for k in ('loss', 'kl', 'lr'))
                inner_update = max(r['update_s'] for r in res)
                exchanges, megabytes = int(pull), (push+pull)*K*w.nbytes/1e6
            else:
                res = call('rollout', w, rms)
                count = sum(r['adv']['count'] for r in res)
                mean = sum(r['adv']['sum'] for r in res)/count
                std = max(sum(r['adv']['sumsq'] for r in res)/count-mean*mean, 0.)**.5
                inner_update = 0.
                for _ in range(p['epochs']):
                    for s in range(self.steps):
                        gs = call('grad', self.weights(), mean, std, s == 0)
                        total = sum(g['n'] for g in gs)
                        flat = torch.as_tensor(sum(g['grad']*(g['n']/total) for g in gs))
                        loss, kl = (float(sum(g[k]*g['n'] for g in gs)/total) for k in ('loss', 'kl'))
                        self.lr = self.ppo.adapt_lr(self.lr, kl, p)
                        for group in self.opt.param_groups:
                            group['lr'] = self.lr
                        i = 0
                        for q in self.model.parameters():
                            q.grad = flat[i:i+q.numel()].view_as(q).clone()
                            i += q.numel()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), p['max_grad_norm'], error_if_nonfinite=True)
                        self.opt.step()
                        inner_update += max(g['grad_s'] for g in gs)
                lr = self.lr
                exchanges, megabytes = 1+p['epochs']*self.steps, (K*w.nbytes+2*K*w.nbytes*p['epochs']*self.steps)/1e6
            for r in res:
                self.rms = merge_moments(self.rms, r['moments'])
            wall = time.time()-t0
            n = sum(r['transitions'] for r in res)
            self.transitions += n
            self.update += 1
            inner_rollout = [round(r['rollout_s'], 3) for r in res]
            tot = {}
            for r in res:
                for k, v in r['totals'].items():
                    tot[k] = tot.get(k, 0.)+v
            row = dict(update=self.update, transitions=self.transitions, minutes=round((time.time()-t_start)/60, 3), wall_s=round(wall, 3),
                       rollout_s=inner_rollout, update_inner_s=round(inner_update, 3),
                       # wall time outside every worker's own rollout and update clocks: transfers and scheduling
                       sync_s=round(wall-max(inner_rollout)-inner_update, 3), exchanges=exchanges, exchange_mb=round(megabytes, 2),
                       tps=round(n/wall, 1), reward=sum(r['reward_sum'] for r in res)/n,
                       level_mean=sum(r['level_sum'] for r in res)/(K*cfg['nworld']), level_max=max(r['level_max'] for r in res),
                       std=float(self.model.log_std.detach().exp().mean()), lr=lr, loss=loss, kl=kl)
            if tot.get('episodes'):
                e = tot['episodes']
                row.update(episodes=int(e), ep_dist=tot['dist']/e, ep_fell=tot['fell']/e, ep_reached=tot['reached']/e, ep_nonfinite=int(tot['nonfinite']))
            log.write(json.dumps(row)+'\n')
            log.flush()
            if self.update % cfg.get('save_every', 50) == 0:
                self.save('latest.pt')
            if until_level is not None and row['level_mean'] >= until_level:
                break
        if self.mode == 'avg' and self.update % every:  # stopped between two averaging points: average once more
            new = np.mean(call('weights_now'), 0)
            torch.nn.utils.vector_to_parameters(torch.as_tensor(new), self.model.parameters())
        self.save('latest.pt')
        done = dict(done=True, mode=self.mode, nodes=K, updates=self.update, transitions=self.transitions, minutes=(time.time()-t_start)/60,
                    level_mean=row['level_mean'] if self.update else None)
        (self.out/'done.json').write_text(json.dumps(done))
        return done
