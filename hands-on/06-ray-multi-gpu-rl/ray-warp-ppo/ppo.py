"""Minimal PPO pieces (PyTorch): actor-critic, GAE, the clipped loss and the KL-adaptive learning rate.

Settings follow the public rsl_rl defaults used with legged_gym (Rudin et al. 2021).
"""
import math

import torch
from torch import nn

DEFAULTS = dict(horizon=24, epochs=5, minibatches=4, gamma=0.99, lam=0.95, clip=0.2, value_coef=1.0, entropy_coef=0.01,
                lr=1e-3, lr_min=1e-5, lr_max=1e-2, desired_kl=0.01, max_grad_norm=1.0, hidden=(512, 256, 128), init_std=1.0)


def mlp(inputs, hidden, outputs):
    layers, last = [], inputs
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ELU()]
        last = h
    return nn.Sequential(*layers, nn.Linear(last, outputs))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(512, 256, 128), init_std=1.0):
        super().__init__()
        self.actor, self.critic = mlp(obs_dim, hidden, act_dim), mlp(obs_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        mean, std = self.actor(obs), self.log_std.exp()
        action = mean if deterministic else mean+std*torch.randn_like(mean)
        logp = torch.distributions.Normal(mean, std).log_prob(action).sum(-1)
        return action, logp, self.critic(obs).squeeze(-1), mean, std.expand_as(mean)

    def evaluate(self, obs, action):
        mean, std = self.actor(obs), self.log_std.exp().expand(obs.shape[0], -1)
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(action).sum(-1), self.critic(obs).squeeze(-1), dist.entropy().sum(-1), mean, std


def gae(rewards, values, last_value, dones, gamma, lam):
    """Generalized advantage estimation over (T, N) tensors. dones marks the last step of an episode."""
    advantage, running = torch.zeros_like(rewards), torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        alive = 1.-dones[t].float()
        delta = rewards[t]+gamma*(last_value if t == rewards.shape[0]-1 else values[t+1])*alive-values[t]
        running = delta+gamma*lam*alive*running
        advantage[t] = running
    return advantage, advantage+values


def loss_and_kl(model, batch, idx, adv_mean, adv_std, cfg):
    """PPO loss of one minibatch and the KL divergence from the policy that collected it."""
    advantage = (batch['advantage'][idx]-adv_mean)/(adv_std+1e-8)
    logp, value, entropy, mean, std = model.evaluate(batch['obs'][idx], batch['action'][idx])
    old_mean, old_std = batch['mean'][idx], batch['std'][idx]
    with torch.no_grad():
        kl = (torch.log(std/old_std)+(old_std**2+(old_mean-mean)**2)/(2*std**2)-.5).sum(-1).mean()
    ratio = (logp-batch['logp'][idx]).exp()
    surrogate = -torch.minimum(ratio*advantage, ratio.clamp(1-cfg['clip'], 1+cfg['clip'])*advantage).mean()
    old_value, returns = batch['value'][idx], batch['returns'][idx]
    clipped = old_value+(value-old_value).clamp(-cfg['clip'], cfg['clip'])
    value_loss = torch.maximum((value-returns)**2, (clipped-returns)**2).mean()
    return surrogate+cfg['value_coef']*value_loss-cfg['entropy_coef']*entropy.mean(), kl


def adapt_lr(lr, kl, cfg):
    if kl > 2*cfg['desired_kl']:
        return max(cfg['lr_min'], lr/1.5)
    if 0 < kl < cfg['desired_kl']/2:
        return min(cfg['lr_max'], lr*1.5)
    return lr
