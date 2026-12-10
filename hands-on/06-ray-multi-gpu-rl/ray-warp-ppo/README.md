# ray-warp-ppo

Distributed PPO for legged robots on rented GPUs: every GPU node simulates thousands of MuJoCo Warp worlds, and Ray joins the nodes into one training run.

The code answers a practical question: when you rent three GPUs, should you join them into one run or use them for three separate runs?

## What is in here

| File | What it does |
|---|---|
| `quadruped_env.py` | A batched quadruped environment on MuJoCo Warp. One GPU, thousands of worlds, a shared height field with a terrain curriculum. |
| `ppo.py` | Actor-critic, GAE, the clipped PPO loss and the KL-adaptive learning rate. |
| `distributed.py` | The worker (one per GPU) and the coordinator, with two ways to join workers: weight averaging and gradient averaging. |
| `train.py` | Runs a plan of stages on a Ray cluster, or in-process on one GPU without Ray. |
| `evaluate.py` | Scores a checkpoint with the deterministic policy on every terrain level. |

## The robot and the task

The robot is a generic 12-joint quadruped built from boxes, capsules and spheres. It is not a model of any product. The feet, the knees and the trunk touch the ground through spheres, and the robot's parts do not collide with each other.

The task follows the public recipe of Rudin et al. 2021, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning" (legged_gym and rsl_rl):

- The policy sees body velocity, gravity direction, the command, joint positions and velocities, and its last action (48 numbers). It outputs 12 joint position targets at 50 Hz. Physics runs at 200 Hz.
- The reward tracks a forward speed and a heading, and penalizes vertical bouncing, body roll and pitch rates, torque and jerky actions. Long steps earn a small bonus.
- With `"env": {"scan": true}` the policy also sees the ground around the robot: the height of the trunk above 187 points of a 17 x 11 grid (0.1 m apart, in the heading frame), the height measurements of the same recipe. The observation grows from 48 to 235 numbers.
- Every world has a terrain level. All worlds share one height field with one lane per level, and bumps grow with the level. A world that walks more than 75% of the commanded distance moves up a level at its next reset. One that walks less than 50% moves down.

## The two ways to join GPUs

- **Weight averaging (`avg`).** Every worker runs the full PPO update on its own rollout, then the coordinator averages the weights. The weights cross the network once per update.
- **Gradient averaging (`grad`).** The coordinator owns the weights and the optimizer. For every minibatch step each worker sends the gradient of its local minibatch and the coordinator applies the mean. This is PPO with a K times larger minibatch, and the weights and gradients cross the network on every minibatch step.

Observation statistics are merged exactly across workers after every update.

## Run it on one GPU

```
pip install mujoco mujoco-warp warp-lang torch numpy
python train.py plans/one_gpu.json
```

`"ray": null` in the plan runs the worker in-process, so Ray is not needed on a single GPU.

## Run it on a cluster

See [cluster/README.md](cluster/README.md) for how the three nodes were joined over a private network, with only SSH exposed to the internet.

## Results

Three RTX 3090 nodes in one data center, joined over a private network. The finish line is a mean terrain level of 16 over all worlds. Times are medians of three runs (six for the first row) and are given relative to the slowest setup. The run logs are not part of this folder.

| Setup | Worlds per update | Time to the finish line |
|---|---|---|
| 1 GPU, 4,096 worlds | 4,096 | 0.33 |
| 3 GPUs, 4,096 worlds each, weight averaging | 12,288 | 0.34 |
| 3 GPUs, 4,096 worlds each, gradient averaging | 12,288 | not reached |
| 1 GPU, 16,384 worlds | 16,384 | 0.48 |
| 3 GPUs, 16,384 worlds each, weight averaging | 49,152 | 0.49 |
| 1 GPU, 49,152 worlds | 49,152 | 1.00 |

What the runs showed:

- **Splitting a fixed number of worlds over three GPUs reached the finish line 2.0 times sooner** than one GPU holding all of them (49,152 worlds). It is not 3 times: the weights cross the network on every update, which took about a quarter of a short update, and a physics step has a cost that does not shrink with the number of worlds.
- **Adding GPUs while keeping the worlds per GPU did not help.** Three joined GPUs collected 2.8 times the experience of one GPU and reached the finish line no sooner. The final policies were equally good.
- **The number of updates to the finish line did not depend on the number of worlds**, from 4,096 to 49,152. Time to the finish line was the number of updates times the duration of one update, so the smallest setup was the fastest. One GPU with a third of the worlds was as fast as three GPUs.
- **Throughput scaled, learning speed did not.** Weight averaging over three nodes delivered 75% of three times the single-GPU throughput at 4,096 worlds per node and 85% at 16,384. Gradient averaging delivered 10% and 18%, slower than one GPU, because it crosses the network on every minibatch step.

So for this task the answer to the opening question is: use the three GPUs for three separate runs (seeds, settings). Joining them pays only when one GPU cannot hold the worlds an update needs, and this task never needed that many.

Notes on the measurement:

- The driver ran on the head node, so a single-GPU run on another node paid a weight round trip on every update. The single-GPU rows include such runs.
- Two joined runs stopped early because a non-finite position crashed the terrain lookup. They were repeated with the same settings, and the lookup is fixed in this version.
- One task, one kind of GPU, three runs per setup.

## Results with the height scan

The same three nodes, the same robot and terrain, with `scan` on. The finish line is a mean terrain level of 20, which the blind policy did not reach in the same number of updates. Single-GPU runs had their driver on their own node, so no run paid a network round trip it did not need. Times are medians (six runs per single-GPU row, three per joined row) relative to the fastest single-GPU setup. All 30 runs reached the finish line.

| Setup | Weights averaged | Time to the finish line | Updates to the finish line |
|---|---|---|---|
| 1 GPU, 1,024 worlds | | 1.68 | 1,656 |
| 1 GPU, 4,096 worlds | | 1.00 | 775 |
| 1 GPU, 16,384 worlds | | 1.70 | 625 |
| 3 GPUs, 1,024 worlds each | every 4th update | 1.99 | 1,506 |
| 3 GPUs, 4,096 worlds each | every update | 1.56 | 711 |
| 3 GPUs, 4,096 worlds each | every 4th update | 1.18 | 747 |
| 3 GPUs, 16,384 worlds each | every 4th update | 1.92 | 629 |

- **Three joined GPUs were not faster than one.** The fastest joined setup was 0.85 times as fast as the fastest single-GPU setup. The ranges of the two overlap, so the runs show "not faster", not by how much it is slower.
- **Joining did not lower the number of updates.** With the same worlds per GPU, three joined GPUs needed 0.91 to 1.01 times the updates of one GPU, while one update took 1.1 to 1.7 times as long.
- **Averaging less often helped.** Averaging every 4th update instead of every update reached the finish line 25% sooner (`"sync_every": 4`).
- **The task needed more worlds than before, but still far fewer than one GPU holds.** With the scan, 1,024 worlds needed 2.1 times the updates of 4,096 worlds (1.1 times without it). 16,384 worlds lowered the updates by 19% and made one update 2.2 times as long.

The plans of these runs are in `plans/vision/`.
