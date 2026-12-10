# Joining three GPU nodes

The runs behind the results used three rented single-GPU machines in one data center, joined over the provider's private network. Only SSH was reachable from the internet. Ray's ports were never published.

## What every node needs

```
pip install "ray[default]" mujoco mujoco-warp warp-lang torch numpy
```

Copy this folder to the same path on every node, for example `/root/pkg`. The plan's `ray.root` must point at it.

## Start Ray

Use the private addresses of the nodes, not the public ones.

On the head node:

```
ray start --head --node-ip-address=HEAD_PRIVATE_IP --port=6379 \
  --include-dashboard=false --disable-usage-stats \
  --num-gpus=1 --num-cpus=8 --min-worker-port=10002 --max-worker-port=10999
```

On every other node:

```
ray start --address=HEAD_PRIVATE_IP:6379 --node-ip-address=OWN_PRIVATE_IP \
  --disable-usage-stats --num-gpus=1 --num-cpus=8 \
  --min-worker-port=10002 --max-worker-port=10999
```

`ray status` on the head should then list three GPUs.

## Run a plan

On the head node:

```
cd /root/pkg
python train.py plans/vision/oss-ray-warp-ppo-vision-join-r1.json
```

The driver places one worker on every node. A stage whose folder already holds a `done.json` is skipped, so a stopped plan can be started again.

## Things that mattered

- **Measure the network first.** The `net` stage times a round trip of a weight-sized payload to every node. On the private network used here a round trip of the weights took about a quarter of the time of a short update. Gradient averaging pays that on every minibatch step.
- **The driver's node has an advantage.** A single-GPU run on another node still exchanges weights with the driver on every update. Compare single-GPU runs on the head node, or account for the difference.
- **Protect the bill.** Start a watchdog on every node that deletes the node at a deadline, and a second one on your own machine. A driver that hangs should not keep three GPUs rented.
- **Keep outputs on shared storage.** Logs and checkpoints were written to a network volume, so deleting the nodes did not lose them.
