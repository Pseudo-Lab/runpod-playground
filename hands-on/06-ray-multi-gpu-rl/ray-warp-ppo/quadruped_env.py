"""Batched quadruped locomotion on MuJoCo Warp: one GPU, thousands of independent worlds.

The robot is a generic 12-joint quadruped built from primitives (not a model of any product). Feet, knees and
trunk touch the ground through spheres; the robot's parts do not collide with each other. The task and its
settings follow the public recipe of Rudin et al. 2021, "Learning to Walk in Minutes Using Massively Parallel
Deep Reinforcement Learning" (legged_gym): velocity tracking rewards,
a heading command, and a terrain curriculum in which every world owns a difficulty level, moves up a level
when it walked most of the commanded distance and down when it walked less than half of it. All worlds share
one height field with one lane per level; a world's level decides the lane it is put into at reset.

With scan=True the robot also sees the ground around it: the height of the trunk above a grid of points laid
out in its heading frame (17 x 11 points, 0.1 m apart, the height measurements of the same recipe). Without it
the robot walks on joint and trunk senses alone.

Everything outside the physics step is plain PyTorch on zero-copy views of the Warp arrays.
"""
import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

DEFAULTS = dict(
    terrain='rough',      # 'rough': shared height field, one lane per level. 'flat': a plane, one level
    levels=30,            # number of difficulty levels (lanes); the top ones are beyond the robot on purpose
    level_height=0.03,    # peak height of the bumps grows by this much per level (m)
    lane_length=16.0, lane_width=4.0, cell=0.05, bump=0.25, terrain_seed=0,
    start_level=0, curriculum=True, up=0.75, down=0.5,  # thresholds as a share of the commanded distance
    command_speed=0.6, episode_s=10.0,
    timestep=0.005, substeps=4,  # 200 Hz physics, 50 Hz control
    action_scale=0.25, action_clip=10.0, kp=40.0, damping=1.0,
    fall_upright=0.5, fall_height=0.13,
    collide='body',       # 'body': feet, knees and trunk touch the ground. 'feet': only the feet do (faster)
    scan=False,           # True: add the heights of the ground around the robot to the observation
    scan_x=(-0.8, 0.8), scan_y=(-0.5, 0.5), scan_step=0.1,  # the grid in the heading frame (m): forward and sideways range, spacing
    nconmax=48, njmax=240,
    rewards=dict(track_lin=1.0, track_ang=0.5, lin_vel_z=-2.0, ang_vel_xy=-0.05, torque=-1e-4, action_rate=-0.01, air_time=1.0),
)
LEGS = (('FR', 1, -1), ('FL', 1, 1), ('RR', -1, -1), ('RL', -1, 1))
HOME = (0.0, 0.8, -1.6)  # hip, thigh, calf (rad): feet under the hips, knees pointing back
STAND = 2*0.2*math.cos(0.8)+0.022  # trunk height above the feet's ground in the home pose (m)


def scene_xml(cfg, hfield):
    """MJCF of the robot and the ground. hfield: None (plane) or (nrow, ncol, half_x, half_y, z_max)."""
    # collision spheres besides the feet: one on every knee and four under the trunk (spheres are cheap on a height field)
    body = cfg['collide'] == 'body'
    legs, knee = '', '<geom class="hit" size="0.03"/>' if body else ''
    belly = ''.join(f'<geom class="hit" size="0.05" pos="{x} {y} 0"/>' for x in (-.15, .15) for y in (-.06, .06)) if body else ''
    for name, sx, sy in LEGS:
        legs += f'''
      <body name="{name}_hip" pos="{sx*0.19} {sy*0.05} 0">
        <joint name="{name}_hip" axis="1 0 0" range="-0.7 0.7"/>
        <geom class="link" type="capsule" fromto="0 0 0 0 {sy*0.08} 0" size="0.03" mass="0.6"/>
        <body name="{name}_thigh" pos="0 {sy*0.08} 0">
          <joint name="{name}_thigh" axis="0 1 0" range="-0.8 2.6"/>
          <geom class="link" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.022" mass="0.9"/>
          <body name="{name}_calf" pos="0 0 -0.2">
            <joint name="{name}_calf" axis="0 1 0" range="-2.6 -0.6"/>
            <geom class="link" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.012" mass="0.15"/>{knee}
            <geom name="{name}_foot" class="foot" pos="0 0 -0.2"/>
          </body>
        </body>
      </body>'''
    motors = ''.join(f'<position name="{n}_{j}" joint="{n}_{j}" inheritrange="1"/>' for n, _, _ in LEGS for j in ('hip', 'thigh', 'calf'))
    if hfield is None:
        asset, ground = '', '<geom name="ground" type="plane" size="0 0 1" contype="1" conaffinity="0" friction="0.8"/>'
    else:
        nrow, ncol, hx, hy, zmax = hfield
        asset = f'<asset><hfield name="terrain" nrow="{nrow}" ncol="{ncol}" size="{hx} {hy} {zmax} 0.2"/></asset>'
        ground = f'<geom name="ground" type="hfield" hfield="terrain" pos="{hx} {hy} 0" contype="1" conaffinity="0" friction="0.8"/>'
    return f'''
<mujoco model="quadruped">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{cfg['timestep']}" iterations="3" ls_iterations="8" cone="pyramidal"/>
  <default>
    <joint damping="{cfg['damping']}" armature="0.01"/>
    <position kp="{cfg['kp']}" forcerange="-25 25"/>
    <default class="link"><geom contype="0" conaffinity="0" rgba="0.75 0.75 0.8 1"/></default>
    <default class="hit"><geom type="sphere" mass="0" contype="0" conaffinity="1" friction="0.8" rgba="0.75 0.75 0.8 0.3"/></default>
    <default class="foot"><geom type="sphere" size="0.022" mass="0.05" contype="0" conaffinity="1" friction="0.8" rgba="0.2 0.2 0.2 1"/></default>
  </default>
  {asset}
  <worldbody>
    {ground}
    <body name="trunk" pos="0 0 {STAND}">
      <freejoint name="root"/>
      <geom class="link" type="box" size="0.19 0.1 0.05" mass="6"/>{belly}{legs}
    </body>
  </worldbody>
  <actuator>{motors}</actuator>
</mujoco>'''


def make_terrain(cfg):
    """Heights (m) on a regular grid, rows along y and columns along x. Lane k covers y in [k, k+1) * lane_width."""
    rng = np.random.default_rng(cfg['terrain_seed'])
    nx = int(round(cfg['lane_length']/cfg['cell']))+1
    rows = int(round(cfg['lane_width']/cfg['cell']))
    cx, cy = int(math.ceil(cfg['lane_length']/cfg['bump']))+2, int(math.ceil(cfg['lane_width']/cfg['bump']))+2
    lanes = []
    for k in range(cfg['levels']):
        coarse = rng.random((cy, cx))*k*cfg['level_height']  # random heights every `bump` metres, bilinear in between
        gy, gx = np.arange(rows)*cfg['cell']/cfg['bump'], np.arange(nx)*cfg['cell']/cfg['bump']
        y0, x0 = gy.astype(int), gx.astype(int)
        fy, fx = (gy-y0)[:, None], (gx-x0)[None, :]
        c = lambda dy, dx: coarse[(y0+dy)[:, None], (x0+dx)[None, :]]
        lanes.append((1-fy)*((1-fx)*c(0, 0)+fx*c(0, 1))+fy*((1-fx)*c(1, 0)+fx*c(1, 1)))
    return np.concatenate(lanes, 0).astype(np.float32)  # (levels*rows, nx)


def rotate_inverse(q, v):
    """Rotate world vectors v (N, 3) into the frames given by unit quaternions q (N, 4; w, x, y, z)."""
    w, u = q[:, :1], q[:, 1:]
    return v*(2*w*w-1)-torch.cross(u, v, dim=-1)*w*2+u*(u*v).sum(-1, keepdim=True)*2


class QuadrupedEnv:
    obs_dim, act_dim = 48, 12

    def __init__(self, cfg=None, nworld=4096, seed=0, device='cuda:0'):
        self.cfg = cfg = {**DEFAULTS, **(cfg or {})}
        cfg['rewards'] = {**DEFAULTS['rewards'], **cfg['rewards']}
        self.n, self.device = nworld, device
        self.rough = cfg['terrain'] == 'rough'
        self.levels = cfg['levels'] if self.rough else 1
        self.gen = torch.Generator(device=device).manual_seed(seed)
        if self.rough:
            heights = make_terrain(cfg)
            zmax = max(float(heights.max()), 1e-3)
            hx, hy = cfg['lane_length']/2, heights.shape[0]*cfg['cell']/2
            m = mujoco.MjModel.from_xml_string(scene_xml(cfg, (heights.shape[0], heights.shape[1], hx, hy, zmax)))
            m.hfield_data[:] = (heights/zmax).ravel()
            self.heights = torch.as_tensor(heights, device=device)
            # grid spacing of the height field: its samples span the full size in both directions
            self.dx, self.dy = 2*hx/(heights.shape[1]-1), 2*hy/(heights.shape[0]-1)
            self.max_y = 2*hy
        else:
            m = mujoco.MjModel.from_xml_string(scene_xml(cfg, None))
            self.heights, self.max_y = None, cfg['lane_width']
        self.mjm = m
        d = mujoco.MjData(m)
        home = np.tile(HOME, 4)
        d.qpos[7:] = home; d.ctrl[:] = home
        mujoco.mj_forward(m, d)
        with wp.ScopedDevice(device):
            self.mm = mjw.put_model(m)
            # the solver runs a fixed, small number of iterations: silence only the notices about that cap
            self.mm.opt.warn_overflow &= ~(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
            self.dd = mjw.put_data(m, d, nworld=nworld, nconmax=cfg['nconmax'], njmax=cfg['njmax'])
            self.reset_wp = wp.zeros(nworld, dtype=wp.int32)
        t = wp.to_torch
        self.qpos, self.qvel, self.ctrl, self.force = t(self.dd.qpos), t(self.dd.qvel), t(self.dd.ctrl), t(self.dd.actuator_force)
        self.reset_mask = t(self.reset_wp)
        self.nacon, self.con_geom, self.con_dist, self.con_world = t(self.dd.nacon), t(self.dd.contact.geom), t(self.dd.contact.dist), t(self.dd.contact.worldid)
        self.con_index = torch.arange(self.con_dist.shape[0], device=device)
        foot_of_geom = torch.full((m.ngeom,), -1, dtype=torch.long, device=device)
        for i, (name, _, _) in enumerate(LEGS):
            foot_of_geom[m.geom(f'{name}_foot').id] = i
        self.foot_of_geom = foot_of_geom
        self.home = torch.as_tensor(home, dtype=torch.float32, device=device)
        self.lo = torch.as_tensor(m.actuator_ctrlrange[:, 0], dtype=torch.float32, device=device)
        self.hi = torch.as_tensor(m.actuator_ctrlrange[:, 1], dtype=torch.float32, device=device)
        self.dt = cfg['timestep']*cfg['substeps']
        self.horizon = int(round(cfg['episode_s']/self.dt))
        self.goal = cfg['command_speed']*cfg['episode_s']  # commanded distance of a full episode (m)
        self.obs_dim = 48
        if cfg['scan']:
            axis = lambda lo, hi: torch.linspace(lo, hi, int(round((hi-lo)/cfg['scan_step']))+1, device=device)
            gx, gy = torch.meshgrid(axis(*cfg['scan_x']), axis(*cfg['scan_y']), indexing='ij')
            self.scan_x, self.scan_y = gx.flatten()[None], gy.flatten()[None]  # (1, points)
            self.obs_dim += self.scan_x.shape[1]
        self.level = torch.full((nworld,), min(cfg['start_level'], self.levels-1), dtype=torch.long, device=device)
        self.steps = torch.zeros(nworld, dtype=torch.long, device=device)
        self.start_x = torch.zeros(nworld, device=device)
        self.last_action = torch.zeros(nworld, 12, device=device)
        self.air = torch.zeros(nworld, 4, device=device)
        self.contact = torch.zeros(nworld, 4, dtype=torch.bool, device=device)
        self.gravity = torch.tensor([0., 0., -1.], device=device).expand(nworld, 3)
        self.graph = None
        self.totals = {}
        self._reset(torch.ones(nworld, dtype=torch.bool, device=device))

    # ----- helpers -----
    def _rand(self, k, low, high):
        return low+(high-low)*torch.rand(k, device=self.device, generator=self.gen)

    def ground(self, x, y):
        """Terrain height (m) at world positions, bilinear on the height field grid."""
        if self.heights is None:
            return torch.zeros_like(x)
        h = self.heights
        x, y = torch.nan_to_num(x), torch.nan_to_num(y)  # a non-finite position must not become an out-of-range index
        gx, gy = (x/self.dx).clamp(0, h.shape[1]-1.001), (y/self.dy).clamp(0, h.shape[0]-1.001)
        x0, y0 = gx.long(), gy.long()
        fx, fy = gx-x0, gy-y0
        return (1-fy)*((1-fx)*h[y0, x0]+fx*h[y0, x0+1])+fy*((1-fx)*h[y0+1, x0]+fx*h[y0+1, x0+1])

    def _reset(self, done):
        self.reset_mask.copy_(done.int())
        with wp.ScopedDevice(self.device):
            mjw.reset_data(self.mm, self.dd, reset=self.reset_wp)  # clears every per-world field of the finished worlds
        idx = done.nonzero().squeeze(-1)
        k = len(idx)
        x, yaw = self._rand(k, 2., 3.), self._rand(k, -.3, .3)
        y = (self.level[idx].float()+.5)*self.cfg['lane_width']+self._rand(k, -.5, .5)
        # stand on the highest ground under the footprint
        top = torch.stack([self.ground(x+ox, y+oy) for ox, oy in ((0., 0.), (.2, .13), (.2, -.13), (-.2, .13), (-.2, -.13))]).max(0).values
        q = torch.zeros(k, 19, device=self.device)
        q[:, 0], q[:, 1], q[:, 2] = x, y, top+STAND+.02
        q[:, 3], q[:, 6] = torch.cos(yaw/2), torch.sin(yaw/2)
        q[:, 7:] = self.home+self._rand(k*12, -.1, .1).view(k, 12)
        self.qpos[idx] = q
        self.qvel[idx] = 0.
        self.ctrl[idx] = self.home
        self.steps[idx] = 0
        self.start_x[idx] = x
        self.last_action[idx] = 0.
        self.air[idx] = 0.
        self.contact[idx] = False

    def _physics(self):
        if not wp.get_device(self.device).is_cuda:
            with wp.ScopedDevice(self.device):
                for _ in range(self.cfg['substeps']):
                    mjw.step(self.mm, self.dd)
        else:
            if self.graph is None:  # record the substeps once (recording does not run them), then replay the CUDA graph
                with wp.ScopedCapture(self.device) as cap:
                    for _ in range(self.cfg['substeps']):
                        mjw.step(self.mm, self.dd)
                self.graph = cap.graph
            wp.capture_launch(self.graph)

    def _state(self):
        q = self.qpos[:, 3:7]
        lin = rotate_inverse(q, self.qvel[:, :3])  # free joint: linear velocity in the world frame, angular in the body frame
        ang = self.qvel[:, 3:6]
        up = rotate_inverse(q, self.gravity)
        yaw = torch.atan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
        yaw_rate = (-.5*yaw).clamp(-1., 1.)  # heading command: turn back towards +x
        return lin, ang, up, yaw_rate, yaw

    def observe(self):
        lin, ang, up, yaw_rate, yaw = self._state()
        command = torch.stack([torch.full_like(yaw_rate, self.cfg['command_speed']), torch.zeros_like(yaw_rate), yaw_rate], 1)
        parts = [lin, ang, up, command, self.qpos[:, 7:]-self.home, self.qvel[:, 6:], self.last_action]
        if self.cfg['scan']:  # trunk height above every grid point, zero when standing on flat ground, clipped to +-1 m
            c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
            px, py = self.qpos[:, :1]+c*self.scan_x-s*self.scan_y, self.qpos[:, 1:2]+s*self.scan_x+c*self.scan_y
            parts.append((self.qpos[:, 2:3]-STAND-self.ground(px, py)).clamp(-1., 1.))
        return torch.cat(parts, 1)

    # ----- one control step -----
    def step(self, action):
        """action (nworld, 12): joint position offsets from the home pose in units of action_scale.

        Returns observation, reward, terminated, timeout. Finished worlds are reset inside the call and the
        observation is that of the new episode. `timeout` marks episodes cut by the time limit or the lane border.
        """
        cfg, w = self.cfg, self.cfg['rewards']
        action = action.clamp(-cfg['action_clip'], cfg['action_clip'])
        self.ctrl.copy_(torch.minimum(torch.maximum(self.home+cfg['action_scale']*action, self.lo), self.hi))
        self._physics()
        self.steps += 1
        lin, ang, up, yaw_rate, _ = self._state()
        x, y, z = self.qpos[:, 0], self.qpos[:, 1], self.qpos[:, 2]
        nonfinite = ~(torch.isfinite(self.qpos).all(1) & torch.isfinite(self.qvel).all(1))
        # feet on the ground, from the contact list (entries past nacon are stale)
        foot = self.foot_of_geom[self.con_geom.long().clamp(min=0)].max(1).values
        hit = (self.con_index < self.nacon[0]) & (foot >= 0) & (self.con_dist < .005)
        contact = torch.zeros(self.n*4, dtype=torch.bool, device=self.device)
        contact[(self.con_world.long()*4+foot)[hit]] = True
        contact = contact.view(self.n, 4)
        first = contact & ~self.contact
        self.air += self.dt
        air_time = ((self.air-.5)*first).sum(1)
        self.air *= ~contact
        self.contact = contact
        terms = dict(track_lin=torch.exp(-((cfg['command_speed']-lin[:, 0])**2+lin[:, 1]**2)/.25), track_ang=torch.exp(-(yaw_rate-ang[:, 2])**2/.25),
                     lin_vel_z=lin[:, 2]**2, ang_vel_xy=(ang[:, :2]**2).sum(1), torque=(self.force**2).sum(1),
                     action_rate=((action-self.last_action)**2).sum(1), air_time=air_time)
        reward = sum(w[k]*v for k, v in terms.items()).clamp(min=0.)*self.dt
        self.last_action = action.clone()
        fell = (-up[:, 2] < cfg['fall_upright']) | (z-self.ground(x, y) < cfg['fall_height'])
        terminated = fell | nonfinite
        outside = (x < .5) | (x > cfg['lane_length']-1.) | (y < .5) | (y > self.max_y-.5)
        timeout = ~terminated & ((self.steps >= self.horizon) | outside)
        done = terminated | timeout
        reward = torch.where(nonfinite, torch.zeros_like(reward), reward)
        if done.any():
            dist = torch.where(nonfinite, torch.zeros_like(x), x-self.start_x)
            ok = done & ~nonfinite
            if cfg['curriculum']:
                up_level = ok & ~fell & (dist > cfg['up']*self.goal)
                down_level = ok & ~up_level & (dist < cfg['down']*self.goal)
                self.level = (self.level+up_level.long()-down_level.long()).clamp(0, self.levels-1)
            for k, v in (('episodes', done), ('fell', done & fell), ('nonfinite', done & nonfinite), ('dist', dist*done),
                         ('reached', ok & ~fell & (dist > cfg['up']*self.goal))):
                self.totals[k] = self.totals.get(k, 0.)+v.float().sum()
            self._reset(done)
        return self.observe(), reward, terminated, timeout

    def pop_totals(self):
        """Sums over the episodes that ended since the last call (one GPU-to-CPU transfer)."""
        out = {k: float(v) for k, v in self.totals.items()}
        self.totals = {}
        return out
