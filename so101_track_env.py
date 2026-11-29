"""Track 4: the SO-101 tip tracks a moving target (circle / figure-8) under servo imperfections."""
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from collections import deque
from pathlib import Path

HERE = Path(__file__).parent
VEL_SCALE = 1.0 / 4.5
POS_SCALE = 1.0 / 0.3
MAX_STEPS = 400                  # 8 s
SETTLE_STEPS = 100               # metrics ignore the first 2 s (the arm still has to reach the path)
# perturbation strength s = 1 corresponds to these values
MAX_LATENCY_STEPS = 3
MAX_BACKLASH_RAD = np.radians(0.5)
MAX_GAIN_MISMATCH = 0.30
PLANES = [(0, 1), (0, 2), (1, 2)]    # xy (horizontal), xz, yz


def track_point(p, t):
    """Target position at time t for trajectory p = [cx, cy, cz, radius, period, phase, plane, pattern]."""
    c, r, T, ph, plane, pat = np.asarray(p[:3]), p[3], p[4], p[5], int(p[6]), int(p[7])
    th = 2 * np.pi * t / T + ph
    if pat == 0:
        a, b = r * np.cos(th), r * np.sin(th)                    # circle
    else:
        a, b = r * np.sin(th), 0.5 * r * np.sin(2 * th)          # figure-8
    out = c.copy()
    i, j = PLANES[plane]
    out[i] += a
    out[j] += b
    return out


class SO101TrackEnv(gym.Env):
    def __init__(self, split="train", perturb=None, smooth_coef=0.3):
        """reset(options={'components': ('latency',)}) switches on only some perturbations (used for the failure analysis).
        perturb=None: domain randomisation (strength drawn uniformly from [0,1] each episode).
        perturb=0.0 or another float: a fixed strength. reset(options={'strength': s}) overrides either."""
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(HERE / "model_patched" / "scene_rl.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.physics_hz = round(1 / m.opt.timestep)
        self.control_hz = 50
        self.substeps = self.physics_hz // self.control_hz
        self.dt = 1.0 / self.control_hz
        self.perturb = perturb
        self.smooth_coef = smooth_coef
        self.site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.mocap_id = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")]
        self.home = np.array([0, -0.8, 1.0, 0.6, 0, 0.3])
        self.pool = np.load(HERE / f"{split}_tracks.npy")
        self.q_lo, self.q_hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
        self.q_mid, self.q_half = 0.5 * (self.q_lo + self.q_hi), 0.5 * (self.q_hi - self.q_lo)
        self.nom_gain = m.actuator_gainprm[:5, 0].copy()          # nominal kp
        self.nom_b1 = m.actuator_biasprm[:5, 1].copy()            # nominal -kp
        self.nom_b2 = m.actuator_biasprm[:5, 2].copy()            # nominal -kv
        self.action_space = spaces.Box(-1, 1, (5,), np.float32)
        self.observation_space = spaces.Box(-5, 5, (30,), np.float32)
        self.track = self.pool[0]
        self.strength = 0.0
        self.latency = 0
        self.backlash = 0.0
        self.cmd_queue = deque()
        self.q_target = self.home[:5].copy()
        self.q_applied = self.home[:5].copy()
        self.prev_action = np.zeros(5, np.float32)
        self.steps = 0
        self.action_change = 0.0
        self.err_sum = 0.0

    # ---------- helpers ----------
    def tip_pos(self):
        return self.data.site_xpos[self.site_id].copy()

    def target_at(self, step):
        return track_point(self.track, step * self.dt)

    def _set_perturbation(self, s, components=("latency", "backlash", "gain")):
        m, rng = self.model, self.np_random
        self.strength = float(s)
        self.latency = int(round(MAX_LATENCY_STEPS * s)) if "latency" in components else 0
        self.backlash = MAX_BACKLASH_RAD * s if "backlash" in components else 0.0
        f = rng.uniform(1 - MAX_GAIN_MISMATCH * s, 1 + MAX_GAIN_MISMATCH * s, 5)     # PD gain mismatch, per joint
        if "gain" not in components:
            f = np.ones(5)                                  # (the random draw above is always made, so results stay reproducible)
        m.actuator_gainprm[:5, 0] = self.nom_gain * f
        m.actuator_biasprm[:5, 1] = self.nom_b1 * f
        m.actuator_biasprm[:5, 2] = self.nom_b2 * f

    def _get_obs(self):
        q, qd = self.data.qpos[:5], self.data.qvel[:5]
        tip = self.tip_pos()
        tgt = self.target_at(self.steps)
        vel = (self.target_at(self.steps + 1) - tgt) / self.dt
        f1 = self.target_at(self.steps + 5) - tip          # target 0.1 s ahead, relative to tip
        f2 = self.target_at(self.steps + 10) - tip         # target 0.2 s ahead
        obs = np.concatenate([
            (q - self.q_mid) / self.q_half, qd * VEL_SCALE, self.prev_action,
            tgt * POS_SCALE, (tgt - tip) * POS_SCALE,
            vel * 5.0, f1 * POS_SCALE, f2 * POS_SCALE,
        ])
        return np.clip(obs, -5, 5).astype(np.float32)

    def _info(self):
        d = float(np.linalg.norm(self.target_at(self.steps) - self.tip_pos()))
        return {"dist": d, "mean_dist": self.err_sum / max(self.steps, 1), "action_change": self.action_change,
                "strength": self.strength, "latency": self.latency, "backlash_deg": float(np.degrees(self.backlash)),
                "tip": self.tip_pos(), "target": self.target_at(self.steps)}

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        self.track = self.pool[rng.integers(len(self.pool))]
        if "strength" in options:
            s = options["strength"]
        elif self.perturb is None:
            s = rng.uniform(0.0, 1.0)
        else:
            s = self.perturb
        self._set_perturbation(s, options.get("components", ("latency", "backlash", "gain")))   # which perturbations are switched on
        mujoco.mj_resetData(self.model, self.data)
        q = self.home.copy()
        q[:5] += rng.uniform(-0.05, 0.05, 5)
        self.data.qpos[:6] = q
        self.data.ctrl[:6] = q
        self.q_target = q[:5].copy()
        self.q_applied = q[:5].copy()
        self.cmd_queue = deque([q[:5].copy()] * self.latency, maxlen=max(self.latency, 1))
        self.prev_action = np.zeros(5, np.float32)
        self.steps, self.action_change, self.err_sum = 0, 0.0, 0.0
        self.data.mocap_pos[self.mocap_id] = self.target_at(0)
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        self.action_change = float(np.abs(action - self.prev_action).mean())
        self.prev_action = action.copy()
        self.q_target = np.clip(self.q_target + action * 0.05, self.q_lo, self.q_hi)

        cmd = self.q_target.copy()
        if self.latency > 0:                                   # command latency: the servo gets the command `latency` steps late
            self.cmd_queue.append(cmd)
            cmd = self.cmd_queue.popleft()
        self.q_applied = np.clip(self.q_applied, cmd - self.backlash, cmd + self.backlash)   # backlash (play) around the command
        self.data.ctrl[:5] = self.q_applied
        self.data.ctrl[5] = self.home[5]

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_kinematics(self.model, self.data)
        self.steps += 1
        self.data.mocap_pos[self.mocap_id] = self.target_at(self.steps)

        dist = float(np.linalg.norm(self.target_at(self.steps) - self.tip_pos()))
        self.err_sum += dist
        reward = -5.0 * dist + (1.0 if dist < 0.01 else 0.0) - self.smooth_coef * self.action_change
        return self._get_obs(), reward, False, self.steps >= MAX_STEPS, self._info()
