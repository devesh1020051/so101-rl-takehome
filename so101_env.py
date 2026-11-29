import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path

HERE = Path(__file__).parent
VEL_SCALE = 1.0 / 4.5      # joint speeds are at most a few rad/s -> divide to get ~1
POS_SCALE = 1.0 / 0.3      # metres -> roughly size 1
SUCCESS_RADIUS = 0.01      # 1 cm
HOLD_STEPS = 25            # 0.5 s at 50 Hz


class SO101Env(gym.Env):
    def __init__(self, split="train", smooth_coef=0.1):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(HERE / "model_patched" / "scene_rl.xml"))
        self.data = mujoco.MjData(self.model)

        self.physics_hz = round(1 / self.model.opt.timestep)
        self.control_hz = 50
        self.substeps = self.physics_hz // self.control_hz

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.mocap_id = self.model.body_mocapid[body_id]
        self.home = np.array([0, -0.8, 1.0, 0.6, 0, 0.3])   # starting joint angles (radians)

        self.pool = np.load(HERE / f"{split}_targets.npy")  # reachable targets ("train" or "eval")
        self.smooth_coef = smooth_coef

        self.q_lo = self.model.jnt_range[:5, 0]
        self.q_hi = self.model.jnt_range[:5, 1]
        self.q_mid = 0.5 * (self.q_lo + self.q_hi)
        self.q_half = 0.5 * (self.q_hi - self.q_lo)

        self.action_space = spaces.Box(low=-1, high=1, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5, high=5, shape=(21,), dtype=np.float32)

        self.q_target = self.home.copy()
        self.prev_action = np.zeros(5, dtype=np.float32)
        self.target = np.zeros(3)
        self.steps = 0
        self.hold_steps = 0
        self.success = False
        self.first_reach_step = -1
        self.action_change = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)               # sets up self.np_random from the seed
        mujoco.mj_resetData(self.model, self.data)

        q = self.home.copy()
        q[:5] += self.np_random.uniform(-0.05, 0.05, size=5)   # small random start
        self.data.qpos[:6] = q
        self.data.ctrl[:6] = q
        self.q_target = q.copy()
        self.prev_action = np.zeros(5, dtype=np.float32)
        self.steps = 0
        self.hold_steps = 0
        self.success = False
        self.first_reach_step = -1
        self.action_change = 0.0

        if options is not None and "target" in options:
            self.target = np.asarray(options["target"], dtype=np.float64)
        else:
            self.target = self.pool[self.np_random.integers(len(self.pool))]
        self.data.mocap_pos[self.mocap_id] = self.target   # move the green ball

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        self.action_change = float(np.abs(action - self.prev_action).mean())   # smoothness metric
        self.prev_action = action.copy()

        self.q_target[:5] += action * 0.05            # nudge each target by up to 0.05 rad
        self.q_target[:5] = np.clip(self.q_target[:5], self.q_lo, self.q_hi)
        self.data.ctrl[:6] = self.q_target            # send targets to the motors

        for _ in range(self.substeps):                # 10 physics steps per policy step
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_kinematics(self.model, self.data)   # make tip position match the final joint angles
        self.steps += 1

        dist = float(np.linalg.norm(self.target - self.tip_pos()))
        inside = dist < SUCCESS_RADIUS
        if inside:
            self.hold_steps += 1                      # consecutive steps inside 1 cm
            if self.first_reach_step < 0:
                self.first_reach_step = self.steps
        else:
            self.hold_steps = 0
        if self.hold_steps >= HOLD_STEPS:
            self.success = True                       # held for 0.5 s at least once

        reward = -5.0 * dist + (1.0 if inside else 0.0) - self.smooth_coef * self.action_change
        truncated = self.steps >= 250                 # time limit: 250 steps = 5 seconds
        return self._get_obs(), reward, False, truncated, self._info()

    def tip_pos(self):
        return self.data.site_xpos[self.site_id].copy()

    def _info(self):
        tip = self.tip_pos()
        return {
            "tip": tip,
            "target": self.target.copy(),
            "dist": float(np.linalg.norm(self.target - tip)),
            "is_success": self.success,
            "first_reach_step": self.first_reach_step,
            "action_change": self.action_change,
        }

    def _get_obs(self):
        q = self.data.qpos[:5]
        qd = self.data.qvel[:5]
        q_norm = (q - self.q_mid) / self.q_half               # joint angles in [-1, 1]
        rel = self.target - self.tip_pos()
        obs = np.concatenate([
            q_norm,
            qd * VEL_SCALE,
            self.prev_action,
            self.target * POS_SCALE,
            rel * POS_SCALE,
        ])
        return obs.astype(np.float32)