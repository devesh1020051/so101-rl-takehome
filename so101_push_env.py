import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path

HERE = Path(__file__).parent
VEL_SCALE = 1.0 / 4.5          # joint speed scale
POS_SCALE = 1.0 / 0.3          # metres -> about 1
POS_TOL = 0.02                 # success: block within 2 cm of the target ...
YAW_TOL = np.radians(10)       # ... and within 10 degrees of its yaw
HOLD_STEPS = 25                # ... for 0.5 s (25 steps at 50 Hz)
MAX_STEPS = 400                # 8 s per episode
FLING_SPEED = 1.0              # block faster than this (m/s) = flung -> episode ends
BLOCK_LO, BLOCK_HI = np.array([0.19, -0.12]), np.array([0.27, 0.12])     # where the block may start (x, y in metres)
TARGET_LO, TARGET_HI = np.array([0.17, -0.13]), np.array([0.30, 0.13])   # where the target may be
GRIPPER_CLOSED = 0.0           # gripper joint command (radians), never changed


def wrap_yaw(a):
    """Wrap an angle to [-pi/2, pi/2): the block is a rectangle, so a turn of 180 deg looks identical."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


class SO101PushEnv(gym.Env):
    def __init__(self, smooth_coef=0.3, randomize=True, yaw_range_deg=90.0):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(HERE / "model_patched" / "scene_push.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.physics_hz = round(1 / m.opt.timestep)
        self.control_hz = 50
        self.substeps = self.physics_hz // self.control_hz
        self.smooth_coef = smooth_coef
        self.randomize = randomize
        self.yaw_range = np.radians(yaw_range_deg)      # curriculum: how far the target yaw may differ from the block yaw
        self.prev_pos_err = 0.0
        self.prev_yaw_err = 0.0

        self.site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.block_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "block")
        self.block_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "block_geom")
        self.table_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.mocap_id = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_pose")]
        self.block_qpos = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_joint")]
        self.block_dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_joint")]
        self.nominal_half = m.geom_size[self.block_geom].copy()        # (0.03, 0.02, 0.015)

        self.home = np.array([0, -0.8, 1.0, 0.6, 0])                   # 5 arm joints
        self.q_lo, self.q_hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
        self.q_mid, self.q_half = 0.5 * (self.q_lo + self.q_hi), 0.5 * (self.q_hi - self.q_lo)

        self.action_space = spaces.Box(-1, 1, (5,), np.float32)
        self.observation_space = spaces.Box(-5, 5, (29,), np.float32)
        self.q_target = self.home.copy()
        self.prev_action = np.zeros(5, np.float32)
        self.target_xy = np.zeros(2)
        self.target_yaw = 0.0
        self.steps = 0
        self.hold = 0
        self.success = False
        self.fault = ""
        self.action_change = 0.0
        self.max_pen = 0.0

    # ----- helpers -----
    def tip_pos(self):
        return self.data.site_xpos[self.site_id].copy()

    def block_pos(self):
        return self.data.xpos[self.block_body].copy()

    def block_yaw(self):
        w, x, y, z = self.data.xquat[self.block_body]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def errors(self):
        pos_err = float(np.linalg.norm(self.target_xy - self.block_pos()[:2]))
        yaw_err = float(wrap_yaw(self.target_yaw - self.block_yaw()))
        return pos_err, yaw_err

    def _randomize_block(self):
        m, rng = self.model, self.np_random
        s = rng.uniform(0.8, 1.2) if self.randomize else 1.0                 # size +-20%
        mass = rng.uniform(0.03, 0.08) if self.randomize else 0.05
        mu_b = rng.uniform(0.4, 0.9) if self.randomize else 0.6
        mu_t = rng.uniform(0.4, 0.9) if self.randomize else 0.6
        half = self.nominal_half * s
        m.geom_size[self.block_geom] = half
        m.geom_rbound[self.block_geom] = np.linalg.norm(half)               # keep collision bounds consistent
        m.geom_aabb[self.block_geom] = [0, 0, 0, *half]
        m.body_mass[self.block_body] = mass
        a, b, c = 2 * half
        m.body_inertia[self.block_body] = mass / 12 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
        m.geom_friction[self.block_geom, 0] = mu_b
        m.geom_friction[self.table_geom, 0] = mu_t
        mujoco.mj_setConst(m, self.data)
        return half, s, mass, mu_b, mu_t

    # ----- gym API -----
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mujoco.mj_resetData(self.model, self.data)
        half, s, mass, mu_b, mu_t = self._randomize_block()

        q = self.home + rng.uniform(-0.05, 0.05, 5)
        self.data.qpos[:5] = q
        self.data.qpos[5] = GRIPPER_CLOSED
        self.data.ctrl[:5] = q
        self.data.ctrl[5] = GRIPPER_CLOSED
        self.q_target = q.copy()
        self.prev_action = np.zeros(5, np.float32)

        while True:                                                      # block and target at least 6 cm apart
            bxy = rng.uniform(BLOCK_LO, BLOCK_HI)
            txy = rng.uniform(TARGET_LO, TARGET_HI)
            if np.linalg.norm(bxy - txy) > 0.06:
                break
        byaw = rng.uniform(-np.pi, np.pi)
        tyaw = byaw + rng.uniform(-self.yaw_range, self.yaw_range)
        self.target_xy, self.target_yaw = txy, float(tyaw)
        self.data.qpos[self.block_qpos:self.block_qpos + 3] = [bxy[0], bxy[1], half[2]]
        self.data.qpos[self.block_qpos + 3:self.block_qpos + 7] = [np.cos(byaw / 2), 0, 0, np.sin(byaw / 2)]
        self.data.mocap_pos[self.mocap_id] = [txy[0], txy[1], 0.001]
        self.data.mocap_quat[self.mocap_id] = [np.cos(tyaw / 2), 0, 0, np.sin(tyaw / 2)]
        self.model.geom_size[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_vis")] = [half[0], half[1], 0.0005]

        self.steps, self.hold, self.success, self.fault, self.action_change, self.max_pen = 0, 0, False, "", 0.0, 0.0
        mujoco.mj_forward(self.model, self.data)
        self.prev_pos_err, self.prev_yaw_err = self.errors()
        return self._get_obs(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        self.action_change = float(np.abs(action - self.prev_action).mean())
        self.prev_action = action.copy()
        self.q_target += action * 0.05
        self.q_target = np.clip(self.q_target, self.q_lo, self.q_hi)
        self.data.ctrl[:5] = self.q_target
        self.data.ctrl[5] = GRIPPER_CLOSED

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        for c in self.data.contact[:self.data.ncon]:                     # worst block penetration, checked once per policy step
            if self.block_geom in (c.geom1, c.geom2):
                self.max_pen = max(self.max_pen, -c.dist)
        mujoco.mj_kinematics(self.model, self.data)
        self.steps += 1

        pos_err, yaw_err = self.errors()
        inside = pos_err < POS_TOL and abs(yaw_err) < YAW_TOL
        self.hold = self.hold + 1 if inside else 0
        if self.hold >= HOLD_STEPS:
            self.success = True

        # Pre-push point: 6 cm behind the block centre, on the line from the target through the block, just above the table.
        bxy = self.block_pos()[:2]
        u = (self.target_xy - bxy) / max(np.linalg.norm(self.target_xy - bxy), 1e-6)
        pre_push = np.array([bxy[0] - 0.06 * u[0], bxy[1] - 0.06 * u[1], 0.02])
        d_pre = float(np.linalg.norm(self.tip_pos() - pre_push))
        reward = (-1.0 * d_pre                                           # get behind the block
                  + 20.0 * (self.prev_pos_err - pos_err)                 # progress: block moved closer to the target
                  + 2.0 * (abs(self.prev_yaw_err) - abs(yaw_err))        # progress: yaw got closer to the target yaw
                  - 2.0 * pos_err - 0.1 * abs(yaw_err)
                  + (1.0 if inside else 0.0)
                  - self.smooth_coef * self.action_change)
        self.prev_pos_err, self.prev_yaw_err = pos_err, yaw_err

        speed = float(np.linalg.norm(self.data.qvel[self.block_dof:self.block_dof + 3]))
        bp = self.block_pos()
        terminated = False
        if speed > FLING_SPEED:
            self.fault, terminated = "flung", True
        elif bp[2] > 0.06:
            self.fault, terminated = "lifted", True
        elif abs(bp[0] - 0.25) > 0.35 or abs(bp[1]) > 0.40:
            self.fault, terminated = "off_table", True
        if terminated:
            reward -= 10.0
        truncated = self.steps >= MAX_STEPS
        return self._get_obs(), reward, terminated, truncated, self._info()

    def _info(self):
        pos_err, yaw_err = self.errors()
        return {"is_success": self.success, "pos_err": pos_err, "yaw_err": yaw_err,
                "fault": self.fault, "action_change": self.action_change, "max_pen": self.max_pen,
                "tip": self.tip_pos(), "block": self.block_pos(), "block_yaw": self.block_yaw()}

    def _get_obs(self):
        q = self.data.qpos[:5]
        qd = self.data.qvel[:5]
        tip, bp = self.tip_pos(), self.block_pos()
        pos_err, yaw_err = self.errors()
        th = self.block_yaw()
        lin = self.data.qvel[self.block_dof:self.block_dof + 2]
        ang = self.data.qvel[self.block_dof + 5]
        obs = np.concatenate([
            (q - self.q_mid) / self.q_half,            # 5  joint angles
            qd * VEL_SCALE,                            # 5  joint speeds
            self.prev_action,                          # 5  previous action
            tip * POS_SCALE,                           # 3  fingertip position
            (bp - tip) * POS_SCALE,                    # 3  block relative to fingertip
            [np.sin(2 * th), np.cos(2 * th)],          # 2  block yaw (repeats every 180 deg)
            (self.target_xy - bp[:2]) * POS_SCALE,     # 2  target position relative to block
            [yaw_err / (np.pi / 2)],                   # 1  yaw error, wrapped to +-90 deg
            lin * 2.0, [ang / 5.0],                    # 3  block velocity (linear xy, yaw rate)
        ])
        return np.clip(obs, -5, 5).astype(np.float32)
