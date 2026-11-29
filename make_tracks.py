"""Generate pools of reachable tracking trajectories. Every sampled point along a trajectory must be reachable
by IK with no contacts and tip height >= 2 cm. Usage: python make_tracks.py"""
import time
import numpy as np
import mujoco
from workspace import solve_ik, HOME, ARM, SCENE
from so101_track_env import track_point

MAX_JOINT_SPEED = 2.0      # rad/s: below the 2.5 rad/s action limit and the ~3.1 rad/s servo limit
model = mujoco.MjModel.from_xml_path(SCENE)
data = mujoco.MjData(model)
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")


def reachable(p, n_points=40):
    """IK along the trajectory, warm-started from the previous point. Returns max joint speed (rad/s) or None."""
    q_prev, qs = HOME[:ARM].copy(), []
    for k in range(n_points + 1):
        pt = track_point(p, k * p[4] / n_points)
        q, ok = solve_ik(model, data, site_id, pt, q_prev)
        if not ok:
            return None
        mujoco.mj_resetData(model, data)
        data.qpos[:ARM] = q
        data.qpos[ARM] = HOME[ARM]
        mujoco.mj_forward(model, data)
        if data.ncon > 0 or data.site_xpos[site_id][2] < 0.02:
            return None
        qs.append(q.copy())
        q_prev = q
    qs = np.array(qs)
    return float(np.abs(np.diff(qs, axis=0)).max() / (p[4] / n_points))


def make(n, seed):
    rng = np.random.default_rng(seed)
    out, speeds, tried = [], [], 0
    while len(out) < n:
        tried += 1
        p = np.array([rng.uniform(0.18, 0.32), rng.uniform(-0.10, 0.10), rng.uniform(0.08, 0.20),
                      rng.uniform(0.03, 0.07), rng.uniform(2.0, 4.0), rng.uniform(0, 2 * np.pi),
                      rng.integers(3), rng.integers(2)])
        v = reachable(p)
        if v is not None and v < MAX_JOINT_SPEED:      # reject paths the servos could not follow
            out.append(p)
            speeds.append(v)
    return np.array(out), np.array(speeds), len(out) / tried


if __name__ == "__main__":
    for name, n, seed in [("train", 2000, 1000), ("eval", 500, 2000)]:
        t0 = time.time()
        tracks, speeds, acc = make(n, seed)
        np.save(f"{name}_tracks.npy", tracks)
        print(f"{name}: {len(tracks)} trajectories, acceptance {100 * acc:.0f}%, max joint speed needed: "
              f"median {np.median(speeds):.2f}, max {speeds.max():.2f} rad/s  ({time.time() - t0:.0f} s)")
