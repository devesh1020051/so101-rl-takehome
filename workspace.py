import numpy as np
import mujoco

SCENE = "model_patched/scene_rl.xml"
BOX_LO = np.array([0.08, -0.25, 0.03])     # sampling box (metres): x, y, z
BOX_HI = np.array([0.40, 0.25, 0.30])
ARM = 5                                    # pan, lift, elbow, wrist_flex, wrist_roll
HOME = np.array([0, -0.8, 1.0, 0.6, 0, 0.3])


def solve_ik(model, data, site_id, target, q0, iters=80):
    """Find joint angles that put the tip at `target`. Returns (angles, success)."""
    lo, hi = model.jnt_range[:ARM, 0], model.jnt_range[:ARM, 1]
    q = q0.copy()
    jac = np.zeros((3, model.nv))
    for _ in range(iters):
        data.qpos[:ARM] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)                  # needed before computing the jacobian
        err = target - data.site_xpos[site_id]
        if np.linalg.norm(err) < 1e-3:                 # within 1 mm
            return q, True
        mujoco.mj_jacSite(model, data, jac, None, site_id)
        J = jac[:, :ARM]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-2 * np.eye(3), err)   # damped least squares step
        q = np.clip(q + dq, lo, hi)
    data.qpos[:ARM] = q
    mujoco.mj_kinematics(model, data)
    return q, np.linalg.norm(target - data.site_xpos[site_id]) < 1e-3


def sample_reachable_targets(n, seed):
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    rng = np.random.default_rng(seed)
    lo, hi = model.jnt_range[:ARM, 0], model.jnt_range[:ARM, 1]

    targets, tried = [], 0
    while len(targets) < n:
        cand = rng.uniform(BOX_LO, BOX_HI)
        tried += 1
        for attempt in range(6):                       # try a few starting guesses
            q0 = HOME[:ARM] if attempt == 0 else rng.uniform(lo, hi)
            q, ok = solve_ik(model, data, site_id, cand, q0)
            if not ok:
                continue
            mujoco.mj_resetData(model, data)           # check that this pose touches nothing
            data.qpos[:ARM] = q
            data.qpos[ARM] = HOME[ARM]
            mujoco.mj_forward(model, data)
            if data.ncon == 0 and data.site_xpos[site_id][2] >= 0.02:
                targets.append(cand)
                break
    return np.array(targets), len(targets) / tried


if __name__ == "__main__":
    for name, n, seed in [("train", 20000, 1000), ("eval", 2000, 2000)]:
        t, acc = sample_reachable_targets(n, seed)
        np.save(f"{name}_targets.npy", t)
        print(name, t.shape, f"acceptance {100 * acc:.1f}%", "min", t.min(0).round(3), "max", t.max(0).round(3))