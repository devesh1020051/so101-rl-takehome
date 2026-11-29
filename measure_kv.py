"""Measures the servo step response (0.3 rad step) of the patched model, in two arm poses. Prints overshoot and time to 90 %."""
import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path("model_patched/scene_rl.xml")
d = mujoco.MjData(m)
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(5)]
print(f"kp = {m.actuator_gainprm[0,0]:.2f}, kv = {-m.actuator_biasprm[0,2]:.2f}, force limit = {m.actuator_forcerange[0,1]:.3f}, dt = {m.opt.timestep}")
poses = {"home pose": np.array([0, -0.8, 1.0, 0.6, 0, 0.3]),
         "stretched pose": np.array([0, 0.0, 0.0, 0.0, 0, 0.3])}
for pname, q0 in poses.items():
    print(f"\n{pname}: 0.3 rad step on each joint")
    for j in range(5):
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = q0; d.ctrl[:6] = q0
        mujoco.mj_forward(m, d)
        for _ in range(500): mujoco.mj_step(m, d)         # settle
        start = d.qpos[j]
        step = 0.3 if start + 0.3 < m.jnt_range[j, 1] else -0.3
        d.ctrl[j] = start + step
        tr = []
        for _ in range(500):
            mujoco.mj_step(m, d); tr.append(d.qpos[j])
        tr = (np.array(tr) - start) * np.sign(step)
        ov = max(0.0, tr.max() - 0.3) / 0.3 * 100
        t90 = (np.argmax(tr >= 0.27) + 1) * m.opt.timestep * 1000
        print(f"  {names[j]:14s} overshoot {ov:5.1f} %   time to 90 % {t90:4.0f} ms")
