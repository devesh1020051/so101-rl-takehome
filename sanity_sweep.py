import numpy as np
import mujoco

model = mujoco.MjModel.from_xml_path("model_patched/scene_rl.xml")
data = mujoco.MjData(model)
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
home = np.array([0, -0.8, 1.0, 0.6, 0, 0.3])
names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(6)]
dt = model.opt.timestep

print(f"physics dt = {dt * 1000:.1f} ms ({1 / dt:.0f} Hz)")
print("joint           cmd(deg)  achieved(deg)     tip x      y      z   contacts")
for j in range(6):
    lo, hi = model.jnt_range[j]
    for frac in [0, 0.25, 0.5, 0.75, 1.0]:
        cmd = np.clip(lo + frac * (hi - lo), lo + 1e-3, hi - 1e-3)
        mujoco.mj_resetData(model, data)
        data.qpos[:6] = home
        data.ctrl[:6] = home
        mujoco.mj_forward(model, data)
        n_ramp, n_hold = int(1.5 / dt), int(0.5 / dt)
        for k in range(n_ramp + n_hold):
            s = min(1.0, (k + 1) / n_ramp)               # ramp the command over 1.5 s
            data.ctrl[j] = home[j] + s * (cmd - home[j])
            mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        tip = data.site_xpos[site_id]
        print(f"{names[j]:14s} {np.degrees(cmd):8.1f} {np.degrees(data.qpos[j]):12.1f}   "
              f"{tip[0]:7.3f} {tip[1]:6.3f} {tip[2]:6.3f}   {data.ncon}")