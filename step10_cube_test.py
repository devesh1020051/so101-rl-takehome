import numpy as np
import mujoco

model = mujoco.MjModel.from_xml_path("model_patched/scene_pick.xml")
data = mujoco.MjData(model)
home = np.array([0, -0.8, 1.0, 0.6, 0, 0.3])
data.qpos[:6] = home
data.ctrl[:6] = home
mujoco.mj_forward(model, data)

cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
print("qpos size:", model.nq, "  (6 arm joints + 7 for the cube: position + rotation)")

for second in range(1, 4):
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    print(f"t = {second} s   cube position = {data.xpos[cube_id].round(4)}   cube speed = {np.linalg.norm(data.qvel[6:9]):.5f} m/s")