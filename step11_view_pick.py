import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("model_patched/scene_pick.xml")
data = mujoco.MjData(model)
home = np.array([0, -0.8, 1.0, 0.6, 0, 0.3])
data.qpos[:6] = home
data.ctrl[:6] = home
data.ctrl[5] = 1.5          # open the gripper wide (radians)
mujoco.mj_forward(model, data)

site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
print("tip position:", data.site_xpos[site].round(3))
print("tip frame axes (columns = x, y, z of the gripper in world):")
print(data.site_xmat[site].reshape(3, 3).round(2))

mujoco.viewer.launch(model, data)