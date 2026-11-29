import mujoco

model = mujoco.MjModel.from_xml_path("mujoco_menagerie-main/robotstudio_so101/scene.xml")

print("timestep (seconds):", model.opt.timestep)
print("number of joints:", model.njnt)
print("number of actuators:", model.nu)

for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    low, high = model.jnt_range[i]
    print(name, low, high)