import mujoco

model = mujoco.MjModel.from_xml_path("model_patched/scene.xml")
data = mujoco.MjData(model)

joint = 1      # 0=pan, 1=lift, 2=elbow, 3=wrist_flex, 4=wrist_roll, 5=gripper
step = 0.3     # size of the jump, in radians

# 1. let the arm settle for 2 seconds
for _ in range(int(2.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)

# 2. command a sudden jump
start = data.qpos[joint]
target = start + step
data.ctrl[joint] = target

# 3. run and record
peak = start
for i in range(int(2.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)
    angle = data.qpos[joint]
    peak = max(peak, angle)
    if i % 10 == 0:
        print(f"t = {i * model.opt.timestep:.3f} s   angle = {angle:.3f}   (target {target:.3f})")

overshoot = peak - target
print()
print("overshoot (radians):", round(overshoot, 3))
print("overshoot as % of the jump:", round(100 * overshoot / step, 1))