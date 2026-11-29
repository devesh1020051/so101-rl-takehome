import mujoco

model = mujoco.MjModel.from_xml_path("model_patched/scene_rl.xml")
data = mujoco.MjData(model)

# a "site" is a marked point on the robot; this one is the gripper tip
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

physics_hz = round(1 / model.opt.timestep)
control_hz = 50
substeps = physics_hz // control_hz
print("physics_hz:", physics_hz, "  control_hz:", control_hz, "  substeps:", substeps)

# ask the arm to go to a bent-over pose
data.ctrl[1] = -0.8   # shoulder_lift
data.ctrl[2] = 1.0    # elbow_flex
data.ctrl[3] = 0.6    # wrist_flex

for step in range(50):                 # 50 policy steps
    for _ in range(substeps):          # 10 physics steps per policy step
        mujoco.mj_step(model, data)
    if step % 5 == 0:
        tip = data.site_xpos[site_id]
        print(f"step {step:2d}   t = {data.time:.2f} s   tip = {tip.round(3)}")

print("final tip:", data.site_xpos[site_id].round(3), "  time:", round(data.time, 2), "s")