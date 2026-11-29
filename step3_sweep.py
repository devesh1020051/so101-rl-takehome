import mujoco

joint = 1      # shoulder_lift
step = 0.3     # radians

for kv in [2.731, 5, 10, 15, 25, 40]:
    model = mujoco.MjModel.from_xml_path("model_patched/scene.xml")
    data = mujoco.MjData(model)
    model.actuator_biasprm[:, 2] = -kv      # sets the brake strength for all motors

    n = int(2.0 / model.opt.timestep)       # 2 seconds of steps
    for _ in range(n):
        mujoco.mj_step(model, data)

    start = data.qpos[joint]
    target = start + step
    data.ctrl[joint] = target

    peak = start
    t90 = None
    for i in range(n):
        mujoco.mj_step(model, data)
        angle = data.qpos[joint]
        peak = max(peak, angle)
        if t90 is None and angle >= start + 0.9 * step:
            t90 = (i + 1) * model.opt.timestep

    overshoot = 100 * (peak - target) / step
    print(f"kv = {kv:6.2f}   overshoot = {overshoot:5.1f} %   time to 90% = {t90 * 1000:4.0f} ms")