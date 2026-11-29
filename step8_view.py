import time
import numpy as np
import mujoco.viewer
from so101_env import SO101Env

env = SO101Env()
env.reset(seed=0)                      # change the seed to get a different target

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    t = 0
    while viewer.is_running() and t < 1000:
        # smooth back-and-forth motion on 5 joints (a = delta of the joint target)
        action = np.array([
            0.4 * np.cos(t / 40),      # shoulder_pan: swings left and right
            0.15 * np.cos(t / 30),     # shoulder_lift
            0.3 * np.cos(t / 35),      # elbow_flex
            0.3 * np.cos(t / 25),      # wrist_flex
            0.5 * np.cos(t / 20),      # wrist_roll
        ], dtype=np.float32)

        with viewer.lock():            # stop the viewer reading while we change the simulation
            env.step(action)
        viewer.sync()                  # redraw
        time.sleep(1 / env.control_hz) # run at real-time speed (50 steps per second)
        t += 1