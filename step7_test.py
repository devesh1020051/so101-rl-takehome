import numpy as np
from so101_env import SO101Env

env = SO101Env()
obs, info = env.reset(seed=0)
print("observation shape:", obs.shape)
print("target:", info["target"].round(3), "  tip:", info["tip"].round(3), "  distance:", round(info["dist"], 3), "m")
print("obs min/max:", obs.min().round(2), obs.max().round(2))

for i in range(5):
    action = env.action_space.sample()      # random action
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"step {i+1}  reward = {reward:.3f}   distance = {info['dist']:.3f} m")