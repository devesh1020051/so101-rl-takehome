import numpy as np
from so101_env import SO101Env

env = SO101Env()
env.reset(seed=0)

print("push shoulder_pan with action +1 for 20 steps")
for i in range(20):
    obs, reward, terminated, truncated, info = env.step(np.array([1, 0, 0, 0, 0], dtype=np.float32))
    if i % 5 == 4:
        print(f"step {i + 1:2d}  tip = {info['tip'].round(3)}")

print("now hold still until the episode ends")
count = 20
while not truncated:
    obs, reward, terminated, truncated, info = env.step(np.zeros(5, dtype=np.float32))
    count += 1
print("episode ended after", count, "steps =", count / env.control_hz, "seconds")