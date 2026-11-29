import numpy as np
from stable_baselines3 import PPO
from so101_env import SO101Env

model = PPO.load("checkpoints/b1s03_seed1.zip", device="cpu")   # seed 1 had the most failures (5)
env = SO101Env(split="eval")

for ep in range(500):
    obs, info = env.reset(seed=12345 + ep)
    done, min_dist, contacts = False, 9.9, 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(action)
        min_dist = min(min_dist, info["dist"])
        contacts += env.data.ncon > 0
        done = te or tr
    if not info["is_success"]:
        print(f"ep {ep:3d}  target {info['target'].round(3)}  final {1000*info['dist']:.1f} mm  "
              f"closest {1000*min_dist:.1f} mm  steps with contact {contacts}  first reach {info['first_reach_step']}")