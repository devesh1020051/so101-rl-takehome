import argparse
import numpy as np
from stable_baselines3 import PPO
from so101_env import SO101Env

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--episodes", type=int, default=500)
p.add_argument("--seed", type=int, default=12345)       # fixed seed -> same episodes every time
args = p.parse_args()

model = PPO.load(args.checkpoint, device="cpu")
env = SO101Env(split="eval")                            # held-out targets, never used in training

success, final_err, reach_time, smooth = [], [], [], []
for ep in range(args.episodes):
    obs, info = env.reset(seed=args.seed + ep)
    done = False
    changes = []
    while not done:
        action, _ = model.predict(obs, deterministic=True)   # no exploration noise
        obs, r, terminated, truncated, info = env.step(action)
        changes.append(info["action_change"])
        done = terminated or truncated
    success.append(info["is_success"])
    final_err.append(info["dist"] * 1000)                    # metres -> mm
    if info["first_reach_step"] >= 0:
        reach_time.append(info["first_reach_step"] / env.control_hz)
    smooth.append(np.mean(changes))

print(f"checkpoint: {args.checkpoint}   episodes: {args.episodes}   seed: {args.seed}")
print(f"  success rate (1 cm, 0.5 s) : {100 * np.mean(success):.1f} %")
print(f"  mean final error           : {np.mean(final_err):.1f} mm  (median {np.median(final_err):.1f})")
print(f"  time to first reach        : {np.mean(reach_time):.2f} s  (reached in {len(reach_time)}/{args.episodes} episodes)")
print(f"  smoothness mean |delta a|  : {np.mean(smooth):.3f}")