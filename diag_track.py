"""Failure analysis: which perturbation breaks the policy? Switches on ONE perturbation at a time.
Usage: python diag_track.py --checkpoint checkpoints/track_dr_seed0.zip"""
import argparse
import numpy as np
from stable_baselines3 import PPO
from so101_track_env import SO101TrackEnv, SETTLE_STEPS, MAX_STEPS

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--seed", type=int, default=12345)
args = p.parse_args()

model = PPO.load(args.checkpoint, device="cpu")
env = SO101TrackEnv(split="eval")
print(f"checkpoint: {args.checkpoint}   {args.episodes} episodes per cell   (mean tracking error in mm; strength 1 = nominal)")
strengths = [1.0, 1.5, 2.0, 3.0]
print("only this perturbation on |" + "".join(f"   s={s:<4g}" for s in strengths) + "   (what it means at s=2)")
meaning = {"latency": "6 steps late", "backlash": "1.0 deg play", "gain": "+-60% kp/kv"}
for comp in ("latency", "backlash", "gain"):
    cells = []
    for s in strengths:
        errs = []
        for ep in range(args.episodes):
            obs, info = env.reset(seed=args.seed + ep, options={"strength": s, "components": (comp,)})
            d = []
            for t in range(MAX_STEPS):
                action, _ = model.predict(obs, deterministic=True)
                obs, r, te, tr, info = env.step(action)
                d.append(info["dist"])
            errs.append(1000 * np.mean(d[SETTLE_STEPS:]))
        cells.append(np.mean(errs))
    print(f"{comp:24s}|" + "".join(f"  {c:6.1f} " for c in cells) + f"   {meaning[comp]}")
