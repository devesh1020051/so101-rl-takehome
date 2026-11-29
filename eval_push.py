import argparse
import numpy as np
from stable_baselines3 import PPO
from so101_push_env import SO101PushEnv

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)        # a .zip file, or the word "zero" or "random" for baselines
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--seed", type=int, default=12345)    # fixed seed -> the same episodes every time
p.add_argument("--yaw-range", type=float, default=90.0)   # 90 = the full task
args = p.parse_args()

model = None if args.checkpoint in ("zero", "random") else PPO.load(args.checkpoint, device="cpu")
env = SO101PushEnv(yaw_range_deg=args.yaw_range)
env.action_space.seed(0)

success, pos_err, yaw_err, smooth, pen, t_first, faults = [], [], [], [], [], [], {}
for ep in range(args.episodes):
    obs, info = env.reset(seed=args.seed + ep)
    done, changes, first = False, [], None
    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        elif args.checkpoint == "random":
            action = env.action_space.sample()
        else:
            action = np.zeros(5, dtype=np.float32)
        obs, r, te, tr, info = env.step(action)
        changes.append(info["action_change"])
        if info["is_success"] and first is None:
            first = env.steps / env.control_hz
        done = te or tr
    success.append(info["is_success"])
    pos_err.append(1000 * info["pos_err"])
    yaw_err.append(np.degrees(abs(info["yaw_err"])))
    smooth.append(np.mean(changes))
    pen.append(1000 * info["max_pen"])
    if first is not None:
        t_first.append(first)
    key = info["fault"] or "none"
    faults[key] = faults.get(key, 0) + 1

print(f"checkpoint: {args.checkpoint}   episodes: {args.episodes}   seed: {args.seed}   yaw range: {args.yaw_range:.0f} deg")
print(f"  success (2 cm, 10 deg, 0.5 s)  : {100 * np.mean(success):.1f} %")
print(f"  final position within 2 cm     : {100 * np.mean(np.array(pos_err) < 20):.1f} %   (position only, ignoring yaw)")
print(f"  final block position error     : {np.mean(pos_err):.1f} mm  (median {np.median(pos_err):.1f})")
print(f"  final block yaw error          : {np.mean(yaw_err):.1f} deg (median {np.median(yaw_err):.1f})")
print(f"  time to first success          : {np.mean(t_first) if t_first else float('nan'):.2f} s  ({len(t_first)}/{args.episodes} episodes)")
print(f"  smoothness mean |delta a|      : {np.mean(smooth):.3f}")
print(f"  episode endings                : {faults}")
print(f"  episodes with block penetration > 2 mm: {sum(p_ > 2 for p_ in pen)}/{args.episodes}")
