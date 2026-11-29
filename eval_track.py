import argparse
import csv
import numpy as np
import mujoco
from so101_track_env import SO101TrackEnv, SETTLE_STEPS, MAX_STEPS

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)            # a .zip policy, or the word "classical" or "zero" for baselines
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--seed", type=int, default=12345)        # fixed seed -> the same trajectories every time
p.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0])
p.add_argument("--out", type=str, default=None)          # optional csv with the results
args = p.parse_args()

env = SO101TrackEnv(split="eval")                        # held-out trajectories, never used in training
model = None
if args.checkpoint not in ("classical", "zero"):
    from stable_baselines3 import PPO
    model = PPO.load(args.checkpoint, device="cpu")
jac = np.zeros((3, env.model.nv))


def classical(kp=6.0):
    """Model-based baseline: Jacobian pseudo-inverse with target-velocity feed-forward. No learning."""
    mujoco.mj_comPos(env.model, env.data)
    mujoco.mj_jacSite(env.model, env.data, jac, None, env.site_id)
    J = jac[:, :5]
    tgt = env.target_at(env.steps)
    vel = (env.target_at(env.steps + 1) - tgt) / env.dt
    v = vel + kp * (tgt - env.tip_pos())
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), v) * env.dt
    return np.clip(dq / 0.05, -1, 1).astype(np.float32)


print(f"checkpoint: {args.checkpoint}   episodes per strength: {args.episodes}   seed: {args.seed}")
print("strength | mean error (mm) | median (mm) | time within 1 cm (%) | smoothness |delta a|")
rows = []
for s in args.strengths:
    errs, within, smooth = [], [], []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep, options={"strength": s})
        d, changes = [], []
        for t in range(MAX_STEPS):
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            elif args.checkpoint == "classical":
                action = classical()
            else:
                action = np.zeros(5, dtype=np.float32)
            obs, r, te, tr, info = env.step(action)
            d.append(info["dist"])
            changes.append(info["action_change"])
        d = np.array(d[SETTLE_STEPS:])                   # ignore the first 2 s (the arm still has to reach the path)
        errs.append(1000 * d.mean())
        within.append(100 * (d < 0.01).mean())
        smooth.append(np.mean(changes))
    rows.append((s, np.mean(errs), np.median(errs), np.mean(within), np.mean(smooth)))
    print(f"   {s:4.1f}  |     {np.mean(errs):6.1f}      |   {np.median(errs):6.1f}    |       {np.mean(within):5.1f}          |   {np.mean(smooth):.3f}")

if args.out:
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strength", "mean_error_mm", "median_error_mm", "time_within_1cm_pct", "smoothness"])
        w.writerows(rows)
    print("saved", args.out)
