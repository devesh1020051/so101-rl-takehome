"""Failure analysis for Track 4: where do the worst episodes come from?
Usage: python find_track_failures.py --checkpoint checkpoints/track_dr_seed0.zip --strength 1.0
Prints the error distribution, the 3 worst held-out episodes (with their trajectory type / plane / period)
and saves error-vs-time plots for them to failures_<name>_s<strength>.png"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from so101_track_env import SO101TrackEnv, SETTLE_STEPS, MAX_STEPS

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--strength", type=float, default=1.0)
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--seed", type=int, default=12345)
args = p.parse_args()

model = PPO.load(args.checkpoint, device="cpu")
env = SO101TrackEnv(split="eval")
rows, curves = [], {}
for ep in range(args.episodes):
    obs, info = env.reset(seed=args.seed + ep, options={"strength": args.strength})
    tr = env.track
    d = []
    for t in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, te, tru, info = env.step(action)
        d.append(info["dist"])
    d = np.array(d) * 1000
    rows.append((args.seed + ep, d[SETTLE_STEPS:].mean(), tr[4], int(tr[7]), int(tr[6]), tr[3], info["latency"]))
    curves[args.seed + ep] = d

err = np.array([r[1] for r in rows])
print(f"{args.checkpoint} at strength {args.strength}: {args.episodes} episodes")
print(f"mean {err.mean():.1f} mm | median {np.median(err):.1f} | 90th pct {np.percentile(err, 90):.1f} | worst {err.max():.1f} | episodes above 10 mm: {(err > 10).sum()}")
pat, plane = ["circle", "figure-8"], ["xy (horizontal)", "xz", "yz"]
order = np.argsort(err)[::-1]
print("\nworst 3 episodes:   seed | mean err (mm) | pattern | plane | period (s) | radius (cm)")
for i in order[:3]:
    s, e, T, pt, pl, rad, lat = rows[i]
    print(f"   {s} | {e:6.1f} | {pat[pt]} | {plane[pl]} | {T:.2f} | {rad*100:.1f}")
# does error relate to how FAST the target moves? (speed = 2*pi*r/T)
speed = np.array([2 * np.pi * r[5] / r[2] for r in rows])
corr = np.corrcoef(speed, err)[0, 1]
print(f"\ncorrelation between target speed and episode error: {corr:.2f}")
fast = speed > np.median(speed)
print(f"mean error, faster half of trajectories: {err[fast].mean():.1f} mm | slower half: {err[~fast].mean():.1f} mm")
for k, pt in enumerate(pat):
    m = np.array([r[3] == k for r in rows])
    if m.any(): print(f"mean error, {pt}: {err[m].mean():.1f} mm ({m.sum()} episodes)")

fig, ax = plt.subplots(figsize=(7, 3.5))
t = np.arange(MAX_STEPS) / 50
for i in order[:3]:
    ax.plot(t, curves[rows[i][0]], label=f"seed {rows[i][0]} ({rows[i][1]:.0f} mm)")
ax.plot(t, np.median(np.array(list(curves.values())), 0), "k--", label="median episode")
ax.axvline(SETTLE_STEPS / 50, color="gray", ls=":"); ax.set_yscale("log")
ax.set_xlabel("time (s)"); ax.set_ylabel("tip-to-target distance (mm)")
ax.set_title(f"worst episodes, strength {args.strength:g}"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
out = f"failures_{Path(args.checkpoint).stem}_s{args.strength:g}.png"
fig.savefig(out, dpi=150); print("saved", out)
