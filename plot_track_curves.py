"""Learning curves for Track 4: training-episode tracking error vs environment steps, mean +- std over seeds.
Usage: python plot_track_curves.py   (reads logs/track_dr_seed*/ and logs/track_nodr_seed*/)"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EP_STEPS = 400
GRID = np.linspace(0, 1_000_000, 101)

def load_run(d):
    """Merge the env*.monitor.csv files of one run into (cumulative steps, error in mm), sorted by wall time."""
    dfs = [pd.read_csv(f, skiprows=1) for f in sorted(glob.glob(str(Path(d) / "env*.monitor.csv")))]
    df = pd.concat(dfs).sort_values("t")
    steps = np.arange(1, len(df) + 1) * EP_STEPS
    return steps, df["mean_dist"].to_numpy() * 1000

def smooth_on_grid(steps, y, width=200_000):
    return np.array([y[(steps > g - width) & (steps <= g)].mean() if ((steps > g - width) & (steps <= g)).any() else np.nan for g in GRID])

fig, ax = plt.subplots(figsize=(7, 4))
for name, label, color in (("track_dr", "with domain randomisation", "tab:blue"), ("track_nodr", "no randomisation", "tab:red")):
    runs = sorted(glob.glob(f"logs/{name}_seed*"))
    if not runs:
        print("no logs for", name); continue
    curves = np.array([smooth_on_grid(*load_run(r)) for r in runs])
    m, s = np.nanmean(curves, 0), np.nanstd(curves, 0)
    ax.plot(GRID / 1e6, m, color=color, label=f"{label} ({len(runs)} seeds)")
    ax.fill_between(GRID / 1e6, m - s, m + s, color=color, alpha=0.2)
    print(f"{name}: {len(runs)} seeds, final training error {m[-1]:.1f} +- {s[-1]:.1f} mm")
ax.set_yscale("log"); ax.set_xlabel("environment steps (millions)"); ax.set_ylabel("training tracking error (mm, log)")
ax.set_title("Track 4 learning curves (mean +- std over seeds)"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("track_learning_curves.png", dpi=150)
print("saved track_learning_curves.png")
