"""Plot tracking error vs perturbation strength, with and without domain randomisation (DR).
Reads results/*.csv written by eval_track.py. Usage: python plot_track.py [results_dir]"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = sys.argv[1] if len(sys.argv) > 1 else "results"
groups = {"track_dr": "PPO trained WITH domain randomisation (3 seeds)",
          "track_nodr": "PPO trained WITHOUT domain randomisation (3 seeds)"}
colors = {"track_dr": "#1f77b4", "track_nodr": "#d62728", "classical": "#2ca02c"}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
table = {}
for key, label in groups.items():
    files = sorted(glob.glob(f"{folder}/{key}_seed*.csv"))
    if not files:
        continue
    dfs = [pd.read_csv(f) for f in files]
    s = dfs[0]["strength"].values
    err = np.array([d["mean_error_mm"].values for d in dfs])
    win = np.array([d["time_within_1cm_pct"].values for d in dfs])
    table[key] = (s, err, win)
    ax[0].errorbar(s, err.mean(0), yerr=err.std(0, ddof=1) if len(dfs) > 1 else None, marker="o", capsize=3, color=colors[key], label=f"{label}")
    ax[1].errorbar(s, win.mean(0), yerr=win.std(0, ddof=1) if len(dfs) > 1 else None, marker="o", capsize=3, color=colors[key], label=label)
try:
    c = pd.read_csv(f"{folder}/classical.csv")
    ax[0].plot(c["strength"], c["mean_error_mm"], "s--", color=colors["classical"], label="classical Jacobian tracker (no learning)")
    ax[1].plot(c["strength"], c["time_within_1cm_pct"], "s--", color=colors["classical"], label="classical Jacobian tracker")
except FileNotFoundError:
    pass
for a in ax:
    a.axvspan(0, 1, color="grey", alpha=0.12, label="DR training range")
    a.set_xlabel("perturbation strength s")
    a.grid(alpha=0.3)
ax[0].set_ylabel("mean tracking error (mm)"); ax[0].set_yscale("log"); ax[0].set_title("Tracking error (lower is better)")
ax[1].set_ylabel("time within 1 cm (%)"); ax[1].set_title("Time within 1 cm (higher is better)")
ax[0].legend(fontsize=7, loc="upper left")
fig.suptitle("s = 1: 3 steps latency, 0.5 deg backlash, +-30% PD gains", fontsize=9)
plt.tight_layout()
plt.savefig("track_robustness.png", dpi=150)
print("saved track_robustness.png\n")

print("mean +- std over seeds (mean error in mm):")
for key, (s, err, win) in table.items():
    print(f"  {key:11s}", "  ".join(f"s={x:g}: {m:5.1f}+-{sd:4.1f}" for x, m, sd in zip(s, err.mean(0), err.std(0, ddof=1) if len(err) > 1 else np.zeros(len(s)))))
