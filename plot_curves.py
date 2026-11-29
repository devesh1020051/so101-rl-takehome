import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for seed in (0, 1, 2):
    frames = []
    for f in glob.glob(f"logs/b1s03_seed{seed}/env*.monitor.csv"):
        df = pd.read_csv(f, skiprows=1)            # first line is a comment header
        df["steps"] = df["l"].cumsum() * 4         # 4 parallel envs -> approx total steps
        frames.append(df)
    df = pd.concat(frames).sort_values("steps")
    k = 200                                        # smoothing window (episodes)
    ax[0].plot(df["steps"], df["r"].rolling(k).mean(), label=f"seed {seed}")
    ax[1].plot(df["steps"], 100 * df["is_success"].rolling(k).mean(), label=f"seed {seed}")

ax[0].set_title("Episode reward (smoothed)"); ax[0].set_xlabel("environment steps")
ax[1].set_title("Training success rate (%)"); ax[1].set_xlabel("environment steps")
ax[0].legend(); ax[1].legend()
plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)
print("saved learning_curves.png")