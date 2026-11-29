"""Prints the Track 4 results as markdown tables: mean +- sample std (n-1) over seeds. Reads results/*.csv"""
import glob
import numpy as np
import pandas as pd

groups = {"DR": "results/track_dr_seed*.csv", "No DR": "results/track_nodr_seed*.csv", "Classical": "results/classical.csv"}
cols = [("mean_error_mm", "Mean error (mm)", "{:.1f}"), ("time_within_1cm_pct", "Time within 1 cm (%)", "{:.1f}"),
        ("smoothness", "Smoothness mean abs(delta a)", "{:.3f}")]
data = {}
for g, pat in groups.items():
    files = sorted(glob.glob(pat))
    data[g] = [pd.read_csv(f) for f in files]
    print(f"{g}: {len(files)} file(s)")
strengths = data["DR"][0]["strength"].to_numpy()
for col, title, fmt in cols:
    print(f"\n**{title}**\n\n| s | " + " | ".join(groups) + " |\n|---|" + "---|" * len(groups))
    for i, s in enumerate(strengths):
        cells = []
        for g in groups:
            v = np.array([d[col].iloc[i] for d in data[g]])
            cells.append(fmt.format(v.mean()) + (" ± " + fmt.format(v.std(ddof=1)) if len(v) > 1 else ""))
        print(f"| {s:g} | " + " | ".join(cells) + " |")
