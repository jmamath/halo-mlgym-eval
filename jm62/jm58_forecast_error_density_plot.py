"""Kernel density of forecast error for Inkling's pick and greedy's pick at the forked JM-58 disagreements."""

import json
from getpass import getuser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
pairs = [p for p in json.loads((REPO / "trajectories" / getuser() / "jm58_forecast_errors.json").read_text())["forked_pairs"] if p["greedy_rmse"] < 1e6]
xs = np.linspace(-14000, 10000, 481)
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
for side, label, color, style, rug in (
    ("model", "Inkling's choice", "#257de0", "-", -0.012),
    ("greedy", "Lowest-forecast proposal", "#f47230", "--", -0.027),
):
    e = np.array([p[f"{side}_error"] for p in pairs], float)
    bw = 1.06 * e.std(ddof=1) * len(e) ** -0.2
    density = np.exp(-0.5 * ((xs[:, None] - e[None]) / bw) ** 2).sum(1) / (len(e) * bw * np.sqrt(2 * np.pi)) * 1000
    ax.plot(xs, density, color=color, ls=style, lw=2, label=f"{label}, mean " + f"{e.mean():,.0f}".replace("-", "−"))
    ax.fill_between(xs, density, color=color, alpha=0.1)
    ax.plot(e, np.full_like(e, rug), "|", color=color, ms=10, mew=2)
ax.axvline(0, color="#c2c2c2", lw=1)
ax.set_xlim(-14000, 10000)
ax.set_ylim(-0.04, 0.13)
ax.set_yticks([0, 0.04, 0.08, 0.12])
ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace("-", "−"))
ax.set_xlabel("Forecast error = forecast − actual validation RMSE (negative: too optimistic)")
ax.set_ylabel("Density per 1,000 RMSE")
ax.grid(axis="y", color="#e7e7e7")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Inkling Mini's forecasts were too optimistic", fontsize=11, loc="left")
fig.text(0.01, 0.01, "Gaussian kernel, Silverman bandwidth (~2,100). Ticks: individual errors. 15 decision points; one broken model left out.",
         fontsize=7, color="#666666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
(REPO / "jm62" / "figures").mkdir(exist_ok=True)
fig.savefig(REPO / "jm62" / "figures" / "forecast_error_density.png")
