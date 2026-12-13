"""Figure 2 of the write-up: how measured outcomes were collected, drawn from the first two decision points of seed 201."""

import json
from getpass import getuser
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "trajectories" / getuser()
FIGURES = REPO / "jm62" / "figures"
RUN = HERE / "2026-12-10_1115__inkling-2-mini__100steps__jm62-collect-s201"
OUT = FIGURES / "collection_tree.png"

MAIN = "#333333"
REPLAY = "#9a9a9a"
BEST = "#2a7de1"


def box(ax, x, y, text, edge, bold=False, width=2.0):
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, fontweight="bold" if bold else "normal",
            bbox={"boxstyle": "round,pad=0.45", "fc": "white", "ec": edge, "lw": 2.2 if bold else 1.3})


def edge(ax, x0, y0, x1, y1, main):
    ax.plot([x0, x1], [y0, y1], color=MAIN if main else REPLAY, lw=2.4 if main else 1.4,
            ls="-" if main else (0, (4, 3)), zorder=0)


def main() -> None:
    points = json.loads((RUN / "outcomes.json").read_text())["points"]
    n_points = len(points)
    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=150)
    ax.set_xlim(0, 13.4)
    ax.set_ylim(-3.6, 1.9)
    ax.axis("off")

    box(ax, 0.8, 0, "Start\nstarter train.py\nval 42,555", MAIN)
    x_prev = 1.55
    for i, point in enumerate(points[:2]):
        xd, xo = 2.7 + i * 4.6, 4.9 + i * 4.6
        edge(ax, x_prev, 0, xd, 0, True)
        ax.plot(xd, 0, "o", color=MAIN, markersize=13, zorder=2)
        ax.text(xd - 0.2, 0.22, f"Decision {point['decision']}", ha="right", fontsize=10, fontweight="bold")
        ax.text(xd - 0.2, -0.38, f"Inkling picks {point['choice']}", ha="right", fontsize=9, color=MAIN)
        best = min(point["proposals"], key=lambda p: p["rmse"])
        others = [p for p in point["proposals"] if not p["chosen"]]
        ys = {p["id"]: y for p, y in zip(others, (1.1, -1.25, -2.35))}
        for p in point["proposals"]:
            y = 0 if p["chosen"] else ys[p["id"]]
            edge(ax, xd, 0, xo - 0.8, y, p["chosen"])
            label = "run continues" if p["chosen"] else "replayed"
            text = (f"{p['id']} ({label})\nforecast {p['forecast_rmse']:,.0f}\nmeasured {p['rmse']:,.0f}")
            is_best = p is best
            box(ax, xo, y, text, BEST if is_best else (MAIN if p["chosen"] else REPLAY), bold=is_best)
        x_prev = xo + 0.8

    edge(ax, x_prev, 0, 11.75, 0, True)
    box(ax, 12.45, 0, f"Decisions 3–{n_points}\nsame pattern,\nuntil the $0.06\nbudget is spent", MAIN)

    ax.text(0.15, -3.5,
            "Solid: the main run follows Inkling's pick. Dashed: each other proposal is replayed from the state saved "
            "before the choice, until its first successful validate (at most 15 steps).\n"
            "Each decision point thus gives four measured validation RMSEs, one per proposal: one training example. "
            "Blue: the proposal with the best measured RMSE at that point.",
            fontsize=9, color="#444444", va="bottom")
    ax.set_title("Collecting measured outcomes: seed 201, first two decision points", fontsize=12.5, pad=10)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
