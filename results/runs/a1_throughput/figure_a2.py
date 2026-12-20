"""Figure A2: questions per hour against clients, batcher on and off. Reads throughput.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
data = json.load(open(here / "throughput.json", encoding="utf-8"))
rate = {(s["clients"], s["batcher"]): s["questions_per_hour"] for s in data["settings"]}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})

fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
clients = [1, 4, 8]
for on, color, marker, name in [(True, "#257de0", "o", "batcher on"), (False, "#f47230", "s", "batcher off")]:
    y = [rate[c, on] for c in clients]
    ax.plot(clients, y, color=color, marker=marker, lw=2, ms=8, mec="white", mew=1.5, label=name, clip_on=False, zorder=3)
    for c, v in zip(clients, y):
        if c > 1:
            ax.annotate(f"{v:.0f}", (c, v), (0, 8 if on else -15), textcoords="offset points", ha="center", color=INK)
ax.annotate(f"{rate[1, True]:.0f} / {rate[1, False]:.0f}", (1, rate[1, True]), (0, -17), textcoords="offset points", ha="center", color=INK)
t1 = data["task1_questions_per_hour"]
ax.axhline(t1, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
ax.text(0.5, t1 + 5, f"Task 1 runner, batch 8, 1,000 questions: {t1}", color=MUTED, va="bottom")
ax.set(xlim=(0.4, 8.6), ylim=(0, 360), xticks=clients, xlabel="Clients at the same time", ylabel="Questions per hour")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#b5b5b5")
ax.legend(loc="lower right", facecolor="white", edgecolor="none", framealpha=1)
fig.savefig(here / "figure_a2.png", dpi=220)
fig.savefig(here / "figure_a2.pdf")
