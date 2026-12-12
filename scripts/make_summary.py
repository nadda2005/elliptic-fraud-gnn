"""Draws the three summary cards at the top of the README (figures/summary.png)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG, CARD, EDGE = "#0D1117", "#161B22", "#30363D"
cards = [
    ("0.784", "Random Forest PR-AUC", "no graph, and still the best model", "#E3B341"),
    ("1 of 3", "GNNs beat a graph-free MLP", "only GraphSAGE; GCN and GAT do worse", "#FF7B72"),
    ("0.82 → 0.03", "Best F1 before / after t = 43", "every model fails when fraud changes", "#58A6FF"),
]
fig = plt.figure(figsize=(12.8, 2.6), dpi=150, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 3); ax.set_ylim(0, 1); ax.axis("off")
for i, (big, title, sub, color) in enumerate(cards):
    x = i + 0.04
    ax.add_patch(FancyBboxPatch((x, 0.08), 0.92, 0.84, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=CARD, ec=EDGE, lw=1.2, mutation_aspect=3))
    ax.add_patch(FancyBboxPatch((x + 0.06, 0.80), 0.10, 0.025, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=color, ec="none", mutation_aspect=3))
    ax.text(x + 0.06, 0.56, big, color=color, fontsize=30, fontweight="bold", va="center")
    ax.text(x + 0.06, 0.30, title, color="#E6EDF3", fontsize=12.5, fontweight="bold", va="center")
    ax.text(x + 0.06, 0.17, sub, color="#8B949E", fontsize=10.5, va="center")
fig.savefig("figures/summary.png", facecolor=BG)
print("saved figures/summary.png")
