"""Draws the README banner: the Bitcoin transaction graph at one time step,
illicit transactions in red, licit in blue, unknown in grey.

Run it after the notebook has downloaded the data:  python scripts/make_banner.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

RAW = Path("data/elliptic/raw")
OUT = Path("figures/banner.png")
TIME_STEP = 32
BG, UNKNOWN, LICIT, ILLICIT = "#0D1117", "#2D333B", "#3D7BC4", "#FF4D4D"

feat = pd.read_csv(RAW / "elliptic_txs_features.csv", header=None, usecols=[0, 1], names=["txId", "t"])
classes = pd.read_csv(RAW / "elliptic_txs_classes.csv").set_index("txId")["class"]
edges = pd.read_csv(RAW / "elliptic_txs_edgelist.csv")

ids = set(feat.loc[feat.t == TIME_STEP, "txId"])
g = nx.Graph()
g.add_edges_from(edges[edges.txId1.isin(ids) & edges.txId2.isin(ids)].itertuples(index=False))

# every time step is a single connected component: draw all of it
pos = nx.spring_layout(g, k=0.9 / np.sqrt(g.number_of_nodes()), iterations=60, seed=7)
xy = np.array([pos[n] for n in g.nodes])
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
pos = {n: (0.42 + 0.57 * x, 0.04 + 0.92 * y) for n, (x, y) in zip(g.nodes, xy)}   # leave room for the title

kind = {n: classes.get(n, "unknown") for n in g.nodes}
fig = plt.figure(figsize=(12.8, 4.2), dpi=150)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.patch.set_facecolor(BG)
nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#30363D", width=0.5, alpha=0.8)
for label, color, size, glow in (("unknown", UNKNOWN, 5, False), ("2", LICIT, 9, False), ("1", ILLICIT, 16, True)):
    nodes = [n for n in g.nodes if kind[n] == label]
    if glow:
        nx.draw_networkx_nodes(g, pos, nodelist=nodes, ax=ax, node_size=size * 6, node_color=color,
                               alpha=0.15, linewidths=0)
    nx.draw_networkx_nodes(g, pos, nodelist=nodes, ax=ax, node_size=size, node_color=color, linewidths=0)

# a soft dark panel behind the title, fading into the graph
for i in range(60):
    ax.axvspan(0, 0.40 + i * 0.0035, color=BG, alpha=0.035, lw=0)
ax.axvspan(0, 0.385, color=BG, alpha=0.9, lw=0)
ax.text(0.035, 0.66, "Fraud Detection", color="#E6EDF3", fontsize=34, fontweight="bold", va="center")
ax.text(0.035, 0.50, "on the Elliptic Bitcoin Graph", color="#E6EDF3", fontsize=20, va="center")
ax.text(0.035, 0.34, "GCN · GraphSAGE · GAT  vs  Random Forest · MLP", color="#8B949E", fontsize=12.5, va="center")
for i, (c, t) in enumerate(((ILLICIT, "illicit"), (LICIT, "licit"), ("#6E7681", "unknown"))):
    x = 0.035 + i * 0.085
    ax.scatter([x], [0.17], s=60, color=c, zorder=5); ax.text(x + 0.012, 0.17, t, color="#C9D1D9", fontsize=11, va="center")
ax.text(0.985, 0.04, f"time step {TIME_STEP} · {g.number_of_nodes():,} transactions", color="#6E7681",
        fontsize=9, ha="right")
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, facecolor=BG)
print("saved", OUT, g.number_of_nodes(), "nodes")
