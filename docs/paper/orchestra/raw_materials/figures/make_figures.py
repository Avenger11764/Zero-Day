"""Generate paper figures from the verified artifacts.

Every number here is copied from docs/paper/orchestra/raw_materials/experimental_log.md,
which in turn cites the JSON. Run from the repo root:

    python docs/paper/orchestra/raw_materials/figures/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C_OURS = "#1f4e79"
C_BASE = "#b0b7bd"
C_ACC = "#c0504d"
C_ACC2 = "#d9a441"
C_GRID = "#d9dde1"


def style(ax):
    ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- fig 1
def fig_architecture():
    fig, ax = plt.subplots(figsize=(3.45, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, label, fc="#eef2f6", ec="#5a6b7b", fs=6.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fs, linespacing=1.25)

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=6.0, lw=0.7, color="#33404d",
                                     linestyle=ls, shrinkA=0, shrinkB=0))

    W, X, H = 42, 1, 12
    ys = [86, 70, 54, 38, 22, 6]
    box(X, ys[0], W, H, "flows\n(src, dst, port,\nbytes, time)", fc="#f7f9fa")
    box(X, ys[1], W, H, "time windows\n60 s and 300 s")
    box(X, ys[2], W, H, "host graph\n$G_t=(V,E_t)$")
    box(X, ys[3], W, H, "GraphSAGE AE\n2 layers, 8-d\nMSE score")
    box(X, ys[4], W, H, "rank fusion\n60 s + 300 s")
    box(X, ys[5], W, H, "host rank | queue\ntwo units")

    for a, b in zip(ys[:-1], ys[1:]):
        arrow(X + W / 2, a, X + W / 2, b + H)

    # side callouts
    bx, bw = 46, 53
    ax.add_patch(FancyBboxPatch((bx, 37.5), bw, 13,
                                boxstyle="round,pad=0.5,rounding_size=1.5",
                                fc="#fbeeee", ec=C_ACC, lw=0.7))
    ax.text(bx + bw / 2, 44, "weights + scaler:\nbenign-only training\n(Monday, 20% hold-out)",
            ha="center", va="center", fontsize=5.3, color="#7d2b28", linespacing=1.55)
    arrow(X + W, 44, bx, 44, ls=(0, (3, 2)))

    ax.add_patch(FancyBboxPatch((bx, 5.5), bw, 13,
                                boxstyle="round,pad=0.5,rounding_size=1.5",
                                fc="#f4f6f8", ec="#7a8794", lw=0.7))
    ax.text(bx + bw / 2, 12, "node level: model quality\nedge level: the queue\nnever pooled",
            ha="center", va="center", fontsize=5.3, color="#3d4954", linespacing=1.55)
    arrow(X + W, 12, bx, 12, ls=(0, (3, 2)))

    save(fig, "fig1_architecture")


# ---------------------------------------------------------------- fig 2
def fig_fusion():
    cfg = [
        ("noisy-or + revived arm", 0.9996, 0.0001, True),
        ("revived arm in 60 s + 300 s", 0.9996, 0.0000, False),
        ("3-way, revived arm", 0.9996, 0.0001, False),
        ("revived arm + rank max", 0.9992, 0.0003, False),
        ("60 s + 300 s, rank mean", 0.9990, 0.0003, False),
        ("60 s + 300 s, rank max", 0.9979, 0.0007, False),
        ("300 s alone", 0.9978, 0.0010, False),
        ("60 s alone", 0.9971, 0.0015, False),
        ("3-way, shipped flow arm", 0.9862, 0.0018, False),
        ("shipped flow arm inside fusion", 0.9499, 0.0021, False),
    ]
    labels = [c[0] for c in cfg][::-1]
    means = np.array([c[1] for c in cfg])[::-1]
    stds = np.array([c[2] for c in cfg])[::-1]
    highlight = [c[3] for c in cfg][::-1]

    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    y = np.arange(len(labels))
    colors = [C_OURS if h else C_BASE for h in highlight]
    ax.barh(y, means, xerr=stds, color=colors, height=0.62,
            error_kw=dict(lw=0.7, capsize=1.8, ecolor="#333333"), zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.94, 1.002)
    ax.set_xlabel("mean ROC-AUC (7 held-out families, 4 seeds)")
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=C_GRID, lw=0.5, zorder=0)
    for yi, m, s in zip(y, means, stds):
        ax.text(m + 0.0018, yi, f"{m:.4f}", va="center", fontsize=6.4)
    ax.set_title("Fusion ablation, node level", loc="left")
    save(fig, "fig2_fusion_ablation")


# ---------------------------------------------------------------- fig 3
def fig_per_family():
    fams = ["PortScan", "DDoS", "Botnet", "Infiltration", "WebAttacks", "Patator", "DoS"]
    ours = [0.9999, 1.0000, 0.9987, 0.9996, 1.0000, 1.0000, 1.0000]
    ours_sd = [0.0002, 0.0001, 0.0004, 0.0002, 0.0001, 0.0000, 0.0000]
    base = [0.9520, 0.9627, 0.9335, 0.9557, 0.9888, 0.9859, 0.9438]
    base_name = ["PCA", "MLP-AE", "MLP-AE", "IF", "PCA", "PCA", "IF"]

    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    y = np.arange(len(fams))[::-1]
    h = 0.36
    ax.barh(y + h / 2, base, h, color=C_BASE, label="best non-relational", zorder=3)
    ax.barh(y - h / 2, ours, h, xerr=ours_sd, color=C_OURS,
            label="host graph + fusion",
            error_kw=dict(lw=0.6, capsize=1.4, ecolor="#333333"), zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(fams)
    ax.set_xlim(0.90, 1.012)
    ax.set_xlabel("mean ROC-AUC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              frameon=False, fontsize=6.2)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=C_GRID, lw=0.5, zorder=0)
    for yi, b in zip(y, base):
        ax.text(b - 0.002, yi + h / 2, f"{b:.3f}", va="center", ha="right",
                fontsize=5.6, color="#3c3c3c")
    ax.set_title("Host graph + fusion vs v1-era baselines (older features, same benign-only protocol)", loc="left")
    save(fig, "fig3_per_family")


# ---------------------------------------------------------------- fig 4
def fig_adversarial():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.95))

    ax = axes[0]
    edges = [0, 1, 2, 5, 10, 20]
    edge_auc = [0.8714, 0.8553, 0.8395, 0.8191, 0.8088, 0.7149]
    nodes = [0, 1, 2, 4, 8]
    node_auc = [0.8714, 0.8523, 0.8253, 0.7948, 0.7317]
    ax.plot(edges, edge_auc, "o-", color=C_OURS, ms=3.4, lw=1.2, label="injected edges (0-20)")
    ax.plot(nodes, node_auc, "s--", color=C_ACC, ms=3.2, lw=1.2, label="injected nodes (0-8)")
    ax.set_xlabel("spurious units injected")
    ax.set_ylabel("relative AUC (anchor = 0.8714)")
    ax.set_ylim(0.68, 0.90)
    ax.legend(frameon=False)
    style(ax)
    ax.set_title("(a) structural poisoning is gradual", loc="left")

    ax = axes[1]
    dil = [1, 2, 5, 10]
    a60 = [0.8714, 0.3578, 0.0637, 0.0651]
    a300 = [0.9589, 0.4390, 0.0990, np.nan]
    ax.plot(dil, a60, "o-", color=C_OURS, ms=3.4, lw=1.2, label="60 s window")
    ax.plot(dil, a300, "s--", color=C_ACC2, ms=3.2, lw=1.2, label="300 s window")
    ax.axhline(0.5, color="#888888", lw=0.7, ls=":")
    ax.text(1.05, 0.52, "chance", fontsize=6.2, color="#666666")
    ax.set_xlabel("temporal dilation of the same sweep")
    ax.set_ylabel("edge AUC")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    ax.set_title("(b) slow-drip collapses detection", loc="left")

    save(fig, "fig5_adversarial")


# ---------------------------------------------------------------- fig 5
def fig_p100():
    fams = ["PortScan", "DDoS", "Botnet", "WebAttacks", "Patator", "DoS", "Infiltration"]
    bad = [1, 2, 8, 1, 1, 1, 1]
    host = [0.010, 0.020, 0.080, 0.010, 0.010, 0.010, 0.010]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.85))

    ax = axes[0]
    xs = np.linspace(0, 9, 50)
    ax.plot(xs, xs / 100.0, color=C_ACC, lw=1.0, ls="--",
            label=r"$n_{\mathrm{bad}}/100$")
    jitter = {1: [-0.16, -0.08, 0.0, 0.08, 0.16], 2: [0.0], 8: [0.0]}
    seen = {}
    for b, h in zip(bad, host):
        i = seen.get(b, 0)
        seen[b] = i + 1
        dx = jitter[b][i] if b == 1 else jitter[b][0]
        ax.plot(b + dx, h, "o", ms=4.0, color=C_OURS, zorder=3)
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 0.10)
    ax.set_xlabel(r"number of attacker hosts $n_{\mathrm{bad}}$")
    ax.set_ylabel("P@100, unique-host unit")
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    ax.set_title("(a) points on the cap, recall@100 = 1", loc="left")

    ax = axes[1]
    seeds = ["seed 0", "seed 1", "seed 2", "seed 3"]
    p100 = [0.80, 1.00, 0.87, 0.07]
    p500 = [0.89, 1.00, 0.97, 0.29]
    x = np.arange(len(seeds))
    ax.bar(x - 0.21, p100, 0.38, color=C_OURS, zorder=3, label="P@100")
    ax.bar(x + 0.21, p500, 0.38, color=C_BASE, zorder=3, label="P@500")
    ax.axhline(0.685, color=C_OURS, lw=1.1, ls="--", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(seeds, fontsize=6.8)
    ax.set_ylabel("P@100 / P@500, host-window unit")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper left", fontsize=6.0)
    style(ax)
    ax.set_title("(b) free denominator, four seeds (IDS2018)", loc="left")

    save(fig, "fig4_p100_cap")


def fig_host():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.8), sharey=True)

    ax = axes[0]
    m = [0.7768, 0.7217, 0.8340]
    e = [0.0050, 0.0, 0.0037]
    lab = ["seq. AE\n(matched budget)", "HMM\ncontrol", "seq. AE\n(longer grid)"]
    cols = [C_OURS, C_BASE, C_OURS]
    ax.bar(np.arange(3), m, yerr=e, color=cols, width=0.58,
           error_kw=dict(lw=0.7, capsize=2, ecolor="#333333"), zorder=3)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(lab)
    ax.set_ylim(0.60, 0.90)
    ax.set_ylabel("AUC")
    style(ax)
    ax.set_title("(a) ADFA-LD, 4 seeds", loc="left")
    for i, (v, ee) in enumerate(zip(m, e)):
        ax.text(i, v + ee + 0.008, f"{v:.4f}", ha="center", fontsize=6.2)

    ax = axes[1]
    m2 = [0.7709, 0.7226]
    e2 = [0.0114, 0.0291]
    ax.bar(np.arange(2), m2, yerr=e2, color=[C_OURS, C_BASE], width=0.45,
           error_kw=dict(lw=0.7, capsize=2, ecolor="#333333"), zorder=3)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(["sequence AE", "count-only AE\n(same capacity)"])
    style(ax)
    ax.set_title("(b) LID-DS, 4 seeds", loc="left")
    for i, (v, ee) in enumerate(zip(m2, e2)):
        ax.text(i, v + ee + 0.008, f"{v:.4f}", ha="center", fontsize=6.2)

    save(fig, "fig6_host_pillar")


if __name__ == "__main__":
    fig_architecture()
    fig_fusion()
    fig_per_family()
    fig_adversarial()
    fig_p100()
    fig_host()
