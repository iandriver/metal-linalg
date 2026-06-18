"""Generate the post graphics: the journey arc + the op-speedup chart."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

GREEN, RED, AMBER, INK, MUTE = "#2a9d54", "#c0392b", "#b8860b", "#1c2530", "#6b7785"


# ── Graphic 1: the journey arc ──────────────────────────────────────────────
def journey():
    stages = [
        ("THE QUESTION", "Can rapids-singlecell\n(NVIDIA RAPIDS) run\non the Apple GPU?", MUTE),
        ("THE WALL", "No GPU SVD / eigh on\nApple Metal — PyTorch-MPS\nand MLX both lack it.\nPCA was a wash.", RED),
        ("FIRST CRACK", "PCA IS GPU-able:\nCholeskyQR randomized\nSVD — 7.5×, no kernel.", AMBER),
        ("BUILD THE PIECE", "Custom Metal kernels:\nJacobi eigh/svd,\nHouseholder QR,\nfused QR-solve.", GREEN),
        ("THE RESULT", "metal-linalg:\n8 torch.linalg ops on\nthe Apple GPU, drop-in,\npip-installable.", GREEN),
    ]
    fig, ax = plt.subplots(figsize=(13, 4.3), dpi=200)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.set_xlim(0, 10 * len(stages)); ax.set_ylim(0, 10); ax.axis("off")
    w, x0 = 7.6, 0.7
    for i, (tag, body, color) in enumerate(stages):
        x = x0 + i * 10
        box = FancyBboxPatch((x, 2.4), w, 5.2, boxstyle="round,pad=0.15,rounding_size=0.4",
                             linewidth=2, edgecolor=color, facecolor=color + "12")
        ax.add_patch(box)
        ax.text(x + w / 2, 7.0, tag, ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=color)
        ax.text(x + w / 2, 4.6, body, ha="center", va="center", fontsize=9, color=INK)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.05, 5), (x + 10 + 0.2, 5),
                         arrowstyle="-|>", mutation_scale=18, linewidth=2, color=MUTE))
    ax.text(5 * len(stages), 9.4, "From “can it even run?” to a shipped GPU linear-algebra package for Apple Silicon",
            ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig("assets/journey.png", facecolor="white", bbox_inches="tight")
    print("wrote assets/journey.png")


# ── Graphic 2: op speedups ──────────────────────────────────────────────────
def speedups():
    ops = ["eigh  (Jacobi)", "svd  (Jacobi)", "pinv  (via SVD)",
           "lstsq  (fused QR-solve)", "qr  (Householder)", "matrix_rank  (via svdvals)"]
    sp = [7.5, 6.4, 6.2, 6.0, 3.3, 1.7]
    y = np.arange(len(ops))[::-1]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    bars = ax.barh(y, sp, height=0.62, color=GREEN, edgecolor="white")
    ax.axvline(1.0, color=INK, lw=1.4, ls="--")
    ax.text(1.05, len(ops) - 0.5, "break-even (CPU)", fontsize=9, color=INK, style="italic")
    for yi, s in zip(y, sp):
        ax.text(s + 0.12, yi, f"{s:.1f}×", va="center", fontsize=11, fontweight="bold", color=GREEN)
    ax.set_yticks(y); ax.set_yticklabels(ops, fontsize=10.5)
    ax.set_xlim(0, 8.6); ax.set_xlabel("speedup vs CPU / Accelerate  (higher = GPU faster)", fontsize=10.5)
    ax.set_title("metal-linalg: torch.linalg factorizations on the Apple GPU\n"
                 "Apple M5 Pro · batched-small · vs LAPACK (fp32, ~1e-6)",
                 fontsize=12.5, fontweight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#eee", lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("assets/speedups.png", facecolor="white", bbox_inches="tight")
    print("wrote assets/speedups.png")


if __name__ == "__main__":
    journey()
    speedups()
