"""Draw Fig. 1: active blocks, conflict support and the edit cap on a six-event example.

The example is checked with the paper's own code before drawing: one active block (the strict
triangle), six assertions in the conflicting strongly connected component, support 3, active-block
cap 1, whole-graph cycle rank 2.
"""
import argparse, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parents[1] / "priority_one"), str(here.parents[1] / "experiments/2026-12-support")]
from conflict_support import decompose
import unlabelled_ceiling as UC

E = [(0, 1, False), (1, 2, False), (2, 0, False), (2, 3, True), (3, 4, True), (4, 2, True), (1, 5, False)]
blocks, coarse = decompose(6, E); _, z = UC.profile(6, E)
assert blocks and sorted(blocks[0]) == [0, 1, 2] and len(blocks) == 1 and coarse == 6
assert (z["support"], z["U"], z["whole_graph_cycle_rank"]) == (3, 1, 2)

ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=here)
ap.add_argument("--submission", type=Path, help="also write Fig1.eps and Fig1.tif (1200 dpi) here, as LRE asks")
args = ap.parse_args()
pos = {0: (0.0, 0.0), 1: (1.0, 1.35), 2: (2.0, 0.0), 3: (3.35, 0.85), 4: (3.35, -0.85), 5: (2.45, 2.25)}
name = "abcdef"
teal, rust, grey, ink = "#006b68", "#954b28", "#8c8c8c", "#353535"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.6, 3.0)); fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)

def flat(colour, alpha):
    """The colour of `colour` at opacity `alpha` over white, as an opaque colour (EPS has no transparency)."""
    rgb = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(alpha * c + (1 - alpha) for c in rgb)

def hull(ids, colour, alpha):
    pts = [pos[i] for i in ids]; cx = sum(p[0] for p in pts) / 3; cy = sum(p[1] for p in pts) / 3
    grow = [(cx + 1.45 * (x - cx), cy + 1.45 * (y - cy)) for x, y in pts]
    ax.add_patch(Polygon(grow, closed=True, facecolor=flat(colour, alpha), edgecolor="none", zorder=0))

hull([0, 1, 2], teal, .16); hull([2, 3, 4], grey, .16)
for u, v, eq in E:
    (x1, y1), (x2, y2) = pos[u], pos[v]
    if eq:
        dx, dy = x2 - x1, y2 - y1; n = (dx * dx + dy * dy) ** .5; ox, oy = -dy / n * .045, dx / n * .045
        for s in (1, -1):
            ax.plot([x1 + s * ox, x2 + s * ox], [y1 + s * oy, y2 + s * oy], color=grey, lw=1.3, zorder=1)
    else:
        colour = rust if (u, v) == (1, 5) else teal
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.5, color=colour,
                                     shrinkA=11, shrinkB=11, linestyle="--" if (u, v) == (1, 5) else "-", zorder=2))
for i, (x, y) in pos.items():
    ax.add_patch(plt.Circle((x, y), .17, facecolor="white", edgecolor=ink, lw=1.1, zorder=3))
    ax.text(x, y, name[i], ha="center", va="center", zorder=4, fontsize=10)
ax.text(-.15, 1.05, "Active block\n3 assertions, 3 events\ncap  3 − 3 + 1 = 1", ha="right", va="center", color=teal, fontsize=8.6)
ax.text(3.75, 0, "Equalities only:\nconsistent, outside\nthe conflict support", ha="left", va="center", color="#555555", fontsize=8.6)
ax.text(2.75, 2.25, "Bridge: outside every cycle", ha="left", va="center", color=rust, fontsize=8.6)
ax.set_xlim(-1.75, 5.3); ax.set_ylim(-1.25, 2.55); ax.set_aspect("equal"); ax.axis("off")
args.out.mkdir(parents=True, exist_ok=True)
for ext in ["png", "pdf"]:
    fig.savefig(args.out / ("support_example." + ext), dpi=360, facecolor="white")
if args.submission:
    args.submission.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.submission / "Fig1.eps", facecolor="white")
    fig.savefig(args.submission / "Fig1.tif", dpi=1200, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
print("support 3, active-block cap 1, whole-graph cycle rank 2")
