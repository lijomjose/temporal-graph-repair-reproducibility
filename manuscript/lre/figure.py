"""Draw the TCR frontier from the released aggregate histogram (no raw data)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=here.parents[1] / "experiments/2026-12-support/results")
parser.add_argument("--out", type=Path, default=here)
parser.add_argument("--submission", type=Path, help="also write Fig2.eps and Fig2.tif (1200 dpi) here, as LRE asks")
args = parser.parse_args()
record = json.loads((args.results / "headroom.json").read_text())
P, G, T = [record["raw"][v] for v in ["P", "G", "T"]]
hist = record["unconstrained"]["by_edits"]
x = [p["edits"] for p in hist]
y = lambda field: [100 * 2 * (T - p[field]) / (P + G - p["edits"]) for p in hist]
best, worst = y("min_correct_lost"), y("max_correct_lost")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.6, 3.45))
fig.subplots_adjust(left=.13, right=.977, top=.84, bottom=.19)
ax.axhline(100*record["raw"]["f1"], color="#353535", linestyle=(0, (3, 3)), lw=1.1, label="Raw predictions", zorder=1)
ax.scatter(x, best, s=24, marker="o", color="#006b68", label="Best at edit count", zorder=3)
ax.scatter(x, worst, s=24, marker="s", facecolor="white", edgecolor="#954b28", linewidth=1.1, label="Worst at edit count", zorder=3)
ax.set(xlabel="Assertions withdrawn across the 25 documents", ylabel="Exact-label micro-F1 (%)", xlim=(11.2,30.8), ylim=(78.51,79.46))
ax.set_xticks(range(12,31,2)); ax.yaxis.set_major_locator(MultipleLocator(.2)); ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax.grid(axis="y", color="#dddddd", linewidth=.55); ax.set_axisbelow(True)
for side in ["right","top"]: ax.spines[side].set_visible(False)
for side in ["left","bottom"]: ax.spines[side].set_color("#666666")
handles, labels = ax.get_legend_handles_labels()
ax.legend([handles[i] for i in (1,2,0)], [labels[i] for i in (1,2,0)], loc="lower center", bbox_to_anchor=(.5,1.02), frameon=False, ncol=3, handletextpad=.4, columnspacing=1.1, fontsize=8.5)
args.out.mkdir(parents=True, exist_ok=True)
for ext in ["png","pdf"]:
    fig.savefig(args.out / ("tcr_frontier." + ext), dpi=360, facecolor="white")
if args.submission:
    args.submission.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.submission / "Fig2.eps", facecolor="white")
    fig.savefig(args.submission / "Fig2.tif", dpi=1200, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
