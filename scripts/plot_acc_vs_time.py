"""Reusable accuracy-vs-{time,steps,flops} plotting tool for conference-style figures on this
project.

Reads metrics JSON files directly (no training code involved) and plots test_acc against one of
three x-axes for one or more methods on a given config, styled for a single-column conference
figure (small figsize, large fonts, serif, 300dpi -- see memory/publication-figure-style.md
conventions).

By default, the 5 core methods (efficientmatch, fixmatch, flexmatch, mixmatch, regmixmatch)
are plotted using their standard "<method>_ema_metrics.json" (or "..._ema_wf4_metrics.json" for
cifar100) file. Use --methods to override with an explicit "label:filename" list when a config
has ambiguous files (e.g. fixmatch_ema vs fixmatch_ema_orig vs fixmatch_ema_bis).

Legend labels are the method labels themselves, whether they come from the default list or from
--methods. DISPLAY_LABEL_OVERRIDES renames one in the legend without touching the file name.

Usage:
    python plot_acc_vs_time.py --dataset cifar10 --num_labeled 250 --seed 2312 --target_acc 0.80
    python plot_acc_vs_time.py --dataset cifar10 --num_labeled 250 --seed 2312 --target_acc 0.80 \
        --xaxis steps --xmax 40000
    python plot_acc_vs_time.py --dataset cifar10 --num_labeled 250 --seed 2312 --target_acc 0.80 \
        --xaxis flops
    python plot_acc_vs_time.py --dataset cifar10 --num_labeled 250 --seed 2312 --target_acc 0.80 \
        --xmax 120 --ymin 0 --ymax 1.0 --legend_loc "lower right"
    python plot_acc_vs_time.py --dataset cifar100 --num_labeled 10000 --seed 2312 --target_acc 0.60 \
        --methods "efficientmatch:efficientmatch_ema_wf4_metrics.json,fixmatch:fixmatch_ema_wf4_metrics.json"
    python plot_acc_vs_time.py --dataset cifar10 --num_labeled 250 --seed 2312 --target_acc 0.80 \
        --methods "efficientmatch:efficientmatch_ema_metrics.json,fixmatch:fixmatch_ema_bis_metrics.json"

Output is saved directly into the repo's figures/ directory (default naming:
all_methods_acc_vs_<xaxis>_<dataset>_<num_labeled>_seed<seed>.png), matching the standing
convention of keeping every validated figure there rather than only in a scratchpad.
"""
import argparse
import json
import math
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
FIGURES_ROOT = os.path.join(REPO_ROOT, "figures")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_analysis import gflops_for  # noqa: E402

DEFAULT_METHOD_ORDER = ["efficientmatch", "fixmatch", "flexmatch", "mixmatch", "regmixmatch"]

# Cosmetic-only renames applied to whatever label is used (default or --methods-supplied).
DISPLAY_LABEL_OVERRIDES = {}  # result-file name -> legend label, when they differ

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "font.family": "serif",
})


def display_label(label):
    return DISPLAY_LABEL_OVERRIDES.get(label, label)


def default_methods(dataset):
    suffix = "_wf4" if dataset == "cifar100" else ""
    return [(label, f"{label}_ema{suffix}_metrics.json") for label in DEFAULT_METHOD_ORDER]


def parse_methods_arg(methods_arg):
    pairs = []
    for item in methods_arg.split(","):
        label, fname = item.split(":", 1)
        pairs.append((label.strip(), fname.strip()))
    return pairs


def dataset_title(dataset):
    return {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN"}.get(dataset, dataset)


AXIS_CONFIG = {
    "time": {"label": "Time (min)", "suffix": "time"},
    "steps": {"label": "Iterations", "suffix": "steps"},
    "flops": {"label": "Cumulated GFLOPs", "suffix": "flops"},
}


BUDGET_MIN = 120  # per-run wall-clock budget: evaluations after 2h are never plotted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--num_labeled", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--target_acc", type=float, required=True, help="Target accuracy (0-1 fraction) for the horizontal line.")
    ap.add_argument("--methods", type=str, default=None, help='Override as "label:filename,label:filename,...". Defaults to the 5 core methods.')
    ap.add_argument("--xaxis", choices=["time", "steps", "flops"], default="time", help="What to plot accuracy against.")
    ap.add_argument("--widen_factor", type=int, default=None, help="Architecture for FLOPs lookup. Defaults to 4 for cifar100, 2 otherwise.")
    ap.add_argument("--xmax", type=float, default=None, help="Max x-axis. Defaults to the longest run's last value on that axis.")
    ap.add_argument("--xmin", type=float, default=0.0)
    ap.add_argument("--auto_xmax", action="store_true", help="Zoom the x-axis on the methods that reach the target (extreme outliers, >2.5x the median end, and methods that never converge just trail off the edge); time is still capped at 120 min.")
    ap.add_argument("--auto_xmin", action="store_true", help="Start the x-axis where the first curve enters the y-window (drops the empty left margin once --ymin crops the early ramp-up).")
    ap.add_argument("--auto_ymax", action="store_true", help="Pick --ymax so that the top ~25%% of the axes is free of data, leaving room for --legend_top.")
    ap.add_argument("--legend_top", action="store_true", help="Two-column legend in the free band at the top of the axes (never overlaps curves; use with --auto_ymax).")
    ap.add_argument("--no_budget", action="store_true", help="Do not truncate curves at the 2h budget (for deliberately unlimited runs).")
    ap.add_argument("--hide_target", action="store_true", help="Do not draw the target-accuracy line.")
    ap.add_argument("--skip_existing", action="store_true", help="Do nothing if the output figure already exists (never overwrite a validated figure).")
    ap.add_argument("--ymin", type=float, default=0.0)
    ap.add_argument("--ymax", type=float, default=1.0)
    ap.add_argument("--legend_loc", type=str, default="lower right")
    ap.add_argument("--out", type=str, default=None, help="Output path. Defaults to figures/all_methods_acc_vs_<xaxis>_<dataset>_<num_labeled>_seed<seed>.png")
    args = ap.parse_args()

    result_dir = os.path.join(RESULTS_ROOT, f"{args.dataset}-labeled-{args.num_labeled}-seed-{args.seed}")
    methods = parse_methods_arg(args.methods) if args.methods else default_methods(args.dataset)
    wf = args.widen_factor if args.widen_factor is not None else (4 if args.dataset == "cifar100" else 2)

    suffix = AXIS_CONFIG[args.xaxis]["suffix"]
    out_path = args.out or os.path.join(FIGURES_ROOT, f"all_methods_acc_vs_{suffix}_{args.dataset}_{args.num_labeled}_seed{args.seed}.png")
    if args.skip_existing and os.path.exists(out_path):
        print("exists, skipped:", out_path)
        return

    fig, ax = plt.subplots(figsize=(3.4, 3.1))

    xmax = 0
    curves = []
    for label, fname in methods:
        path = os.path.join(result_dir, fname)
        if not os.path.exists(path):
            print(f"WARNING: missing {path}, skipping {label}")
            continue
        with open(path) as f:
            d = json.load(f)
        acc = d["test_acc"]

        if args.xaxis == "time":
            xvals = [t / 60 for t in d["time_elapsed"]]
        elif args.xaxis == "steps":
            xvals = d["step"]
        else:
            gflops_per_it = gflops_for(fname.replace("_metrics.json", ""), wf, None, result_dir)
            if gflops_per_it is None:
                print(f"WARNING: no GFLOPs/iteration entry for '{label}' at wf={wf}, skipping")
                continue
            xvals = [s * gflops_per_it for s in d["step"]]

        keep = [i for i, t in enumerate(d["time_elapsed"]) if args.no_budget or t / 60 <= BUDGET_MIN]
        xvals, acc = [xvals[i] for i in keep], [acc[i] for i in keep]

        xmax = max(xmax, xvals[-1])
        curves.append((label, xvals, acc))
        ax.plot(xvals, acc, label=display_label(label), linewidth=1.3)

    if args.xmax is None and args.auto_xmax:
        ends = sorted(x[-1] for _, x, a in curves if max(a) >= args.target_acc - 1e-9)
        if len(ends) >= 2:
            median = (ends[(len(ends) - 1) // 2] + ends[len(ends) // 2]) / 2
            kept = [e for e in ends if e <= 2.5 * median]
            xmax = 1.04 * max(kept)
        if args.xaxis == "time":
            xmax = min(xmax, 120)
        args.xmax = xmax

    x_hi = args.xmax if args.xmax is not None else xmax
    if args.auto_xmin:
        firsts = [next(x for x, a in zip(xs, accs) if a >= args.ymin) for _, xs, accs in curves if max(accs) >= args.ymin]
        if firsts and min(firsts) > 0.06 * x_hi:
            args.xmin = 0.9 * min(firsts)
    if args.auto_ymax:
        top = max([args.target_acc] + [a for _, xs, accs in curves for x, a in zip(xs, accs) if args.xmin <= x <= x_hi])
        args.ymax = math.ceil((args.ymin + (top + 0.005 - args.ymin) / 0.74) / 0.005) * 0.005

    if not args.hide_target:
      ax.axhline(args.target_acc, color="black", linestyle="--", linewidth=1.0, alpha=0.7, label=f"target {args.target_acc*100:.0f}%")

    ax.set_xlabel(AXIS_CONFIG[args.xaxis]["label"])
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{dataset_title(args.dataset)}, {args.num_labeled} labels\nseed {args.seed}", fontweight="bold", fontsize=11, pad=4)
    ax.set_ylim(args.ymin, args.ymax)
    ax.set_xlim(args.xmin, args.xmax if args.xmax is not None else xmax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    if args.xaxis == "steps":
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"))
    ax.grid(True, alpha=0.3, linewidth=0.5)
    if args.legend_top:
        ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.9, fontsize=7, columnspacing=1.0,
                  handlelength=1.6, borderpad=0.3, labelspacing=0.25)
    else:
        ax.legend(loc=args.legend_loc, frameon=True, framealpha=0.85, fontsize=8)

    fig.tight_layout(pad=0.5)

    fig.savefig(out_path, dpi=300)
    print("saved to", out_path)


if __name__ == "__main__":
    main()
