"""Reusable analysis tool for the questions asked repeatedly about a run/config during this
project: full comparison table, comparison "at equivalent accuracy" against an in-progress run,
and "corrected time" (raw time minus evaluation overhead). Reads metrics JSON files directly --
no training code involved, safe to run alongside an active run.

Eval-time-per-call and FLOPs/iteration constants below come from `docs/flops.md` (in-situ
measurements via scripts/ghost_method.py, and scripts/flops_analysis.py) -- update both places if
either changes.

Widen factor (architecture) is detected PER FILE, not per directory: a training script now
appends "_wf{N}" to its output filename whenever --widen_factor differs from its own default (2),
so a single results directory (typically a CIFAR-100 config) can legitimately mix WRN-28-2/4/8
runs -- e.g. `fixmatch_ema_metrics.json` (implicit default, historically WF8 for the early
CIFAR-100 runs made before this suffix existed) next to `fixmatch_ema_wf4_metrics.json`. Use
--default_widen_factor to override what a bare, unsuffixed filename should be assumed to mean for
older files (defaults to 8 for cifar100, 2 otherwise).

Usage:
    # Full comparison table for a config, sorted by best accuracy, includes corrected time.
    python run_analysis.py compare --dataset cifar10 --num_labeled 250 --seed 2312
    python run_analysis.py compare --dir ../results/svhn-labeled-250-seed-2312

    # "At equivalent accuracy": for every other method in the config, find the step/time at which
    # it first reached the same accuracy as --like's current (or best) accuracy.
    python run_analysis.py at-acc --dataset cifar100 --num_labeled 10000 --seed 2312 --like efficientmatch_ema_wf4
    python run_analysis.py at-acc --dataset cifar10 --num_labeled 250 --seed 2312 --target 0.75

    # Threshold-free comparison: mean accuracy over [0, H] of corrected time
    # (or of PFLOPs), the curve being held at its last value once a run stops at its target and cut
    # at the 2-hour protocol budget. Per seed, then averaged over seeds, with the rank per horizon.
    python run_analysis.py auc --dataset cifar10 --num_labeled 250 --seeds 2312 308 2701 --horizons 30 60 120
    python run_analysis.py auc --dataset cifar10 --num_labeled 250 --seeds 2312 308 2701 --axis flops --horizons 25 50 100

    # Just the current status of one method's run (step/acc/time, raw and corrected).
    python run_analysis.py status --dataset cifar10 --num_labeled 250 --seed 2312 --method efficientmatch
"""
import argparse
import glob
import json
import os
import re

# GFLOPs per training iteration, keyed by widen_factor then by method name. See docs/flops.md.
GFLOPS_PER_IT = {
    2: {
        "fixmatch": 850.10, "fixmatch_mu3": 411.33, "flexmatch": 850.10, "mixmatch": 301.64,
        "efficientmatch": 740.35, "efficientmatch_hard": 740.35, "efficientmatch_soft": 740.35,
        "efficientmatch_mu1": 356.46, "efficientmatch_mu5": 1124.25, "efficientmatch_mu7": 1508.14,
        "efficientmatch_flex": 740.35, "efficientmatch_flex_mu2": 548.40, "efficientmatch_hard_flex": 740.35,
        "regmixmatch": 1891.86, "regmixmatch_mu3": 904.80,
    },
    4: {
        "fixmatch": 3354.88, "flexmatch": 3354.88, "mixmatch": 1190.43,
        "regmixmatch": 7467.01, "efficientmatch": 2921.93,
    },
    8: {
        "fixmatch": 13332.36, "flexmatch": 13332.36, "mixmatch": 4730.83,
    },
}

# Mean wall-clock cost of one evaluate_f1_and_accuracy() call (EMA copy included), measured in
# situ via scripts/ghost_method.py, per widen_factor.
EVAL_SECONDS = {2: 0.5537, 4: 1.4991, 8: 4.4763}

WF_SUFFIX_RE = re.compile(r"_wf(\d+)$")


def default_widen_factor(args, result_dir):
    if args.default_widen_factor:
        return args.default_widen_factor
    return 8 if "cifar100" in result_dir else 2


def parse_widen_factor(name, default_wf):
    """Returns (base_name_without_wf_suffix, widen_factor) for a method name as it appears in a
    filename (e.g. 'fixmatch_ema_wf4' -> ('fixmatch_ema', 4); 'fixmatch_ema' -> ('fixmatch_ema', default_wf))."""
    m = WF_SUFFIX_RE.search(name)
    if m:
        return name[:m.start()], int(m.group(1))
    return name, default_wf


def freematch_threshold_flops(n_unlabeled, num_classes, svhn_clamp):
    """Exact number of scalar operations per iteration that FreeMatch's self-adaptive thresholding
    (efficientmatch.py --freematch_threshold) adds on top of a fixed-tau threshold.

    Convention: one add / mul / div / compare / max = 1 FLOP; indexing, casts and copies = 0.
    FlopCounterMode (used for every other number in this file) only counts conv/matmul FLOPs, so
    these element-wise operations are counted here by hand. n_u = unlabeled batch size (mu * 64),
    C = number of classes:
      max_prob.mean()                        n_u
      time_p EMA (2 mul + 1 add)             3
      probs_u_w.mean(dim=0)                  n_u * C
      p_model EMA (2 mul + 1 add per class)  3 * C
      p_model.max()                          C - 1
      p_model / max                          C
      time_p * cutoff[pseudo]                n_u
      SVHN clamp (2 compares)                2 * n_u        (only when the clamp is active)
    The final `max_prob >= threshold` compare (n_u) is not counted: the fixed-tau baseline does the
    same compare, so it is not an extra."""
    ops = n_unlabeled + 3 + n_unlabeled * num_classes + 3 * num_classes + (num_classes - 1) + num_classes + n_unlabeled
    if svhn_clamp:
        ops += 2 * n_unlabeled
    return ops


def freematch_extra_flops_per_iter(name, dataset, mu=3, batch_size_l=64):
    """Extra FLOPs/iteration of the FreeMatch thresholding for a result name, or 0 if `name` is not
    an efficientmatch_freematch run (or the dataset is unknown)."""
    if "freematch" not in name or dataset is None:
        return 0
    num_classes = 100 if dataset == "cifar100" else 10
    svhn_clamp = dataset == "svhn" and "noclamp" not in name
    return freematch_threshold_flops(batch_size_l * mu, num_classes, svhn_clamp)


def regmixmatch_exact_gflops(name, widen_factor, result_dir):
    """Mean GFLOPs per iteration of RegMixMatch's default (filtered) path, or None.
    GFLOPS_PER_IT["regmixmatch"] counts the second pass on the full mixed batch (B + mu*B), an
    upper bound: the filtered path mixes only the confident pool, whose size varies per step. The
    main runs did not log that size; the `_poolsize` reruns of the same config and seed did
    (mixed_samples_cum). This returns the per-image cost times (B + 2*mu*B + mean mixed samples
    per step of the rerun), for the main run `regmixmatch_ema[_wfN]` only."""
    if result_dir is None or name.replace("_ema", "").split("_wf")[0] != "regmixmatch":
        return None
    full = GFLOPS_PER_IT.get(widen_factor, {}).get("regmixmatch")
    suffix = f"_wf{widen_factor}" if f"_wf{widen_factor}" in name else ""
    path = os.path.join(result_dir, f"regmixmatch_ema{suffix}_poolsize_metrics.json")
    if full is None or not os.path.exists(path):
        return None
    with open(path) as fh:
        data = json.load(fh)
    b, mu = 64, 7
    per_image = full / (b + 2 * mu * b + b + mu * b)
    mixed_per_step = data["mixed_samples_cum"][-1] / data["step"][-1]
    return per_image * (b + 2 * mu * b + mixed_per_step)


def gflops_for(name, widen_factor, dataset=None, result_dir=None):
    """GFLOPs per iteration for a result name. Pass `dataset` to include the (tiny but non-zero)
    FreeMatch-thresholding overhead for efficientmatch_freematch runs. Pass `result_dir` to use the
    exact cost of RegMixMatch's filtered path (see regmixmatch_exact_gflops)."""
    exact = regmixmatch_exact_gflops(name, widen_factor, result_dir)
    if exact is not None:
        return exact
    table = GFLOPS_PER_IT.get(widen_factor, {})
    n = name.replace("_ema", "")
    base = None
    if n in table:
        base = table[n]
    else:
        parts = n.split("_")
        for i in range(len(parts), 0, -1):
            cand = "_".join(parts[:i])
            if cand in table:
                base = table[cand]
                break
    if base is None:
        return None
    return base + freematch_extra_flops_per_iter(name, dataset) / 1e9


def resolve_dir(args):
    if args.dir:
        return args.dir
    if not (args.dataset and args.num_labeled and args.seed):
        raise SystemExit("Pass either --dir, or all of --dataset/--num_labeled/--seed")
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results",
                         f"{args.dataset}-labeled-{args.num_labeled}-seed-{args.seed}")


def load_runs(result_dir, default_wf):
    """Returns {display_name: (data, widen_factor)}. display_name is the filename's method name
    as-is (including any _wfN suffix), so distinct architectures never collide."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(result_dir, "*_metrics.json"))):
        name = os.path.basename(f).replace("_metrics.json", "")
        with open(f) as fh:
            data = json.load(fh)
        if data.get("test_acc"):
            _, wf = parse_widen_factor(name, default_wf)
            runs[name] = (data, wf)
    return runs


def best_point(data):
    """(index, step, acc, time_s) of the best accuracy reached so far."""
    acc = data["test_acc"]
    idx = acc.index(max(acc))
    return idx, data["step"][idx], acc[idx], data["time_elapsed"][idx]


def first_reaching(data, target):
    """(index, step, acc, time_s) of the first evaluation reaching >= target, or None."""
    for i, a in enumerate(data["test_acc"]):
        if a >= target:
            return i, data["step"][i], a, data["time_elapsed"][i]
    return None


def corrected_minutes(time_s, n_evals, eval_s):
    return (time_s - n_evals * eval_s) / 60


def cmd_compare(args):
    result_dir = resolve_dir(args)
    default_wf = default_widen_factor(args, result_dir)
    runs = load_runs(result_dir, default_wf)
    if not runs:
        raise SystemExit(f"No *_metrics.json found in {result_dir}")

    dataset = os.path.basename(os.path.normpath(result_dir)).split("-labeled-")[0]
    rows = []
    for name, (data, wf) in runs.items():
        eval_s = EVAL_SECONDS.get(wf)
        idx, step, acc, time_s = best_point(data)
        n_evals = idx + 1
        gflops_it = gflops_for(name, wf, dataset, result_dir)
        tflops = gflops_it * step / 1000 if gflops_it else None
        corr = corrected_minutes(time_s, n_evals, eval_s) if eval_s else None
        rows.append((name, wf, acc, step, time_s / 60, corr, tflops, n_evals))
    rows.sort(key=lambda r: -r[2])

    print(f"\n{result_dir}  (default WF for unsuffixed files: {default_wf})\n")
    header = f"{'method':<28}{'wf':>4}{'best_acc':>10}{'@step':>10}{'@min':>8}{'corrected':>11}{'TFLOPs':>11}{'evals':>7}"
    print(header)
    print("-" * len(header))
    for name, wf, acc, step, tm, corr, tflops, n in rows:
        tflops_str = f"{tflops:,.0f}".replace(",", " ") if tflops else "N/A"
        corr_str = f"{corr:.1f}m" if corr is not None else "N/A"
        print(f"{name:<28}{wf:>4}{acc*100:>9.2f}%{step:>10}{tm:>7.1f}m{corr_str:>11}{tflops_str:>11}{n:>7}")


def cmd_status(args):
    result_dir = resolve_dir(args)
    default_wf = default_widen_factor(args, result_dir)
    runs = load_runs(result_dir, default_wf)
    if args.method not in runs:
        raise SystemExit(f"No metrics file for method '{args.method}' in {result_dir}. Available: {sorted(runs)}")
    data, wf = runs[args.method]
    eval_s = EVAL_SECONDS.get(wf)
    idx, step, acc, time_s = best_point(data)
    n_evals = idx + 1
    corr_str = f"{corrected_minutes(time_s, n_evals, eval_s):.2f}min" if eval_s else "N/A"
    print(f"{args.method} (WRN-28-{wf}): best step={step} acc={acc*100:.2f}% time={time_s/60:.2f}min "
          f"corrected={corr_str} n_evals={len(data['test_acc'])} "
          f"(last logged step={data['step'][-1]}, acc={data['test_acc'][-1]*100:.2f}%)")

    if args.tail:
        print(f"\nLast {args.tail} evaluations:")
        for i in range(max(0, len(data["test_acc"]) - args.tail), len(data["test_acc"])):
            print(f"  step={data['step'][i]:<8} acc={data['test_acc'][i]*100:>6.2f}%  t={data['time_elapsed'][i]/60:>7.2f}min")


def cmd_at_acc(args):
    result_dir = resolve_dir(args)
    default_wf = default_widen_factor(args, result_dir)
    runs = load_runs(result_dir, default_wf)

    if args.target is not None:
        target = args.target
        ref_name = None
    elif args.like:
        if args.like not in runs:
            raise SystemExit(f"No metrics file for method '{args.like}' in {result_dir}. Available: {sorted(runs)}")
        ref_data, ref_wf = runs[args.like]
        _, ref_step, target, ref_time_s = best_point(ref_data)
        ref_name = args.like
        print(f"Reference: {ref_name} (WRN-28-{ref_wf}) currently at acc={target*100:.2f}% "
              f"(step={ref_step}, t={ref_time_s/60:.2f}min)\n")
    else:
        raise SystemExit("Pass either --target <accuracy 0-1> or --like <method name>")

    rows = []
    for name, (data, wf) in runs.items():
        if name == ref_name:
            continue
        eval_s = EVAL_SECONDS.get(wf)
        hit = first_reaching(data, target)
        if hit is None:
            rows.append((name, wf, None, None, None, max(data["test_acc"])))
        else:
            idx, step, acc, time_s = hit
            n_evals = idx + 1
            corr = corrected_minutes(time_s, n_evals, eval_s) if eval_s else None
            rows.append((name, wf, step, time_s / 60, corr, acc))

    rows.sort(key=lambda r: (r[2] is None, r[3] if r[3] is not None else 0))
    print(f"At accuracy >= {target*100:.2f}%:\n")
    for name, wf, step, tm, corr, acc in rows:
        if tm is None:
            print(f"  {name:<28} (WRN-28-{wf}) never reached (max {acc*100:.2f}%)")
        else:
            corr_str = f"{corr:.2f}min" if corr is not None else "N/A"
            print(f"  {name:<28} (WRN-28-{wf}) step={step:<8} t={tm:>7.2f}min  corrected={corr_str:>9}  acc={acc*100:.2f}%")


MAIN_METHODS = ["efficientmatch_ema", "fixmatch_ema", "flexmatch_ema", "mixmatch_ema", "regmixmatch_ema"]


def held_curve(data, wf, name, dataset, axis, cap_minutes, result_dir=None):
    """(x, acc) points of one run along corrected minutes or PFLOPs, keeping only evaluations made
    within cap_minutes of raw time (the protocol's budget). Returns None if a cost is unknown."""
    eval_s = EVAL_SECONDS.get(wf)
    gflops_it = gflops_for(name, wf, dataset, result_dir)
    xs, accs = [], []
    for i, (step, acc, t) in enumerate(zip(data["step"], data["test_acc"], data["time_elapsed"])):
        if cap_minutes is not None and t / 60 > cap_minutes:
            break
        if axis == "time":
            if eval_s is None:
                return None
            xs.append(max(corrected_minutes(t, i + 1, eval_s), 0.0))
        else:
            if gflops_it is None:
                return None
            xs.append(step * gflops_it / 1e6)  # PFLOPs
        accs.append(acc)
    return xs, accs


def mean_acc_over(xs, accs, horizon):
    """Mean accuracy over [0, horizon] of a step function: each evaluation's accuracy holds until
    the next evaluation, the first one also covers [0, x_0], and the last one holds up to the
    horizon (option (a): a run stopped at its target keeps its final accuracy)."""
    area, prev_x, prev_acc = 0.0, 0.0, accs[0]
    for x, acc in zip(xs, accs):
        if x >= horizon:
            break
        area += prev_acc * (x - prev_x)
        prev_x, prev_acc = x, acc
    area += prev_acc * (horizon - prev_x)
    return area / horizon


def cmd_auc(args):
    seeds = args.seeds or [args.seed]
    if not (args.dataset and args.num_labeled and seeds and seeds[0] is not None):
        raise SystemExit("auc needs --dataset, --num_labeled and --seeds (or --seed)")
    methods = args.methods or ([m + "_wf4" for m in MAIN_METHODS] if args.dataset == "cifar100" else MAIN_METHODS)
    unit = "min (corrected)" if args.axis == "time" else "PFLOPs"
    print(f"\nMean test accuracy (%) over [0, H] {unit}, {args.dataset}/{args.num_labeled}, "
          f"curves held after the last evaluation, cut at {args.cap_minutes} min of raw time\n")

    table = {m: {h: [] for h in args.horizons} for m in methods}
    for seed in seeds:
        args.seed, args.dir = seed, None
        result_dir = resolve_dir(args)
        runs = load_runs(result_dir, default_widen_factor(args, result_dir))
        print(f"seed {seed}")
        for m in methods:
            if m not in runs:
                print(f"  {m:<24} missing")
                continue
            data, wf = runs[m]
            curve = held_curve(data, wf, m, args.dataset, args.axis, args.cap_minutes, result_dir)
            if curve is None or not curve[0]:
                print(f"  {m:<24} no cost constant or no point within the cap")
                continue
            vals = [mean_acc_over(*curve, h) * 100 for h in args.horizons]
            for h, v in zip(args.horizons, vals):
                table[m][h].append(v)
            print(f"  {m:<24}" + "".join(f"  H={h:g}: {v:6.2f}" for h, v in zip(args.horizons, vals)))

    print(f"\nMean over {len(seeds)} seed(s), rank in parentheses (1 = highest)")
    means = {h: {m: sum(v[h]) / len(v[h]) for m, v in table.items() if len(v[h]) == len(seeds)}
             for h in args.horizons}
    ranks = {h: {m: r + 1 for r, (m, _) in enumerate(sorted(means[h].items(), key=lambda kv: -kv[1]))}
             for h in args.horizons}
    for m in methods:
        cells = "".join(f"  H={h:g}: {means[h][m]:6.2f} ({ranks[h][m]})" if m in means[h] else f"  H={h:g}:    n/a    "
                        for h in args.horizons)
        print(f"  {m:<24}{cells}")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", type=str)
    common.add_argument("--num_labeled", type=int)
    common.add_argument("--seed", type=int)
    common.add_argument("--dir", type=str, default=None, help="Results directory directly (overrides --dataset/--num_labeled/--seed)")
    common.add_argument("--default_widen_factor", type=int, default=None,
                         help="Architecture assumed for files with no _wfN suffix (default: cifar100 -> 8, else -> 2). "
                              "Files with an explicit _wfN suffix always use that value regardless of this flag.")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_compare = sub.add_parser("compare", help="Full comparison table for a config", parents=[common])
    p_compare.set_defaults(func=cmd_compare)

    p_status = sub.add_parser("status", help="Current status of one method's run", parents=[common])
    p_status.add_argument("--method", type=str, required=True, help="e.g. efficientmatch_ema, efficientmatch_ema_wf4")
    p_status.add_argument("--tail", type=int, default=0, help="Also print the last N evaluations (step/acc/time), useful to see if a no-target_acc run has plateaued")
    p_status.set_defaults(func=cmd_status)

    p_at_acc = sub.add_parser("at-acc", help="Compare methods at equivalent accuracy", parents=[common])
    group = p_at_acc.add_mutually_exclusive_group(required=True)
    group.add_argument("--target", type=float, help="Target accuracy as a 0-1 fraction")
    group.add_argument("--like", type=str, help="Use this method's current best accuracy as the target")
    p_at_acc.set_defaults(func=cmd_at_acc)

    p_auc = sub.add_parser("auc", help="Threshold-free comparison: mean accuracy over a time or FLOPs horizon",
                           parents=[common])
    p_auc.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds to aggregate (overrides --seed)")
    p_auc.add_argument("--methods", type=str, nargs="+", default=None,
                       help="Result names to compare (default: the five methods of the main experiment)")
    p_auc.add_argument("--axis", choices=["time", "flops"], default="time")
    p_auc.add_argument("--horizons", type=float, nargs="+", default=[30, 60, 120],
                       help="Horizons H, in corrected minutes (--axis time) or PFLOPs (--axis flops)")
    p_auc.add_argument("--cap_minutes", type=float, default=120,
                       help="Drop evaluations made after this raw time, as the protocol's 2-hour budget does")
    p_auc.set_defaults(func=cmd_auc)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
