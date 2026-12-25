"""Does the Mixup channel still help when augmentations are drawn per image?

Every run of the paper draws one flip, crop and RandAugment per batch. This sweep repeats the key
comparison with one draw per image (--per_image_augment True): CIFAR-10, 250 labels, mu = 3 for the
three arms, the paper's three seeds and stopping rule (80% or 120 minutes).

    fixmatch   FixMatch
    mixup      FixMatch + unfiltered Mixup channel
    extraview  FixMatch + one more strong view per image, no mixing (same model calls as mixup)

    python run_per_image.py --status     # what is done, partial or missing
    python run_per_image.py --timing     # 1000 iterations per arm, to estimate the duration
    python run_per_image.py              # run what is not complete, seed by seed

Metrics files are written at every evaluation, so an interrupted run leaves a partial one. A run
counts as done only if it reached the target or its time budget; a partial run restarts from zero.
"""
import argparse
import json
import os
import subprocess
import sys

from run_experiment import BUDGET_MINUTES, CONFIGS, SCRIPTS, SEEDS, command, run

CONFIG = "cifar10-250"
TARGET = CONFIGS[CONFIG]["target_acc"]
PER_IMAGE = ["--per_image_augment", "True"]
ARMS = {
    "fixmatch": dict(script="fixmatch", pre="_mu3", post="_perimg", extra=["--mu", "3"] + PER_IMAGE),
    "mixup": dict(script="efficientmatch", post="_mixmask_none_perimg",
                  extra=["--mix_mask", "none"] + PER_IMAGE),
    "extraview": dict(script="efficientmatch", post="_mixmask_none_extrastrong_perimg",
                      extra=["--mix_mask", "none", "--mix_input", "extra_strong"] + PER_IMAGE),
}


def entry(arm, seed, tag=""):
    a = ARMS[arm]
    return run("per-image", "", CONFIG, a["script"], seed, pre=a.get("pre", ""),
               post=a["post"] + (f"_{tag}" if tag else ""),
               extra=a["extra"] + (["--tag", tag] if tag else []))


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def state(metrics):
    if not metrics or not metrics["step"]:
        return "missing"
    if max(metrics["test_acc"]) >= TARGET:
        return "reached"
    return "budget" if metrics["time_elapsed"][-1] >= BUDGET_MINUTES * 60 else "partial"


def status():
    print(f"{'seed':>6} {'arm':<10} {'state':<8} {'steps':>7} {'minutes':>8} {'best acc':>9}")
    for seed in SEEDS:
        for arm in ARMS:
            m = read(entry(arm, seed)["file"])
            s = state(m)
            tail = "" if s == "missing" else (f"{m['step'][-1]:>7} {m['time_elapsed'][-1] / 60:>8.1f} "
                                              f"{100 * max(m['test_acc']):>8.2f}%")
            print(f"{seed:>6} {arm:<10} {s:<8} {tail}")


def launch(cmd):
    print(" ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=SCRIPTS).returncode
    if code != 0:
        sys.exit(f"Run failed ({code}); stopping here.")


def timing():
    for arm in ARMS:
        e = entry(arm, SEEDS[0], tag="timing")
        launch(command(e) + ["--max_steps", "1000"])
        m = read(e["file"])
        ms = 1000 * (m["time_elapsed"][-1] - m["time_elapsed"][-2]) / (m["step"][-1] - m["step"][-2])
        print(f"{arm}: {ms:.0f} ms per iteration, evaluation included", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.status:
        status()
    elif args.timing:
        timing()
    else:
        for seed in SEEDS:
            for arm in ARMS:
                e = entry(arm, seed)
                if state(read(e["file"])) in ("reached", "budget"):
                    continue
                if args.dry_run:
                    print(" ".join(command(e)))
                else:
                    launch(command(e))
        status()
