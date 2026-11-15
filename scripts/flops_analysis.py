"""FLOPs per training iteration (forward + backward) for every method in scripts/.

Measured on dummy tensors of the right shape: no CIFAR-10, no dataloader, no real run. Each
`<method>_iter_flops` reproduces exactly the sequence of model calls its training script makes --
how many forward passes, at what batch sizes, under no_grad or not -- so the number is the real
per-iteration cost rather than an estimate.

FLOPs depend only on tensor shapes and on the architecture: they are independent of the data, of
--optimized, of mixed precision, of torch.compile and of the device. That is what makes them the
one metric of this work comparable across machines, and it is why they are reported alongside
wall-clock time rather than instead of it (see docs/flops.md).

Usage:
    python flops_analysis.py
    python flops_analysis.py --methods fixmatch efficientmatch
    python flops_analysis.py --out flops_metrics.json --md ../docs/flops.md
"""
import argparse
import json
import platform
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from models import WideResNet
from run_analysis import freematch_threshold_flops

NUM_CLASSES = 10
IMAGE_SIZE = 32
BATCH_SIZE_L = 64

# Unlabeled:labeled ratio per method, as hardcoded in each training script.
MU = {
    "fixmatch": 7,
    "fixmatch_mu3": 3,
    "flexmatch": 7,
    "mixmatch": 1,
    "efficientmatch": 3,
    "efficientmatch_hard": 3,
    "efficientmatch_soft": 3,
    "efficientmatch_freematch": 3,
    "efficientmatch_freematch_svhn": 3,
    "efficientmatch_freematch_c100": 3,
    "efficientmatch_mu1": 1,
    "efficientmatch_mu5": 5,
    "efficientmatch_mu7": 7,
    "efficientmatch_flex_mu2": 2,
    "regmixmatch": 7,
    "regmixmatch_mu3": 3,
}


def build_model(device, depth=28, widen_factor=2):
    model = WideResNet(depth=depth, widen_factor=widen_factor, num_classes=NUM_CLASSES).to(device)
    model.train()
    return model


def _dummy_images(n, device):
    return torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)


def _dummy_labels(n, device):
    return torch.randint(0, NUM_CLASSES, (n,), device=device)


def fixmatch_iter_flops(model, device, mu=None):
    """1 no-grad forward for the pseudo-labels (mu*B), then 1 fused forward+backward (B + mu*B)."""
    B, muB = BATCH_SIZE_L, (mu if mu is not None else MU["fixmatch"]) * BATCH_SIZE_L
    x_l, y_l = _dummy_images(B, device), _dummy_labels(B, device)
    x_u_w, x_u_s = _dummy_images(muB, device), _dummy_images(muB, device)

    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            probs_u_w = F.softmax(model(x_u_w), dim=1)
        max_prob, pseudo = torch.max(probs_u_w, dim=1)
        mask = max_prob.ge(0.95).float()

        all_logits = model(torch.cat([x_l, x_u_s], dim=0))
        logits_l, logits_u_s = all_logits[:B], all_logits[B:]
        loss = F.cross_entropy(logits_l, y_l) + (
            mask * F.cross_entropy(logits_u_s, pseudo, reduction="none")
        ).mean()
        loss.backward()
    model.zero_grad(set_to_none=True)
    return fc.get_total_flops()


def flexmatch_iter_flops(model, device):
    """Same sequence of model calls as FixMatch: per-class thresholding changes neither the number
    of forward passes nor the batch sizes."""
    return fixmatch_iter_flops(model, device)


def mixmatch_iter_flops(model, device):
    """1 no-grad forward over the pair of weak views (2*mu*B), then 1 forward+backward over the
    mixed batch (B + 2*mu*B)."""
    B, muB = BATCH_SIZE_L, MU["mixmatch"] * BATCH_SIZE_L
    x_l, y_l = _dummy_images(B, device), _dummy_labels(B, device)
    x_u_w_1, x_u_w_2 = _dummy_images(muB, device), _dummy_images(muB, device)
    beta_dist = torch.distributions.Beta(0.75, 0.75)

    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            x_u_pair = torch.cat([x_u_w_1, x_u_w_2], dim=0)
            all_logits = model(x_u_pair)
            probs_avg = (F.softmax(all_logits[:muB], dim=1) + F.softmax(all_logits[muB:], dim=1)) / 2
            probs_sharpened = probs_avg ** (1 / 0.5)
            probs_sharpened = probs_sharpened / probs_sharpened.sum(dim=1, keepdim=True)

        y_l_onehot = F.one_hot(y_l, NUM_CLASSES).float()
        probs_pair = torch.cat([probs_sharpened, probs_sharpened], dim=0)
        all_inputs = torch.cat([x_l, x_u_pair], dim=0)
        all_targets = torch.cat([y_l_onehot, probs_pair], dim=0)
        indices = torch.randperm(all_inputs.size(0), device=device)
        all_inputs, all_targets = all_inputs[indices], all_targets[indices]

        lam_x = torch.maximum(beta_dist.sample((B,)), 1 - beta_dist.sample((B,))).view(-1, 1, 1, 1).to(device)
        lam_u = torch.maximum(beta_dist.sample((2 * muB,)), 1 - beta_dist.sample((2 * muB,))).view(-1, 1, 1, 1).to(device)

        mixup_x = torch.lerp(all_inputs[:B], x_l, lam_x)
        mixup_u = torch.lerp(all_inputs[B:], x_u_pair, lam_u)
        all_mixup_inputs = torch.cat([mixup_x, mixup_u], dim=0)

        all_logits = model(all_mixup_inputs)
        logits_l, logits_u = all_logits[:B], all_logits[B:]
        loss = F.cross_entropy(logits_l, y_l) + F.mse_loss(
            F.softmax(logits_u, dim=1), all_targets[B:]
        )
        loss.backward()
    model.zero_grad(set_to_none=True)
    return fc.get_total_flops()


def efficientmatch_iter_flops(model, device, mu=None):
    """1 no-grad forward for pseudo-labels (mu*B), then 2 forward+backward passes of size
    B + mu*B each: the FixMatch-like fused pass and the pass over the mixed batch."""
    B, muB = BATCH_SIZE_L, (mu if mu is not None else MU["efficientmatch"]) * BATCH_SIZE_L
    x_l, y_l = _dummy_images(B, device), _dummy_labels(B, device)
    x_u_w, x_u_s = _dummy_images(muB, device), _dummy_images(muB, device)
    beta_dist = torch.distributions.Beta(0.75, 0.75)

    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            probs_u_w = F.softmax(model(x_u_w), dim=1)
        max_prob, pseudo = torch.max(probs_u_w, dim=1)
        mask = max_prob.ge(0.95).float()

        all_logits = model(torch.cat([x_l, x_u_s], dim=0))
        logits_l, logits_u_s = all_logits[:B], all_logits[B:]
        loss_supervised = F.cross_entropy(logits_l, y_l)
        loss_consistency = (mask * F.cross_entropy(logits_u_s, pseudo, reduction="none")).mean()

        all_inputs = torch.cat([x_l, x_u_w], dim=0)
        all_targets = torch.cat(
            [F.one_hot(y_l, NUM_CLASSES).float(), F.one_hot(pseudo, NUM_CLASSES).float()], dim=0
        )
        indices = torch.randperm(all_inputs.size(0), device=device)
        all_inputs, all_targets = all_inputs[indices], all_targets[indices]

        lam_x = torch.maximum(beta_dist.sample((B,)), 1 - beta_dist.sample((B,))).view(-1, 1, 1, 1).to(device)
        lam_u = torch.maximum(beta_dist.sample((muB,)), 1 - beta_dist.sample((muB,))).view(-1, 1, 1, 1).to(device)
        mixup_x = torch.lerp(all_inputs[:B], x_l, lam_x)
        mixup_u = torch.lerp(all_inputs[B:], x_u_w, lam_u)
        all_mixup_inputs = torch.cat([mixup_x, mixup_u], dim=0)

        all_logits = model(all_mixup_inputs)
        logits_l_mixup, logits_u_mixup = all_logits[:B], all_logits[B:]
        loss_mixup = (
            F.cross_entropy(logits_l_mixup, all_targets[:B].argmax(dim=1), reduction="none").mean()
            + F.cross_entropy(logits_u_mixup, all_targets[B:].argmax(dim=1), reduction="none").mean()
        )
        loss = loss_supervised + loss_consistency + loss_mixup
        loss.backward()
    model.zero_grad(set_to_none=True)
    return fc.get_total_flops()


def efficientmatch_hard_iter_flops(model, device, mu=None):
    """Mixing-target ablation (paper Table 8, "Hard"). Only the Mixup loss formula changes -- an
    elementwise/reduction op that FlopCounterMode does not attribute conv/matmul FLOPs to. The
    model() calls and their shapes are identical, so the FLOPs/iteration are unchanged."""
    return efficientmatch_iter_flops(model, device, mu)


def efficientmatch_soft_iter_flops(model, device, mu=None):
    """Mixing-target ablation (paper Table 8, "Soft"). Only drops the .argmax(dim=1) on the Mixup
    cross-entropy target, which changes no model() call nor tensor shape: same FLOPs/iteration."""
    return efficientmatch_iter_flops(model, device, mu)


def efficientmatch_freematch_iter_flops(model, device, mu=None, num_classes=NUM_CLASSES, svhn_clamp=False):
    """efficientmatch + FreeMatch's self-adaptive thresholding (--freematch_threshold).

    Same model() call sequence as efficientmatch (measured by FlopCounterMode, which only counts
    conv/matmul FLOPs), PLUS the element-wise operations of the thresholding (EMA trackers, mean,
    max, product, compare), which FlopCounterMode does not see and are therefore counted by hand
    in run_analysis.freematch_threshold_flops (dependent on the number of classes and on the SVHN
    clamp)."""
    mu = mu if mu is not None else MU["efficientmatch_freematch"]
    model_flops = efficientmatch_iter_flops(model, device, mu)
    return model_flops + freematch_threshold_flops(mu * BATCH_SIZE_L, num_classes, svhn_clamp)


def regmixmatch_iter_flops(model, device, mu=None):
    """Upper bound for the default path (--static_shapes False): the second pass is counted on the
    full labeled+unlabeled batch, while the default path mixes only the confident pool, whose size
    varies per step (logged as mixed_samples_cum). Exact for --static_shapes True, used only by the
    mu=3 comparison. With --disab_cam True (default): 2 forward+backward calls, no separate no_grad pseudo-label
    pass -- the first forward already yields the pseudo-labels as a slice of its own output.
    1) model(cat(x_l, x_u_w, x_u_s)): B + 2*mu*B.
    2) model(mixed_x) where mixed_x = resizemix(cat(x_l, x_u_s)): B + mu*B (static_shapes mixes
    over the full labeled+unlabeled population every step, not a confidence-filtered subset)."""
    B, muB = BATCH_SIZE_L, (mu if mu is not None else MU["regmixmatch"]) * BATCH_SIZE_L
    x_l, y_l = _dummy_images(B, device), _dummy_labels(B, device)
    x_u_w, x_u_s = _dummy_images(muB, device), _dummy_images(muB, device)

    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc:
        all_logits = model(torch.cat([x_l, x_u_w, x_u_s], dim=0))
        logits_l, logits_w, logits_s = all_logits[:B], all_logits[B:B + muB], all_logits[B + muB:]

        sup_loss = F.cross_entropy(logits_l, y_l)
        with torch.no_grad():
            prob_w = F.softmax(logits_w.float(), dim=-1)
            max_probs, pseudo = torch.max(prob_w, dim=-1)
        ce_per_sample = F.cross_entropy(logits_s, pseudo, reduction="none")
        unsup_loss = ce_per_sample.mean()

        mixed_x = _dummy_images(B + muB, device)  # resizemix output: same shape as its conf_data_full input
        logits_mix = model(mixed_x)
        mixed_y = F.one_hot(_dummy_labels(B + muB, device), NUM_CLASSES).float()
        mix_loss = (F.log_softmax(logits_mix, dim=-1) * -mixed_y).sum(dim=-1).mean()

        loss = sup_loss + unsup_loss + mix_loss
        loss.backward()
    model.zero_grad(set_to_none=True)
    return fc.get_total_flops()


METHODS = {
    "fixmatch": fixmatch_iter_flops,
    "fixmatch_mu3": partial(fixmatch_iter_flops, mu=MU["fixmatch_mu3"]),
    "flexmatch": flexmatch_iter_flops,
    "mixmatch": mixmatch_iter_flops,
    "efficientmatch": efficientmatch_iter_flops,
    "efficientmatch_hard": efficientmatch_hard_iter_flops,
    "efficientmatch_soft": efficientmatch_soft_iter_flops,
    "efficientmatch_freematch": efficientmatch_freematch_iter_flops,
    "efficientmatch_freematch_svhn": partial(efficientmatch_freematch_iter_flops, svhn_clamp=True),
    "efficientmatch_freematch_c100": partial(efficientmatch_freematch_iter_flops, num_classes=100),
    "efficientmatch_mu1": partial(efficientmatch_iter_flops, mu=MU["efficientmatch_mu1"]),
    "efficientmatch_mu5": partial(efficientmatch_iter_flops, mu=MU["efficientmatch_mu5"]),
    "efficientmatch_mu7": partial(efficientmatch_iter_flops, mu=MU["efficientmatch_mu7"]),
    "efficientmatch_flex_mu2": partial(efficientmatch_iter_flops, mu=MU["efficientmatch_flex_mu2"]),
    "regmixmatch": regmixmatch_iter_flops,
    "regmixmatch_mu3": partial(regmixmatch_iter_flops, mu=MU["regmixmatch_mu3"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=sorted(METHODS), choices=sorted(METHODS))
    parser.add_argument("--depth", type=int, default=28)
    parser.add_argument("--widen-factor", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--K", type=int, default=None,
                         help="also report the total FLOPs extrapolated over K iterations")
    parser.add_argument("--out", type=str, default=None, help="path of the JSON summary to write")
    parser.add_argument("--md", type=str, default=None, help="path of the Markdown summary to write")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device} | WideResNet-{args.depth}-{args.widen_factor} | labeled batch={BATCH_SIZE_L}")

    results = {}
    for name in args.methods:
        model = build_model(device, args.depth, args.widen_factor)
        flops = METHODS[name](model, device)
        mu = MU[name]
        unlabeled_batch = mu * BATCH_SIZE_L
        results[name] = {"mu": mu, "unlabeled_batch": unlabeled_batch, "flops_per_iter": flops}
        line = f"{name:<16} mu={mu}  {flops:>14.3e} FLOPs/it  ({flops / 1e9:.2f} GFLOPs/it)"
        if args.K:
            line += f"  ->  {flops * args.K:.3e} FLOPs sur K={args.K}"
        print(line)

    header = f"{'Method':<16}{'mu':>4}{'Unlabeled batch':>22}{'FLOPs/it':>16}{'GFLOPs/it':>14}"
    print("\n" + header)
    print("-" * len(header))
    for name, r in results.items():
        print(f"{name:<16}{r['mu']:>4}{r['unlabeled_batch']:>22}{r['flops_per_iter']:>16.3e}"
              f"{r['flops_per_iter'] / 1e9:>14.2f}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=4), encoding="utf-8")
        print(f"\nJSON summary written to {args.out}")

    if args.md:
        write_markdown(args.md, args, device, results)
        print(f"Markdown summary written to {args.md}")


def write_markdown(out_path, args, device, results):
    lines = [
        "# FLOPs per training iteration",
        "",
        f"Measured with `scripts/flops_analysis.py` on {device} "
        f"(`torch=={torch.__version__}`, Python {platform.python_version()}), avec "
        f"`torch.utils.flop_counter.FlopCounterMode` sur des tenseurs factices (dummy tensors) -- "
        f"independent of the data, of --optimized, of mixed precision and of torch.compile.",
        "",
        f"Model: WideResNet-{args.depth}-{args.widen_factor}; labeled batch = {BATCH_SIZE_L}.",
        "",
        "## Results",
        "",
        "| Method | mu | Unlabeled batch | FLOPs / iteration | GFLOPs / iteration |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['mu']} | {r['unlabeled_batch']} | {r['flops_per_iter']:.3e} | "
            f"{r['flops_per_iter'] / 1e9:.2f} |"
        )
    lines.append("")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
