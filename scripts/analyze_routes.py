"""CPU-only reproduction of the routing exposure study."""

import argparse
import csv
from pathlib import Path

import numpy as np


def share(x):
    total = x.sum(-1, keepdims=True)
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(total <= 0):
        raise ValueError("Empty or invalid group. Check the corpus and tool spans.")
    return x / total


def analyze(path, sizes):
    with np.load(path, allow_pickle=False) as data:
        domains, keep = data["domains"], data["keep"]
        mass, tools = data["mass"], data["tool_mass"]
        if mass.shape != (63, len(domains), 2, 256) or not keep.any() or keep.all():
            raise ValueError("Expected 63 routed layers with keep and contrast domains")
        if not data["tool_tokens"][1]:
            raise ValueError("The row split needs held-out tool tokens")
    # Round only pooled weights to match the original route_counts.json export.
    pooled = share(mass.sum(2).round(4))
    fit = share(mass[:, :, 0])
    hold = share(mass[:, :, 1])
    pooled_rank = pooled[:, keep].max(1).argsort(axis=1, kind="stable")
    rank = fit[:, keep].max(1).argsort(axis=1, kind="stable")
    summary, details = [], []
    for n in sizes:
        if not 1 <= n <= 256:
            raise ValueError("Choose 1 to 256 experts per layer")
        mask = np.zeros((63, 256), bool)
        np.put_along_axis(mask, rank[:, :n], True, 1)
        all_mask = np.zeros_like(mask)
        np.put_along_axis(all_mask, pooled_rank[:, :n], True, 1)
        held_mass = (hold * mask[:, None, :]).sum(-1)
        full_mass = (pooled * all_mask[:, None, :]).sum(-1)
        worst = np.argmax(held_mass[:, keep].mean(0))
        row = dict(
            tail=n,
            uniform=n / 256,
            keep_full=full_mass[:, keep].mean(),
            keep_holdout=held_mass[:, keep].mean(),
            contrast_holdout=held_mass[:, ~keep].mean(),
            tool_full=(share(tools.sum(1)) * all_mask).sum(-1).mean(),
            tool_holdout=(share(tools[:, 1]) * mask).sum(-1).mean(),
            highest_keep_domain=domains[keep][worst],
            highest_keep_holdout=held_mass[:, keep].mean(0)[worst],
        )
        summary.append(row)
        for i, d in enumerate(domains):
            details.append(
                dict(
                    tail=n,
                    domain=d,
                    group="keep" if keep[i] else "contrast",
                    exposure_holdout=held_mass[:, i].mean(),
                    peak_layer=1 + held_mass[:, i].argmax(),
                    peak_exposure=held_mass[:, i].max(),
                )
            )
    return summary, details


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1] / "data/routing/v2/routes.npz")
    ap.add_argument("--sizes", nargs="+", type=int, default=[32, 64, 96, 128])
    ap.add_argument("--csv", type=Path, help="Write summary.csv and domains.csv in this folder")
    args = ap.parse_args()
    summary, details = analyze(args.input, args.sizes)
    print("Held-out routing mass by tail size (uniform is the random-selection expectation)")
    print("Tail  Uniform     Keep     Tool  Contrast   Highest keep domain")
    for row in summary:
        print(
            "{tail:4}  {uniform:7.2%}  {keep_holdout:7.2%}  {tool_holdout:7.2%}   {contrast_holdout:7.2%}   {highest_keep_domain} {highest_keep_holdout:.2%}".format(
                **row
            )
        )
    if args.csv:
        args.csv.mkdir(parents=True, exist_ok=True)
        for name, rows in [("summary", summary), ("domains", details)]:
            with (args.csv / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
