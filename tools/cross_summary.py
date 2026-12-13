"""Evaluate paired candidate vs re-encode control vs unchanged HBP with group bootstrap."""

from pathlib import Path
import json
import numpy as np
from itertools import product

out = Path(__file__).resolve().parents[1] / "runs/cross-forward"


def read(p):
    return json.loads((out / p).read_text("utf8"))


design = read("design.json")
assert read("progress.json")["layer"] == 63
assert design["profiles"] == ["baseline", "less_early", "middle", "more_early"]
groups, idx = np.unique([r["group"] for r in design["panel"]], return_inverse=True)
m = np.load(out / "metrics.npy")
assert np.isfinite(m).all() and np.all(m[..., 0] == m[:, :1, :, :, 0])
ref = np.load(out.parent / "early-splice/metrics.npy", allow_pickle=False)
assert np.allclose(ref[:, 0], m[:, 0], atol=1e-6, rtol=1e-6), "prior baseline drift"
assert m[:, 0, :, 2, 0].sum() == 16044 and m[:, 0, :, :, 0].sum() == 48748
overlap = {i: read(f"overlap-{i:02d}.json") for i in range(1, 64)}
assert all(v["baseline"] == 1 for v in overlap.values())
rng = np.random.default_rng(1852)
w = rng.multinomial(len(groups), np.repeat(1 / len(groups), len(groups)), 10000)
report = {}
for kind, select in [("assistant", [1, 2]), ("tool", [2]), ("other", [1])]:
    for pos, bins in [
        ("all", [0, 1, 2, 3]),
        ("1-512", [0]),
        ("513-2048", [1]),
        ("2049-4096", [2]),
        ("4097-8192", [3]),
    ]:
        arr = m[:, :, bins][:, :, :, select].sum((2, 3))
        sums = np.zeros((len(groups), 4, 5))
        np.add.at(sums, idx, arr)
        n = sums[:, 0, 0]
        if not n.sum():
            continue
        den = w @ n
        valid = den > 0

        def diff(x):
            lo, hi = np.quantile((w[valid] @ x) / den[valid], [0.025, 0.975])
            return [x.sum() / n.sum(), lo, hi]

        data = dict(n=int(n.sum()), groups=int((n > 0).sum()))
        for j, key in enumerate(("kl", "disagreement", "nll", "accuracy"), 1):
            data[key] = dict(zip(design["profiles"], (sums[:, :, j].sum(0) / n.sum()).tolist()))
            data[key]["more_minus_less"] = diff(sums[:, 3, j] - sums[:, 1, j])
            data[key]["middle_minus_less"] = diff(sums[:, 2, j] - sums[:, 1, j])
            data[key]["more_minus_middle"] = diff(sums[:, 3, j] - sums[:, 2, j])
            data[key]["more_minus_hbp"] = diff(sums[:, 3, j] - sums[:, 0, j])
        report[kind + "/" + pos] = data
        if pos == "all":
            print(kind, n.sum(), data["kl"], data["accuracy"])
print("final overlap", overlap[63])
(out / "paired.json").write_bytes(
    json.dumps(dict(by_group=report, overlap=overlap), indent=1, allow_nan=False).encode()
)
