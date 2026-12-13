"""Independent planning checks. CPU only. Reads existing v2 fit traces, never v2/eval."""

from pathlib import Path
import json
import numpy as np
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
pack = root / "models/Ergo-EXL3-3.25bpw-HawkBearPig"
run = root / "runs/ergo-v2-5500k"


def read(p):
    return json.loads(p.read_text("utf8"))


recipe = read(pack / "tools/recipe.json")
lw = np.array([recipe["layer_weights"][str(i)] for i in range(1, 64)])
u, d = (np.array(recipe[k + "_bits"][1:]) for k in ("up", "down"))
bits = u + d - 4
assert bits.sum() == 151
with np.load(root / "ergo-calibration/results/v2/routes.npz", allow_pickle=False) as data:
    labels = data["domains"][data["keep"]]
    mass = data["mass"][:, data["keep"]]
    tools = data["tool_mass"]
    sizes = data["tokens"][data["keep"]]


def share(x):
    return x / x.sum(-1, keepdims=True)


kfit, ktest = (share(mass[:, :, i]) for i in range(2))
tfit, ttest = (share(tools[:, i]) for i in range(2))
mix = share(0.7 * kfit.mean(1) + 0.3 * tfit)
old = np.maximum(kfit.max(1), tfit)
# Read all six measured columns, rather than extrapolating the native bit widths.
table = np.array(
    [
        [float(v) for v in line.split("|")[1:8]]
        for line in (pack / "README.md").read_text("utf8").splitlines()
        if line.count("|") == 10 and line.split("|")[1].strip().isdigit()
    ]
)
assert table.shape == (9, 7), table.shape
up2, up3, up4, dn3, dn4, dn5 = [
    np.interp(np.arange(1, 64), table[:, 0], col) ** 2 for col in table.T[1:]
]
base = up2 * 0.25 ** (u - 2) + dn3 * 0.25 ** (d - 3)
delta = up2 + dn3 * 4 - base
cost = lw * delta


def choose(score, cap=256):
    mask = np.zeros_like(score, dtype=bool)
    left = 9664
    for j in np.argsort((score / bits[:, None]).ravel(), kind="stable"):
        i, e = divmod(j, 256)
        if bits[i] <= left and mask[i].sum() < cap:
            mask[i, e] = True
            left -= bits[i]
        if not left:
            break
    assert not left
    return mask


fixed = np.zeros_like(mix, dtype=bool)
np.put_along_axis(fixed, np.argsort(kfit.max(1), axis=1, kind="stable")[:, :64], True, 1)
masks = {"fixed": fixed, "cap80": choose(old, 80), "neon": choose(cost[:, None] * mix)}


def stress(k, t, wt, tag):
    print(tag, "added error proxy relative to fixed-64, keep/tool")

    def loss(mask, traffic):
        return ((mask * traffic).sum(1) * wt).sum()

    for name, mask in masks.items():
        print(name, *(round(loss(mask, traffic) / loss(fixed, traffic), 3) for traffic in (k, t)))


stress(ktest.mean(1), ttest, cost, "original")
for factor in (2, 4, 8):
    # Proxy where down-2 power relative to down-3 is the only unknown column.
    native = np.choose(u - 2, [up2, up3, up4]) + np.choose(d - 3, [dn3, dn4])
    stress(ktest.mean(1), ttest, lw * (up2 + dn3 * factor - native), f"down2/down3 power {factor}")
for name, mask in masks.items():
    print(
        name,
        "selected",
        mask.sum(),
        "peak count",
        mask.sum(1).max(),
        "full layers",
        np.where(mask.all(1))[0] + 1,
        "early tool exposure",
        round((ttest * mask).sum(1)[:15].mean(), 4),
    )
for traffic in (ktest.mean(1), ttest):
    diff = cost * ((masks["neon"] - masks["cap80"].astype(int)) * traffic).sum(1)
    print("L1-15 break-even multiplier vs cap80", -diff[15:].sum() / diff[:15].sum())
# Reconstruct the v2 fit retrospective split. Group by domain, then row.
rows = [json.loads(s) for s in (run / "rows.jsonl").read_text().splitlines()]
rng = np.random.default_rng(1212)
tok = Tokenizer.from_file(str(pack / "tokenizer.json"))
test = np.full(5500000, -1, np.int16)
istool = np.zeros(len(test), bool)
for i, name in enumerate(labels):
    texts = {
        r["id"]: r["text"]
        for r in map(
            json.loads, (root / f"ergo_calib_corpus/v2/fit/data/{name}.jsonl").open(encoding="utf8")
        )
    }
    for j, r in enumerate(rng.permutation([r for r in rows if r["domain"] == name])):
        if j % 5:
            continue
        a = r["offset"]
        test[a : a + r["length"]] = i
        text = texts[r["id"]]
        if "<ctrl3>" not in text:
            continue
        ids = np.array(tok.encode(text, add_special_tokens=False).ids)
        for first, last in zip(
            np.flatnonzero(ids == tok.token_to_id("<ctrl3>")),
            np.flatnonzero(ids == tok.token_to_id("<ctrl4>")),
            strict=True,
        ):
            istool[a + first : a + last + 1] = True
assert istool.sum() == 8473 and np.array_equal(np.bincount(test[test >= 0]), sizes[:, 1])


# Independent vectorized DP, HBP-hot only as in Neon's B and C candidates.
def placement(target):
    budget = round(target * 2 * 16 * 63) - 63 * 16 * 4
    order = np.argsort(-mix, axis=1, kind="stable")
    value = np.take_along_axis(mix, order, 1).reshape(63, 16, 16).sum(2).cumsum(1) * cost[:, None]
    best = np.full(budget + 1, -np.inf)
    best[0] = 0
    choices = []
    for l in range(63):
        options = np.full((17, budget + 1), -np.inf)
        options[0] = best
        for nb in range(1, 17):
            price = nb * bits[l]
            options[nb, price:] = best[:-price] + value[l, nb - 1]
        choices.append(options.argmax(0))
        best = options.max(0)
    b = best.argmax()
    hot = np.zeros_like(mix, bool)
    for l in reversed(range(63)):
        nb = choices[l][b]
        hot[l, order[l, : nb * 16]] = True
        b -= nb * bits[l]
    assert b == 0
    mb = 16 + bits[:, None] * 4 * hot
    cpu = np.ones_like(hot)
    left = 304 * 1024
    for j in np.argsort(-(mix / mb).ravel(), kind="stable"):
        if mb.flat[j] <= left:
            left -= mb.flat[j]
            cpu.flat[j] = False
    print(
        target,
        "routed GiB",
        mb.sum() / 1024,
        "reuse",
        hot.mean(),
        "CPU mass (keep/tool)",
        (cpu * ktest.mean(1)).sum(1).mean(),
        (cpu * ttest).sum(1).mean(),
    )
    return cpu


cpu_masks = {t: placement(t) for t in (2.75, 2.90)}
stats = {t: [] for t in cpu_masks}
sel = np.flatnonzero(test >= 0)
labels_flat = test[sel].astype(np.int32)
tools_flat = istool[sel]


def avg(arr):
    return (np.bincount(labels_flat, arr) / sizes[:, 1]).mean()


k2, t2 = [], []
for i in range(63):
    prefix = run / "routes" / f"layer-{i + 1:02d}"
    idx, w = [np.load(str(prefix) + s, mmap_mode="r")[sel] for s in (".idx.npy", ".w.npy")]
    keys = (256 * labels_flat[:, None] + idx).ravel()
    power = w.astype(np.float64) ** 2
    k2.append(
        share(np.bincount(keys, power.ravel(), minlength=256 * len(labels)).reshape(-1, 256)).mean(
            0
        )
    )
    t2.append(share(np.bincount(idx[tools_flat].ravel(), power[tools_flat].ravel(), minlength=256)))
    for t, cpu in cpu_masks.items():
        calls = cpu[i, idx].sum(1)
        stats[t].append(
            [
                avg(calls) / 8,
                avg(calls > 0),
                calls[tools_flat].mean() / 8,
                (calls[tools_flat] > 0).mean(),
            ]
        )
for t, values in stats.items():
    print(t, "keep visits, keep any, tool visits, tool any", np.mean(values, 0))
stress(np.array(k2), np.array(t2), cost, "gate squared shares")
