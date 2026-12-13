"""Fit only L1 D2 and L40 U2/D2; reuse the native pair everywhere else."""

import time, hashlib, os
from cross_plan import key, file, out
from pilot_measure import fit, dev, read, write, examples, background, base_expert, gather, metrics
from pilot_codec import encode, torch, DEV
from safetensors.torch import load_file
import numpy as np
from torch.nn.functional import rms_norm, relu


@torch.inference_mode()
def run(l, spec):
    selected = sorted(set().union(*spec.values()))
    train = examples(fit, l, read(fit / "design.json")["tokens"])
    test = examples(dev, l, read(dev / "design.json")["N"])
    tools = torch.from_numpy(np.load(dev / "tool.npy"))
    xp, hs = background(train[0])

    def act(x, u):
        return relu(x @ u).square_()

    for i, e in enumerate(selected):
        name = key(l, e)
        marker = out / (name + ".json")
        if marker.exists():
            for fname, sha in read(marker)["sha"].items():
                assert hashlib.sha256((out / fname).read_bytes()).hexdigest() == sha
            continue
        start = time.monotonic()
        ck = out / (name + ".sha256")
        while not ck.exists():
            status = read(out.parent / "cross-fetch/job.json")
            if status["stage"] != "running" or time.monotonic() - start > 600:
                raise RuntimeError(name)
            time.sleep(1)
        src = file(l, e)
        with src.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == ck.read_text()
        raw = load_file(str(src), device="cuda:0")
        u0, d0, scale = base_expert(l, e)
        xc, wc, _ = gather(train, e)
        x, w, ix = gather(test, e)
        s = float(wc.sum())
        assert s > 0
        info = dict(layer=l, expert=e, fit=len(xc), dev=len(x), sha={})

        def enc(proj, H, count):
            p = out / f"{name}-{proj}.safetensors"
            val, details = encode(raw[proj], H, count, 2, proj, l, verify=i % 32 == 0, export=p)
            info[proj] = details
            info["sha"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            return val

        if l == 40:
            H = hs.mul(0.01 * s / len(train[0]))
            for xx, ww in zip(xc.split(4096), wc.split(4096)):
                a = xx.float()
                H.addmm_((a * ww[:, None]).T, a, alpha=1 / len(train[0]))
            u = enc("up_proj", H, 1)
            del H
        else:
            u = u0
        H = torch.zeros((4096, 4096), device=DEV)
        for xx, ww in zip(xc.split(4096), wc.split(4096)):
            a = act(xx, u).float()
            H.addmm_((a * ww[:, None]).T, a)
        for part in xp.split(4096):
            a = act(part, u).float()
            H.addmm_(a.T, a, alpha=0.01 * s / len(xp))
        d = enc("down_proj", H, 1.01 * s)
        del H
        if len(x):

            def pred(u, d):
                return (rms_norm((act(x, u) @ d).float(), (8192,), eps=1e-12) * scale).bfloat16()

            ref = pred(raw.get("up_proj", u0), raw["down_proj"])
            info["shipped"] = metrics(pred(u0, d0), ref, w, tools[ix].to(DEV))
            info["converted"] = metrics(pred(u, d), ref, w, tools[ix].to(DEV))
        write(marker, info)
        print(
            l, i + 1, len(selected), name, len(xc), round(time.monotonic() - start, 2), flush=True
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    for l, spec in read(out / "plan.json").items():
        run(int(l), spec)
