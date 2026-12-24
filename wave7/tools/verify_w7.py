"""Wave 7 checkpoint verifier (read-only). Library + CLI.

    python tools/wave7b/verify_w7.py --ckpt DIR --arch ergo --codebook mul1 --arm A --recipe RECIPE.json
           [--manifest-sha SHA] [--committed progress.json] [--native-src BF16_DIR] [--decode-sample 2] [--gpu]

Checks: complete file set; SHA256SUMS and (optionally) build-committed per-layer hashes; declared codec (config.json ==
codec.json == registered tables); arm/manifest binding; recipe_widths.npz == arm recipe; per layer: header binding,
exact expected key set, marker == codebook, exact widths, trellis shapes, finite non-zero scales, finite native tensors,
(optional) native tensors byte-identical to the BF16 source, distinct (up, down) pair counts == recipe; decoded smoke
(portable numpy reader, and GPU reconstruction parity when --gpu); top: exact BF16 head, embedding, norm; dev readiness.
Never writes anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arch as AR  # noqa: E402
import reader_np as RN  # noqa: E402
import scale_policy as SP  # noqa: E402


def tensor_sha_pt(t) -> str:
    import torch
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()

PAYLOAD_REQUIRED = ("top.safetensors", "config.json", "codec.json", "recipe_widths.npz", "quantization_report.json", "SHA256SUMS")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(64 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Report:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, name, ok, detail=None):
        self.checks.append({"check": name, "pass": bool(ok), "detail": detail})
        return ok

    @property
    def ok(self):
        return all(c["pass"] for c in self.checks)

    def failed(self):
        return [c for c in self.checks if not c["pass"]]


def load_recipe(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"u": np.asarray(raw["u"], np.int64), "d": np.asarray(raw["d"], np.int64),
            "dense_bits_layer": np.asarray(raw["dense_bits_layer"], np.int64)}


def verify(ckpt: Path, arch: str, codebook: str, arm: str, recipe: dict, manifest_sha: str | None = None,
           committed: dict | None = None, native_src: Path | None = None, decode_sample: int = 2, gpu: bool = False,
           check_hashes: bool = True, only_layers: list[int] | None = None, evidence_required: bool = True) -> Report:
    """Full verification, or (only_layers) a partial review of committed layers before finish (e.g. the first chunk)."""
    R = Report()
    a = AR.ARCHS[arch]
    L = a["N_LAYERS"]
    ckpt = Path(ckpt)
    if not ckpt.is_dir():
        R.add("checkpoint directory exists", False, str(ckpt.name))
        return R
    layers = [f"layer-{i:03d}.safetensors" for i in range(L)]
    lrange = list(range(L)) if only_layers is None else list(only_layers)
    evid = [f"scale_evidence-{i:03d}.json" for i in lrange] if evidence_required else []
    if only_layers is not None:
        missing = [layers[i] for i in lrange if not (ckpt / layers[i]).is_file()] + [f for f in evid if not (ckpt / f).is_file()]
        R.add(f"partial file set (layers {lrange[0]}-{lrange[-1]} + scale evidence)", not missing, missing[:8])
        if committed:
            badc = [i for i in lrange if str(i) not in committed or sha256_file(ckpt / layers[i]) != committed[str(i)]["sha256"]
                    or (evidence_required and sha256_file(ckpt / evid[lrange.index(i)]) != committed[str(i)].get("evidence_sha256"))]
            R.add("reviewed layers and evidence equal the committed hashes", not badc, badc[:6])
        if missing:
            return R
        return _verify_layers(R, ckpt, a, lrange, layers, codebook, arm, recipe, manifest_sha, committed, native_src, decode_sample, gpu,
                              evidence_required, partial=True)
    missing = [f for f in layers + list(PAYLOAD_REQUIRED) + evid if not (ckpt / f).is_file()]
    if not R.add("complete file set (all layers + scale evidence + top + metadata)", not missing, missing[:8]):
        return R
    stray = sorted(p.name for p in ckpt.iterdir() if p.name.endswith((".tmp", ".partial")))
    R.add("no temporary or partial files", not stray, stray[:5])

    sums = {}
    for line in (ckpt / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, fn = line.split(None, 1)
            sums[fn.strip()] = h
    payload = sorted(p.name for p in ckpt.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    R.add("SHA256SUMS lists exactly the payload files", set(sums) == set(payload), sorted(set(sums) ^ set(payload))[:6])
    if check_hashes:
        bad = [fn for fn in payload if fn in sums and sha256_file(ckpt / fn) != sums[fn]]
        R.add("every file matches SHA256SUMS", not bad, bad[:6])
    if committed:
        badc = [k for k, c in committed.items() if sums.get(f"layer-{int(k):03d}.safetensors") != c["sha256"]]
        R.add("layer hashes equal the build's committed hashes (immutable record)", not badc and len(committed) == L, badc[:6])

    try:
        cc = RN.checkpoint_codec(ckpt)
        R.add("declared codec: config.json == codec.json == registered tables and LUT digests", True)
    except (RN.FormatError, KeyError, ValueError) as e:
        R.add("declared codec: config.json == codec.json == registered tables and LUT digests", False, str(e))
        return R
    R.add(f"declared codebook is {codebook}", cc["codebook"] == codebook, cc["codebook"])
    R.add(f"declared arm is {arm}", cc["arm"] == arm, cc["arm"])
    if manifest_sha:
        R.add("arm manifest hash bound in config", cc["manifest"] == manifest_sha, str(cc["manifest"])[:16])
    qc = cc["qc"]
    R.add("exact BF16 head declared", qc.get("head_format") == "bf16_exact" and int(qc.get("head_bits", 0)) == 16)

    z = np.load(ckpt / "recipe_widths.npz")
    R.add("recipe_widths.npz equals the arm recipe (u, d, dense per layer)",
          np.array_equal(z["u"], recipe["u"]) and np.array_equal(z["d"], recipe["d"]) and np.array_equal(z["dense_bits_layer"], recipe["dense_bits_layer"]))
    R.add("config dense_bits_layer equals recipe", list(qc.get("dense_bits_layer", [])) == [int(x) for x in recipe["dense_bits_layer"]])

    _verify_layers(R, ckpt, a, list(range(L)), layers, codebook, arm, recipe, manifest_sha, committed, native_src, decode_sample, gpu,
                   evidence_required, partial=False)
    return _verify_top(R, ckpt, a, arch, native_src)


def _verify_layers(R, ckpt, a, lrange, layers, codebook, arm, recipe, manifest_sha, committed, native_src, decode_sample, gpu,
                   evidence_required, partial):
    widths_bad, keys_bad, marker_bad, shape_bad, native_bad, header_bad, pair_bad, nat_exact_bad = ([] for _ in range(8))
    scale_results, nat_hash_bad = [], []
    max_pairs = 0
    sample_decodes = []
    for l in lrange:
        evf = ckpt / f"scale_evidence-{l:03d}.json"
        ev_tensors = json.loads(evf.read_text(encoding="utf-8"))["tensors"] if evf.is_file() else None
        fn = ckpt / layers[l]
        with safe_open(str(fn), framework="np") as sf:
            meta = sf.metadata() or {}
            try:
                hm = json.loads(meta.get("ergoq_w7", "{}"))
            except ValueError:
                hm = {}
            if not (hm.get("format") == RN.FORMAT and hm.get("version") == RN.FORMAT_VERSION and hm.get("arm") == arm
                    and hm.get("codebook") == codebook and hm.get("layer") == l and (manifest_sha is None or hm.get("manifest_sha256") == manifest_sha)):
                header_bad.append(l)
            qs = AR.quantized_shapes(a, l)
            p = f"layers.{l}."
            exp_keys = {p + k for k in AR.native_keys(l)}
            for base in qs:
                exp_keys |= {f"{p}{base}.{s}" for s in ("trellis", "suh", "svh", "cptc" if codebook == RN.CPTC_NAME else "mul1")}
            got = set(sf.keys())
            if got != exp_keys:
                keys_bad.append((l, sorted(exp_keys - got)[:3], sorted(got - exp_keys)[:3]))
            pairs = set()
            for base, (k, n) in qs.items():
                if f"{p}{base}.trellis" not in got:
                    continue
                grp = RN.read_group(sf, p + base)
                try:
                    cb, K = RN.identify(grp)
                except RN.FormatError as e:
                    marker_bad.append((l, base, str(e)))
                    continue
                if cb != codebook:
                    marker_bad.append((l, base, cb))
                if K != AR.expected_bits(recipe, l, base) or hm.get("tensors", {}).get(f"layers.{l}.{base}") != K:
                    widths_bad.append((l, base, K, AR.expected_bits(recipe, l, base)))
                if grp["trellis"].shape != (k // 16, n // 16, 16 * K) or grp["suh"].shape != (k,) or grp["svh"].shape != (n,):
                    shape_bad.append((l, base))
                for s in ("suh", "svh"):
                    ev = (ev_tensors or {}).get(p + base) if ev_tensors is not None else None
                    res_ = SP.check_vector(p + base, s, grp[s], k if s == "suh" else n, ev if ev_tensors is not None else None, None,
                                           evidence_required)
                    zi = np.flatnonzero(grp[s].astype(np.float32) == 0)
                    if native_src is not None and zi.size and res_["status"] != "FAIL":
                        e_src = _source_zero_energy(native_src, l, base, s, zi)
                        res_["source_energy_frac_recomputed"] = e_src
                        if e_src is None or e_src > SP.MAX_ZERO_ENERGY:
                            res_.update(status="FAIL", reasons=res_["reasons"] + [f"independent source check: zeroed channels carry energy {e_src}"])
                    scale_results.append(res_)
                if ".up_proj." in base:
                    e = int(base.rsplit(".", 1)[1])
                    pairs.add((K, int(recipe["d"][l - 1][e])))
            if l >= 1:
                rp = {(int(u), int(d)) for u, d in zip(recipe["u"][l - 1], recipe["d"][l - 1])}
                if pairs != rp:
                    pair_bad.append(l)
                max_pairs = max(max_pairs, len(pairs))
            import torch  # native tensors may be BF16 (not representable in numpy)
            nat_rec = (committed or {}).get(str(l), {}).get("native_sha256")
            with safe_open(str(fn), framework="pt") as sft:
                for k in AR.native_keys(l):
                    if p + k in got:
                        tt = sft.get_tensor(p + k)
                        if not bool(torch.isfinite(tt.float()).all()):
                            native_bad.append((l, k))
                        if nat_rec is not None and nat_rec.get(p + k) != tensor_sha_pt(tt):
                            nat_hash_bad.append((l, k))
            # decoded smoke on a deterministic sample
            bases = list(qs)
            pick = bases[:2] + [b for b in bases if ".up_proj." in b][:decode_sample] + [b for b in bases if ".down_proj." in b][-decode_sample:]
            for base in pick:
                if f"{p}{base}.trellis" in got:
                    try:
                        w = RN.decode(RN.read_group(sf, p + base), codebook)
                        sample_decodes.append((l, base, bool(np.isfinite(w).all()), float(np.sqrt((w.astype(np.float64) ** 2).mean()))))
                        if gpu:
                            sample_decodes[-1] += (_gpu_parity(RN.read_group(sf, p + base), w, codebook),)
                    except RN.FormatError as e:
                        sample_decodes.append((l, base, False, str(e)))
        if native_src is not None:
            nat_exact_bad += _native_exact(fn, native_src, l)
    R.add("layer headers bound to arm/codebook/manifest/layer", not header_bad, header_bad[:6])
    R.add("exact expected key set per layer (no missing, no extra)", not keys_bad, keys_bad[:3])
    R.add("every quantized tensor carries exactly the declared marker", not marker_bad, marker_bad[:4])
    R.add("exact widths per tensor (recipe and header)", not widths_bad, widths_bad[:4])
    R.add("trellis/scale shapes match the architecture", not shape_bad, shape_bad[:4])
    sp = SP.summarize(scale_results)
    R.add("scale vectors: source-aware policy PASS (no FAIL, no unreviewed novel zeros)", sp["status"] == "PASS",
          {k: sp[k] for k in ("vectors", "PASS", "REVIEW", "FAIL", "zeros")} | {"fail": sp["fail"][:3], "review": sp["review"][:3]})
    R.scale_summary = sp
    if committed and any("native_sha256" in (committed.get(str(l)) or {}) for l in lrange):
        R.add("stored native tensors equal the source content hashed at write time", not nat_hash_bad, nat_hash_bad[:4])
    R.add("native tensors finite", not native_bad, native_bad[:4])
    R.add("(up, down) pairs per layer equal the recipe", not pair_bad, {"bad_layers": pair_bad[:6], "max_pairs": max_pairs})
    if native_src is not None:
        R.add("native tensors byte-identical to the BF16 source", not nat_exact_bad, nat_exact_bad[:4])
    sd_bad = [s for s in sample_decodes if s[2] is not True or (gpu and len(s) > 4 and not s[4])]
    R.add("decoded smoke (portable reader): finite" + (" and GPU bit-identical" if gpu else ""), not sd_bad and bool(sample_decodes),
          {"n": len(sample_decodes), "bad": sd_bad[:3]})
    return R


def _verify_top(R, ckpt, a, arch, native_src):

    with safe_open(str(ckpt / "top.safetensors"), framework="np") as tf:
        keys = set(tf.keys())
        okt = keys == {"norm.weight", "output.weight", "tok_embeddings.weight"}
        R.add("top.safetensors holds exactly norm, BF16 head, embedding", okt, sorted(keys))
    if okt:
        import torch  # BF16 is not representable in numpy
        from safetensors import safe_open as so
        with so(str(ckpt / "top.safetensors"), framework="pt") as tf:
            hw = tf.get_tensor("output.weight")
            em = tf.get_tensor("tok_embeddings.weight")
            nw = tf.get_tensor("norm.weight")
        R.add("head is BF16 [V, H]", hw.dtype == torch.bfloat16 and tuple(hw.shape) == (a["VOCAB_SIZE"], a["H_DIM"]), (str(hw.dtype), tuple(hw.shape)))
        R.add("embedding [V, H] finite", tuple(em.shape) == (a["VOCAB_SIZE"], a["H_DIM"]) and bool(torch.isfinite(em.float()).all()))
        R.add("final norm [H] finite", tuple(nw.shape) == (a["H_DIM"],) and bool(torch.isfinite(nw.float()).all()))
        if native_src is not None:
            R.add("head/embedding/norm byte-identical to the declared sources", _top_exact(ckpt, native_src))
    if arch == "ergo":
        tok = [f for f in ("tokenizer.json", "tokenizer_config.json") if not (ckpt / f).is_file()]
        R.add("dev readiness: tokenizer files present", not tok, tok)
    return R


def _gpu_parity(grp, w_np, codebook) -> bool:
    import torch
    import codebooks as CB
    import codec as C
    g = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in grp.items()}
    K = g["trellis"].shape[2] // 16
    w = C.reconstruct(g, CB.lut(codebook, K), "cuda:0", out_dtype=torch.float32).cpu().numpy()
    return bool(np.array_equal(w.view(np.uint32), w_np.view(np.uint32)))  # canonical decode: bit-identical


def _source_weight_in_out(src_dir: Path, l: int, base: str):
    """BF16 source weight of one quantized tensor in (in, out) orientation, from a local BF16 directory."""
    import torch
    from safetensors import safe_open as so
    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    p = f"layers.{l}."
    if ".up_proj." in base or ".down_proj." in base:
        stem, e = base.rsplit(".", 1)
        with so(str(src_dir / idx[p + stem]), framework="pt") as f:
            return f.get_slice(p + stem)[int(e)].float()
    if base.endswith(("shared_up_proj", "shared_down_proj")):
        with so(str(src_dir / idx[p + base]), framework="pt") as f:
            return f.get_tensor(p + base).float()
    with so(str(src_dir / idx[p + base + ".weight"]), framework="pt") as f:
        return f.get_tensor(p + base + ".weight").float().T


def _source_zero_energy(src_dir: Path, l: int, base: str, side: str, zi) -> float | None:
    try:
        w = _source_weight_in_out(src_dir, l, base)
    except Exception:  # noqa: BLE001
        return None
    tot = float(w.square().sum().clamp(min=1e-30))
    sel = w[list(zi)] if side == "suh" else w[:, list(zi)]
    return float(sel.square().sum()) / tot


def _native_exact(layer_file: Path, src_dir: Path, l: int) -> list:
    import torch
    from safetensors import safe_open as so
    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    bad = []
    with so(str(layer_file), framework="pt") as q:
        for k in AR.native_keys(l):
            key = f"layers.{l}.{k}"
            with so(str(src_dir / idx[key]), framework="pt") as s:
                a, b = q.get_tensor(key), s.get_tensor(key)
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                bad.append((l, k))
    return bad


def _top_exact(ckpt: Path, src_dir: Path) -> bool:
    import torch
    from safetensors import safe_open as so
    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    with so(str(ckpt / "top.safetensors"), framework="pt") as q:
        for k in ("output.weight", "norm.weight", "tok_embeddings.weight"):
            with so(str(src_dir / idx[k]), framework="pt") as s:
                a, b = q.get_tensor(k), s.get_tensor(k)
            same = torch.equal(a, b) if a.dtype == b.dtype else (b.dtype == torch.float32 and torch.equal(a.float(), b))
            if not same:
                return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", default="ergo")
    ap.add_argument("--codebook", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--manifest-sha")
    ap.add_argument("--committed", help="progress.json of the build (immutable committed layer hashes)")
    ap.add_argument("--native-src")
    ap.add_argument("--decode-sample", type=int, default=2)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--json-out")
    a = ap.parse_args(argv)
    committed = json.loads(Path(a.committed).read_text(encoding="utf-8"))["committed"] if a.committed else None
    R = verify(Path(a.ckpt), a.arch, a.codebook, a.arm, load_recipe(Path(a.recipe)), a.manifest_sha, committed,
               Path(a.native_src) if a.native_src else None, a.decode_sample, a.gpu)
    for c in R.checks:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"], "" if c["detail"] in (None, [], {}) else str(c["detail"])[:160])
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(R.checks, indent=1, default=str), encoding="utf-8")
    return 0 if R.ok else 1


if __name__ == "__main__":
    sys.exit(main())

def legacy_scale_check(layer_file: Path, ref_files: list[Path]) -> dict:
    """Source-aware scale check for a legacy (pre-W7, no build evidence) layer: zeros corroborated by independent
    reference quantizations of the same layer pass; uncorroborated zeros or unobserved sites are REVIEW; hard failures FAIL."""
    masks: dict[str, list[set]] = {}
    for rf in ref_files:
        with safe_open(str(rf), framework="np") as f:
            for k in f.keys():
                if k.endswith((".suh", ".svh")):
                    masks.setdefault(k, []).append(set(np.flatnonzero(f.get_tensor(k) == 0).tolist()))
    res = []
    with safe_open(str(layer_file), framework="np") as f:
        for k in sorted(x for x in f.keys() if x.endswith(".trellis")):
            base = k[:-8]
            tr = f.get_tensor(k)
            for s, n in (("suh", tr.shape[0] * 16), ("svh", tr.shape[1] * 16)):
                res.append(SP.check_vector(base, s, f.get_tensor(f"{base}.{s}"), n, None, masks.get(f"{base}.{s}"), False))
    out = SP.summarize(res)
    out["max_abs_scale"] = None
    return out
