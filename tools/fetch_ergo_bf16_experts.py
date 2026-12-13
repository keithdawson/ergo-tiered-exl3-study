#!/usr/bin/env python3
"""Fetch individual Ergo BF16 experts (or non-routed tensors) by HTTP range requests.

Source: Amazon-FMR/Ergo-bf16 @173c7520 (2,216 GB; one ~35 GB shard per layer).
Each layer stores its experts fused and expert-major:
    layers.L.feed_forward.up_proj                  BF16 [256, 8192, 4096]   (in, out)
    layers.L.feed_forward.down_proj                BF16 [256, 4096, 8192]   (in, out)
    layers.L.feed_forward.expert_output_norm.scale F32  [256, 8192]
so one expert is a contiguous 64 MiB slice of each tensor and can be fetched without
the rest of the shard.

Store layout (resumable, one file per expert, written .partial then renamed):
    <store>/layer-LL/expert-EEE.safetensors   keys: up_proj, down_proj, expert_output_norm.scale
    <store>/nonrouted/layer-LL.safetensors    every non-expert tensor of the layer (--nonrouted)
    <store>/nonrouted/top.safetensors         tok_embeddings, norm, output (--nonrouted --top)
    <store>/manifest.jsonl                    one line per finished file with sha256

Library use (streaming, nothing written to disk):
    src = Bf16Source(cache_dir)
    arrs = src.expert(layer, e)   # dict of numpy arrays; BF16 as uint16 views

Examples:
    python tools/fetch_ergo_bf16_experts.py --store ./scratch/ergo-bf16-tail --experts 5:206,7
    python tools/fetch_ergo_bf16_experts.py --store ./scratch/ergo-bf16-tail --tiers tiers.json --tier B
    python tools/fetch_ergo_bf16_experts.py --store ./scratch/ergo-bf16-tail --layers 1-63 --nonrouted --top
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = "Amazon-FMR/Ergo-bf16"
REV = "173c7520f36aca27fd694aeb5835c42b1a182827"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}"
UA = "ergo-bf16-expert-fetch"
N_EXPERTS = 256
EXPERT_KEYS = ("up_proj", "down_proj", "expert_output_norm.scale")
DT_NUMPY = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I64": np.int64}
DT_SIZE = {"BF16": 2, "F32": 4, "F16": 2, "I64": 8}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # noqa: D401
        return None


_no_redirect = urllib.request.build_opener(_NoRedirect)


class Bf16Source:
    """Range reader over the pinned BF16 repo. Caches the index, shard headers and
    the signed CDN URL per shard (refreshed on 403/expiry), so the HF resolver is hit
    about once per shard per hour rather than once per chunk."""

    def __init__(self, cache_dir: Path, chunk_mib: int = 32, workers: int = 16):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.chunk = chunk_mib * 1024 * 1024
        self.workers = workers
        self._cdn: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()
        self.index = self._load_index()
        self._headers: dict[str, tuple[int, dict]] = {}

    # ---- metadata -------------------------------------------------------------
    def _load_index(self) -> dict:
        p = self.cache / "model.safetensors.index.json"
        if not p.exists():
            data = self._get_small(f"{BASE}/model.safetensors.index.json")
            p.write_bytes(data)
        return json.loads(p.read_text())["weight_map"]

    def _get_small(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as f:
            return f.read()

    def shard_of(self, key: str) -> str:
        return self.index[key]

    def header(self, shard: str) -> tuple[int, dict]:
        """Returns (data_base_offset, header_dict)."""
        if shard in self._headers:
            return self._headers[shard]
        p = self.cache / "headers" / (shard + ".json")
        if p.exists():
            j = json.loads(p.read_text())
        else:
            n = struct.unpack("<Q", self._range(shard, 0, 8))[0]
            hdr = json.loads(self._range(shard, 8, 8 + n))
            j = {"hlen": n, "header": hdr}
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(j))
        out = (8 + j["hlen"], j["header"])
        self._headers[shard] = out
        return out

    def tensor_info(self, key: str) -> tuple[str, int, dict]:
        shard = self.shard_of(key)
        base, hdr = self.header(shard)
        return shard, base, hdr[key]

    # ---- transport ------------------------------------------------------------
    def _cdn_url(self, shard: str, refresh: bool = False) -> str:
        with self._lock:
            hit = self._cdn.get(shard)
            if hit and not refresh and time.time() - hit[1] < 1800:
                return hit[0]
        url = f"{BASE}/{shard}"
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        loc = url
        try:
            _no_redirect.open(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                loc = e.headers["Location"]
                if loc.startswith("/"):
                    loc = "https://huggingface.co" + loc
            else:
                raise
        with self._lock:
            self._cdn[shard] = (loc, time.time())
        return loc

    def _range(self, shard: str, a: int, b: int) -> bytes:
        """Bytes [a, b) of a shard, with retries and CDN-URL refresh."""
        for att in range(10):
            url = self._cdn_url(shard, refresh=att > 0 and att % 3 == 0)
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": UA})
                with urllib.request.urlopen(req, timeout=180) as f:
                    d = f.read()
                if len(d) != b - a:
                    raise IOError(f"short read {len(d)} != {b - a}")
                return d
            except Exception as e:  # noqa: BLE001
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
                    self._cdn_url(shard, refresh=True)
                print(f"  retry {shard} [{a},{b}) #{att + 1}: {e}", file=sys.stderr, flush=True)
                time.sleep(min(30, 2 * (att + 1)))
        raise RuntimeError(f"range {shard} [{a},{b}) failed")

    def read_span(self, shard: str, a: int, b: int, pool: ThreadPoolExecutor | None = None) -> bytearray:
        """Bytes [a, b) fetched in parallel chunks."""
        buf = bytearray(b - a)
        spans = [(o, min(b, o + self.chunk)) for o in range(a, b, self.chunk)]

        def one(s):
            lo, hi = s
            buf[lo - a:hi - a] = self._range(shard, lo, hi)

        if pool is None or len(spans) == 1:
            for s in spans:
                one(s)
        else:
            for f in [pool.submit(one, s) for s in spans]:
                f.result()
        return buf

    # ---- tensors ----------------------------------------------------------------
    def expert_spans(self, layer: int, e: int) -> list[tuple[str, str, int, int, list[int]]]:
        """[(name, dtype, abs_start, abs_end, shape_per_expert)] for one expert."""
        out = []
        for name in EXPERT_KEYS:
            key = f"layers.{layer}.feed_forward.{name}"
            shard, base, info = self.tensor_info(key)
            shape = info["shape"]
            assert shape[0] == N_EXPERTS, (key, shape)
            lo, hi = info["data_offsets"]
            per = (hi - lo) // N_EXPERTS
            out.append((name, info["dtype"], base + lo + e * per, base + lo + (e + 1) * per, shape[1:]))
        return out

    def expert(self, layer: int, e: int, pool: ThreadPoolExecutor | None = None) -> dict[str, np.ndarray]:
        res = {}
        for name, dt, a, b, shape in self.expert_spans(layer, e):
            shard = self.shard_of(f"layers.{layer}.feed_forward.{name}")
            raw = self.read_span(shard, a, b, pool)
            res[name] = np.frombuffer(bytes(raw), dtype=DT_NUMPY[dt]).reshape(shape)
        return res


# ---- safetensors writer ---------------------------------------------------------
def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]], meta: dict) -> str:
    """tensors: [(name, dtype, shape, raw_bytes)] -> sha256 of the file."""
    hdr, off = {"__metadata__": {k: str(v) for k, v in meta.items()}}, 0
    for name, dt, shape, raw in tensors:
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    part = path.with_suffix(path.suffix + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with open(part, "wb") as f:
        for chunk in (struct.pack("<Q", len(hj)), hj, *(t[3] for t in tensors)):
            f.write(chunk)
            h.update(chunk)
    os.replace(part, path)
    return h.hexdigest()


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = self.root / "manifest.jsonl"
        self._lock = threading.Lock()

    def expert_path(self, layer: int, e: int) -> Path:
        return self.root / f"layer-{layer:02d}" / f"expert-{e:03d}.safetensors"

    def record(self, path: Path, sha: str, extra: dict):
        line = {"file": str(path.relative_to(self.root)).replace("\\", "/"), "sha256": sha,
                "bytes": path.stat().st_size, "repo": REPO, "rev": REV, **extra}
        with self._lock, open(self.manifest, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line) + "\n")


# ---- selection ------------------------------------------------------------------
def parse_layers(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def parse_experts(s: str) -> list[tuple[int, int]]:
    """'5:206,7;6:1-3' -> [(5,206),(5,7),(6,1),(6,2),(6,3)]"""
    out = []
    for grp in s.split(";"):
        if not grp:
            continue
        layer, es = grp.split(":")
        out += [(int(layer), e) for e in parse_layers(es)]
    return out


def experts_from_tiers(path: Path, tier: str) -> list[tuple[int, int]]:
    """tiers.json: {"layers": {"<L>": {"<e>": {"tier": "B", ...}}}} or {"<L>": {"B": [e,...]}}."""
    j = json.loads(Path(path).read_text())
    layers = j.get("layers", j)
    out = []
    for L, v in layers.items():
        if isinstance(v, dict) and tier in v and isinstance(v[tier], list):
            out += [(int(L), int(e)) for e in v[tier]]
        elif isinstance(v, dict):
            out += [(int(L), int(e)) for e, d in v.items() if isinstance(d, dict) and d.get("tier") == tier]
    return sorted(out)


# ---- jobs -----------------------------------------------------------------------
def fetch_expert_to_store(src: Bf16Source, store: Store, layer: int, e: int, pool) -> int:
    path = store.expert_path(layer, e)
    if path.exists():
        return 0
    tensors, spans = [], {}
    for name, dt, a, b, shape in src.expert_spans(layer, e):
        shard = src.shard_of(f"layers.{layer}.feed_forward.{name}")
        tensors.append((name, dt, shape, bytes(src.read_span(shard, a, b, pool))))
        spans[name] = [shard, a, b]
    sha = write_safetensors(path, tensors, {"repo": REPO, "rev": REV, "layer": layer, "expert": e})
    store.record(path, sha, {"layer": layer, "expert": e, "spans": spans})
    return sum(len(t[3]) for t in tensors)


def fetch_nonrouted(src: Bf16Source, store: Store, layer: int | None, pool) -> int:
    if layer is None:
        keys = [k for k in src.index if not k.startswith("layers.")]
        path = store.root / "nonrouted" / "top.safetensors"
    else:
        pre = f"layers.{layer}."
        fused = {f"{pre}feed_forward.{n}" for n in EXPERT_KEYS}
        keys = [k for k in src.index if k.startswith(pre) and k not in fused]
        path = store.root / "nonrouted" / f"layer-{layer:02d}.safetensors"
    if path.exists():
        return 0
    tensors = []
    for key in sorted(keys):
        shard, base, info = src.tensor_info(key)
        lo, hi = info["data_offsets"]
        tensors.append((key, info["dtype"], info["shape"], bytes(src.read_span(shard, base + lo, base + hi, pool))))
    sha = write_safetensors(path, tensors, {"repo": REPO, "rev": REV, "layer": "top" if layer is None else layer})
    store.record(path, sha, {"layer": "top" if layer is None else layer, "nonrouted": True})
    return sum(len(t[3]) for t in tensors)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="output directory (local NVMe recommended)")
    ap.add_argument("--experts", help="'L:e,e-e;L:e' explicit list")
    ap.add_argument("--tiers", help="tiers.json from the tier builder")
    ap.add_argument("--tier", default="B", help="tier to fetch from --tiers (default B = 2-bit tail)")
    ap.add_argument("--layers", help="layer list/ranges for --all-experts / --nonrouted, e.g. 1-63")
    ap.add_argument("--all-experts", action="store_true", help="every expert of --layers")
    ap.add_argument("--nonrouted", action="store_true", help="non-expert tensors of --layers")
    ap.add_argument("--top", action="store_true", help="with --nonrouted: embeddings, final norm, head")
    ap.add_argument("--workers", type=int, default=16, help="parallel range requests")
    ap.add_argument("--chunk-mib", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true", help="list work and sizes only")
    args = ap.parse_args()

    store = Store(Path(args.store))
    src = Bf16Source(store.root / ".cache", args.chunk_mib, args.workers)

    jobs: list[tuple[int, int]] = []
    if args.experts:
        jobs += parse_experts(args.experts)
    if args.tiers:
        jobs += experts_from_tiers(Path(args.tiers), args.tier)
    layers = parse_layers(args.layers) if args.layers else []
    if args.all_experts:
        jobs += [(L, e) for L in layers for e in range(N_EXPERTS)]
    jobs = sorted(set(j for j in jobs if j[0] >= 1))  # layer 0 is dense
    nonrouted = ([None] if args.top else []) + (layers if args.nonrouted else [])

    per_expert = 2 * 64 * 1024 * 1024 + 8192 * 4
    todo = [j for j in jobs if not store.expert_path(*j).exists()]
    print(f"experts requested {len(jobs)}, to fetch {len(todo)} (~{len(todo) * per_expert / 1e9:.1f} GB); "
          f"nonrouted files {len(nonrouted)}", flush=True)
    if args.dry_run:
        return 0

    t0, done_bytes = time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool, ThreadPoolExecutor(max(1, args.workers // 8)) as outer:
        for target in nonrouted:
            done_bytes += fetch_nonrouted(src, store, target, pool)
            print(f"nonrouted {'top' if target is None else target} done", flush=True)
        futs = {outer.submit(fetch_expert_to_store, src, store, L, e, pool): (L, e) for L, e in todo}
        for i, f in enumerate(as_completed(futs), 1):
            done_bytes += f.result()
            dt = time.time() - t0
            print(f"[{i}/{len(todo)}] L{futs[f][0]} E{futs[f][1]}  {done_bytes / 1e9:.1f} GB  "
                  f"{done_bytes / max(dt, 1e-9) / 1e6:.0f} MB/s", flush=True)
    print("FETCH_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
