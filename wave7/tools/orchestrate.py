"""Wave 7 orchestration library: recipes, frozen arm manifests, run lock, chunked worker execution, shard reference
counting, L31 recovery snapshots and resumable archive copy. Every function that changes files takes explicit paths and
is only reached from an explicit command (smoke / execute); plan and dry-run code paths are read-only.

Exit codes from the worker: 0 ok, 75 disk guard, 76 integrity, 77 binding. None of them is ever retried automatically.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import arch as AR  # noqa: E402

GiB = 1 << 30
SEALED = ("ergo_calib_corpus/v2/eval", "ergo_calib_corpus/v2/pools", "ergo_calib_corpus/v3_supplement/score_id",
          "ergo_calib_corpus/v3_supplement/score_ood")
EXIT_NAMES = {0: "ok", 75: "disk guard", 76: "integrity", 77: "binding"}
CONFIG_FILES = ("config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                "special_tokens_map.json")
SETTINGS_FULL = {"affinity_eps": 0.05, "plain_rows": 65536, "seed_offset": 0, "expert_batch": 4, "max_attn_tokens": 8192,
                 "vram_frac": 0.85, "head_bits": 16, "experts_cap": None, "save_router_stats": True}


class OrchError(RuntimeError):
    pass


def guard(p) -> Path:
    s = str(p).replace("\\", "/").lower()
    if any(f in s for f in SEALED):
        raise OrchError(f"refused: path points into a sealed corpus directory ({p})")
    return Path(p)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(guard(p), "rb") as f:
        for c in iter(lambda: f.read(64 << 20), b""):
            h.update(c)
    return h.hexdigest()


def canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ recipes
def resolve_recipe(arm: str, arm2_recipe: Path, hawk_config: Path) -> dict:
    """A, B: exact Arm2 widths, six-bit dense. C: published Hawk 3.08 v2 widths incl. its dense schedule. Head BF16."""
    if arm in ("A", "B"):
        rec = json.loads(guard(arm2_recipe).read_text(encoding="utf-8"))
        return {"name": f"arm{arm}-{Path(arm2_recipe).stem}", "u": rec["u"], "d": rec["d"], "dense_bits_layer": [6] * 64,
                "head_bits": 16, "source": {"file": Path(arm2_recipe).name, "sha256": sha256_file(arm2_recipe)}}
    if arm == "C":
        w = json.loads(guard(hawk_config).read_text(encoding="utf-8"))["quantization_config"]["widths"]
        return {"name": "armC-hawk308v2-widths", "u": w["expert_up"][1:], "d": w["expert_down"][1:],
                "dense_bits_layer": [int(x) for x in w["dense"]], "head_bits": 16,
                "source": {"file": Path(hawk_config).name, "sha256": sha256_file(hawk_config)}}
    raise OrchError(f"unknown arm {arm}")


def recipe_stats(rec: dict) -> dict:
    u, d = np.asarray(rec["u"]), np.asarray(rec["d"])
    pairs = [len({(int(a), int(b)) for a, b in zip(u[l], d[l])}) for l in range(u.shape[0])]
    rates = sorted(set(np.unique(u).tolist()) | set(np.unique(d).tolist()) | set(int(x) for x in rec["dense_bits_layer"]))
    return {"rates": [int(r) for r in rates], "max_pairs": int(max(pairs)), "four_pair_layers": [l + 1 for l, n in enumerate(pairs) if n >= 4],
            "dense_schedule": sorted(set(int(x) for x in rec["dense_bits_layer"])), "routed_mean_bits": float((u + d).mean() / 2)}


# ------------------------------------------------------------------------------------------------ manifest
def code_hashes() -> dict:
    sys.path.insert(0, str(HERE))
    import ergoq_w7 as WK  # heavy import (torch, exllamav3) but no CUDA initialisation
    return WK.code_hashes()


def build_manifest(arm: str, mode: str, arch: str, codebook: str, recipe_path: Path, calib: dict, source: dict,
                   embed_src: Path, head_src: Path, config_src: Path, out: Path, work: Path, settings: dict,
                   lut_sha: dict, code: dict) -> dict:
    for p in (recipe_path, embed_src, head_src, config_src, out, work):
        guard(p)
    if calib.get("path"):
        guard(calib["path"])
    import ergoq_w7 as WK
    cfg_files = {f: sha256_file(Path(config_src) / f) for f in CONFIG_FILES if (Path(config_src) / f).is_file()}
    if "config.json" not in cfg_files:
        raise OrchError("config source lacks config.json")
    src = dict(source)
    idx_dir = Path(src.get("bf16_dir") or src.get("meta_cache_seed") or src.get("meta_cache"))
    src.update(source_digests(idx_dir))
    src["revision"] = WK.REV
    man = {"schema": "w7-arm-manifest/2", "arm": arm, "mode": mode, "arch": arch, "codebook": codebook, "backend": "fp32",
           "recipe": {"path": str(recipe_path), "sha256": sha256_file(recipe_path), "name": json.loads(Path(recipe_path).read_text())["name"]},
           "calibration": calib, "source": src, "embed_src": {"path": str(embed_src), "sha256": sha256_file(embed_src)},
           "head_src": {"path": str(head_src), "sha256": sha256_file(head_src)}, "config_src": str(config_src), "config_files": cfg_files,
           "out": str(out), "work": str(work), "settings": settings, "lut_sha256": lut_sha, "code": code, "runtime": WK.runtime_versions(),
           "decode_version": "exact-dyadic-fp64-v1", "no_prefix_reuse": True, "stage_policy": "first_chunk L0-1 then bound continuation"}
    man["manifest_sha256"] = canonical_sha(man)
    return man


def source_digests(idx_dir: Path) -> dict:
    """index_sha256 of model.safetensors.index.json and the sorted headers/ digest (name + NUL + bytes) of one directory."""
    out: dict = {}
    idx_dir = guard(idx_dir)
    if (idx_dir / "model.safetensors.index.json").is_file():
        out["index_sha256"] = sha256_file(idx_dir / "model.safetensors.index.json")
    hdr = idx_dir / "headers"
    if hdr.is_dir():
        h = hashlib.sha256()
        for f in sorted(hdr.iterdir()):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
        out["headers_sha256"] = h.hexdigest()
        out["headers_n"] = len(list(hdr.iterdir()))
    return out


def source_index_dir(src: dict) -> Path | None:
    """Directory the worker actually reads the BF16 index/headers from: bf16_dir (local fixtures), else the run's meta_cache
    once populated, else the seed it will be copied from."""
    if src.get("bf16_dir"):
        return Path(src["bf16_dir"])
    mc = src.get("meta_cache")
    if mc and (Path(mc) / "model.safetensors.index.json").is_file():
        return Path(mc)
    if src.get("meta_cache_seed"):
        return Path(src["meta_cache_seed"])
    return Path(mc) if mc else None


def verify_source_index(src: dict) -> tuple[bool, list[str]]:
    """C3 (w7r-20261221-02): re-check the frozen source.index_sha256 / source.headers_sha256 (and headers_n) on disk."""
    want = [k for k in ("index_sha256", "headers_sha256", "headers_n") if k in src]
    if not want:
        return True, []
    d = source_index_dir(src)
    if d is None or not d.is_dir():
        return False, [f"source index directory missing ({d})"]
    got = source_digests(d)
    errs = [f"source {k} differs in {d.name} (frozen {str(src[k])[:12]}, now {str(got.get(k))[:12]})" for k in want if got.get(k) != src[k]]
    return not errs, errs


def lut_digests(codebook: str, rates: list[int]) -> dict:
    import codebooks as CB
    return {str(K): CB.lut_sha256(CB.lut(codebook, K)) for K in rates}


# ------------------------------------------------------------------------------------------------ lock
def acquire_lock(work: Path, manifest_sha: str) -> str:
    work.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_hex(16)
    try:
        fd = os.open(str(work / "RUN.lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise OrchError(f"run lock already held: {work / 'RUN.lock'} (never broken automatically)")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"token": tok, "pid": os.getpid(), "manifest_sha256": manifest_sha, "t": time.time()}, f)
    return tok


def release_lock(work: Path, token: str) -> None:
    p = work / "RUN.lock"
    lk = json.loads(p.read_text(encoding="utf-8"))
    if lk.get("token") != token:
        raise OrchError("refusing to release a lock held by another run")
    p.unlink()


# ------------------------------------------------------------------------------------------------ shards
@dataclass
class ShardBook:
    """Reference counts for BF16 shards in a run-owned directory. A shard is released only after every consumer
    (layer index, 'embed', 'finish') is done, it lies inside the run-owned directory, and it is in the run's registry."""
    shard_dir: Path
    consumers: dict[str, set]
    done: set = field(default_factory=set)
    released: list = field(default_factory=list)

    @classmethod
    def from_index(cls, shard_dir: Path, layer_shards: dict, top_shard: str | None, top_consumers: tuple = ("finish",)) -> "ShardBook":
        c: dict[str, set] = {}
        for l, s in layer_shards.items():
            c.setdefault(s, set()).add(int(l))
        if top_shard is not None:
            c.setdefault(top_shard, set()).update(top_consumers)
        return cls(Path(shard_dir), c)

    def releasable(self) -> list[str]:
        return sorted(s for s, cons in self.consumers.items() if cons <= self.done and s not in self.released
                      and (self.shard_dir / s).is_file())

    def release(self, free_fn: Callable[[Path], int], remove=os.remove, min_fraction: float = 0.9) -> list[dict]:
        out = []
        for s in self.releasable():
            p = (self.shard_dir / s).resolve()
            if p.parent != self.shard_dir.resolve():
                raise OrchError(f"shard {s} is outside the run-owned shard directory")
            size = p.stat().st_size
            f0 = free_fn(self.shard_dir)
            try:
                remove(str(p))
            except PermissionError as e:
                raise OrchError(f"shard {s} still open by another process: {e}")
            gained = free_fn(self.shard_dir) - f0
            rec = {"shard": s, "bytes": size, "free_gained": gained, "recovered": gained >= min_fraction * size}
            out.append(rec)
            self.released.append(s)
            if not rec["recovered"]:
                raise OrchError(f"space for {s} not recovered after delete ({gained} of {size} bytes): handle still open?")
        return out


# ------------------------------------------------------------------------------------------------ resumable copy
def file_sha(p: Path) -> str:
    return sha256_file(p)


def make_manifest(d: Path) -> dict:
    files = {}
    for p in sorted(Path(d).rglob("*")):
        if p.is_file() and not p.name.endswith((".partial", ".tmp")):
            files[p.relative_to(d).as_posix()] = {"bytes": p.stat().st_size, "sha256": file_sha(p)}
    return {"root_name": Path(d).name, "files": files, "n": len(files), "total_bytes": sum(f["bytes"] for f in files.values())}


def copy_resumable(src: Path, dst: Path, manifest: dict, interrupt_after_bytes: int | None = None, chunk: int = 8 << 20) -> dict:
    """Per-file .partial copy; finished files are skipped after a hash check; a .partial is resumed from its length;
    a file is renamed into place only after its full SHA-256 matches the manifest. interrupt_after_bytes simulates a
    crash (raises InterruptedError) for tests."""
    dst.mkdir(parents=True, exist_ok=True)
    moved = 0
    log = []
    files = manifest["files"]
    if isinstance(files, list):  # runs/wave7-storage manifest format
        files = {f["rel"]: {"bytes": f.get("bytes", f.get("size")), "sha256": f["sha256"]} for f in files}
    for rel, meta in files.items():
        s, t = src / rel, dst / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists() and t.stat().st_size == meta["bytes"] and file_sha(t) == meta["sha256"]:
            log.append((rel, "skip-verified"))
            continue
        part = t.with_name(t.name + ".partial")
        start = part.stat().st_size if part.exists() and part.stat().st_size <= meta["bytes"] else 0
        if start == 0 and part.exists():
            part.unlink()
        with open(s, "rb") as fi, open(part, "ab" if start else "wb") as fo:
            fi.seek(start)
            while True:
                buf = fi.read(chunk)
                if not buf:
                    break
                if interrupt_after_bytes is not None and moved + len(buf) > interrupt_after_bytes:
                    cut = max(0, interrupt_after_bytes - moved)
                    fo.write(buf[:cut])
                    fo.flush()
                    raise InterruptedError(f"simulated interruption in {rel}")
                fo.write(buf)
                moved += len(buf)
            fo.flush()
            os.fsync(fo.fileno())
        if file_sha(part) != meta["sha256"]:
            part.unlink()
            raise OrchError(f"{rel}: hash mismatch after copy (partial discarded)")
        os.replace(part, t)
        log.append((rel, "resumed" if start else "copied"))
    return {"moved_bytes": moved, "log": log}


# ------------------------------------------------------------------------------------------------ snapshots (W7B)
def state_blocks_of(path: Path, block: int = 256 << 20) -> list[str]:
    out = []
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            out.append(hashlib.sha256(b).hexdigest())
    return out


def take_snapshot(work: Path, dst: Path, input_layer: int, n_layers: int) -> dict:
    """Independent recovery snapshot of this arm's own L{input_layer} input state (+ progress, reports). Allowed only
    while that state still exists: progress.next in {input_layer, input_layer + 1}. Its full block digest must equal the
    build's recorded state history for that layer. Snapshots are never overwritten or shared between arms."""
    prog = json.loads((work / "progress.json").read_text(encoding="utf-8"))
    nxt = int(prog["next"])
    if nxt not in (input_layer, input_layer + 1):
        raise OrchError(f"L{input_layer} input state no longer recoverable (progress.next={nxt})")
    want = (prog.get("state_history") or {}).get(str(input_layer))
    sf = f"qs_{input_layer % 2}.f32"
    got = hashlib.sha256("".join(state_blocks_of(work / sf)).encode()).hexdigest()
    if want is None or got != want:
        raise OrchError(f"L{input_layer} input state does not match the recorded state history (snapshot refused)")
    files = [sf, "progress.json"] + [f"report-{i:03d}.json" for i in range(input_layer) if (work / f"report-{i:03d}.json").exists()]
    src_man = {"files": {f: {"bytes": (work / f).stat().st_size, "sha256": file_sha(work / f)} for f in files}}
    if dst.exists() and any(dst.iterdir()) and not (dst / "SNAPSHOT.json").exists():
        pass  # an interrupted earlier snapshot attempt: copy_resumable resumes/validates it
    elif (dst / "SNAPSHOT.json").exists():
        raise OrchError(f"snapshot {dst} already complete (never overwritten)")
    copy_resumable(work, dst, src_man)
    meta = {"arm": prog["arm"], "manifest_sha256": prog["manifest_sha256"], "input_layer": input_layer, "state_history_sha256": want,
            "files": src_man["files"], "taken_at_next": nxt}
    (dst / "SNAPSHOT.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def snapshot_valid(dst: Path, man: dict, prog: dict, input_layer: int) -> tuple[bool, str]:
    sj = dst / "SNAPSHOT.json"
    if not sj.exists():
        return False, "missing"
    m = json.loads(sj.read_text(encoding="utf-8"))
    if m.get("arm") != man["arm"] or m.get("manifest_sha256") != man["manifest_sha256"] or m.get("input_layer") != input_layer:
        return False, "belongs to another arm/manifest/layer"
    if m.get("state_history_sha256") != (prog.get("state_history") or {}).get(str(input_layer)):
        return False, "state digest differs from this build's history"
    for f, meta in m["files"].items():
        q = dst / f
        if not q.exists() or q.stat().st_size != meta["bytes"]:
            return False, f"file {f} missing or resized"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ ownership, locks, preflights (W7B)
def write_owner(d: Path, man: dict, role: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    f = d / "RUN.owner.json"
    if f.exists():
        o = json.loads(f.read_text(encoding="utf-8"))
        if o.get("manifest_sha256") != man["manifest_sha256"] or o.get("arm") != man["arm"]:
            raise OrchError(f"{role} directory is owned by another run")
        return
    f.write_text(json.dumps({"arm": man["arm"], "manifest_sha256": man["manifest_sha256"], "role": role}), encoding="utf-8")


def owner_ok(d: Path, man: dict) -> bool:
    f = d / "RUN.owner.json"
    if not f.exists():
        return False
    o = json.loads(f.read_text(encoding="utf-8"))
    return o.get("manifest_sha256") == man["manifest_sha256"] and o.get("arm") == man["arm"]


def pid_alive(pid: int) -> bool:
    try:
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    except Exception:  # noqa: BLE001
        return True  # unknown: treat as alive (never break a lock on doubt)


def lock_state(work: Path) -> dict:
    p_ = work / "RUN.lock"
    if not p_.exists():
        return {"held": False}
    try:
        lk = json.loads(p_.read_text(encoding="utf-8"))
    except ValueError:
        return {"held": True, "stale": None, "reason": "unreadable lock"}
    return {"held": True, "pid": lk.get("pid"), "stale": not pid_alive(lk.get("pid", -1)), "manifest_sha256": lk.get("manifest_sha256")}


def fresh_preflight(man: dict, snapshot_dir: Path | None) -> list[str]:
    """Blockers for a FRESH start: output/work must be absent or empty, snapshot absent, no lock, no progress."""
    b = []
    for role in ("out", "work"):
        d = Path(man[role])
        if d.exists() and any(x for x in d.iterdir()):
            b.append(f"{role} directory is not empty (fresh start refused; use the resume path)")
    if snapshot_dir is not None and snapshot_dir.exists() and any(snapshot_dir.iterdir()):
        b.append("snapshot directory is not empty")
    return b


def resume_preflight(man: dict, snapshot_dir: Path | None, n_layers: int) -> dict:
    """Read-only validation of an existing run before RESUME. Returns {"blockers", "actions", "prog", "remaining_layers", "occupied"}."""
    work, out = Path(man["work"]), Path(man["out"])
    r = {"blockers": [], "actions": [], "prog": None, "remaining_layers": [], "occupied": {}}
    for d, role in ((work, "work"), (out, "out")):
        if not d.exists() or not owner_ok(d, man):
            r["blockers"].append(f"{role} directory missing or not owned by this arm/manifest")
    lk = lock_state(work)
    if lk["held"]:
        r["blockers"].append(f"run lock present (pid {lk.get('pid')}, stale={lk.get('stale')}); never broken automatically")
    pp = work / "progress.json"
    if not pp.exists():
        r["blockers"].append("no progress.json: nothing to resume")
        return r
    prog = json.loads(pp.read_text(encoding="utf-8"))
    r["prog"] = {k: prog.get(k) for k in ("arm", "manifest_sha256", "next", "finished", "embedded")}
    if prog.get("arm") != man["arm"] or prog.get("manifest_sha256") != man["manifest_sha256"] or prog.get("codebook") != man["codebook"]:
        r["blockers"].append("progress belongs to another arm/manifest/codebook")
        return r
    nxt = int(prog["next"])
    if sorted(int(k) for k in prog["committed"]) != list(range(nxt)):
        r["blockers"].append("committed layers are not a contiguous prefix")
    for k, c in prog["committed"].items():
        f = out / f"layer-{int(k):03d}.safetensors"
        if not f.exists() or f.stat().st_size != c["bytes"]:
            r["blockers"].append(f"committed layer {k} missing or resized")
    extra = sorted(p_.name for p_ in out.glob("layer-*.safetensors*") if int(p_.name[6:9]) >= nxt)
    if extra:
        r["actions"].append(f"uncommitted partial output {extra[:3]} will be recomputed by the worker (not deleted)")
    for s in ("qs_0.f32", "qs_1.f32"):
        if prog.get("embedded") and not (work / s).exists():
            r["blockers"].append(f"live state {s} missing")
    half = n_layers // 2
    if snapshot_dir is not None:
        ok, why = snapshot_valid(snapshot_dir, man, prog, half)
        if nxt > half + 1 and not ok:
            r["blockers"].append(f"L{half - 1} recovery snapshot {why} and its source state is already overwritten (owner decision required)")
        elif nxt in (half, half + 1) and not ok:
            r["actions"].append(f"take the L{half - 1} recovery snapshot before any further writes ({why})")
    if nxt == n_layers and not prog.get("finished"):
        r["actions"].append("all layers committed, not finished: finish-only (no layer re-encoded)")
    if prog.get("finished"):
        r["actions"].append("already finished")
    r["remaining_layers"] = list(range(nxt, n_layers))
    r["occupied"] = {"out_bytes": sum(p_.stat().st_size for p_ in out.iterdir() if p_.is_file()) if out.exists() else 0,
                     "work_bytes": sum(p_.stat().st_size for p_ in work.rglob("*") if p_.is_file()) if work.exists() else 0}
    return r


# ------------------------------------------------------------------------------------------------ chunk runner
def chunks_for(n_layers: int, size: int = 2) -> list[tuple[int, int]]:
    return [(a, min(n_layers - 1, a + size - 1)) for a in range(0, n_layers, size)]


def worker_cmd(python: str, man_path: Path, man_sha: str, token: str, stop: int, finish: bool, reserves: tuple[float, float],
               approval: Path | None = None, prefetch: bool = True, finish_only: bool = False) -> list[str]:
    cmd = [python, "-B", str(HERE / "ergoq_w7.py"), "--arm-manifest", str(man_path), "--manifest-sha", man_sha, "--lock-token", token,
           "--stop-after", str(stop), "--min-free-out-gib", str(reserves[0]), "--min-free-work-gib", str(reserves[1])]
    if prefetch:
        cmd.append("--prefetch-next")
    if approval is not None:
        cmd += ["--approval", str(approval)]
    if finish_only:
        return cmd + ["--finish-only"]
    return cmd + (["--finish"] if finish else [])


def run_chunks(man: dict, man_path: Path, python: str, token: str, reserves: tuple[float, float], preflight: Callable[[int, int], None],
               after_chunk: Callable[[int, dict], None], spawn=subprocess.run, timeout_s: int = 4 * 3600, log=print,
               chunk_size: int = 2, cap: int | None = None, finish_allowed: bool = True, approval: Path | None = None,
               before_chunk: Callable[[int, dict | None], None] | None = None) -> dict:
    """Run the remaining chunks up to the approved boundary `cap` as separate worker processes. A run whose layers are all
    committed but not finished is completed with a single --finish-only worker (no layer re-encoded). Stops (no retry) on
    non-zero exit, unchanged progress, timeout or a preflight failure. Never prefetches beyond `cap`."""
    work = Path(man["work"])
    L = AR.ARCHS[man["arch"]]["N_LAYERS"]
    cap = L - 1 if cap is None else cap
    history = []
    prog_p = work / "progress.json"

    def read():
        return json.loads(prog_p.read_text(encoding="utf-8")) if prog_p.exists() else None

    def go(cmd, label, expect_next, expect_finished):
        t0 = time.time()
        log(label)
        try:
            r = spawn(cmd, timeout=timeout_s, cwd=str(ROOT))
        except subprocess.TimeoutExpired:
            raise OrchError(f"worker exceeded {timeout_s}s on {label}; stopped (no retry)")
        if r.returncode != 0:
            raise OrchError(f"worker exit {r.returncode} ({EXIT_NAMES.get(r.returncode, 'error')}) on {label}; stopped (no retry)")
        prog = read()
        if prog is None or int(prog["next"]) != expect_next or (expect_finished and not prog.get("finished")):
            raise OrchError(f"progress did not reach next={expect_next}{' + finished' if expect_finished else ''} after {label}; stopped (no retry)")
        history.append({"label": label, "seconds": round(time.time() - t0, 1), "next": prog["next"]})
        return prog

    prog = read()
    if prog is not None and int(prog["next"]) == L and not prog.get("finished"):
        if not finish_allowed:
            raise OrchError("finish is outside the approved scope")
        if before_chunk:
            before_chunk(L, prog)
        preflight(L, L)
        prog = go(worker_cmd(python, man_path, man["manifest_sha256"], token, L - 1, True, reserves, approval, False, finish_only=True),
                  "finish-only", L, True)
        after_chunk(L - 1, prog)
        return {"chunks": history}
    for a, b in chunks_for(L, chunk_size):
        prog = read()
        nxt = int(prog["next"]) if prog else 0
        if nxt > b:
            continue
        if a > cap:
            break
        b = min(b, cap)
        if before_chunk:
            before_chunk(max(a, nxt), prog)
        preflight(max(a, nxt), b)
        finish = b == L - 1 and finish_allowed
        cmd = worker_cmd(python, man_path, man["manifest_sha256"], token, b, finish, reserves, approval, prefetch=b < cap)
        prog = go(cmd, f"chunk L{max(a, nxt)}-L{b}{' + finish' if finish else ''}", b + 1, finish)
        after_chunk(b, prog)
        if b >= cap:
            break
    return {"chunks": history}
