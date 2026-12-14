"""Master sequential overnight GPU pipeline:
  Job 1 (~1.5h): Whole-layer L40 equal-byte (3.00 bpw) bit-swap + 2-bucket vs 3-bucket + asym 4/3
  Job 2 (~2.2h): 5-layer early cascade stress test (L1, L3, L4, L5, L7 together at 64/96/128)
  Job 3 (~1.2h): 6-layer mid/late BF16 depth blind-spot survey (L24, L28, L32, L48, L52, L56)

Each job is self-contained, auto-cleans its temporary BF16 downloads and state files
immediately after verification, and logs progress to runs/gemini-overnight/status.json.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTE_PY = str(ROOT / "venvs/ergo-route/bin/python")
QUANT_PY = str(ROOT / "venvs/ergo-quant/bin/python")
OUT = ROOT / "runs/gemini-overnight"
STATUS = OUT / "status.json"


def save_status(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATUS.with_suffix(".partial")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATUS)


def run_step(cmd: list[str], log_path: Path) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        rc = proc.wait()
        elapsed = round(time.monotonic() - t0, 1)
        if rc != 0:
            raise RuntimeError(f"Step failed (rc={rc}, {elapsed}s): {' '.join(cmd)} | log: {log_path}")
    return elapsed


def cleanup_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        print(f"  Cleaned up {path}", flush=True)


def run_job1(state: dict) -> None:
    job = state["jobs"]["job1_l40_bitswap"]
    jdir = ROOT / "runs/gemini-l40-bitswap"
    t0 = time.monotonic()

    job["stage"] = "fetch"
    save_status(state)
    print("[Job 1] Fetching L40 BF16 experts...", flush=True)
    job["fetch_s"] = run_step([ROUTE_PY, "-u", "tools/gemini_l40_bitswap_fetch.py", "--fetch"], jdir / "stage_fetch.log")

    job["stage"] = "encode"
    save_status(state)
    print(f"[Job 1] Encoding all 256 L40 experts (fetch took {job['fetch_s']}s)...", flush=True)
    job["encode_s"] = run_step([QUANT_PY, "-u", "tools/gemini_l40_bitswap_encode.py"], jdir / "stage_encode.log")
    cleanup_dir(Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-l40-bitswap-temp")))

    job["stage"] = "forward"
    save_status(state)
    print(f"[Job 1] Running split-at-L40 8-profile forward (encode took {job['encode_s']}s)...", flush=True)
    job["forward_s"] = run_step([ROUTE_PY, "-u", "tools/gemini_l40_bitswap_forward.py"], jdir / "stage_forward.log")

    job["stage"] = "complete"
    job["total_s"] = round(time.monotonic() - t0, 1)
    save_status(state)
    print(f"[Job 1] COMPLETE in {job['total_s']/60:.1f} min!", flush=True)


def run_job2(state: dict) -> None:
    job = state["jobs"]["job2_early5_cascade"]
    jdir = ROOT / "runs/gemini-early5-cascade"
    t0 = time.monotonic()

    job["stage"] = "fetch"
    save_status(state)
    print("[Job 2] Fetching early-5 down_proj BF16 experts...", flush=True)
    job["fetch_s"] = run_step([ROUTE_PY, "-u", "tools/gemini_early5_fetch.py", "--fetch"], jdir / "stage_fetch.log")

    job["stage"] = "encode"
    save_status(state)
    print(f"[Job 2] Encoding 640 early-5 down_proj experts (fetch took {job['fetch_s']}s)...", flush=True)
    job["encode_s"] = run_step([QUANT_PY, "-u", "tools/gemini_early5_encode.py"], jdir / "stage_encode.log")
    cleanup_dir(Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-early5-temp")))

    job["stage"] = "forward"
    save_status(state)
    print(f"[Job 2] Running split-at-L1 6-profile cascade forward (encode took {job['encode_s']}s)...", flush=True)
    job["forward_s"] = run_step([ROUTE_PY, "-u", "tools/gemini_early5_forward.py"], jdir / "stage_forward.log")

    job["stage"] = "complete"
    job["total_s"] = round(time.monotonic() - t0, 1)
    save_status(state)
    print(f"[Job 2] COMPLETE in {job['total_s']/60:.1f} min!", flush=True)


def run_job3(state: dict) -> None:
    job = state["jobs"]["job3_bf16_midlate"]
    jdir = ROOT / "runs/gemini-bf16-midlate"
    t0 = time.monotonic()

    job["stage"] = "capture"
    save_status(state)
    print("[Job 3] Capturing L24/28/32/48/52/56 dev + fit inputs...", flush=True)
    job["capture_s"] = run_step([ROUTE_PY, "-u", "tools/gemini_midlate_capture.py"], jdir / "stage_capture.log")

    job["stage"] = "fetch"
    save_status(state)
    print(f"[Job 3] Fetching 96 stratified BF16 experts (capture took {job['capture_s']}s)...", flush=True)
    job["fetch_s"] = run_step([ROUTE_PY, "-u", "tools/gemini_midlate_fetch.py", "--fetch"], jdir / "stage_fetch.log")

    job["stage"] = "encode"
    save_status(state)
    print(f"[Job 3] Running 7-width BF16 measurement on 96 experts (fetch took {job['fetch_s']}s)...", flush=True)
    job["encode_s"] = run_step([QUANT_PY, "-u", "tools/gemini_midlate_encode.py"], jdir / "stage_encode.log")
    cleanup_dir(Path(os.environ.get("ERGO_TMP_DIR", "./scratch/ergo-midlate-temp")))

    job["stage"] = "complete"
    job["total_s"] = round(time.monotonic() - t0, 1)
    save_status(state)
    print(f"[Job 3] COMPLETE in {job['total_s']/60:.1f} min!", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    state = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "overall": "running",
        "jobs": {
            "job1_l40_bitswap": {"stage": "pending"},
            "job2_early5_cascade": {"stage": "pending"},
            "job3_bf16_midlate": {"stage": "pending"},
        },
    }
    save_status(state)

    for key, fn in (
        ("job1_l40_bitswap", run_job1),
        ("job2_early5_cascade", run_job2),
        ("job3_bf16_midlate", run_job3),
    ):
        try:
            fn(state)
        except Exception as exc:
            state["jobs"][key]["stage"] = "failed"
            state["jobs"][key]["error"] = str(exc)
            state["jobs"][key]["traceback"] = traceback.format_exc()
            save_status(state)
            print(f"[{key}] FAILED: {exc}", flush=True)

    failed = [k for k, v in state["jobs"].items() if v["stage"] != "complete"]
    state["overall"] = "complete" if not failed else f"partial_failure:{','.join(failed)}"
    state["total_elapsed_s"] = round(time.monotonic() - t_all, 1)
    save_status(state)
    print(f"=== OVERNIGHT PIPELINE FINISHED ({state['overall']}) in {state['total_elapsed_s']/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
