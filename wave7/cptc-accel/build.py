"""CPU-only build script for the isolated Wave 6B CPTC accelerator (runs/cptc-accel/).

Compiles:
  1. csrc/kernels_exl3_lut.cu  -> build/kernels_exl3_lut.fatbin   (-O3 --use_fast_math, sm_89 + compute_89)
  2. csrc/kernels_fp32_exact.cu -> build/kernels_fp32_exact.fatbin (-O3 --fmad=false, sm_89 + compute_89)
  3. csrc/cptc_viterbi_host.cpp -> build/cptc_viterbi_ext.cp311-win_amd64.pyd (MSVC cl.exe, NO cudart.lib!)

NEVER initializes CUDA. Enforces CUDA_VISIBLE_DEVICES="" throughout.
Uses 8.3 short paths for TEMP/TMP to work around nvcc 13.1's silent exit on paths with spaces.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
CSRC = HERE / "csrc"
BUILD = HERE / "build"

VCVARS64 = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
CUDA_HOME = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1")
NVCC = CUDA_HOME / "bin" / "nvcc.exe"
CUDA_INCLUDE = CUDA_HOME / "include"


def short_path(p: str) -> str:
    if " " not in p:
        return p
    buf = ctypes.create_unicode_buffer(2048)
    n = ctypes.windll.kernel32.GetShortPathNameW(p, buf, 2048)
    if n > 0 and " " not in buf.value:
        return buf.value
    return p


def get_msvc_env() -> dict[str, str]:
    assert VCVARS64.is_file(), f"vcvars64.bat not found at {VCVARS64}"
    helper = BUILD / "_get_msvc_env.cmd"
    helper.write_text(f'@echo off\r\ncall "{VCVARS64}" >nul\r\nif errorlevel 1 exit /b 1\r\nset\r\n', encoding="utf-8")
    try:
        proc = subprocess.run(["cmd.exe", "/c", str(helper)], capture_output=True, text=True, check=True)
    finally:
        helper.unlink(missing_ok=True)
    env: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    env["CUDA_VISIBLE_DEVICES"] = ""
    # Fix nvcc 13.1 silent failure when TEMP/TMP contain spaces.
    for key in ("TEMP", "TMP"):
        if key in env:
            env[key] = short_path(env[key])
    # Also ensure build dir exists and create a space-free nvcc scratch temp inside build if needed.
    env["CUDA_PATH"] = str(CUDA_HOME)
    env["CUDA_HOME"] = str(CUDA_HOME)
    return env


def parse_ptxas(text: str) -> list[dict]:
    """Parse ptxas -v output into per-kernel register, smem, and spill stats."""
    entries: list[dict] = []
    cur: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        m = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if m:
            cur = {"kernel": m.group(1), "arch": m.group(2)}
            entries.append(cur)
            continue
        if cur is None:
            continue
        m_reg = re.search(r"Used (\d+) registers", line)
        if m_reg:
            cur["registers"] = int(m_reg.group(1))
        m_spill = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_spill:
            cur["stack_bytes"] = int(m_spill.group(1))
            cur["spill_stores"] = int(m_spill.group(2))
            cur["spill_loads"] = int(m_spill.group(3))
        m_smem = re.search(r"(\d+) bytes smem", line)
        if m_smem:
            cur["static_smem_bytes"] = int(m_smem.group(1))
        m_cmem = re.search(r"(\d+) bytes cmem\[0\]", line)
        if m_cmem:
            cur["cmem0_bytes"] = int(m_cmem.group(1))
        m_lmem = re.search(r"(\d+) bytes lmem", line)
        if m_lmem:
            cur["lmem_bytes"] = int(m_lmem.group(1))
    return entries


def run_step(label: str, cmd: list[str], env: dict[str, str], cwd: Path) -> tuple[float, str, str]:
    print(f"[build] {label}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd=str(cwd), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"--- STDOUT ({label}) ---\n{proc.stdout}", file=sys.stderr)
        print(f"--- STDERR ({label}) ---\n{proc.stderr}", file=sys.stderr)
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    print(f"[build] {label} done in {dt:.2f}s", flush=True)
    return dt, proc.stdout, proc.stderr


def main() -> None:
    assert NVCC.is_file(), f"nvcc not found at {NVCC}"
    BUILD.mkdir(parents=True, exist_ok=True)
    env = get_msvc_env()

    # Check torch paths without touching CUDA.
    import torch
    torch_dir = Path(torch.__file__).resolve().parent
    torch_inc = torch_dir / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = torch_dir / "lib"
    py_inc = Path(sys.base_prefix) / "include"
    py_lib = Path(sys.base_prefix) / "libs"

    # Use short path for output directory if needed? nvcc handles -o fine when TEMP/TMP are short.
    info: dict = {
        "nvcc": str(NVCC),
        "cuda_home": str(CUDA_HOME),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "python_version": sys.version,
        "env_temp": env.get("TEMP"),
        "env_tmp": env.get("TMP"),
        "steps": {},
        "ptxas": {},
    }

    # 1. kernels_exl3_lut.cu -> kernels_exl3_lut.fatbin
    fatbin_exl3 = BUILD / "kernels_exl3_lut.fatbin"
    cmd_exl3 = [
        str(NVCC),
        "-fatbin",
        "-O3",
        "--use_fast_math",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_89,code=compute_89",
        "--ptxas-options=-v",
        "-Xcompiler=/Zc:preprocessor",
        "-DWIN32_LEAN_AND_MEAN",
        "-DNOMINMAX",
        str(CSRC / "kernels_exl3_lut.cu"),
        "-o", str(fatbin_exl3),
    ]
    dt1, out1, err1 = run_step("nvcc kernels_exl3_lut.cu", cmd_exl3, env, BUILD)
    ptx1 = parse_ptxas(out1 + "\n" + err1)
    info["steps"]["kernels_exl3_lut"] = {"seconds": round(dt1, 2), "bytes": fatbin_exl3.stat().st_size}
    info["ptxas"]["kernels_exl3_lut"] = ptx1
    (BUILD / "ptxas_exl3_lut.log").write_text(out1 + "\n" + err1, encoding="utf-8")

    # 2. kernels_fp32_exact.cu -> kernels_fp32_exact.fatbin
    fatbin_fp32 = BUILD / "kernels_fp32_exact.fatbin"
    cmd_fp32 = [
        str(NVCC),
        "-fatbin",
        "-O3",
        "--fmad=false",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_89,code=compute_89",
        "--ptxas-options=-v",
        "-Xcompiler=/Zc:preprocessor",
        "-DWIN32_LEAN_AND_MEAN",
        "-DNOMINMAX",
        str(CSRC / "kernels_fp32_exact.cu"),
        "-o", str(fatbin_fp32),
    ]
    dt2, out2, err2 = run_step("nvcc kernels_fp32_exact.cu", cmd_fp32, env, BUILD)
    ptx2 = parse_ptxas(out2 + "\n" + err2)
    info["steps"]["kernels_fp32_exact"] = {"seconds": round(dt2, 2), "bytes": fatbin_fp32.stat().st_size}
    info["ptxas"]["kernels_fp32_exact"] = ptx2
    (BUILD / "ptxas_fp32_exact.log").write_text(out2 + "\n" + err2, encoding="utf-8")

    # Resolve MSVC binaries from env["PATH"] (CreateProcess searches parent PATH for bare exe names).
    env_path = env.get("PATH") or env.get("Path") or ""
    cl_exe = shutil.which("cl.exe", path=env_path)
    dumpbin_exe = shutil.which("dumpbin.exe", path=env_path)
    assert cl_exe, "cl.exe not found in vcvars64 PATH"
    assert dumpbin_exe, "dumpbin.exe not found in vcvars64 PATH"

    # 3. cptc_viterbi_host.cpp -> cptc_viterbi_ext.cp311-win_amd64.pyd (NO cudart.lib!)
    pyd_path = BUILD / "cptc_viterbi_ext.cp311-win_amd64.pyd"
    obj_path = BUILD / "cptc_viterbi_host.obj"
    cmd_host = [
        cl_exe,
        "/nologo",
        "/O2",
        "/EHsc",
        "/MD",
        "/std:c++17",
        "/Zc:preprocessor",
        "/DWIN32_LEAN_AND_MEAN",
        "/DNOMINMAX",
        "/DTORCH_EXTENSION_NAME=cptc_viterbi_ext",
        f"/I{torch_inc}",
        f"/I{torch_api_inc}",
        f"/I{py_inc}",
        f"/I{CUDA_INCLUDE}",
        f"/Fo{obj_path}",
        str(CSRC / "cptc_viterbi_host.cpp"),
        "/LD",
        f"/Fe{pyd_path}",
        "/link",
        f"/LIBPATH:{torch_lib}",
        f"/LIBPATH:{py_lib}",
        "c10.lib",
        "c10_cuda.lib",
        "torch_cpu.lib",
        "torch_cuda.lib",
        "torch_python.lib",
        "python311.lib",
        "/EXPORT:PyInit_cptc_viterbi_ext",
    ]
    dt3, out3, err3 = run_step("cl cptc_viterbi_host.cpp", cmd_host, env, BUILD)
    info["steps"]["cptc_viterbi_host"] = {"seconds": round(dt3, 2), "bytes": pyd_path.stat().st_size}

    # 4. Inspect PE dependents to confirm zero cudart64_13.dll linkage.
    dt4, out4, _ = run_step("dumpbin /dependents", [dumpbin_exe, "/nologo", "/dependents", str(pyd_path)], env, BUILD)
    dlls = [l.strip() for l in out4.splitlines() if l.strip().lower().endswith(".dll")]
    info["pyd_dll_dependencies"] = dlls
    has_cudart = any("cudart" in d.lower() for d in dlls)
    info["links_cudart"] = has_cudart
    assert not has_cudart, f"ERROR: .pyd unexpectedly links cudart: {dlls}"

    info["total_compile_seconds"] = round(dt1 + dt2 + dt3, 2)
    (BUILD / "build_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # Summary print
    print("\n=== ptxas summary (sm_89) ===", flush=True)
    for mod_name, entries in info["ptxas"].items():
        print(f"-- {mod_name} --", flush=True)
        for e in entries:
            print(
                f"  {e['kernel']:28s} regs={e.get('registers','?'):>3} "
                f"smem={e.get('static_smem_bytes',0):>5} "
                f"stack={e.get('stack_bytes',0):>4} "
                f"spill_s={e.get('spill_stores',0):>3} spill_l={e.get('spill_loads',0):>3}",
                flush=True,
            )
    print(f"\nDLL deps: {dlls}", flush=True)
    print(f"Total compile time: {info['total_compile_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
