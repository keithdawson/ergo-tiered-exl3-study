"""Exhaustive CPU-only verification suite for runs/cptc-accel/.

Enforces CUDA_VISIBLE_DEVICES="" BEFORE importing torch — zero GPU access.

Verifies:
  1. All 65,536 LUT entries for K=1..6 vs cptc_lib.cptc_lut_oracle(K) + lossless IEEE FP16 round-trip.
  2. mul1 LUT FP16 exactness + golden_vectors.npz SHA-256 integrity.
  3. cptc_lut_fp32 CPU simulator bit-exact match vs golden_vectors.npz AND vs cptc_lib.encode_tiles
     across random, zero, constant, outlier (40, -40, 300), tiny (1e-5), alternating, batch tails,
     L=128 alternate length, and repeated K switching.
  4. exl3_lut_fp16 CPU simulator: opt == gen bit-exactness, tail-biting, reconstruction, EXL3 pack/unpack
     round-trip on CPU, determinism, and quantitative MSE/state/seam comparison vs FP32 reference for
     both CPTC and mul1 control (including outlier characterization).
  5. gptq_native_fp32 CPU simulator: orientation-bridge tail-biting, reconstruction, EXL3 pack/unpack,
     determinism, and quantitative MSE/state/seam comparison vs FP32 reference.
  6. Build artifact & isolation audit (fatbins exist, no cudart link, cptc_lib.py SHA-256 unchanged).

Writes runs/cptc-accel/cpu_tests.json.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WAVE6 = ROOT / "runs/wave6-cptc"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WAVE6))
sys.path.insert(0, str(ROOT / "tools/ergo_pipeline_v2"))

import cptc_accel as A  # noqa: E402
import cptc_lib as C  # noqa: E402
import exl3_mul1 as lab  # noqa: E402

EXPECTED_CPTC_LIB_SHA256 = "7d7c3bb296e12ba6eba7db818f5129e6179aa596c1ddd6021bd48c3ef9409f51"
RESULTS: dict[str, dict] = {}
METRICS: dict[str, dict] = {}


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS[name] = {"pass": bool(cond), "detail": str(detail)[:600]}
    print(("PASS " if cond else "FAIL ") + name + (f" | {detail}" if detail else ""), flush=True)


def cpu_pack_unpack_exl3(states_u16: torch.Tensor, K: int) -> torch.Tensor:
    """Exact CPU mirror of ExLlamaV3 pack_trellis_kernel (pack.cu) + exl3_mul1._window decoder."""
    N, T = states_u16.shape
    assert T == 256
    st = states_u16.numpy().astype(np.uint32)
    packed_words = 256 * K // 16
    s_packed = np.zeros((N, packed_words), dtype=np.uint16)
    mask = np.uint32((1 << K) - 1)
    # 16 spans of 16 weights, MSB-first into 16-bit words (exact match to pack.cu lines 29-52)
    for t in range(16):
        i0 = 16 * t
        j = K * t
        k = np.int32(32)
        buf = np.zeros(N, dtype=np.uint32)
        for n in range(16):
            v = st[:, i0 + n] & mask
            k -= K
            buf |= v << np.uint32(k)
            if k <= 16:
                s_packed[:, j] = (buf >> np.uint32(16)).astype(np.uint16)
                buf <<= np.uint32(16)
                k += 16
                j += 1
    # SWAP16 across adjacent uint16 halves within every uint32 word (pack.cu line 56)
    g_packed = np.empty_like(s_packed)
    g_packed[:, 0::2] = s_packed[:, 1::2]
    g_packed[:, 1::2] = s_packed[:, 0::2]
    trellis = torch.from_numpy(g_packed.view(np.int16).copy()).view(N, 1, packed_words)
    return C.decode_states_exl3(trellis)


def compare_vs_ref(x: torch.Tensor, ref_st: torch.Tensor, cand_st: torch.Tensor, lut: torch.Tensor, K: int) -> dict:
    ref_w = lut[ref_st]
    cand_w = lut[cand_st]
    ref_tile_mse = (ref_w - x).square().mean(dim=1)
    cand_tile_mse = (cand_w - x).square().mean(dim=1)
    ref_agg = float(ref_tile_mse.mean())
    cand_agg = float(cand_tile_mse.mean())
    denom = max(ref_agg, 1e-30)
    ratios = (cand_tile_mse / ref_tile_mse.clamp_min(1e-30)).numpy()
    exact_match = float((ref_st == cand_st).float().mean())
    nlo_mask = (1 << (16 - K)) - 1
    seam_match = float(((ref_st[:, -1] & nlo_mask) == (cand_st[:, -1] & nlo_mask)).float().mean())
    return {
        "ref_mse": ref_agg,
        "cand_mse": cand_agg,
        "agg_ratio": cand_agg / denom,
        "agg_delta": cand_agg - ref_agg,
        "tile_ratio_min": float(ratios.min()),
        "tile_ratio_median": float(np.median(ratios)),
        "tile_ratio_max": float(ratios.max()),
        "same_state_frac": exact_match,
        "seam_match_frac": seam_match,
    }


def make_suite_tiles() -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(20261219)
    tiles: dict[str, torch.Tensor] = {}
    tiles["random_8"] = torch.randn(8, 256, generator=g, dtype=torch.float32)
    tiles["zeros_2"] = torch.zeros(2, 256, dtype=torch.float32)
    tiles["const_0p5"] = torch.full((2, 256), 0.5, dtype=torch.float32)
    tiles["const_neg1p5"] = torch.full((2, 256), -1.5, dtype=torch.float32)
    o40 = torch.randn(2, 256, generator=g, dtype=torch.float32)
    o40[0, 17] = 40.0
    o40[1, 0] = -40.0
    o40[1, 255] = 40.0
    tiles["outlier_40"] = o40
    o300 = torch.randn(2, 256, generator=g, dtype=torch.float32)
    o300[0, 128] = 300.0
    o300[1, 17] = -300.0
    tiles["outlier_300"] = o300
    tiles["tiny_1e5"] = torch.randn(2, 256, generator=g, dtype=torch.float32) * 1e-5
    alt = torch.ones(2, 256, dtype=torch.float32)
    alt[:, 1::2] = -1.0
    tiles["alternating"] = alt
    tiles["tail_1"] = torch.randn(1, 256, generator=g, dtype=torch.float32)
    tiles["tail_3"] = torch.randn(3, 256, generator=g, dtype=torch.float32)
    tiles["len_128"] = torch.randn(3, 128, generator=g, dtype=torch.float32)
    return tiles


def main() -> None:
    t_start = time.perf_counter()

    # 0. Isolation & build checks
    actual_sha = hashlib.sha256((WAVE6 / "cptc_lib.py").read_bytes()).hexdigest()
    check("isolation_cptc_lib_sha256_unchanged", actual_sha == EXPECTED_CPTC_LIB_SHA256, actual_sha[:16])

    build_dir = HERE / "build"
    info_path = build_dir / "build_info.json"
    check("build_artifacts_exist",
          (build_dir / "kernels_exl3_lut.fatbin").is_file()
          and (build_dir / "kernels_fp32_exact.fatbin").is_file()
          and (build_dir / "cptc_viterbi_ext.cp311-win_amd64.pyd").is_file()
          and info_path.is_file())
    binfo = json.loads(info_path.read_text(encoding="utf-8"))
    check("build_no_cudart_linkage", binfo.get("links_cudart") is False, str(binfo.get("pyd_dll_dependencies")))
    k234_spills = []
    for mod_name, entries in binfo["ptxas"].items():
        for e in entries:
            if any(f"k{k}" in e["kernel"] for k in (2, 3, 4)):
                if e.get("spill_stores", 0) > 0 or e.get("spill_loads", 0) > 0:
                    k234_spills.append(f"{e['kernel']}:{e.get('spill_stores')}/{e.get('spill_loads')}")
    check("build_ptxas_k234_zero_spills", len(k234_spills) == 0,
          "all 0 spill" if not k234_spills else f"spills={k234_spills}")

    # Load extension cleanly with CUDA_VISIBLE_DEVICES=""
    ext = A.get_ext()
    check("ext_import_no_cuda_init", not torch.cuda.is_initialized(), "CUDA uninitialized after ext import")

    # 1. LUT oracle & IEEE FP16 exactness for K=1..6 and mul1
    luts: dict[int, torch.Tensor] = {}
    for K in range(1, 7):
        lut = C.cptc_lut(K, "cpu")
        luts[K] = lut
        orc = np.array(C.cptc_lut_oracle(K), dtype=np.float64).astype(np.float32)
        eq_orc = np.array_equal(lut.numpy(), orc)
        fp16_exact = bool(torch.equal(lut, lut.half().float()))
        check(f"lut_oracle_and_fp16_exact_K{K}", eq_orc and fp16_exact and bool(torch.isfinite(lut).all()),
              f"distinct={len(np.unique(lut.numpy()))} max={float(lut.abs().max()):.4f}")
    mlut = C.mul1_lut("cpu")
    check("mul1_lut_fp16_exact", bool(torch.equal(mlut, mlut.half().float())) and bool(torch.isfinite(mlut).all()),
          f"distinct={len(np.unique(mlut.numpy()))} max={float(mlut.abs().max()):.4f}")

    # 2. Golden vectors SHA-256 and exact bit-for-bit FP32 match
    gold = np.load(WAVE6 / "golden/golden_vectors.npz")
    gx = torch.from_numpy(gold["x"].copy()).float()
    for K in (2, 3, 4):
        expected_lut_sha = str(gold[f"lut_sha256_K{K}"])
        got_lut_sha = hashlib.sha256(luts[K].numpy().tobytes()).hexdigest()
        check(f"golden_lut_sha256_K{K}", got_lut_sha == expected_lut_sha, got_lut_sha[:16])
        gst = torch.from_numpy(gold[f"states_K{K}"].astype(np.int64))
        gval = torch.from_numpy(gold[f"values_K{K}"].copy())

        ow, oi = ext.cpu_viterbi_fp32_exact(gx, luts[K], K)
        st = oi.long() & 0xFFFF
        check(f"fp32_exact_matches_golden_states_K{K}", torch.equal(st, gst),
              f"exact={(st == gst).float().mean().item():.6f}")
        check(f"fp32_exact_matches_golden_values_K{K}", torch.equal(ow, gval))
        check(f"fp32_exact_golden_tailbiting_K{K}", C.check_tailbiting(st, K))

    # 3. Full synthetic & adversarial suite on CPU
    suite = make_suite_tiles()
    fp32_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="cptc_lut_fp32")
    opt_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="exl3_lut_fp16", exl3_mode="optimized")
    gen_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="exl3_lut_fp16", exl3_mode="generic")
    gptq_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="gptq_native_fp32")
    mul1_fp32_qt = A.make_quantize_tiles({2: mlut, 3: mlut, 4: mlut}, backend="cptc_lut_fp32")
    mul1_opt_qt = A.make_quantize_tiles({2: mlut, 3: mlut, 4: mlut}, backend="exl3_lut_fp16", exl3_mode="optimized")

    # Repeated K-switching test across the adapter closures
    for seq_idx, K in enumerate((2, 3, 4, 2, 4, 3)):
        ow, oi = fp32_qt(suite["tail_1"], {"K": K, "mul1": True})  # deliberately pass mul1=True to verify it is ignored
        st = oi.long() & 0xFFFF
        ref_st = C.encode_tiles(suite["tail_1"], luts[K], K)
        check(f"adapter_kswitch_step{seq_idx}_K{K}_exact", torch.equal(st, ref_st) and torch.equal(ow, luts[K][st]))

    # N == 0 edge case
    ow0, oi0 = opt_qt(torch.empty((0, 256), dtype=torch.float32), {"K": 3})
    check("adapter_empty_batch_N0", ow0.shape == (0, 256) and oi0.shape == (0, 256) and oi0.dtype == torch.int16)

    for K in (2, 3, 4):
        for name, x in suite.items():
            ref_st = C.encode_tiles(x, luts[K], K)
            fp32_w, fp32_i = fp32_qt(x, {"K": K})
            fp32_st = fp32_i.long() & 0xFFFF
            ok_fp32 = torch.equal(fp32_st, ref_st) and torch.equal(fp32_w, luts[K][fp32_st]) and C.check_tailbiting(fp32_st, K)
            if not ok_fp32:
                mism = int((fp32_st != ref_st).sum())
                check(f"fp32_exact_vs_cptc_lib_K{K}_{name}", False, f"mismatches={mism}/{ref_st.numel()}")
            else:
                check(f"fp32_exact_vs_cptc_lib_K{K}_{name}", True)

            opt_w, opt_i = opt_qt(x, {"K": K})
            gen_w, gen_i = gen_qt(x, {"K": K})
            opt_st = opt_i.long() & 0xFFFF
            gen_st = gen_i.long() & 0xFFFF
            check(f"exl3_opt_eq_gen_K{K}_{name}",
                  torch.equal(opt_st, gen_st) and torch.equal(opt_w, gen_w)
                  and C.check_tailbiting(opt_st, K) and torch.equal(opt_w, luts[K][opt_st]))

            g_w, g_i = gptq_qt(x, {"K": K}) if x.shape[1] in (128, 256) else (None, None)
            if g_w is not None:
                g_st = g_i.long() & 0xFFFF
                check(f"gptq_bridge_valid_K{K}_{name}",
                      C.check_tailbiting(g_st, K) and torch.equal(g_w, luts[K][g_st]))

            # Record detailed precision metrics on key sets
            if name in ("random_8", "zeros_2", "outlier_40", "outlier_300"):
                METRICS[f"cptc_exl3_fp16_K{K}_{name}"] = compare_vs_ref(x, ref_st, opt_st, luts[K], K)
                METRICS[f"cptc_gptq_fp32_K{K}_{name}"] = compare_vs_ref(x, ref_st, g_st, luts[K], K)

            # EXL3 pack/unpack round-trip on CPU for T=256 representative sets
            if x.shape[1] == 256 and name in ("random_8", "zeros_2", "outlier_40"):
                check(f"cpu_pack_rt_fp32_K{K}_{name}", torch.equal(cpu_pack_unpack_exl3(fp32_st, K), fp32_st))
                check(f"cpu_pack_rt_exl3_K{K}_{name}", torch.equal(cpu_pack_unpack_exl3(opt_st, K), opt_st))
                check(f"cpu_pack_rt_gptq_K{K}_{name}", torch.equal(cpu_pack_unpack_exl3(g_st, K), g_st))

        # Determinism check
        opt_w2, opt_i2 = opt_qt(suite["random_8"], {"K": K})
        g_w2, g_i2 = gptq_qt(suite["random_8"], {"K": K})
        check(f"determinism_exl3_and_gptq_K{K}",
              torch.equal(opt_qt(suite["random_8"], {"K": K})[1], opt_i2)
              and torch.equal(gptq_qt(suite["random_8"], {"K": K})[1], g_i2))

        # mul1 control comparison on random_8 and outlier_40
        for name in ("random_8", "outlier_40"):
            x = suite[name]
            m_ref_w, m_ref_i = mul1_fp32_qt(x, {"K": K})
            m_opt_w, m_opt_i = mul1_opt_qt(x, {"K": K})
            m_ref_st = m_ref_i.long() & 0xFFFF
            m_opt_st = m_opt_i.long() & 0xFFFF
            METRICS[f"mul1_exl3_fp16_K{K}_{name}"] = compare_vs_ref(x, m_ref_st, m_opt_st, mlut, K)
            check(f"mul1_control_valid_K{K}_{name}",
                  C.check_tailbiting(m_opt_st, K) and torch.equal(m_opt_w, mlut[m_opt_st]))

    # Final CUDA-uninitialized check
    check("no_cuda_initialized_during_entire_suite", not torch.cuda.is_initialized())

    out_doc = {
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "total": len(RESULTS),
        "passed": sum(1 for v in RESULTS.values() if v["pass"]),
        "failed": sum(1 for v in RESULTS.values() if not v["pass"]),
        "tests": RESULTS,
        "precision_metrics": METRICS,
    }
    (HERE / "cpu_tests.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("\n=== Precision metrics vs FP32 reference (cptc_lib.encode_tiles) ===", flush=True)
    for k, m in METRICS.items():
        print(
            f"  {k:36s} agg_ratio={m['agg_ratio']:.6f} "
            f"tile_max={m['tile_ratio_max']:.6f} "
            f"same_st={m['same_state_frac']:.4f} "
            f"seam={m['seam_match_frac']:.2f}",
            flush=True,
        )
    print(f"\nSUMMARY: {out_doc['passed']}/{out_doc['total']} passed in {out_doc['elapsed_seconds']}s", flush=True)
    sys.exit(0 if out_doc["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
