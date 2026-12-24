"""Standalone GPU qualification & benchmark runner for runs/cptc-accel/.

DO NOT RUN UNTIL EXPLICIT GPU HANDOFF!
Enforces --i-have-gpu-handoff BEFORE importing torch or touching CUDA.

Usage after GPU handoff:
    $env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:512"
    .\\venvs\\ergo-quant\\Scripts\\python.exe -B runs/cptc-accel/qualify_gpu.py --i-have-gpu-handoff --mode all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GPU qualification and benchmark suite for accelerated CPTC encoder.")
    ap.add_argument(
        "--i-have-gpu-handoff",
        action="store_true",
        help="Required explicit confirmation that exclusive GPU access has been handed off.",
    )
    ap.add_argument(
        "--mode",
        choices=("qualify", "bench", "all"),
        default="all",
        help="Run correctness qualification, benchmarks, or both.",
    )
    ap.add_argument("--repeats", type=int, default=5, help="Warm repeats for isolated kernel benchmarks.")
    ap.add_argument("--proj-repeats", type=int, default=3, help="Warm repeats for full projection benchmarks.")
    ap.add_argument(
        "--skip-ref-full",
        action="store_true",
        help="Skip re-running the slow Python cptc_lib full 8192x4096 benchmark (use recorded 02_throughput.log baseline).",
    )
    ap.add_argument(
        "--verify-full-ref-k3",
        action="store_true",
        help="Run a single live cptc_lib up_K3 8192x4096 parity check against fp32_exact, exl3_lut_opt, and mul1_prod.",
    )
    ap.add_argument("--out", default=None, help="Output JSON path (defaults to runs/cptc-accel/gpu_qualification.json).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.i_have_gpu_handoff:
        print(
            "REFUSING TO RUN: --i-have-gpu-handoff not provided. "
            "Claude holds exclusive GPU ownership until explicit user handoff.",
            file=sys.stderr,
        )
        sys.exit(2)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")

    import numpy as np
    import torch

    HERE = Path(__file__).resolve().parent
    ROOT = HERE.parents[1]
    WAVE6 = ROOT / "runs/wave6-cptc"
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(WAVE6))
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "tools/ergo_pipeline_v2"))

    import cptc_accel as A
    import cptc_lib as C

    DEV = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.85)
    torch.backends.cuda.matmul.allow_tf32 = False

    def spd(n: int, seed: int) -> torch.Tensor:
        g = torch.Generator(device=DEV).manual_seed(seed)
        x = torch.randn(12288, n, device=DEV, generator=g) * torch.linspace(0.2, 2.0, n, device=DEV)
        return (x.T @ x) / 12288

    def spd_small(n: int, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(4 * n, n, generator=g) * torch.linspace(0.3, 2.0, n)
        return ((x.T @ x) / (4 * n)).to(DEV)

    def compare_vs_ref(x: torch.Tensor, ref_st: torch.Tensor, cand_st: torch.Tensor, lut: torch.Tensor, K: int) -> dict:
        ref_w = lut[ref_st]
        cand_w = lut[cand_st]
        rtm = (ref_w - x).square().mean(dim=1)
        ctm = (cand_w - x).square().mean(dim=1)
        ra = float(rtm.mean())
        ca = float(ctm.mean())
        ratios = (ctm / rtm.clamp_min(1e-30)).cpu().numpy()
        nlo_mask = (1 << (16 - K)) - 1
        return {
            "ref_mse": ra,
            "cand_mse": ca,
            "agg_ratio": ca / max(ra, 1e-30),
            "agg_delta": ca - ra,
            "tile_ratio_min": float(ratios.min()),
            "tile_ratio_median": float(np.median(ratios)),
            "tile_ratio_max": float(ratios.max()),
            "same_state_frac": float((ref_st == cand_st).float().mean()),
            "seam_match_frac": float(((ref_st[:, -1] & nlo_mask) == (cand_st[:, -1] & nlo_mask)).float().mean()),
        }

    report: dict = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tests": {},
        "precision": {},
        "isolated_bench": {},
        "projection_bench": {},
        "cost_model": {},
    }

    def check(name: str, cond: bool, detail: str = "") -> None:
        report["tests"][name] = {"pass": bool(cond), "detail": str(detail)[:600]}
        print(("PASS " if cond else "FAIL ") + name + (f" | {detail}" if detail else ""), flush=True)

    luts_cpu = {K: C.cptc_lut(K, "cpu") for K in (1, 2, 3, 4, 5, 6)}
    luts = {K: luts_cpu[K].to(DEV) for K in (1, 2, 3, 4, 5, 6)}
    mlut = C.mul1_lut(DEV)

    # ------------------------------------------------------------------
    # QUALIFICATION SUITE
    # ------------------------------------------------------------------
    if args.mode in ("qualify", "all"):
        from ergoq_stream import QuantEngine
        from exllamav3.modules.quant.exl3_lib import quantize as q_mod

        # 1. Verify all 65,536 LUT entries & GPU decode kernel for K=2,3,4 (+1,5,6)
        all_idx_u16 = torch.arange(65536, device=DEV, dtype=torch.int64)
        all_idx_i16 = (all_idx_u16 - ((all_idx_u16 >= 32768).long() << 16)).to(torch.int16)
        for K in (1, 2, 3, 4, 5, 6):
            dec = A.decode_with_lut(all_idx_i16, luts[K], torch.float32)
            check(f"gpu_decode_all_65536_K{K}", torch.equal(dec, luts[K]))

        # 2. Golden vectors parity
        gold = np.load(WAVE6 / "golden/golden_vectors.npz")
        gx = torch.from_numpy(gold["x"].copy()).to(DEV)
        fp32_qt = A.make_quantize_tiles({K: luts[K] for K in (1, 2, 3, 4, 5, 6)}, backend="cptc_lut_fp32")
        opt_qt = A.make_quantize_tiles({K: luts[K] for K in (1, 2, 3, 4, 5, 6)}, backend="exl3_lut_fp16", exl3_mode="optimized")
        gen_qt = A.make_quantize_tiles({K: luts[K] for K in (1, 2, 3, 4, 5, 6)}, backend="exl3_lut_fp16", exl3_mode="generic")
        gptq_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="gptq_native_fp32")
        gptq_unc_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="gptq_native_fp32", gptq_chunk_mode="uncapped")
        mul1_opt_qt = A.make_quantize_tiles({2: mlut, 3: mlut, 4: mlut}, backend="exl3_lut_fp16", exl3_mode="optimized")
        mul1_gen_qt = A.make_quantize_tiles({2: mlut, 3: mlut, 4: mlut}, backend="exl3_lut_fp16", exl3_mode="generic")

        for K in (2, 3, 4):
            gst = torch.from_numpy(gold[f"states_K{K}"].astype(np.int64)).to(DEV)
            ow, oi = fp32_qt(gx, {"K": K})
            st = oi.long() & 0xFFFF
            check(f"gpu_fp32_exact_golden_K{K}", torch.equal(st, gst) and torch.equal(ow, luts[K][st]))

        # 3. Random + adversarial tiles across K=2,3,4
        g = torch.Generator(device=DEV).manual_seed(42)
        adv = {
            "rand_256": torch.randn(256, 256, device=DEV, generator=g),
            "zeros_16": torch.zeros(16, 256, device=DEV),
            "const_0p5": torch.full((8, 256), 0.5, device=DEV),
            "outlier_40": torch.randn(16, 256, device=DEV, generator=g),
            "outlier_300": torch.randn(16, 256, device=DEV, generator=g),
            "tiny_1e5": torch.randn(16, 256, device=DEV, generator=g) * 1e-5,
            "len_128": torch.randn(32, 128, device=DEV, generator=g),
        }
        adv["outlier_40"][:, 17] = 40.0
        adv["outlier_300"][:, 128] = 300.0

        for K in (2, 3, 4):
            for name, x in adv.items():
                ref_st = C.encode_tiles(x, luts[K], K)
                fw, fi = fp32_qt(x, {"K": K})
                fst = fi.long() & 0xFFFF
                check(f"gpu_fp32_exact_K{K}_{name}",
                      torch.equal(fst, ref_st) and torch.equal(fw, luts[K][fst]) and C.check_tailbiting(fst, K))

                ow, oi = opt_qt(x, {"K": K})
                gw, gi = gen_qt(x, {"K": K})
                ost, gst = oi.long() & 0xFFFF, gi.long() & 0xFFFF
                check(f"gpu_exl3_opt_eq_gen_K{K}_{name}",
                      torch.equal(ost, gst) and torch.equal(ow, gw) and C.check_tailbiting(ost, K) and torch.equal(ow, luts[K][ost]))

                qtw, qti = gptq_qt(x, {"K": K})
                qst = qti.long() & 0xFFFF
                check(f"gpu_gptq_valid_K{K}_{name}",
                      C.check_tailbiting(qst, K) and torch.equal(qtw, luts[K][qst]))

                if x.shape[1] == 256:
                    # EXL3 pack_trellis + decode_states_exl3 round trip
                    for tag, st_t in (("fp32", fst), ("exl3", ost), ("gptq", qst)):
                        enc_i16 = (st_t - ((st_t >= 32768).long() << 16)).to(torch.int16).view(1, x.shape[0], 256)
                        tr = q_mod.pack_trellis(enc_i16, {"K": K})
                        back = C.decode_states_exl3(tr)
                        check(f"gpu_pack_rt_{tag}_K{K}_{name}", torch.equal(back, st_t))

                if name in ("rand_256", "zeros_16", "outlier_40", "outlier_300"):
                    report["precision"][f"cptc_exl3_fp16_K{K}_{name}"] = compare_vs_ref(x, ref_st, ost, luts[K], K)
                    report["precision"][f"cptc_gptq_fp32_K{K}_{name}"] = compare_vs_ref(x, ref_st, qst, luts[K], K)

            # mul1 control: compare exl3_lut_fp16 (opt & gen) bit-for-bit against production exllamav3_ext!
            xm = adv["rand_256"]
            prod_w, prod_i = q_mod.quantize_tiles(xm.clone(), {"K": K, "mul1": True})
            m_ow, m_oi = mul1_opt_qt(xm, {"K": K, "mul1": True})
            m_gw, m_gi = mul1_gen_qt(xm, {"K": K, "mul1": True})
            check(f"gpu_mul1_ctrl_opt_eq_prod_K{K}", torch.equal(m_oi, prod_i) and torch.equal(m_ow, prod_w))
            check(f"gpu_mul1_ctrl_gen_eq_prod_K{K}", torch.equal(m_gi, prod_i) and torch.equal(m_gw, prod_w))

            # Batch tail sizes
            tail_sizes = (1, 2, 3, 7, 17, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1728, 5760)
            for bsz in tail_sizes:
                xb = torch.randn(bsz, 256, device=DEV, generator=g)
                fw, fi = fp32_qt(xb, {"K": K})
                ow, oi = opt_qt(xb, {"K": K})
                fst, ost = fi.long() & 0xFFFF, oi.long() & 0xFFFF
                ok = C.check_tailbiting(fst, K) and C.check_tailbiting(ost, K) and torch.equal(fw, luts[K][fst]) and torch.equal(ow, luts[K][ost])
                if bsz in (1, 7, 256, 513):
                    ref_b = C.encode_tiles(xb, luts[K], K)
                    ok = ok and torch.equal(fst, ref_b)
                check(f"gpu_batch_tail_K{K}_N{bsz}", ok)

            # Determinism repeat
            xd = adv["rand_256"]
            check(f"gpu_determinism_K{K}",
                  torch.equal(fp32_qt(xd, {"K": K})[1], fp32_qt(xd, {"K": K})[1])
                  and torch.equal(opt_qt(xd, {"K": K})[1], opt_qt(xd, {"K": K})[1])
                  and torch.equal(gptq_qt(xd, {"K": K})[1], gptq_qt(xd, {"K": K})[1]))

        # Repeated K & LUT switching check
        xs = torch.randn(64, 256, device=DEV, generator=g)
        seq = [(opt_qt, luts, 2, "c2"), (mul1_opt_qt, {2: mlut}, 2, "m2"), (fp32_qt, luts, 3, "c3"),
               (opt_qt, luts, 4, "c4"), (mul1_opt_qt, {3: mlut}, 3, "m3"), (fp32_qt, luts, 2, "c2b")]
        for fn, ldict, K, label in seq:
            w, idx = fn(xs, {"K": K, "mul1": True})
            st = idx.long() & 0xFFFF
            check(f"gpu_kswitch_{label}", C.check_tailbiting(st, K) and torch.equal(w, ldict[K][st]))

        # Full-pipeline small matrix check (256x512, 512x256, random & outlier)
        Q = QuantEngine(HERE / "debug_work")
        ref_qt = C.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]})
        report["pipeline_small"] = {}
        for (k, n) in ((256, 512), (512, 256)):
            H = spd_small(k, k)
            for kind in ("random", "outlier"):
                W = torch.randn(k, n, device=DEV, generator=g) * 0.02
                if kind == "outlier":
                    W[3, 5] = 1.0
                for K in (2, 3, 4):
                    hd_m = Q.hdata(H.clone(), 1.0, "m")
                    wm, pm, _ = Q.q.quantize_exl3(W.clone(), hd_m, Q.args(K, "m", 7), True)
                    with A.codebook_patch(Q.q, ref_qt):
                        wref, pref, oref = Q.q.quantize_exl3(W.clone(), Q.hdata(H.clone(), 1.0, "ref"), Q.args(K, "ref", 7), True)
                    ref_tr_sha = hashlib.sha256(oref["trellis"].cpu().numpy().tobytes()).hexdigest()[:16]
                    entry = {"mul1_proxy": float(pm), "ref_proxy": float(pref), "ref_trellis_sha": ref_tr_sha}
                    for bname, bfn in (("fp32_exact", fp32_qt), ("exl3_lut_fp16", opt_qt), ("gptq_native", gptq_qt)):
                        with A.codebook_patch(Q.q, bfn):
                            wc, pc, oc = Q.q.quantize_exl3(W.clone(), Q.hdata(H.clone(), 1.0, bname), Q.args(K, bname, 7), True)
                        cw = C.reconstruct_lut(oc["trellis"], oc["suh"], oc["svh"], luts[K])
                        relc = float((cw - wc.float()).norm() / wc.float().norm())
                        tr_sha = hashlib.sha256(oc["trellis"].cpu().numpy().tobytes()).hexdigest()[:16]
                        entry[bname] = {"proxy": float(pc), "rel": relc, "trellis_sha": tr_sha, "delta_vs_ref": float(pc - pref), "delta_vs_mul1": float(pc - pm)}
                        ok = relc < 2e-3 and bool(torch.isfinite(cw).all())
                        detail = f"rel={relc:.2e} proxy_cptc={pc:.6f} proxy_ref={pref:.6f} proxy_mul1={pm:.6f}"
                        if bname == "fp32_exact":
                            same_tr = (tr_sha == ref_tr_sha) and (float(pc) == float(pref)) and torch.equal(wc, wref)
                            ok = ok and same_tr
                            detail += f" exact_ref_trellis={same_tr}"
                        check(f"gpu_pipeline_{k}x{n}_{kind}_K{K}_{bname}", ok, detail)
                    report["pipeline_small"][f"{k}x{n}_{kind}_K{K}"] = entry

    # ------------------------------------------------------------------
    # BENCHMARKS
    # ------------------------------------------------------------------
    if args.mode in ("bench", "all"):
        from ergoq_stream import QuantEngine
        from exllamav3.modules.quant.exl3_lib import quantize as q_mod

        def time_fn(fn, repeats: int) -> dict:
            # Warmup
            fn()
            torch.cuda.synchronize()
            times = []
            peak = 0.0
            for _ in range(repeats):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
            return {
                "median_s": round(statistics.median(times), 5),
                "min_s": round(min(times), 5),
                "max_s": round(max(times), 5),
                "peak_gib": round(peak, 3),
            }

        # Isolated search benchmarks
        fp32_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="cptc_lut_fp32")
        opt_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="exl3_lut_fp16", exl3_mode="optimized")
        gen_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="exl3_lut_fp16", exl3_mode="generic")
        gptq_s_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="gptq_native_fp32", gptq_chunk_mode="stock")
        gptq_u_qt = A.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]}, backend="gptq_native_fp32", gptq_chunk_mode="uncapped")
        ref_qt = C.make_quantize_tiles({2: luts[2], 3: luts[3], 4: luts[4]})

        for K in (2, 3, 4):
            for bsz in (256, 512, 1728, 5760, 8640):
                xb = torch.randn(bsz, 256, device=DEV)
                row = {}
                iso_list = [
                    ("mul1_prod", lambda: q_mod.quantize_tiles(xb, {"K": K, "mul1": True}), args.repeats),
                    ("exl3_lut_opt", lambda: opt_qt(xb, {"K": K}), args.repeats),
                    ("exl3_lut_gen", lambda: gen_qt(xb, {"K": K}), args.repeats),
                    ("fp32_exact", lambda: fp32_qt(xb, {"K": K}), args.repeats),
                ]
                if bsz <= 5760:
                    iso_list.append(("gptq_stock", lambda: gptq_s_qt(xb, {"K": K}), args.repeats))
                    iso_list.append(("gptq_uncapped", lambda: gptq_u_qt(xb, {"K": K}), args.repeats))
                if bsz in (256, 512):
                    iso_list.append(("cptc_ref_py", lambda: ref_qt(xb, {"K": K}), 2))
                for bname, fn, reps in iso_list:
                    A.clear_scratch_cache()
                    q_mod.get_temp_buffers.cache_clear()
                    torch.cuda.empty_cache()
                    row[bname] = time_fn(fn, reps)
                report["isolated_bench"][f"K{K}_N{bsz}"] = row
                print(f"[iso K={K} N={bsz}]", {k: f"{v['median_s']*1000:.2f}ms" for k, v in row.items()}, flush=True)

        # Full-projection end-to-end benchmarks matching w6b_throughput.py
        Q = QuantEngine(HERE / "debug_work")
        Hu, Hd = spd(8192, 1), spd(4096, 2)
        Wu = torch.randn(8192, 4096, device=DEV) * 0.02
        Wd = torch.randn(4096, 8192, device=DEV) * 0.02

        recorded_ref = json.loads((WAVE6 / "throughput.json").read_text(encoding="utf-8"))
        backends = [
            ("mul1_prod", None),
            ("exl3_lut_opt", opt_qt),
            ("exl3_lut_gen", gen_qt),
            ("fp32_exact", fp32_qt),
            ("gptq_stock", gptq_s_qt),
        ]
        if not args.skip_ref_full:
            backends.append(("cptc_ref_py", ref_qt))

        for K in (2, 3, 4):
            for pname, W, H in (("up", Wu, Hu), ("down", Wd, Hd)):
                res_block = {}
                for bname, bfn in backends:
                    A.clear_scratch_cache()
                    q_mod.get_temp_buffers.cache_clear()
                    torch.cuda.empty_cache()
                    last_proxy = [None]
                    last_sha = [None]
                    def run_one():
                        if bfn is None:
                            ots, pr = Q.batch([W.clone()], [H.clone()], [1.0], K, ["t"], 7)
                        else:
                            with A.codebook_patch(Q.q, bfn):
                                ots, pr = Q.batch([W.clone()], [H.clone()], [1.0], K, ["t"], 7)
                        last_proxy[0] = pr[0]
                        last_sha[0] = hashlib.sha256(ots[0]["trellis"].cpu().numpy().tobytes()).hexdigest()[:16]
                    reps = 1 if bname == "cptc_ref_py" else args.proj_repeats
                    t = time_fn(run_one, reps)
                    t["proxy"] = last_proxy[0]
                    t["trellis_sha"] = last_sha[0]
                    res_block[bname] = t
                if args.skip_ref_full:
                    res_block["cptc_ref_py_recorded"] = {"median_s": recorded_ref[f"{pname}_K{K}_cptc"]["seconds"],
                                                         "proxy": recorded_ref[f"{pname}_K{K}_cptc"]["proxy"]}
                if args.verify_full_ref_k3 and K == 3 and pname == "up":
                    A.clear_scratch_cache()
                    q_mod.get_temp_buffers.cache_clear()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with A.codebook_patch(Q.q, ref_qt):
                        ots_r, pr_r = Q.batch([W.clone()], [H.clone()], [1.0], K, ["t"], 7)
                    torch.cuda.synchronize()
                    dt_r = time.perf_counter() - t0
                    sha_r = hashlib.sha256(ots_r[0]["trellis"].cpu().numpy().tobytes()).hexdigest()[:16]
                    res_block["cptc_ref_py_live"] = {"median_s": round(dt_r, 3), "proxy": pr_r[0], "trellis_sha": sha_r}
                    check("gpu_full_up_K3_fp32_exact_eq_ref_live",
                          sha_r == res_block["fp32_exact"]["trellis_sha"] and pr_r[0] == res_block["fp32_exact"]["proxy"],
                          f"ref_sha={sha_r} fp32_sha={res_block['fp32_exact']['trellis_sha']} ref_proxy={pr_r[0]:.8f} fp32_proxy={res_block['fp32_exact']['proxy']:.8f}")
                report["projection_bench"][f"{pname}_K{K}"] = res_block
                print(f"[proj {pname} K={K}]", {k: f"{v['median_s']:.2f}s" for k, v in res_block.items()}, flush=True)

        # Two seeds batched (K=2, 3, 4)
        for K in (2, 3, 4):
            for pname, W, H in (("up", Wu, Hu), ("down", Wd, Hd)):
                res2 = {}
                for bname, bfn in (("mul1_prod", None), ("exl3_lut_opt", opt_qt), ("fp32_exact", fp32_qt)):
                    A.clear_scratch_cache()
                    q_mod.get_temp_buffers.cache_clear()
                    torch.cuda.empty_cache()
                    def run_two():
                        if bfn is None:
                            Q.q.quantize_exl3_batch(
                                [W.clone(), W.clone()],
                                [Q.hdata(H.clone(), 1.0, "a"), Q.hdata(H.clone(), 1.0, "b")],
                                [Q.args(K, "a", 7), Q.args(K, "b", 1007)],
                            )
                        else:
                            with A.codebook_patch(Q.q, bfn):
                                Q.q.quantize_exl3_batch(
                                    [W.clone(), W.clone()],
                                    [Q.hdata(H.clone(), 1.0, "a"), Q.hdata(H.clone(), 1.0, "b")],
                                    [Q.args(K, "a", 7), Q.args(K, "b", 1007)],
                                )
                    res2[bname] = time_fn(run_two, args.proj_repeats)
                report["projection_bench"][f"{pname}_K{K}_2seed_batched"] = res2
                print(f"[proj {pname} K={K} 2-seed]", {k: f"{v['median_s']:.2f}s" for k, v in res2.items()}, flush=True)

        # Cost model using exact width counts
        panel_up = {2: 27, 3: 71, 4: 30}
        panel_dn = {2: 3, 3: 91, 4: 34}
        ckpt_up = {2: 3709, 3: 9591, 4: 2828}
        ckpt_dn = {2: 909, 3: 11637, 4: 3582}
        non_enc_64l_s = 64 * (90.0 + 15.0)  # replay pack (~90s/L) + dev (~15s/L) from 10_pilot.log
        for bname in ("mul1_prod", "exl3_lut_opt", "exl3_lut_gen", "fp32_exact", "gptq_stock"):
            enc_panel_1s = sum(panel_up[K] * report["projection_bench"][f"up_K{K}"][bname]["median_s"]
                               + panel_dn[K] * report["projection_bench"][f"down_K{K}"][bname]["median_s"] for K in (2, 3, 4))
            enc_ckpt_1s = sum(ckpt_up[K] * report["projection_bench"][f"up_K{K}"][bname]["median_s"]
                              + ckpt_dn[K] * report["projection_bench"][f"down_K{K}"][bname]["median_s"] for K in (2, 3, 4))
            report["cost_model"][bname] = {
                "panel_128_encode_1seed_min": round(enc_panel_1s / 60, 2),
                "panel_128_encode_2seed_min": round(2 * enc_panel_1s / 60, 2),
                "panel_128_total_2seed_incl_replay_min": round((2 * enc_panel_1s + non_enc_64l_s) / 60, 2),
                "full_ckpt_encode_only_hours": round(enc_ckpt_1s / 3600, 2),
                "full_ckpt_total_incl_replay_hours": round((enc_ckpt_1s + non_enc_64l_s) / 3600, 2),
            }

    out_path = Path(args.out) if args.out else (HERE / "gpu_qualification.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    n_tot = len(report["tests"])
    n_fail = sum(1 for v in report["tests"].values() if not v["pass"])
    print(f"Wrote {out_path} | tests: {n_tot - n_fail}/{n_tot} passed", flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
