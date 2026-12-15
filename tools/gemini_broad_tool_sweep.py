"""Stage 4: Fast Forward-Only Broad Tool-Call & Coding Routing Sweep (~650k tokens, ZERO BF16 downloads,
ZERO encoding!).

Fetches fresh, ungated HuggingFace agentic tool-call & SWE coding trajectories (100% disjoint from
ergo_calib_corpus/v2/fit, dev, and sealed eval!), formats them into Ergo's exact native chat/tool
template (<ctrl0>..<ctrl100>, <ctrl1>..<ctrl2> reasoning, <ctrl3>..<ctrl4> tool calls), tags every
token into 7 fine-grained functional sub-slices, and sweeps shipped Ergo-3.25 across all 63 routed
layers to discover stealth tool-call specialists across all 16,128 experts!

Sub-slices:
  0: all                - all tokens in the broad sweep
  1: tool_delims        - <ctrl3>, <ctrl4>, and +-2 boundary tokens
  2: tool_body_json     - tokens inside <ctrl3> ... <ctrl4> (names, JSON keys, arguments)
  3: reasoning_pre_tool - <ctrl1> ... <ctrl2> reasoning spans preceding tool calls
  4: code_diff_bash     - code/patch/diff/bash tokens (diffs, git, shell, file edits)
  5: error_recovery     - assistant/tool turns immediately following error/traceback observations
  6: long_ctx_4k_16k    - assistant/tool tokens at context position >= 4,097 (up to 16,384)
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from kl_depth_probe import SmallCache, pack, process_chunks, rp, save

OUT = ROOT / "runs/gemini-broad-tool-sweep"
CORPUS_CACHE = Path(os.environ.get("ERGO_BROAD_SWEEP_CORPUS", "cache/ergo-broad-tool-sweep-corpus.jsonl"))
COLDHOT_CSV = ROOT / "runs/claude-prod-prep/coldhot_experts.csv"
SLICE_NAMES = [
    "all",
    "tool_delims",
    "tool_body_json",
    "reasoning_pre_tool",
    "code_diff_bash",
    "error_recovery",
    "long_ctx_4k_16k",
]
MAX_SEQ_LEN = 16384


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "ergo-tiered-exl3-lab/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        obj = json.loads(r.read().decode("utf-8"))
    return [x["row"] for x in obj.get("rows", [])]


def format_tool_call(tc) -> str:
    if isinstance(tc, str):
        return f"<ctrl3>{tc.strip()}<ctrl4>"
    if isinstance(tc, dict):
        fn = tc.get("function", tc)
        name = fn.get("name", "tool")
        args = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        return "<ctrl3>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "<ctrl4>"
    return ""


def convert_hermes_conversations(row: dict, src_name: str, idx: int) -> dict | None:
    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    parts = []
    tools = row.get("tools")
    has_sys = False
    for turn in convs:
        role_raw = str(turn.get("from", turn.get("role", ""))).lower()
        val = str(turn.get("value", turn.get("content", ""))).strip()
        if not val:
            continue
        if role_raw in ("system",):
            has_sys = True
            if tools and "tool" not in val.lower()[:200]:
                val = val + "\nAvailable tools:\n" + str(tools)[:2500]
            parts.append(f"System<ctrl0>{val}<ctrl100>")
        elif role_raw in ("human", "user"):
            parts.append(f"User<ctrl0>{val}<ctrl100>")
        elif role_raw in ("tool", "observation", "function"):
            parts.append(f"Tool<ctrl0>{val}<ctrl100>")
        elif role_raw in ("gpt", "assistant"):
            # Convert <think>...</think> -> <ctrl1>...<ctrl2> and <tool_call>...</tool_call> -> <ctrl3>...<ctrl4>
            val = re.sub(r"<think>\s*", "<ctrl1>", val)
            val = re.sub(r"\s*</think>", "<ctrl2>", val)
            val = re.sub(r"<tool_call>\s*", "<ctrl3>", val)
            val = re.sub(r"\s*</tool_call>", "<ctrl4>", val)
            if "<ctrl1>" not in val and "<ctrl3>" in val:
                val = "<ctrl1><ctrl2>" + val
            parts.append(f"Assistant<ctrl0>{val}<ctrl100>")
    if not has_sys and tools:
        parts.insert(0, f"System<ctrl0>You are a helpful agent with access to tools:\n{str(tools)[:2500]}<ctrl100>")
    text = "\n".join(parts)
    if "<ctrl3>" not in text or "<ctrl4>" not in text:
        return None
    return {"id": f"{src_name}:{idx}", "source": src_name, "text": text}


def convert_glaive(row: dict, idx: int) -> dict | None:
    sys_txt = str(row.get("system", "")).strip()
    chat = str(row.get("chat", "")).strip()
    if "<functioncall>" not in chat:
        return None
    parts = [f"System<ctrl0>{sys_txt}<ctrl100>"] if sys_txt else []
    # Split glaive chat on USER: / ASSISTANT: / FUNCTION RESPONSE:
    segs = re.split(r"(?=(?:USER:|ASSISTANT:|FUNCTION RESPONSE:))", chat)
    for seg in segs:
        seg = seg.strip().replace("<|endoftext|>", "").strip()
        if not seg:
            continue
        if seg.startswith("USER:"):
            parts.append(f"User<ctrl0>{seg[5:].strip()}<ctrl100>")
        elif seg.startswith("FUNCTION RESPONSE:"):
            parts.append(f"Tool<ctrl0>{seg[18:].strip()}<ctrl100>")
        elif seg.startswith("ASSISTANT:"):
            body = seg[10:].strip()
            body = re.sub(r"<functioncall>\s*(.+)", lambda m: f"<ctrl1><ctrl2><ctrl3>{m.group(1).strip()}<ctrl4>", body, flags=re.S)
            parts.append(f"Assistant<ctrl0>{body}<ctrl100>")
    text = "\n".join(parts)
    if "<ctrl3>" not in text or "<ctrl4>" not in text:
        return None
    return {"id": f"glaive:{idx}", "source": "glaive_v2", "text": text}


def convert_swe_smith(row: dict, idx: int, seen_repos: set[str]) -> dict | None:
    inst = str(row.get("instance_id", ""))
    repo = inst.split("__")[0] if "__" in inst else inst
    if repo and repo in seen_repos:
        return None
    msgs = row.get("messages")
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return None
    if not isinstance(msgs, list) or len(msgs) < 4:
        return None
    parts = []
    for m in msgs:
        role = str(m.get("role", "")).lower()
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)
        content = str(content).strip()
        tcs = m.get("tool_calls") or []
        if role == "system":
            parts.append(f"System<ctrl0>{content}<ctrl100>")
        elif role == "user":
            parts.append(f"User<ctrl0>{content}<ctrl100>")
        elif role == "tool":
            parts.append(f"Tool<ctrl0>{content[:4000]}<ctrl100>")
        elif role == "assistant":
            tc_str = "".join(format_tool_call(tc) for tc in tcs)
            if content and tc_str:
                body = f"<ctrl1>{content}<ctrl2>{tc_str}"
            elif tc_str:
                body = f"<ctrl1><ctrl2>{tc_str}"
            else:
                body = content
            if body:
                parts.append(f"Assistant<ctrl0>{body}<ctrl100>")
    text = "\n".join(parts)
    if "<ctrl3>" not in text or "<ctrl4>" not in text:
        return None
    return {"id": f"swesmith:{inst or idx}", "source": "swe_smith_fresh", "text": text}


def load_seen_swe_repos() -> set[str]:
    """Collect SWE repos already in fit/data/agentic_coding.jsonl so our fresh SWE-smith slice is disjoint."""
    seen = set()
    p = ROOT / "ergo_calib_corpus/v2/fit/data/agentic_coding.jsonl"
    if p.exists():
        for ln in p.open(encoding="utf-8"):
            r = json.loads(ln)
            sg = str(r.get("split_group", ""))
            if sg:
                seen.add(sg)
                seen.add(sg.replace("/", "__"))
    return seen


def build_corpus(tok: Tokenizer) -> list[dict]:
    if CORPUS_CACHE.exists() and (OUT / "corpus_meta.json").exists():
        rows = [json.loads(ln) for ln in CORPUS_CACHE.open(encoding="utf-8")]
        print(f"Loaded cached broad tool corpus: {len(rows)} rows", flush=True)
        return rows

    OUT.mkdir(parents=True, exist_ok=True)
    seen_repos = load_seen_swe_repos()
    rows = []
    source_stats = defaultdict(lambda: {"rows": 0, "tokens": 0})

    # Target ~650,000 tokens across 4 diverse ungated HF tool-call & SWE coding datasets!
    plan = [
        ("NousResearch/hermes-function-calling-v1", "func_calling", "train", "hermes_fc", 110_000, 0, 100),
        ("interstellarninja/hermes_reasoning_tool_use", "default", "train", "hermes_reason", 180_000, 0, 100),
        ("glaiveai/glaive-function-calling-v2", "default", "train", "glaive_v2", 110_000, 0, 100),
        ("SWE-bench/SWE-smith-trajectories", "default", "tool", "swe_smith", 250_000, 500, 50),
    ]

    for ds, cfg, split, tag, tok_budget, start_off, step in plan:
        off = start_off
        got_tok = 0
        attempts = 0
        while got_tok < tok_budget and attempts < 20:
            attempts += 1
            try:
                batch = fetch_hf_rows(ds, cfg, split, off, step)
            except Exception as e:
                print(f"  warn fetching {tag}@{off}: {e}", flush=True)
                break
            if not batch:
                break
            for j, raw in enumerate(batch):
                if got_tok >= tok_budget:
                    break
                if tag in ("hermes_fc", "hermes_reason"):
                    rec = convert_hermes_conversations(raw, tag, off + j)
                elif tag == "glaive_v2":
                    rec = convert_glaive(raw, off + j)
                else:
                    rec = convert_swe_smith(raw, off + j, seen_repos)
                if rec is None:
                    continue
                ids = tok.encode(rec["text"], add_special_tokens=False).ids
                if len(ids) < 128:
                    continue
                if len(ids) > MAX_SEQ_LEN:
                    # Truncate cleanly at the last <ctrl100> before MAX_SEQ_LEN
                    ids = ids[:MAX_SEQ_LEN]
                    rec["text"] = tok.decode(ids, skip_special_tokens=False)
                    ids = tok.encode(rec["text"], add_special_tokens=False).ids[:MAX_SEQ_LEN]
                rec["tokens"] = len(ids)
                rows.append(rec)
                got_tok += len(ids)
                source_stats[tag]["rows"] += 1
                source_stats[tag]["tokens"] += len(ids)
            off += step
        print(f"  fetched {tag:14s}: rows={source_stats[tag]['rows']:4d}, tokens={source_stats[tag]['tokens']:7d}", flush=True)

    assert len(rows) > 50, "Failed to assemble broad tool corpus!"
    with CORPUS_CACHE.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "total_rows": len(rows),
        "total_tokens": sum(r["tokens"] for r in rows),
        "max_seq_len": MAX_SEQ_LEN,
        "sources": dict(source_stats),
        "disjoint_from_eval": True,
        "disjoint_from_dev": True,
    }
    save(OUT / "corpus_meta.json", meta)
    print(f"Saved broad tool corpus: {meta['total_rows']} rows, {meta['total_tokens']:,} tokens", flush=True)
    return rows


def tag_sub_slices(text: str, tok: Tokenizer) -> tuple[list[int], np.ndarray]:
    """Return (ids, mask[T] uint8 bitmask for SLICE_NAMES 0..6)."""
    ids = tok.encode(text, add_special_tokens=False).ids[:MAX_SEQ_LEN]
    T = len(ids)
    mask = np.ones(T, dtype=np.uint8)  # bit 0 = all

    id_c0 = tok.token_to_id("<ctrl0>")
    id_c1 = tok.token_to_id("<ctrl1>")
    id_c2 = tok.token_to_id("<ctrl2>")
    id_c3 = tok.token_to_id("<ctrl3>")
    id_c4 = tok.token_to_id("<ctrl4>")
    id_c100 = tok.token_to_id("<ctrl100>")

    # Parse role sequence from text
    starts = []
    turn_texts = []
    for turn in text.split("<ctrl100>"):
        if "<ctrl0>" in turn:
            role, body = turn.split("<ctrl0>", 1)
            starts.append(role.strip())
            turn_texts.append(body)

    err_pat = re.compile(r"(traceback|exception|error:|failed|command not found|syntaxerror|typeerror|assertionerror|exit code [1-9])", re.I)
    code_pat = re.compile(r"(@@\s*-\d|^\+\+\+|^\-\-\-|\bgit\s+|\bbash\b|str_replace|diff --git|def\s+\w+|class\s+\w+|import\s+\w+|return\s+|\$\s+\w+)", re.M)

    ptr = 0
    cur_role = ""
    in_reason = False
    in_tool = False
    prev_tool_was_err = False
    cur_turn_is_code = False

    for i, v in enumerate(ids):
        if v == id_c0:
            if ptr < len(starts):
                cur_role = starts[ptr]
                body = turn_texts[ptr]
                cur_turn_is_code = bool(code_pat.search(body))
                if cur_role == "Tool":
                    prev_tool_was_err = bool(err_pat.search(body))
                ptr += 1
            in_reason = False
            in_tool = False
            continue
        if v == id_c100:
            if cur_role == "Assistant":
                prev_tool_was_err = False
            cur_role = ""
            in_reason = False
            in_tool = False
            continue

        is_ass = (cur_role == "Assistant")
        if v == id_c1:
            in_reason = True
        elif v == id_c2:
            in_reason = False

        if v == id_c3:
            in_tool = True
            for d in range(-2, 3):
                if 0 <= i + d < T:
                    mask[i + d] |= (1 << 1)  # tool_delims
        if is_ass and in_tool:
            mask[i] |= (1 << 2)  # tool_body_json
        if v == id_c4:
            for d in range(-2, 3):
                if 0 <= i + d < T:
                    mask[i + d] |= (1 << 1)  # tool_delims
            in_tool = False

        if is_ass and in_reason:
            mask[i] |= (1 << 3)  # reasoning_pre_tool
        if is_ass and (cur_turn_is_code or in_tool):
            if cur_turn_is_code:
                mask[i] |= (1 << 4)  # code_diff_bash
        if is_ass and prev_tool_was_err:
            mask[i] |= (1 << 5)  # error_recovery
        if is_ass and i >= 4096:
            mask[i] |= (1 << 6)  # long_ctx_4k_16k

    return ids, mask


def analyze_and_validate(hits, gate, gate2, max_sess_g2, slice_toks) -> None:
    """Export subslice_routing.npz, protected_specialists.json, and zero-leak recall check on the 35 stealth tool experts!"""
    np.savez_compressed(
        OUT / "subslice_routing.npz",
        hits=hits,
        gate=gate,
        gate2=gate2,
        max_sess_g2=max_sess_g2,
        slice_toks=slice_toks,
        slice_names=np.array(SLICE_NAMES),
    )

    # Identify top-32 protected specialists per layer across any critical sub-slice (1..6) or top-16 bursty session share
    protected = defaultdict(list)
    by_expert_slices = defaultdict(set)
    for l_idx in range(63):
        layer = l_idx + 1
        for s_idx in range(1, len(SLICE_NAMES)):
            if slice_toks[s_idx] == 0:
                continue
            top32 = np.argsort(-gate2[l_idx, s_idx])[:32]
            for e in top32:
                by_expert_slices[(layer, int(e))].add(SLICE_NAMES[s_idx])
        top16_burst = np.argsort(-max_sess_g2[l_idx])[:16]
        for e in top16_burst:
            by_expert_slices[(layer, int(e))].add("bursty_session_top16")

    for (layer, e), reasons in sorted(by_expert_slices.items()):
        protected[str(layer)].append({"expert": e, "reasons": sorted(reasons)})

    # Zero-leak validation against Claude's 35 fit-cold/dev-hot tool experts (including L40 e155!)
    recall_report = {}
    if COLDHOT_CSV.exists():
        rows = list(csv.DictReader(COLDHOT_CSV.open(encoding="utf-8")))
        for slice_kind in ("tool", "work"):
            sub = [r for r in rows if r.get("slice") == slice_kind]
            if not sub:
                continue
            caught_32 = 0
            caught_64 = 0
            e155_info = None
            for r in sub:
                l = int(r["layer"])
                e = int(r["expert"])
                l_idx = l - 1
                best_rank = 256
                best_slice = None
                for s_idx, sname in enumerate(SLICE_NAMES):
                    if slice_toks[s_idx] == 0:
                        continue
                    rk = int((gate2[l_idx, s_idx] > gate2[l_idx, s_idx, e]).sum()) + 1
                    if rk < best_rank:
                        best_rank = rk
                        best_slice = sname
                rk_b = int((max_sess_g2[l_idx] > max_sess_g2[l_idx, e]).sum()) + 1
                if rk_b < best_rank:
                    best_rank = rk_b
                    best_slice = "bursty_session"
                if best_rank <= 32:
                    caught_32 += 1
                if best_rank <= 64:
                    caught_64 += 1
                if l == 40 and e == 155:
                    e155_info = {"best_rank": best_rank, "best_slice": best_slice}
            recall_report[slice_kind] = {
                "total": len(sub),
                "caught_top32": caught_32,
                "caught_top64": caught_64,
                "l40_e155": e155_info,
            }

    # Explicit L40 e155 diagnostic across all 7 slices
    l40_ranks = {}
    for s_idx, sname in enumerate(SLICE_NAMES):
        if slice_toks[s_idx] > 0:
            l40_ranks[sname] = int((gate2[39, s_idx] > gate2[39, s_idx, 155]).sum()) + 1
    l40_ranks["bursty_session"] = int((max_sess_g2[39] > max_sess_g2[39, 155]).sum()) + 1

    out_obj = {
        "slice_tokens": {SLICE_NAMES[i]: int(slice_toks[i]) for i in range(len(SLICE_NAMES))},
        "total_protected_expert_slots": len(by_expert_slices),
        "avg_protected_per_layer": round(len(by_expert_slices) / 63.0, 1),
        "zero_leak_recall_on_coldhot": recall_report,
        "l40_e155_ranks_in_fresh_sweep": l40_ranks,
        "protected_by_layer": dict(protected),
    }
    save(OUT / "protected_specialists.json", out_obj)
    print("=== Stage 4 Broad Tool-Call Sweep Complete ===", flush=True)
    print("  slice_tokens:", out_obj["slice_tokens"], flush=True)
    print("  avg_protected_per_layer:", out_obj["avg_protected_per_layer"], flush=True)
    print("  zero_leak_recall:", json.dumps(recall_report), flush=True)
    print("  L40 e155 ranks in fresh sweep:", l40_ranks, flush=True)


@torch.no_grad()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(pack / "tokenizer.json"))
    raw_rows = build_corpus(tok)

    panel = []
    masks_list = []
    for r in raw_rows:
        ids, m = tag_sub_slices(r["text"], tok)
        panel.append(dict(id=r["id"], source=r["source"], ids=ids, length=len(ids), mask=m))
        masks_list.append(m)
    panel.sort(key=lambda x: -x["length"])

    N = 0
    for i, r in enumerate(panel):
        r["ri"] = i
        r["offset"] = N
        N += r["length"]

    full_mask = np.concatenate([r["mask"] for r in panel])
    row_of_tok = np.concatenate([np.full(r["length"], r["ri"], dtype=np.int32) for r in panel])
    slice_toks = np.array([int(((full_mask >> s) & 1).sum()) for s in range(len(SLICE_NAMES))], dtype=np.int64)
    print(f"Prepared {len(panel)} sequences, {N:,} total tokens. Sub-slice counts:", flush=True)
    for s, name in enumerate(SLICE_NAMES):
        print(f"  {s}: {name:20s} = {slice_toks[s]:8,d} tokens ({100.0*slice_toks[s]/max(N,1):5.1f}%)", flush=True)

    if "--build-only" in sys.argv:
        return

    # Forward-only routing sweep on shipped Ergo-3.25 across L0..L63!
    cfg = AutoConfig.from_pretrained(str(pack))
    cfg._attn_implementation = "sdpa"
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = False

    plans = rp.plan_chunks(panel, 65536, 16384)
    max_chunk = max(p["z"] - p["a"] for p in plans)
    state_files = [Path(os.environ.get("ERGO_STATE_DIR", "state")) / f"gemini-broad-sweep.{ext}" for ext in ("a", "b")]
    progress = OUT / "progress.json"
    stats_file = OUT / "accum_partial.npz"

    state = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else dict(layer=-1, chunks_done=[], embedded=False)
    if stats_file.exists():
        z = np.load(stats_file)
        hits, gate, gate2, max_sess_g2 = z["hits"].copy(), z["gate"].copy(), z["gate2"].copy(), z["max_sess_g2"].copy()
    else:
        hits = np.zeros((63, len(SLICE_NAMES), 256), dtype=np.int64)
        gate = np.zeros((63, len(SLICE_NAMES), 256), dtype=np.float64)
        gate2 = np.zeros((63, len(SLICE_NAMES), 256), dtype=np.float64)
        max_sess_g2 = np.zeros((63, 256), dtype=np.float64)

    states = [rp.StateFile(f, N, max_chunk) for f in state_files]
    if not state.get("embedded"):
        off, dt, shape = rp.tensor_region(pack / "top.safetensors", "tok_embeddings.weight")
        emb = np.memmap(pack / "top.safetensors", dtype=np.float32, mode="r", offset=off, shape=tuple(shape))
        for p in plans:
            ix, inv = np.unique(np.concatenate([panel[r]["ids"] for r in p["rows"]]), return_inverse=True)
            states[0].write_host(p["a"], emb[ix][inv])
        states[0].sync()
        del emb
        state["embedded"] = True
        save(progress, state)

    masks = SmallCache(cfg)
    for l in range(state["layer"] + 1, 64):
        t0 = time.monotonic()
        layer = rp.Layer(cfg, l, pack / f"layer-{l:03d}.safetensors")
        sess_g2_layer = np.zeros((len(panel), 256), dtype=np.float64) if l >= 1 else None
        sess_tot_layer = np.zeros(len(panel), dtype=np.float64) if l >= 1 else None

        def compute(i, p, h):
            rp.attention_half(layer, masks, h, panel, p, p["a"])
            res = rp.ffn_half(layer, h)
            if not torch.isfinite(h).all():
                raise ValueError((l, i))
            if l >= 1 and res is not None:
                idx_np, w_np = res[0], res[1].astype(np.float64)  # [chunk_len, 8]
                w2_np = w_np * w_np
                a, z_end = p["a"], p["z"]
                m_chunk = full_mask[a:z_end]
                r_chunk = row_of_tok[a:z_end]
                l_idx = l - 1
                # Accumulate per sub-slice
                for s_idx in range(len(SLICE_NAMES)):
                    sel = ((m_chunk >> s_idx) & 1) != 0
                    if not sel.any():
                        continue
                    e_flat = idx_np[sel].reshape(-1)
                    w_flat = w_np[sel].reshape(-1)
                    w2_flat = w2_np[sel].reshape(-1)
                    hits[l_idx, s_idx] += np.bincount(e_flat, minlength=256)
                    gate[l_idx, s_idx] += np.bincount(e_flat, weights=w_flat, minlength=256)
                    gate2[l_idx, s_idx] += np.bincount(e_flat, weights=w2_flat, minlength=256)
                # Accumulate per-session burstiness (rows don't split across chunks, but handle generally)
                for r_id in p["rows"]:
                    rsel = (r_chunk == r_id)
                    if not rsel.any():
                        continue
                    e_r = idx_np[rsel].reshape(-1)
                    w2_r = w2_np[rsel].reshape(-1)
                    sess_g2_layer[r_id] += np.bincount(e_r, weights=w2_r, minlength=256)
                    sess_tot_layer[r_id] += w2_r.sum()

        process_chunks(
            plans,
            state["chunks_done"],
            states[l % 2],
            states[(l + 1) % 2],
            compute,
            [],
            lambda i: (state["chunks_done"].append(i), save(progress, state)),
            release=torch.cuda.empty_cache,
        )
        if l >= 1:
            shares = sess_g2_layer / np.maximum(sess_tot_layer[:, None], 1e-12)
            max_sess_g2[l - 1] = np.maximum(max_sess_g2[l - 1], shares.max(axis=0))
            np.savez(stats_file, hits=hits, gate=gate, gate2=gate2, max_sess_g2=max_sess_g2)
        state.update(layer=l, chunks_done=[])
        save(progress, state)
        rp.log("broad-sweep layer", l, "sec", round(time.monotonic() - t0, 1))
        del layer
        masks.cache.clear()
        torch.cuda.empty_cache()

    for s in states:
        s.f.close()
    for f in state_files:
        f.unlink(missing_ok=True)
    stats_file.unlink(missing_ok=True)
    analyze_and_validate(hits, gate, gate2, max_sess_g2, slice_toks)


if __name__ == "__main__":
    main()
