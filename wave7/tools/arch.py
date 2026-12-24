"""Wave 7 architecture table and the expected per-layer key set (shared by builder, verifier and reader)."""
from __future__ import annotations

ARCHS = {
    "ergo": dict(H_DIM=8192, N_LAYERS=64, N_HEADS=64, N_KV_HEADS=8, HEAD_DIM=128, DENSE_INTER=32768, SHARED_INTER=8192,
                 MOE_INTER=4096, N_EXPERTS=256, TOP_K=8, VOCAB_SIZE=262144),
    "mini": dict(H_DIM=256, N_LAYERS=4, N_HEADS=4, N_KV_HEADS=2, HEAD_DIM=64, DENSE_INTER=512, SHARED_INTER=256,
                 MOE_INTER=128, N_EXPERTS=16, TOP_K=4, VOCAB_SIZE=1024),
}

NATIVE_COMMON = ("attention_norm.weight", "post_attention_norm.weight", "post_attention_residual.scale", "ffn_norm.weight",
                 "post_ffn_norm.weight", "post_ffn_residual.scale", "attention.q_norm.weight", "attention.k_norm.weight")
NATIVE_SPARSE = ("feed_forward.gate_kernel", "feed_forward.router_bias", "feed_forward.expert_output_norm.scale",
                 "feed_forward.shared_expert_output_norm.scale")


def quantized_shapes(a: dict, layer: int) -> dict[str, tuple[int, int]]:
    """Quantized tensor bases of one layer -> (in, out)."""
    qkv = (a["N_HEADS"] + 2 * a["N_KV_HEADS"]) * a["HEAD_DIM"]
    out = {"attention.wqkv": (a["H_DIM"], qkv), "attention.wo": (a["H_DIM"], a["H_DIM"])}
    if layer == 0:
        out["feed_forward.up"] = (a["H_DIM"], a["DENSE_INTER"])
        out["feed_forward.down"] = (a["DENSE_INTER"], a["H_DIM"])
    else:
        out["feed_forward.shared_up_proj"] = (a["H_DIM"], a["SHARED_INTER"])
        out["feed_forward.shared_down_proj"] = (a["SHARED_INTER"], a["H_DIM"])
        for e in range(a["N_EXPERTS"]):
            out[f"feed_forward.up_proj.{e}"] = (a["H_DIM"], a["MOE_INTER"])
            out[f"feed_forward.down_proj.{e}"] = (a["MOE_INTER"], a["H_DIM"])
    return out


def native_keys(layer: int) -> tuple[str, ...]:
    return NATIVE_COMMON + (NATIVE_SPARSE if layer >= 1 else ())


def expected_bits(recipe: dict, layer: int, base: str) -> int:
    if ".up_proj." in base:
        return int(recipe["u"][layer - 1][int(base.rsplit(".", 1)[1])])
    if ".down_proj." in base:
        return int(recipe["d"][layer - 1][int(base.rsplit(".", 1)[1])])
    return int(recipe["dense_bits_layer"][layer])
