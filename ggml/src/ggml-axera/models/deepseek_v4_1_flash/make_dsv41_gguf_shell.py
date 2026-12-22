#!/usr/bin/env python3
"""Generate a lightweight metadata + tokenizer GGUF v3 shell for DeepSeek-V4.1-Flash.

This shell carries the exact `deepseek4` architecture hyperparameters, full BPE tokenizer
(tokens, merges, special tokens, chat template), and `deepseek4.external_weights = true`
so `llama-server` / `llama-cli` can open the model in < 1 s while `ggml-axera` drives the
real 4-chip AXCL `.axmodel` Tri-Bucket pack and loads sharded NVFP4->MXFP4 weights via
zero-mmap positional `pread` directly from the read-only checkpoint directory.

Usage:
    python3 make_dsv41_gguf_shell.py --checkpoint <hf_checkpoint_dir> --out <shell.gguf>
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_uint32(key: str, val: int) -> bytes:
    return _pack_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, int(val) & 0xFFFFFFFF)


def _pack_kv_int32(key: str, val: int) -> bytes:
    return _pack_string(key) + struct.pack("<Ii", GGUF_TYPE_INT32, int(val))


def _pack_kv_float32(key: str, val: float) -> bytes:
    return _pack_string(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(val))


def _pack_kv_bool(key: str, val: bool) -> bytes:
    return _pack_string(key) + struct.pack("<IB", GGUF_TYPE_BOOL, 1 if val else 0)


def _pack_kv_string(key: str, val: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_string(val)


def _pack_kv_array_uint32(key: str, vals: list[int]) -> bytes:
    body = b"".join(struct.pack("<I", int(v) & 0xFFFFFFFF) for v in vals)
    return _pack_string(key) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(vals)) + body


def _pack_kv_array_int32(key: str, vals: list[int]) -> bytes:
    body = b"".join(struct.pack("<i", int(v)) for v in vals)
    return _pack_string(key) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(vals)) + body


def _pack_kv_array_float32(key: str, vals: list[float]) -> bytes:
    body = b"".join(struct.pack("<f", float(v)) for v in vals)
    return _pack_string(key) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, len(vals)) + body


def _pack_kv_array_string(key: str, vals: list[str]) -> bytes:
    body = b"".join(_pack_string(v) for v in vals)
    return _pack_string(key) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(vals)) + body


def load_tokenizer_data(ckpt_dir: Path, vocab_size: int) -> tuple[list[str], list[int], list[str], str]:
    """Read tokenizer.json and tokenizer_config.json strictly read-only."""
    tok_path = ckpt_dir / "tokenizer.json"
    tcfg_path = ckpt_dir / "tokenizer_config.json"

    tokens = [f"<unused_{i}>" for i in range(vocab_size)]
    token_types = [1] * vocab_size  # 1 = NORMAL
    merges: list[str] = []
    chat_template = ""

    if tok_path.is_file():
        with tok_path.open("r", encoding="utf-8") as f:
            tj: dict[str, Any] = json.load(f)
        model = tj.get("model", {})
        vocab: dict[str, int] = model.get("vocab", {})
        for tok, tid in vocab.items():
            if 0 <= tid < vocab_size:
                tokens[tid] = tok
        for added in tj.get("added_tokens", []):
            tid = int(added.get("id", -1))
            content = str(added.get("content", ""))
            if 0 <= tid < vocab_size:
                tokens[tid] = content
                token_types[tid] = 3 if added.get("special", False) else 4  # 3=CONTROL, 4=USER_DEFINED
        raw_merges = model.get("merges", [])
        for m in raw_merges:
            if isinstance(m, list) and len(m) == 2:
                merges.append(f"{m[0]} {m[1]}")
            elif isinstance(m, str):
                merges.append(m)

    if tcfg_path.is_file():
        with tcfg_path.open("r", encoding="utf-8") as f:
            tc: dict[str, Any] = json.load(f)
        ct = tc.get("chat_template")
        if isinstance(ct, str):
            chat_template = ct

    if not chat_template:
        compat_jinja = Path(__file__).resolve().parents[4] / "models" / "templates" / "deepseek-ai-DeepSeek-V4.1-Flash.jinja"
        jinja_path = compat_jinja if compat_jinja.is_file() else (ckpt_dir / "chat_template.jinja")
        if jinja_path.is_file():
            chat_template = jinja_path.read_text(encoding="utf-8")

    return tokens, token_types, merges, chat_template


def build_shell_gguf(ckpt_dir: Path, out_path: Path, context_override: int | None = None) -> dict[str, Any]:
    """Build a metadata + tokenizer-only GGUF v3 shell for DeepSeek-V4.1-Flash."""
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = json.load(f)

    tc: dict[str, Any] = cfg.get("text_config", cfg)
    n_layer = int(tc.get("num_hidden_layers", 40))
    n_embd = int(tc.get("hidden_size", 5120))
    n_head = int(tc.get("num_attention_heads", 64))
    n_head_kv = int(tc.get("num_key_value_heads", 1))
    head_dim = int(tc.get("head_dim", 512))
    vocab_size = int(tc.get("vocab_size", 129280))
    ctx_len = int(context_override or tc.get("max_position_embeddings", 65536))
    n_expert = int(tc.get("n_routed_experts", 384))
    n_expert_used = int(tc.get("num_experts_per_tok", 6))
    n_expert_shared = int(tc.get("n_shared_experts", 1))
    n_ff_exp = int(tc.get("moe_intermediate_size", 2304))
    swiglu_limit = float(tc.get("swiglu_limit", 10.0))

    compress_ratios = [int(x) for x in tc.get("compress_ratios", [0, 0] + [2] * 18 + [1] * 20)][:n_layer]
    kv_sources = [int(x) for x in tc.get("kv_source_layer_ids", [2, 8, 14, 20])]
    idx_sources = [int(x) for x in tc.get("index_source_layer_ids", [2, 8, 14, 20, 24, 28, 32, 36])]
    cand_source = int(tc.get("candidate_source_layer_id", 20))

    bos_id = int(cfg.get("bos_token_id", 0))
    eos_id = int(cfg.get("eos_token_id", 1))
    pad_id = int(cfg.get("pad_token_id", 2))

    tokens, token_types, merges, chat_template = load_tokenizer_data(ckpt_dir, vocab_size)

    # LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS == 4 in llama.cpp
    gating_sqrt_softplus = 4

    kvs: list[bytes] = [
        _pack_kv_string("general.architecture", "deepseek4"),
        _pack_kv_string("general.name", "DeepSeek-V4.1-Flash-AX8860-Shell"),
        _pack_kv_uint32("general.file_type", 0),
        _pack_kv_bool("deepseek4.external_weights", True),
        _pack_kv_uint32("deepseek4.block_count", n_layer),
        _pack_kv_uint32("deepseek4.context_length", ctx_len),
        _pack_kv_uint32("deepseek4.embedding_length", n_embd),
        _pack_kv_uint32("deepseek4.feed_forward_length", n_ff_exp),
        _pack_kv_uint32("deepseek4.attention.head_count", n_head),
        _pack_kv_uint32("deepseek4.attention.head_count_kv", n_head_kv),
        _pack_kv_uint32("deepseek4.attention.key_length", head_dim),
        _pack_kv_uint32("deepseek4.attention.value_length", head_dim),
        _pack_kv_float32("deepseek4.attention.layer_norm_rms_epsilon", float(tc.get("rms_norm_eps", 1e-20))),
        _pack_kv_uint32("deepseek4.attention.q_lora_rank", int(tc.get("q_lora_rank", 1280))),
        _pack_kv_uint32("deepseek4.attention.sliding_window", int(tc.get("sliding_window", 128))),
        _pack_kv_uint32("deepseek4.attention.output_group_count", int(tc.get("o_groups", 8))),
        _pack_kv_uint32("deepseek4.attention.output_lora_rank", int(tc.get("o_lora_rank", 1024))),
        _pack_kv_float32("deepseek4.attention.compress_rope_freq_base", float(tc.get("compress_rope_theta", 160000.0))),
        _pack_kv_array_uint32("deepseek4.attention.compress_ratios", compress_ratios),
        _pack_kv_array_uint32("deepseek4.attention.kv_source_layers", kv_sources),
        _pack_kv_array_uint32("deepseek4.attention.index_source_layers", idx_sources),
        _pack_kv_uint32("deepseek4.attention.candidate_source_layer", cand_source),
        _pack_kv_uint32("deepseek4.attention.indexer.head_count", int(tc.get("index_n_heads", 32))),
        _pack_kv_uint32("deepseek4.attention.indexer.key_length", int(tc.get("index_head_dim", 128))),
        _pack_kv_uint32("deepseek4.attention.indexer.top_k", int(tc.get("index_topk", 512))),
        _pack_kv_uint32("deepseek4.hyper_connection.count", int(tc.get("hc_mult", 4))),
        _pack_kv_uint32("deepseek4.hyper_connection.sinkhorn_iterations", int(tc.get("hc_sinkhorn_iters", 20))),
        _pack_kv_float32("deepseek4.hyper_connection.epsilon", float(tc.get("hc_eps", 1e-6))),
        _pack_kv_uint32("deepseek4.rope.dimension_count", int(tc.get("qk_rope_head_dim", 64))),
        _pack_kv_float32("deepseek4.rope.freq_base", float(tc.get("rope_theta", 10000.0))),
        _pack_kv_uint32("deepseek4.expert_count", n_expert),
        _pack_kv_uint32("deepseek4.expert_used_count", n_expert_used),
        _pack_kv_uint32("deepseek4.expert_shared_count", n_expert_shared),
        _pack_kv_array_uint32("deepseek4.expert_feed_forward_length", [n_ff_exp] * n_layer),
        _pack_kv_float32("deepseek4.expert_weights_scale", float(tc.get("routed_scaling_factor", 1.5))),
        _pack_kv_bool("deepseek4.expert_weights_norm", bool(tc.get("norm_topk_prob", True))),
        _pack_kv_uint32("deepseek4.expert_gating_func", gating_sqrt_softplus),
        _pack_kv_array_float32("deepseek4.swiglu_clamp_exp", [swiglu_limit] * n_layer),
        _pack_kv_array_float32("deepseek4.swiglu_clamp_shexp", [swiglu_limit] * n_layer),
        _pack_kv_uint32("deepseek4.vocab_size", vocab_size),
        # Tokenizer metadata
        _pack_kv_string("tokenizer.ggml.model", "gpt2"),
        _pack_kv_string("tokenizer.ggml.pre", "deepseek-v3"),
        _pack_kv_array_string("tokenizer.ggml.tokens", tokens),
        _pack_kv_array_int32("tokenizer.ggml.token_type", token_types),
        _pack_kv_uint32("tokenizer.ggml.bos_token_id", bos_id),
        _pack_kv_uint32("tokenizer.ggml.eos_token_id", eos_id),
        _pack_kv_uint32("tokenizer.ggml.padding_token_id", pad_id),
        _pack_kv_bool("tokenizer.ggml.add_bos_token", True),
        _pack_kv_bool("tokenizer.ggml.add_eos_token", False),
    ]
    if merges:
        kvs.append(_pack_kv_array_string("tokenizer.ggml.merges", merges))
    if not chat_template:
        chat_template = (
            "{{- bos_token -}}"
            "{%- for m in messages -%}"
            "{%- if m['role'] == 'system' -%}{{ m['content'] }}"
            "{%- elif m['role'] == 'user' -%}<｜User｜>{{ m['content'] }}<｜Assistant｜></think>"
            "{%- elif m['role'] == 'assistant' -%}{{ m['content'] }}<｜end▁of▁sentence｜>"
            "{%- endif -%}"
            "{%- endfor -%}"
        )
    kvs.append(_pack_kv_string("tokenizer.chat_template", chat_template))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, len(kvs))
    payload = header + b"".join(kvs)
    # Pad to 32-byte alignment
    pad_n = (32 - (len(payload) % 32)) % 32
    out_path.write_bytes(payload + b"\x00" * pad_n)

    return {
        "out_path": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "kv_count": len(kvs),
        "vocab_size": vocab_size,
        "merges": len(merges),
        "n_layer": n_layer,
        "context_length": ctx_len,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a lightweight DeepSeek-V4.1-Flash GGUF v3 shell.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Read-only HF checkpoint directory")
    parser.add_argument("--out", type=Path, required=True, help="Output GGUF shell path")
    parser.add_argument("--context", type=int, default=4096, help="Context length metadata (default: 4096)")
    args = parser.parse_args()

    info = build_shell_gguf(args.checkpoint, args.out, context_override=args.context)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
