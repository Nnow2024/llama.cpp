"""Export the M17 speech weights for Qwen3-Omni-30B-A3B on AX8860."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import gguf
from safetensors import safe_open
import torch

SEED = 42
MAX_FRAMES = 600
EMBED = "thinker.model.embed_tokens.weight"
SPECIAL = "thinker.tts_special.weight"
CODEC_EMBED = "talker.model.codec_embedding.weight"


def read_weights(hf, config):
    index = json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for key, shard in index.items():
        if key == EMBED or key.startswith(("talker.", "code2wav.")):
            shards[shard].append(key)

    weights = {}
    for shard, keys in sorted(shards.items()):
        with safe_open(hf / shard, framework="pt", device="cpu") as source:
            for key in keys:
                value = source.get_tensor(key)
                if value.dtype != torch.bfloat16:
                    raise ValueError(f"expected BF16 for {key}, got {value.dtype}")
                if key == EMBED:
                    ids = [config[f"tts_{name}_token_id"] for name in ("bos", "eos", "pad")]
                    weights[SPECIAL] = value[ids]
                else:
                    weights[key] = value
    return weights


def embedding_info(thinker):
    reader = gguf.GGUFReader(thinker)
    tokens = [t for t in reader.tensors if t.name == "token_embd.weight"]
    if len(tokens) != 1:
        raise ValueError("expected one token_embd.weight tensor in the Thinker GGUF")
    token = tokens[0]
    if (
        reader.endianess != gguf.GGUFEndian.LITTLE
        or token.tensor_type != gguf.GGMLQuantizationType.Q8_0
        or token.shape.tolist() != [2048, 152064]
    ):
        raise ValueError("expected a little-endian Thinker with Q8_0 token embeddings")
    return dict(offset=int(token.data_offset), bytes=int(token.n_bytes), type="Q8_0")


def strips(matrix):
    # Split input channels by core, preserving any leading layer or expert axis.
    # [..., out, in] -> [..., core, out, in/4] -> [..., 4*out, in/4].
    split = matrix.unflatten(-1, (4, -1))
    return split.transpose(-3, -2).flatten(-3, -2)


def talker_block(weights, layer):
    prefix = f"talker.model.layers.{layer}."

    def get(key):
        return weights[prefix + key + ".weight"]

    yield "n1", get("input_layernorm")[None].float()
    yield "n2", get("post_attention_layernorm")[None].float()
    yield "qn", get("self_attn.q_norm")[None].float()
    yield "kn", get("self_attn.k_norm")[None].float()
    for key in ("q", "k", "v"):
        yield key + "w", get(f"self_attn.{key}_proj")
    yield "ow", strips(get("self_attn.o_proj"))
    yield "router", get("mlp.gate")
    yield "shared_score", get("mlp.shared_expert_gate").float()
    yield "sg", get("mlp.shared_expert.gate_proj")
    yield "su", get("mlp.shared_expert.up_proj")
    yield "sd", strips(get("mlp.shared_expert.down_proj"))
    # Each expert owns consecutive gate and up rows. Expert IDs are numeric.
    yield (
        "gu",
        torch.stack(
            [get(f"mlp.experts.{i}.{part}_proj") for i in range(128) for part in ("gate", "up")]
        ).reshape(128, 768, 1024),
    )
    yield "down", torch.stack([strips(get(f"mlp.experts.{i}.down_proj")) for i in range(128)])


def predictor_params(weights):
    prefix = "talker.code_predictor."

    def layers(key):
        return torch.stack([weights[f"{prefix}model.layers.{i}.{key}.weight"] for i in range(5)])

    yield "norm1", layers("input_layernorm").float()
    yield "norm2", layers("post_attention_layernorm").float()
    yield "q_norm", layers("self_attn.q_norm").float()
    yield "k_norm", layers("self_attn.k_norm").float()
    yield "final_norm", weights[prefix + "model.norm.weight"][None].float()
    for key in ("q", "k", "v"):
        yield "w" + key, layers(f"self_attn.{key}_proj").flatten(0, 1)
    yield "wo", strips(layers("self_attn.o_proj")).flatten(0, 1)
    yield "gate", layers("mlp.gate_proj").flatten(0, 1)
    yield "up", layers("mlp.up_proj").flatten(0, 1)
    yield "down", strips(layers("mlp.down_proj")).flatten(0, 1)
    for name, key in (("heads", "lm_head"), ("embeddings", "model.codec_embedding")):
        yield name, torch.stack([weights[f"{prefix}{key}.{i}.weight"] for i in range(15)])


def predictor_controls():
    freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    angles = torch.arange(16)[:, None] * freq
    yield "cs", torch.stack((angles.cos(), angles.sin()), dim=1)
    # Columns 0..14 are cached positions. Column 15 always holds the live token.
    mask = torch.zeros(16, 16, dtype=torch.float32)
    for pos in range(16):
        mask[pos, pos:15] = -1e9
    yield "attention", mask


def write_draws(root, frames):
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    semantic = torch.empty(frames + 1, 3072, dtype=torch.float32)
    residual = torch.empty(frames, 15, 2048, dtype=torch.float32)
    # Each categorical sample consumes one exponential draw per vocabulary item.
    # Keep the calls interleaved, with one extra semantic row for the stop token.
    for i in range(frames):
        semantic[i].exponential_(1, generator=rng)
        for row in residual[i]:
            row.exponential_(1, generator=rng)
    semantic[-1].exponential_(1, generator=rng)
    semantic.numpy().tofile(root / "semantic.f32")
    residual.numpy().tofile(root / "residual.f32")


def matrix_layout(name, x):
    if x.ndim != 3:
        return x
    if ".dwconv." in name:
        return x[:, 0].T
    # Only the first convolution of each upsampler has transposed channels.
    if re.fullmatch(r"wav\.upsample\.[01]\.0\.conv\.weight", name):
        return x.permute(2, 1, 0).flatten(0, 1)
    # Cropped decoder transposed convolutions combine the previous input's
    # second kernel half with the current input's first half at each stride.
    if re.fullmatch(r"wav\.decoder\.[1-4]\.block\.1\.conv\.weight", name):
        first, second = x.chunk(2, dim=2)
        return torch.cat((second, first), dim=0).permute(2, 1, 0).flatten(0, 1)
    return x.transpose(1, 2).flatten(1)


def block_rows(name, x):
    if (
        x.ndim == 2
        and x.shape[0] % 16 == 0
        and name not in ("wav.code_embedding.weight", CODEC_EMBED)
    ):
        # The CPU kernel reads 16 adjacent output channels per input channel.
        return x.reshape(-1, 16, x.shape[1]).transpose(1, 2), True
    return x, False


def write_tensor(stream, tensor):
    # NumPy has no native BF16 storage type. Preserve each word bit for bit.
    data = tensor.contiguous().view(torch.uint8).numpy()
    if stream.write(memoryview(data)) != tensor.nbytes:
        raise OSError("short tensor write")


def write_speech(root, weights, embedding):
    info = dict(version=1, weights={}, max_frames=MAX_FRAMES, seed=SEED, embedding=embedding)
    with (root / "speech.bf16").open("xb") as stream:
        # Sort the HF names before shortening them for the native reader.
        for key in sorted(weights):
            if key not in (SPECIAL, CODEC_EMBED) and not key.startswith(
                ("code2wav.", "talker.text_projection.", "talker.hidden_projection.")
            ):
                continue
            name = key.replace("code2wav.pre_transformer.layers.", "wav.blk.").replace(
                "code2wav.", "wav."
            )
            matrix = matrix_layout(name, weights[key])
            data, blocked = block_rows(name, matrix)
            info["weights"][name] = dict(
                offset=stream.tell(), shape=list(matrix.shape), blocked=blocked
            )
            write_tensor(stream, data)
        info["bytes"] = stream.tell()
    if len(info["weights"]) != 240 or info["bytes"] != 463515010:
        raise ValueError("unexpected speech archive size or tensor count")
    (root / "speech.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def write_bank(root, filename, tensors):
    members = {}
    types = {torch.float32: "FLOAT", torch.bfloat16: "BFLOAT16"}
    with (root / filename).open("xb") as stream:
        for name, value in tensors:
            members[name] = dict(
                file=filename,
                offset=stream.tell(),
                dtype=types[value.dtype],
                shape=list(value.shape),
                bytes=value.nbytes,
            )
            write_tensor(stream, value)
    return members


def check_talker_inputs(members, inputs):
    # Talker binds sequentially. Its graph input order is part of the file format.
    actual = [
        dict(name=name, shape=m["shape"], dtype=m["dtype"], bytes=m["bytes"])
        for name, m in members.items()
    ]
    if actual != inputs:
        filename = next(iter(members.values()))["file"]
        raise ValueError(f"incompatible Talker input order, type or size for {filename}")


def write_graph_weights(root, weights, layouts):
    (root / "m14/weights").mkdir(parents=True)
    (root / "cp").mkdir()
    params = write_bank(root, "cp/params.bin", predictor_params(weights))
    controls = write_bank(root, "cp/controls.bin", predictor_controls())
    if layouts:
        predictor = json.loads((layouts / "cp/layout.json").read_text())
        if predictor["members"] != (params | controls):
            raise ValueError("incompatible Code Predictor members in cp/layout.json")
        talker = json.loads((layouts / "m14/layout.json").read_text())

    total = 0
    for i in range(20):
        filename = f"m14/weights/{i:02}.bin"
        members = write_bank(root, filename, talker_block(weights, i))
        if layouts:
            check_talker_inputs(members, talker["graphs"]["2048"]["inputs"][5:])
        total += (root / filename).stat().st_size
        print(f"Wrote {filename}", flush=True)
    head = [
        ("norm", weights["talker.model.norm.weight"][None].float()),
        ("head", weights["talker.codec_head.weight"]),
    ]
    members = write_bank(root, "m14/weights/head.bin", head)
    total += (root / "m14/weights/head.bin").stat().st_size
    if layouts:
        check_talker_inputs(members, talker["graphs"]["head"]["inputs"][1:])
        if total != talker["weight_bytes"]:
            raise ValueError("incompatible weight_bytes in m14/layout.json")


def verify(root):
    manifest = Path(__file__).with_name("weights.sha256")
    expected = {
        name: sha for sha, name in (line.split() for line in manifest.read_text().splitlines())
    }
    if len(expected) != 27 or set(expected) != {
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    }:
        raise ValueError("expected exactly the 27 M17 weight files")
    for name, sha in expected.items():
        with (root / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != sha:
            raise ValueError(f"SHA-256 mismatch for {name}: got {digest}, expected {sha}")
        print(f"OK {digest}  {name}", flush=True)


@torch.inference_mode()
def build(hf, thinker, output, layouts=None):
    if os.path.lexists(output):
        raise FileExistsError(f"output must be new: {output}")
    if sys.byteorder != "little":
        raise ValueError("the speech runtime requires little-endian files")
    config = json.loads((hf / "config.json").read_text())
    if config["model_type"] != "qwen3_omni_moe":
        raise ValueError("expected a Qwen3-Omni MoE checkpoint")
    embedding = embedding_info(thinker)
    print(f"Thinker Q8_0 embeddings at byte {embedding['offset']}, {embedding['bytes']} bytes")
    weights = read_weights(hf, config)
    if len(weights) != 8268:
        raise ValueError(f"expected 8268 speech inputs, got {len(weights)}")
    # Publish only a complete, byte-verified tree on the destination filesystem.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".speech-") as tmp:
        root = Path(tmp) / "speech"
        root.mkdir()
        write_speech(root, weights, embedding)
        write_draws(root, MAX_FRAMES)
        write_graph_weights(root, weights, layouts)
        if layouts:
            print("Checked Talker input order, weight sizes and Code Predictor members")
        verify(root)
        root.rename(output)
    print(f"Verified 27 M17 weight files in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True, help="local HF snapshot directory")
    parser.add_argument("--thinker", type=Path, required=True, help="converted Thinker NVFP4 GGUF")
    parser.add_argument("--output", type=Path, required=True, help="new speech directory")
    parser.add_argument(
        "--layouts",
        type=Path,
        help="also check m14/layout.json and cp/layout.json under this directory",
    )
    args = parser.parse_args()
    try:
        build(args.hf, args.thinker, args.output, args.layouts)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"export failed: {exc}\n")


if __name__ == "__main__":
    main()
