"""Offline tests for the AX8860 speech weight formats."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import gguf
import torch
from safetensors.torch import save_file

import export_weights as export


class PackingTests(unittest.TestCase):
    def test_core_strips_preserve_expert_order(self):
        x = torch.arange(32).reshape(2, 2, 8)
        packed = export.strips(x)
        self.assertEqual(packed.shape, (2, 8, 2))
        self.assertEqual(packed[0, :4].tolist(), [[0, 1], [8, 9], [2, 3], [10, 11]])
        self.assertTrue(torch.equal(torch.cat(packed.chunk(4, dim=1), dim=2), x))

    def test_codec_convolution_order(self):
        x = torch.arange(8).reshape(2, 2, 2)
        for key, rows in [
            ("wav.decoder.0.conv.weight", [[0, 2, 1, 3], [4, 6, 5, 7]]),
            ("wav.upsample.1.0.conv.weight", [[0, 4], [2, 6], [1, 5], [3, 7]]),
            ("wav.decoder.3.block.1.conv.weight", [[1, 5, 0, 4], [3, 7, 2, 6]]),
        ]:
            with self.subTest(key=key):
                self.assertEqual(export.matrix_layout(key, x).tolist(), rows)
        depthwise = export.matrix_layout("wav.upsample.0.1.dwconv.conv.weight", x[:, :1])
        self.assertEqual(depthwise.tolist(), [[0, 4], [1, 5]])

    def test_cpu_matrix_tiles_keep_embeddings_row_major(self):
        x = torch.arange(64).reshape(32, 2)
        tile, blocked = export.block_rows("wav.blk.0.self_attn.q_proj.weight", x)
        self.assertTrue(blocked)
        self.assertEqual(tile[1, 0].tolist(), list(range(32, 64, 2)))
        for name in ("wav.code_embedding.weight", "talker.model.codec_embedding.weight"):
            data, blocked = export.block_rows(name, x)
            self.assertFalse(blocked)
            self.assertTrue(torch.equal(x, data))

    def test_bank_offsets_and_talker_input_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            norm = torch.tensor([[1.0, -1.0]])
            head = torch.tensor([[2.0, 0.5]], dtype=torch.bfloat16)
            members = export.write_bank(root, "head.bin", [("norm", norm), ("head", head)])
            self.assertEqual(
                (root / "head.bin").read_bytes(), bytes.fromhex("0000803f000080bf0040003f")
            )
            self.assertEqual(members["head"]["offset"], 8)
            inputs = [
                dict(name="norm", shape=[1, 2], dtype="FLOAT", bytes=8),
                dict(name="head", shape=[1, 2], dtype="BFLOAT16", bytes=4),
            ]
            export.check_talker_inputs(members, inputs)
            with self.assertRaisesRegex(ValueError, "head.bin"):
                export.check_talker_inputs(members, inputs[::-1])

    def test_predictor_controls_keep_live_slot_visible(self):
        controls = dict(export.predictor_controls())
        mask = controls["attention"]
        self.assertEqual(mask[3].tolist(), [0.0] * 3 + [-1e9] * 12 + [0.0])
        self.assertEqual(mask[15].tolist(), [0.0] * 16)
        cs = controls["cs"]
        self.assertEqual(cs[0].tolist(), [[1.0] * 64, [0.0] * 64])
        self.assertAlmostEqual(cs[1, 1, 0].item(), 0.84147098, places=6)

    def test_sampling_order_includes_final_semantic_draw(self):
        # First two semantic rows and first full residual frame in the release.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export.write_draws(root, 1)
            for name, digest in [
                (
                    "semantic.f32",
                    "da1ee0b812dc4a2528b25c24c9ede18133c2555d0932958eef0c1553c99684fe",
                ),
                (
                    "residual.f32",
                    "2c1f4633ba068d1ffe1b49e12903c2620ab69282268efd703af6562e291da685",
                ),
            ]:
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)


class InputTests(unittest.TestCase):
    def test_shard_lookup_selects_bos_eos_pad_and_ignores_text_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            embed = "thinker.model.embed_tokens.weight"
            index = {embed: "part.safetensors", "thinker.model.norm.weight": "unused.safetensors"}
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            x = torch.arange(8).reshape(4, 2).bfloat16()
            save_file({embed: x}, root / "part.safetensors")
            config = {"tts_bos_token_id": 2, "tts_eos_token_id": 3, "tts_pad_token_id": 1}
            weights = export.read_weights(root, config)
            self.assertEqual(list(weights), ["thinker.tts_special.weight"])
            self.assertEqual(
                weights["thinker.tts_special.weight"].tolist(), [[4, 5], [6, 7], [2, 3]]
            )

    def test_reject_fp32_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "talker.model.norm.weight"
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {key: "part.safetensors"}})
            )
            save_file({key: torch.ones(2)}, root / "part.safetensors")
            with self.assertRaisesRegex(ValueError, "BF16"):
                export.read_weights(root, {})

    def test_wrong_gguf_identifies_missing_embedding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projector.gguf"
            writer = gguf.GGUFWriter(path, arch="clip")
            writer.add_tensor("projection.weight", torch.ones(2, 2).numpy())
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            with self.assertRaisesRegex(ValueError, "token_embd.weight"):
                export.embedding_info(path)

    def test_checksum_verification_rejects_corrupt_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = Path(__file__).with_name("weights.sha256").read_text().splitlines()
            for line in manifest:
                path = root / line.split()[1]
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                export.verify(root)

    def test_existing_destination_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "speech.json"
            original.write_text("original")
            with self.assertRaises(FileExistsError):
                export.build(root / "missing", root / "missing.gguf", root)
            self.assertEqual(original.read_text(), "original")


if __name__ == "__main__":
    unittest.main()
