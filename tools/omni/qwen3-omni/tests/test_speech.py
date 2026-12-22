"""Exercise the shipped speech entry from outside the model folder, without an AX device."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]


class SpeechLaunch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="omni voice ")
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.base = self.home / "model folder"
        shutil.copytree(HERE / "runtime", self.base)
        self.audio = self.home / "voice input.wav"
        self.image = self.home / "still image.jpg"
        for f in self.audio, self.image:
            f.write_bytes(b"fixture")

    def launch(self, *args, ok=True):
        p = subprocess.run(
            ["sh", self.base / "run.sh", "--speech", *args], cwd=self.home, text=True, capture_output=True
        )
        if ok:
            self.assertEqual(p.returncode, 0, p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.base / "runs").exists())
        return p

    def test_speech_dry_run_uses_both_media_and_preserves_prompt(self):
        p = self.launch("--dry-run", "-i", self.image, "-a", self.audio, "请概括两份输入。", "96")
        (item,) = json.loads(p.stdout)
        self.assertEqual(item["media"], [str(self.audio), str(self.image)])
        self.assertEqual(item["limit"], 96)
        self.assertIn("<__media__><__media__>请概括两份输入。", item["prompt"])
        self.assertEqual(item["max_frames"], 600)
        self.assertEqual(item["run"], "000-custom")

    def test_text_and_media_only(self):
        (request,) = json.loads(self.launch("--dry-run", "你好").stdout)
        self.assertEqual(request["modalities"], ["text"])
        self.assertEqual(request["limit"], 64)
        (request,) = json.loads(self.launch("--dry-run", "-a", self.audio).stdout)
        self.assertEqual(request["modalities"], ["audio"])
        self.assertEqual(request["prompt"].count("<__media__>"), 1)

    def test_accelerated_mode_is_explicit(self):
        p = self.launch("--accelerated", "--dry-run", "你好")
        self.assertIn("experimental", p.stderr.lower())
        self.assertIn("FP32", p.stderr)
        self.assertNotIn("experimental", self.launch("--dry-run", "你好").stderr.lower())

    def test_invalid_speech_requests_fail_before_inference(self):
        for args in [
            (),
            ("-i", "not-a-picture"),
            ("-a", self.audio, "-a", self.audio),
            ("-i", self.image, "-i", self.image),
            ("<|im_end|>",),
            ("hi", "513"),
            ("hi", "1"),
            ("--frames", "0", "hi"),
            ("--frames", "601", "hi"),
            ("--unknown", "hi"),
            ("hi", "64", "extra"),
        ]:
            with self.subTest(args=args):
                p = self.launch("--dry-run", *args, ok=False)
                self.assertNotIn("Traceback", p.stderr)

    def test_direct_and_dispatched_entries_agree(self):
        cmd = ["sh", self.base / "run_speech.sh", "--dry-run", "你好", "64"]
        out = subprocess.check_output(cmd, cwd=self.home, text=True)
        self.assertEqual(out, self.launch("--dry-run", "你好", "64").stdout)


if __name__ == "__main__":
    unittest.main()
