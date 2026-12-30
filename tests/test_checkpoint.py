"""Safe checkpoint loading tests. No dataset or GPU is needed."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from utils import load_checkpoint, save_checkpoint  # noqa: E402


class _Marker:
    """A pickled object whose deserialization would create a directory if allowed."""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


class CheckpointTests(unittest.TestCase):
    def test_current_checkpoint_roundtrips_with_metadata(self):
        model = torch.nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            save_checkpoint(str(path), model, ["glioma", "notumor"], "resnet18")
            ckpt = load_checkpoint(str(path))
        self.assertEqual(ckpt["class_names"], ["glioma", "notumor"])
        self.assertEqual(ckpt["model_name"], "resnet18")
        self.assertEqual(set(ckpt["model_state"]), {"weight", "bias"})
        self.assertTrue(torch.equal(ckpt["model_state"]["weight"], model.state_dict()["weight"]))

    def test_arbitrary_pickled_object_is_rejected_without_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = str(Path(tmp) / "should-not-exist")
            path = Path(tmp) / "evil.pth"
            torch.save({"model_state": _Marker(marker)}, path)
            with self.assertRaisesRegex(ValueError, "weights_only=True"):
                load_checkpoint(str(path))
            self.assertFalse(Path(marker).exists(), "pickled __reduce__ ran during load")

    def test_legacy_bare_state_dict_gets_the_old_style_error(self):
        model = torch.nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bare.pth"
            torch.save(model.state_dict(), path)
            with self.assertRaisesRegex(ValueError, "old-style checkpoint"):
                load_checkpoint(str(path))

    def test_missing_file_still_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint("definitely-missing-file.pth")


if __name__ == "__main__":
    unittest.main()
