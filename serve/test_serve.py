"""Tests for the serving code that need no checkpoint: preprocessing shape/order and the API error paths.

    python -m unittest serve.test_serve   (from the repo root)
"""
import io
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference  # noqa: E402


class PreprocessTests(unittest.TestCase):
    def test_native_size_for_any_aspect_ratio(self):
        for size in [(256, 256), (1000, 300), (300, 1000), (4032, 3024), (100, 80)]:
            out = inference.to_native(Image.new("RGB", size, (10, 20, 30)), exif=False)
            self.assertEqual(out.size, (256, 256), size)

    def test_256_square_is_untouched(self):
        arr = (np.random.RandomState(0).rand(256, 256, 3) * 255).astype(np.uint8)
        out = np.asarray(inference.to_native(Image.fromarray(arr), exif=False))
        self.assertTrue((out == arr).all())

    def test_rgba_and_gray_become_rgb(self):
        self.assertEqual(inference.to_native(Image.new("RGBA", (300, 200)), exif=False).mode, "RGB")
        self.assertEqual(inference.to_native(Image.new("L", (300, 200)), exif=False).mode, "RGB")

    def test_shorter_side_scaled_then_centre_cropped(self):
        # left half red, right half blue, 512x256: the centre crop 256x256 must contain both colours equally
        arr = np.zeros((256, 512, 3), np.uint8); arr[:, :256, 0] = 255; arr[:, 256:, 2] = 255
        out = np.asarray(inference.to_native(Image.fromarray(arr), exif=False))
        self.assertGreater(out[:, :64, 0].mean(), 200)
        self.assertGreater(out[:, -64:, 2].mean(), 200)


class ApiTests(unittest.TestCase):
    def test_api_rejects_bad_files(self):
        try:
            from fastapi.testclient import TestClient
        except Exception:
            self.skipTest("httpx not installed for TestClient")
        import app as webapp

        class Dummy:
            classes, names_vi, models, meta, config = [], {}, [], [{}], {}
        webapp.classifier = Dummy()
        client = TestClient(webapp.app)
        r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
