import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image

from app import detector


class GeometryTests(unittest.TestCase):
    def test_square_crop_centered_with_margin(self):
        # Face 100x100 at (100,100) in 640x480, margin .25 -> side 150.
        self.assertEqual(
            detector.square_crop_box([100, 100, 100, 100], 640, 480, margin=0.25),
            (75, 75, 225, 225))

    def test_square_crop_clamped_at_edges(self):
        x0, y0, x1, y1 = detector.square_crop_box([0, 0, 80, 80], 320, 240, margin=0.25)
        self.assertEqual((x0, y0), (0, 0))
        self.assertLessEqual(x1, 320)
        self.assertLessEqual(y1, 240)


class EnsembleTests(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        probs = detector.softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(probs.sum()), 1.0)
        self.assertEqual(int(np.argmax(probs)), 2)

    def test_ensemble_average_can_outvote_happy_bias(self):
        # MobileFaceNet says happy, AffectNet model says sad: the average
        # must not blindly keep happy (the reported bug).
        mobile = np.array([0.05, 0.02, 0.02, 0.60, 0.20, 0.08, 0.03])
        enet = np.array([0.10, 0.02, 0.03, 0.05, 0.15, 0.60, 0.05])
        probs = detector.ensemble_probs(mobile, enet, enet_weight=0.5)
        ranked = detector.top_k(probs)
        self.assertEqual(ranked[0]["expression"], "sad")
        self.assertEqual([r["expression"] for r in ranked],
                         ["sad", "happy", "neutral"])
        self.assertAlmostEqual(float(probs.sum()), 1.0)

    def test_top3_shape(self):
        probs = np.array([0.7, 0.1, 0.05, 0.05, 0.05, 0.03, 0.02])
        ranked = detector.top_k(probs)
        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0], {"expression": "angry", "confidence": 0.7})


class DetailedTests(unittest.TestCase):
    def _jpeg(self):
        buf = BytesIO()
        Image.new("RGB", (64, 48), (120, 90, 70)).save(buf, format="JPEG")
        return buf.getvalue()

    def test_no_face_means_no_guess(self):
        with patch.object(detector, "_analyze_bgr",
                          return_value=detector.Detection("no_face", 0.0, [], False, None)):
            result = detector.detect_detailed(self._jpeg())
        self.assertFalse(result.face_found)
        self.assertEqual(result.expression, "no_face")
        self.assertEqual(result.top3, [])

    def test_detect_tuple_compat(self):
        detailed = detector.Detection(
            "sad", 0.62, [{"expression": "sad", "confidence": 0.62}], True,
            [1, 2, 30, 30])
        with patch.object(detector, "detect_detailed", return_value=detailed):
            self.assertEqual(detector.detect(b"x"), ("sad", 0.62))


if __name__ == "__main__":
    unittest.main()
