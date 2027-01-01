import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import model_download

PAYLOAD = b"fake-weights-bytes"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class EnsureModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "models" / "model.onnx"

    def tearDown(self):
        self.tmp.cleanup()

    def test_downloads_and_verifies(self):
        with mock.patch.object(model_download.urllib.request, "urlopen",
                               return_value=FakeResponse(PAYLOAD)) as urlopen:
            result = model_download.ensure_model(
                self.path, url="https://example.test/m.pt", sha256=DIGEST)
        self.assertEqual(result, self.path)
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        urlopen.assert_called_once()

    def test_idempotent_when_present_and_valid(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(PAYLOAD)
        with mock.patch.object(model_download.urllib.request, "urlopen") as urlopen:
            model_download.ensure_model(self.path, "https://example.test/m.onnx", DIGEST)
        urlopen.assert_not_called()

    def test_hash_mismatch_discards_file(self):
        with mock.patch.object(model_download.urllib.request, "urlopen",
                               return_value=FakeResponse(b"tampered")):
            with self.assertRaises(RuntimeError):
                model_download.ensure_model(
                    self.path, url="https://example.test/m.pt", sha256=DIGEST)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.path.with_suffix(".onnx.part").exists())

    def test_corrupt_existing_file_quarantined_and_redownloaded(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"corrupt weights")
        with mock.patch.object(model_download.urllib.request, "urlopen",
                               return_value=FakeResponse(PAYLOAD)):
            model_download.ensure_model(self.path, "https://example.test/m.onnx", DIGEST)
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        quarantined = list(self.path.parent.glob("model.onnx.corrupt-*"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].read_bytes(), b"corrupt weights")

    def test_network_failure_clear_error_no_partial(self):
        with mock.patch.object(model_download.urllib.request, "urlopen",
                               side_effect=OSError("no network")):
            with self.assertRaises(RuntimeError):
                model_download.ensure_model(
                    self.path, url="https://example.test/m.pt", sha256=DIGEST)
        self.assertFalse(self.path.exists())

    def test_auto_download_env_opt_out(self):
        with mock.patch.dict(os.environ, {"AUTO_DOWNLOAD_MODEL": "false"}):
            self.assertFalse(model_download.auto_download_enabled())
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(model_download.auto_download_enabled())


if __name__ == "__main__":
    unittest.main()


class EnsureModelsTests(unittest.TestCase):
    def test_all_pipeline_models_pinned(self):
        self.assertEqual(set(model_download.MODELS),
                         {"yunet", "mobilefacenet", "enet_b2_7"})
        for _name, (_file, url, sha, size) in model_download.MODELS.items():
            self.assertTrue(url.startswith("https://"))
            self.assertEqual(len(sha), 64)
            self.assertGreater(size, 0)

    def test_ensure_models_downloads_each(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(model_download, "ensure_model",
                                  side_effect=lambda path, url, sha, size=None: path) as ensure:
            paths = model_download.ensure_models(Path(tmp))
        self.assertEqual(set(paths), set(model_download.MODELS))
        self.assertEqual(ensure.call_count, 3)


class StartupDownloadTests(unittest.TestCase):
    def test_startup_downloads_and_reports_ready(self):
        with mock.patch.object(model_download, "ensure_models", return_value={}), \
                mock.patch.dict(os.environ, {"AUTO_DOWNLOAD_MODEL": "true"}):
            status = model_download.download_models_at_startup()
        self.assertTrue(status["ready"])

    def test_startup_offline_never_raises(self):
        with mock.patch.object(model_download, "ensure_models",
                               side_effect=RuntimeError("offline")), \
                mock.patch.object(model_download, "missing_models",
                                  return_value=["yunet"]), \
                mock.patch.dict(os.environ, {"AUTO_DOWNLOAD_MODEL": "true"}):
            status = model_download.download_models_at_startup()
        self.assertFalse(status["ready"])
        self.assertEqual(status["missing"], ["yunet"])

    def test_startup_opt_out_reports_missing(self):
        with mock.patch.object(model_download, "ensure_models") as ensure, \
                mock.patch.object(model_download, "missing_models",
                                  return_value=["enet_b2_7"]), \
                mock.patch.dict(os.environ, {"AUTO_DOWNLOAD_MODEL": "false"}):
            status = model_download.download_models_at_startup()
        ensure.assert_not_called()
        self.assertFalse(status["ready"])
