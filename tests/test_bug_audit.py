import os, tempfile, time, unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///" + tempfile.mktemp(suffix=".db"))
os.environ.setdefault("MEMORY_DIR", tempfile.mkdtemp())
os.environ.setdefault("AUTO_DOWNLOAD_MODEL", "false")

from app import main, memory_files
from app.detector import Detection
from app.trigger import TriggerTracker, threshold


class BugAuditTests(unittest.TestCase):
    def test_invalid_threshold_env_falls_back(self):
        with mock.patch.dict(os.environ, {"EXPRESSION_THRESHOLD": "banana"}):
            self.assertEqual(threshold(), 0.5)
        with mock.patch.dict(os.environ, {"EXPRESSION_THRESHOLD": "7"}):
            self.assertEqual(threshold(), 1.0)

    def test_failed_checkin_does_not_503_or_consume_cooldown(self):
        detection = Detection("sad", 0.9, [{"expression": "sad", "confidence": 0.9}], True, [0,0,10,10])
        tracker = TriggerTracker(expressions={"sad"}, min_confidence=0.5,
                                 hold_seconds=0, cooldown_seconds=300)
        # prime hold
        tracker.observe("sad", 0.9, now=time.monotonic())
        with mock.patch.object(main.detector, "detect_detailed", return_value=detection), \
             mock.patch.object(main, "tracker_for", return_value=tracker), \
             mock.patch.object(main.agent, "run_agent", side_effect=RuntimeError("no key")), \
             mock.patch.object(main.db, "record_mood_event") as record, \
             mock.patch.object(main.db, "connect") as connect:
            connect.return_value.__enter__.return_value = object()
            result = main.process_image(b"x", user_id=1, manual=True)
        self.assertFalse(result["triggered"])
        self.assertIn("couldn't check in", result["notice"])
        self.assertIsNone(tracker._last_trigger_at)
        record.assert_called_once()
        self.assertFalse(record.call_args[0][4])

    def test_seed_adds_mood_skill_to_existing_workspace(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.dict(os.environ, {"MEMORY_DIR": tmp}):
            memory_files.remember(7, "likes tea")
            self.assertTrue(memory_files.seed_mood_workspace(7))
            self.assertIn("likes tea", memory_files.read_memory(7))
            self.assertTrue(memory_files.read_skill(7, "Responding to moods"))
            self.assertFalse(memory_files.seed_mood_workspace(7))

    def test_health_reports_models(self):
        from fastapi.testclient import TestClient
        with mock.patch.object(main.model_download, "missing_models", return_value=[]):
            client = TestClient(main.app, raise_server_exceptions=False)
            # no lifespan: status computed on demand
            r = client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["models"]["ready"])


if __name__ == "__main__":
    unittest.main()
