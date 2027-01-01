import os
import tempfile
import unittest
from unittest.mock import patch

from app import db, memory_files
from app.trigger import TriggerTracker


def tracker(**kwargs):
    defaults = dict(
        expressions={"anger", "angry", "sad", "sadness", "fear", "disgust",
                     "surprise", "happy", "happiness"},
        min_confidence=0.6, hold_seconds=5, cooldown_seconds=300,
    )
    defaults.update(kwargs)
    return TriggerTracker(**defaults)


class TriggerTests(unittest.TestCase):
    def test_requires_hold_duration(self):
        t = tracker()
        self.assertFalse(t.observe("anger", 0.9, now=0))
        self.assertFalse(t.observe("anger", 0.9, now=3))
        self.assertFalse(t.observe("anger", 0.9, now=4.9))
        self.assertTrue(t.observe("anger", 0.9, now=5))

    def test_flicker_resets_hold(self):
        t = tracker()
        t.observe("anger", 0.9, now=0)
        t.observe("neutral", 0.9, now=4)  # break in the hold
        self.assertFalse(t.observe("anger", 0.9, now=5))
        self.assertFalse(t.observe("anger", 0.9, now=9))
        self.assertTrue(t.observe("anger", 0.9, now=10))

    def test_below_threshold_never_triggers(self):
        t = tracker()
        for now in range(0, 30):
            self.assertFalse(t.observe("anger", 0.59, now=now))

    def test_several_basic_expressions_trigger(self):
        for expression in ["anger", "sad", "fear", "disgust", "surprise", "happy"]:
            t = tracker()
            t.observe(expression, 0.9, now=0)
            self.assertTrue(t.observe(expression, 0.9, now=5), expression)

    def test_switching_expression_restarts_hold(self):
        t = tracker()
        t.observe("anger", 0.9, now=0)
        t.observe("sad", 0.9, now=4)
        self.assertFalse(t.observe("sad", 0.9, now=8))
        self.assertTrue(t.observe("sad", 0.9, now=9))

    def test_same_mood_never_double_texts(self):
        t = tracker()
        t.observe("anger", 0.9, now=0)
        self.assertTrue(t.observe("anger", 0.9, now=5))
        # Still angry a minute later, and long after the old cooldown:
        # same episode, no second check-in ever.
        for now in range(10, 1006, 5):  # continuous frames, still angry
            self.assertFalse(t.observe("anger", 0.9, now=now), now)
        # Alias is the same mood, not a change.
        self.assertFalse(t.observe("angry", 0.9, now=1010))
        self.assertFalse(t.observe("angry", 0.9, now=1015))

    def test_mood_change_asks_again(self):
        t = tracker()
        t.observe("happy", 0.9, now=0)
        self.assertTrue(t.observe("happy", 0.9, now=5))
        # Changed to a different sustained mood: asks about that one,
        # without waiting out any cooldown.
        t.observe("sad", 0.9, now=10)
        self.assertFalse(t.observe("sad", 0.9, now=14))
        self.assertTrue(t.observe("sad", 0.9, now=15))
        # And back to happy is another change.
        t.observe("happy", 0.9, now=20)
        self.assertTrue(t.observe("happy", 0.9, now=25))

    def test_sustained_neutral_resets_episode(self):
        t = tracker(episode_reset_seconds=30)
        t.observe("happy", 0.9, now=0)
        self.assertTrue(t.observe("happy", 0.9, now=5))
        # Brief neutral does not reset.
        t.observe("neutral", 0.9, now=10)
        self.assertFalse(t.observe("happy", 0.9, now=12))
        self.assertFalse(t.observe("happy", 0.9, now=17))
        # Sustained neutral (30s) clears the episode.
        for now in range(20, 51):
            self.assertFalse(t.observe("neutral", 0.9, now=now))
        t.observe("happy", 0.9, now=55)
        self.assertTrue(t.observe("happy", 0.9, now=60))

    def test_no_face_gap_resets_episode(self):
        t = tracker(episode_reset_seconds=30)
        t.observe("sad", 0.9, now=0)
        self.assertTrue(t.observe("sad", 0.9, now=5))
        for now in range(10, 41):
            self.assertFalse(t.observe_no_face(now=now))
        t.observe("sad", 0.9, now=45)
        self.assertTrue(t.observe("sad", 0.9, now=50))

    def test_manual_snapshot_immediate_but_no_double_text(self):
        t = tracker()
        self.assertTrue(t.manual("sad", 0.9, now=0))
        self.assertFalse(t.manual("sad", 0.9, now=10))
        self.assertFalse(t.manual("neutral", 0.9, now=20))
        self.assertFalse(t.manual("sadness", 0.9, now=25))  # same mood
        self.assertTrue(t.manual("happy", 0.9, now=30))     # changed mood


class SqliteDbTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            "DATABASE_URL": f"sqlite:///{self.tmp.name}/test.db",
        })
        self.env.start()
        db.initialize()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_mood_events_numbers_only_and_summary(self):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (%s, %s)",
                ("ijtsi", "hash"),
            )
            user_id = conn.execute(
                "SELECT id FROM users WHERE username = %s", ("ijtsi",)
            ).fetchone()["id"]
            db.record_mood_event(conn, user_id, "anger", 0.9, True)
            db.record_mood_event(conn, user_id, "neutral", 0.8, False)
            db.record_mood_event(conn, user_id, "anger", 0.85, False)
            rows = conn.execute(
                "SELECT expression, confidence, triggered FROM mood_events ORDER BY id"
            ).fetchall()
            summary = db.recent_mood_summary(conn, user_id)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["triggered"], 1)
        self.assertIn("anger x2", summary)
        self.assertIn("Past check-in triggers: anger", summary)


class MemoryFileTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"MEMORY_DIR": tmp}):
                self.assertEqual(memory_files.read_memory(7), "")
                memory_files.append_memory(7, "Check-in triggered by 'anger'.")
                memory_files.append_memory(7, "She said work was the cause.")
                text = memory_files.read_memory(7)
        self.assertIn("anger", text)
        self.assertIn("work was the cause", text)


if __name__ == "__main__":
    unittest.main()
