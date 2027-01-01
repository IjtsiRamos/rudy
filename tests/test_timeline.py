import os, tempfile, unittest
from unittest import mock
os.environ.setdefault("DATABASE_URL", "sqlite:///" + tempfile.mktemp(suffix=".db"))
os.environ.setdefault("MEMORY_DIR", tempfile.mkdtemp())
os.environ.setdefault("AUTO_DOWNLOAD_MODEL", "false")
from app import agent, main
from app.detector import Detection
from app.timeline import ExpressionTimeline
from app.trigger import TriggerTracker

class TimelineTests(unittest.TestCase):
    def test_full_vector_metrics_and_csv(self):
        tl = ExpressionTimeline(window_seconds=120)
        for i in range(5):
            tl.add({"happy": .8, "neutral": .2}, now=i*.4)
        for i in range(5, 10):
            tl.add({"sad": .7, "neutral": .3}, now=i*.4)
        m = tl.metrics(now=3.6)
        self.assertEqual(m["current"], "sad")
        self.assertAlmostEqual(m["current_streak_seconds"], 1.6, places=1)
        self.assertGreater(m["per_mood"]["happy"]["duration_seconds"], 1.5)
        self.assertEqual(m["transition_count"], 1)
        self.assertIn("seconds_ago,angry,disgust,fear,happy,neutral,sad,surprise", tl.csv_table(now=3.6))
        snap = tl.snapshot(now=3.6)
        self.assertEqual(snap["expression"], "sad")
        self.assertAlmostEqual(sum(snap["probabilities"].values()), 1.0, places=3)

    def test_fast_trigger_speeds(self):
        for conf, latest in ((.9, 1.2), (.6, 1.6), (.52, 2.0)):
            t = TriggerTracker(); fired = None
            for i in range(15):
                if t.observe("happy", conf, now=i*.4,
                             probabilities={"happy": conf, "neutral": 1-conf}):
                    fired = i*.4; break
            self.assertIsNotNone(fired, conf)
            self.assertLessEqual(fired, latest + .01, conf)
            # no double text same episode
            self.assertFalse(t.observe("happy", conf, now=30,
                                       probabilities={"happy": conf}))

    def test_timeline_tool_and_prompt(self):
        tl = ExpressionTimeline(); tl.add({"happy": .9, "neutral": .1}, now=0)
        tools = agent.build_tools(None, 1, check_in=True, timeline=tl,
                                  moment=tl.snapshot(now=0))
        out = tools["get_expression_timeline"].invoke({})
        self.assertIn("Frozen trigger moment", out)
        self.assertIn("seconds_ago", out)
        self.assertIn("candidate, not a command", agent.RUDY_PERSONA)
        self.assertIn("get_expression_timeline", agent.RUDY_PERSONA)

    def test_continuous_checkin_is_async_moment(self):
        main._trackers.clear(); main._timelines.clear()
        det = Detection("happy", .95, [{"expression": "happy", "confidence": .95}],
                        True, [0,0,10,10], {"happy": .95, "neutral": .05})
        tracker = TriggerTracker(expressions={"happy"}, min_confidence=.5,
                                 min_seconds=0, score_threshold=0)
        import time as _t; tracker.observe("happy", .95, now=_t.monotonic(), probabilities={"happy": .95})
        with mock.patch.object(main.detector, "detect_detailed", return_value=det), \
             mock.patch.object(main, "tracker_for", return_value=tracker), \
             mock.patch.object(main.db, "record_mood_event"), \
             mock.patch.object(main._checkin_executor, "submit") as submit:
            result = main.process_image(b"x", user_id=3)
        self.assertTrue(result["triggered"])
        self.assertTrue(result["checkin_pending"])
        self.assertEqual(result["moment"]["expression"], "happy")
        self.assertIn("happy", result["probabilities"])
        submit.assert_called_once()

if __name__ == "__main__":
    unittest.main()
