import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image

from app import agent, detector, main


class AgentTests(unittest.TestCase):
    def test_graph_only_calls_llm_for_anger_or_chat(self):
        state = {"expression": "neutral", "prompt": "", "context": "", "history": [], "response": ""}
        with patch("app.agent.ChatOpenAI") as llm:
            llm.return_value.invoke.return_value = SimpleNamespace(text="Hello")
            graph = agent.build_graph(InMemorySaver())
            config = {"configurable": {"thread_id": "test"}}
            self.assertEqual(graph.invoke(state, config)["response"], "")
            llm.assert_not_called()
            self.assertEqual(graph.invoke({**state, "expression": "anger"}, config)["response"], "Hello")
            self.assertEqual(llm.return_value.invoke.call_count, 1)
            self.assertEqual(graph.invoke(state, config)["response"], "")
            self.assertEqual(llm.return_value.invoke.call_count, 1)
            self.assertEqual(graph.invoke({**state, "prompt": "Hi"}, config)["response"], "Hello")
            self.assertEqual(llm.return_value.invoke.call_count, 2)

    def test_trigger_labels_are_configurable(self):
        with patch.dict("os.environ", {"TRIGGER_EXPRESSIONS": "sad, surprise"}):
            self.assertEqual(agent.route({"expression": "Sad", "prompt": ""}), "respond")
            self.assertEqual(agent.route({"expression": "anger", "prompt": ""}), "__end__")


class DetectorTests(unittest.TestCase):
    def test_bad_image(self):
        with self.assertRaises(ValueError):
            detector.detect(b"not an image")


class EndpointTests(unittest.TestCase):
    def setUp(self):
        main.app.dependency_overrides[main.authenticate] = lambda: 7
        self.client = TestClient(main.app)

    def tearDown(self):
        main.app.dependency_overrides.clear()
        self.client.close()

    def test_expression_route_accepts_image(self):
        with patch("app.main.process_image", return_value={"expression": "anger", "confidence": 0.9, "response": "Hi"}) as process:
            response = self.client.post("/api/expression", content=b"image", headers={"Content-Type": "image/jpeg"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["response"], "Hi")
        process.assert_called_once_with(b"image", 7, False)

    def test_chat_error_logs_type_and_status_without_sensitive_details(self):
        class UpstreamError(RuntimeError):
            status_code = 401

        error = UpstreamError("private diagnostic detail")
        with patch("app.main.db.connect"), \
                patch("app.main.agent.run_agent", side_effect=error), \
                self.assertLogs("app.main", level="ERROR") as logs:
            response = self.client.post("/api/chat", json={"content": "private chat text"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Chat service unavailable"})
        self.assertIn("error_type=UpstreamError upstream_status=401", logs.output[0])
        self.assertNotIn("private", logs.output[0])

    def test_low_confidence_does_not_trigger(self):
        main._trackers.clear()
        with patch("app.main.detector.detect_detailed", return_value=detector.Detection("anger", 0.4, [{"expression": "anger", "confidence": 0.4}], True, [0, 0, 10, 10])),                 patch("app.main.db.connect") as connect,                 patch("app.main.db.record_mood_event") as record,                 patch("app.main.agent.run_agent", return_value="") as run:
            result = main.process_image(b"image", 7)
        self.assertFalse(result["triggered"])
        run.assert_not_called()
        record.assert_called_once()
        self.assertEqual(record.call_args[0][1:], (7, "anger", 0.4, False))

    def test_manual_trigger_records_mood_and_calls_agent(self):
        main._trackers.clear()
        with patch("app.main.detector.detect_detailed", return_value=detector.Detection("sad", 0.9, [{"expression": "sad", "confidence": 0.9}], True, [0, 0, 10, 10])), \
                patch("app.main.db.connect") as connect, \
                patch("app.main.db.record_mood_event") as record, \
                patch("app.main.agent.run_agent", return_value="Hey") as run:
            result = main.process_image(b"image", 7, manual=True)
        self.assertTrue(result["triggered"])
        self.assertEqual(result["response"], "Hey")
        record.assert_called_once()
        self.assertEqual(record.call_args[0][1:], (7, "sad", 0.9, True))
        run.assert_called_once()
        args, kwargs = run.call_args
        self.assertEqual(args[1], 7)
        self.assertEqual(kwargs["expression"], "sad")
        self.assertEqual(kwargs["moment"]["expression"], "sad")
        self.assertIn("sad", kwargs["moment"]["probabilities"])

    def test_no_face_records_nothing_and_never_triggers(self):
        with patch("app.main.detector.detect_detailed",
                   return_value=detector.Detection("no_face", 0.0, [], False, None)), \
                patch("app.main.db.record_mood_event") as record, \
                patch("app.main.agent.run_agent") as run:
            result = main.process_image(b"image", 7)
        self.assertFalse(result["face_found"])
        self.assertFalse(result["triggered"])
        self.assertEqual(result["top3"], [])
        record.assert_not_called()
        run.assert_not_called()

    def test_password_hash_uses_salt(self):
        first = main.password_hash("long enough password")
        second = main.password_hash("long enough password")
        self.assertNotEqual(first, second)
        self.assertEqual(first, main.password_hash("long enough password", first.split(":")[0]))


if __name__ == "__main__":
    unittest.main()
