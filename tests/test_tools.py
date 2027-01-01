import base64
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import agent, db, main

FRAME = b"camera-frame-bytes-that-must-not-be-stored"


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"id-{name}"}])


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_file = Path(self.tmp.name) / "test.db"
        self.env = patch.dict(os.environ, {
            "DATABASE_URL": f"sqlite:///{self.db_file}",
            "MEMORY_DIR": self.tmp.name,
        })
        self.env.start()
        db.initialize()
        with db.connect() as conn:
            conn.execute("INSERT INTO users (username, password_hash) VALUES ('a', 'x')")
            conn.execute("INSERT INTO users (username, password_hash) VALUES ('b', 'x')")

    def tearDown(self):
        main.app.dependency_overrides.clear()
        self.env.stop()
        self.tmp.cleanup()

    def run_with(self, replies, **kwargs):
        actions = []
        with patch("app.agent.ChatOpenAI") as llm, db.connect() as conn:
            model = llm.return_value
            model.bind_tools.return_value.invoke.side_effect = replies
            reply = agent.run_agent(conn, 1, actions=actions, **kwargs)
        return reply, actions, model

    def count(self, table):
        with db.connect() as conn:
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_agent_can_glance_and_remember_without_storing_the_frame(self):
        with patch("app.agent.detector.detect", return_value=("happy", 0.9)) as detect:
            reply, actions, model = self.run_with(
                [call("check_expression"), call("remember", note="Interview on Friday"),
                 AIMessage(content="Good luck!")],
                prompt="How do I look? My interview is Friday.", frame=FRAME,
            )
        self.assertEqual(reply, "Good luck!")
        detect.assert_called_once_with(FRAME)
        self.assertEqual(len(actions), 2)
        seen = model.bind_tools.return_value.invoke.call_args[0][0]
        self.assertTrue(any("happy (90%)" in str(message.content) for message in seen))
        with db.connect() as conn:
            note = conn.execute("SELECT content FROM memories").fetchone()["content"]
        self.assertIn("Interview on Friday", note)
        stored = b"".join(path.read_bytes() for path in Path(self.tmp.name).iterdir())
        self.assertNotIn(FRAME, stored)

    def test_no_frame_means_no_classification(self):
        with patch("app.agent.detector.detect") as detect:
            _, actions, _ = self.run_with(
                [call("check_expression"), AIMessage(content="Camera is off.")], prompt="Look at me")
        detect.assert_not_called()
        self.assertEqual(actions, [])

    def test_check_in_can_stay_quiet(self):
        reply, _, _ = self.run_with([call("stay_quiet")], expression="sad")
        self.assertEqual(reply, "")
        self.assertEqual(self.count("messages"), 0)
        self.assertFalse((Path(self.tmp.name) / "user-1.md").exists())

    def test_tool_loop_ends_with_a_plain_answer(self):
        with patch("app.agent.ChatOpenAI") as llm, db.connect() as conn:
            model = llm.return_value
            model.bind_tools.return_value.invoke.return_value = call("check_expression")
            model.invoke.return_value = AIMessage(content="Done looking.")
            self.assertEqual(agent.run_agent(conn, 1, prompt="hi"), "Done looking.")
        self.assertEqual(model.bind_tools.return_value.invoke.call_count, agent.MAX_TOOL_ROUNDS)

    def test_chat_passes_decoded_frame_and_rejects_bad_data(self):
        main.app.dependency_overrides[main.authenticate] = lambda: 1
        client = TestClient(main.app)
        with patch("app.main.agent.run_agent", return_value="Hi") as run:
            ok = client.post("/api/chat", json={
                "content": "hey", "frame": base64.b64encode(FRAME).decode()})
            bad = client.post("/api/chat", json={"content": "hey", "frame": "not base64!"})
        self.assertEqual(ok.json(), {"response": "Hi", "actions": []})
        self.assertEqual(run.call_args.kwargs["frame"], FRAME)
        self.assertEqual(bad.status_code, 422)
        run.assert_called_once()

    def test_memories_can_only_be_deleted_by_their_owner(self):
        with db.connect() as conn:
            conn.execute("INSERT INTO memories (user_id, content) VALUES (1, 'likes tea')")
        main.app.dependency_overrides[main.authenticate] = lambda: 2
        client = TestClient(main.app)
        client.delete("/api/context/memories/1")
        self.assertEqual(self.count("memories"), 1)
        main.app.dependency_overrides[main.authenticate] = lambda: 1
        self.assertEqual(client.get("/api/context").json()["memories"][0]["content"], "likes tea")
        client.delete("/api/context/memories/1")
        self.assertEqual(self.count("memories"), 0)


if __name__ == "__main__":
    unittest.main()
