"""Learning-robot check-ins: username in prompt, one question per mood."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app import agent, db, memory_files


class LearningRobotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            "DATABASE_URL": f"sqlite:///{Path(self.tmp.name) / 'test.db'}",
            "MEMORY_DIR": self.tmp.name,
        })
        self.env.start()
        db.initialize()
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash) VALUES ('ixi', 'x')")

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def run_checkin(self):
        with patch("app.agent.ChatOpenAI") as llm, db.connect() as conn:
            model = llm.return_value
            model.bind_tools.return_value.invoke.return_value = AIMessage(
                content="Why is ixi happy? What is ixi doing?")
            reply = agent.run_agent(conn, 1, expression="happy")
            messages = model.bind_tools.return_value.invoke.call_args[0][0]
        return reply, messages

    def test_username_in_context_and_checkin_prompt(self):
        reply, messages = self.run_checkin()
        self.assertEqual(reply, "Why is ixi happy? What is ixi doing?")
        system = messages[0].content
        self.assertIn("username=ixi", system)
        self.assertIn("user_id=1", system)
        checkin = messages[-1].content
        self.assertIn("Why is ixi happy?", checkin)
        self.assertIn("What is ixi doing?", checkin)
        self.assertIn("new mood episode", checkin)
        self.assertIn("get_mood_guidance", checkin)

    def test_persona_is_learning_robot(self):
        self.assertIn("learning about human emotions", agent.RUDY_PERSONA)
        self.assertIn("Why is <username> happy?", agent.RUDY_PERSONA)
        self.assertIn("never the same question twice", agent.RUDY_PERSONA)
        self.assertIn("that is a lesson: call remember", agent.RUDY_PERSONA)

    def test_mood_guidance_learning_framing_all_moods(self):
        memory_files.seed_mood_workspace(1)
        for mood in ("angry", "sad", "fear", "disgust", "surprise", "happy"):
            text = memory_files.mood_guidance(1, mood)
            self.assertIn("<username>", text, mood)
            self.assertIn("learning", text.lower(), mood)
        self.assertIn("Why is <username> happy?",
                      memory_files.mood_guidance(1, "happy"))
        self.assertIn("one question per mood episode",
                      memory_files.mood_guidance(1, "sad").lower())

    def test_checkin_tools_include_remember_and_stay_quiet(self):
        with db.connect() as conn:
            tools = agent.build_tools(conn, 1, check_in=True)
        self.assertIn("remember", tools)
        self.assertIn("stay_quiet", tools)
        self.assertIn("get_mood_guidance", tools)


if __name__ == "__main__":
    unittest.main()
