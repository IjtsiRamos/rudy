"""Seeded ixi user, 3-char passwords, mood-guidance tool/skill seeding."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import agent, db, main, memory_files


class SeedAndPasswordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            "DATABASE_URL": f"sqlite:///{self.tmp.name}/test.db",
            "MEMORY_DIR": str(Path(self.tmp.name) / "memory"),
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_seeded_user_can_login_and_password_minimum_is_3(self):
        with TestClient(main.app) as client:  # lifespan seeds ixi/123
            login = client.post("/api/login",
                                json={"username": "ixi", "password": "123"})
            self.assertEqual(login.status_code, 200)
            # 3-char password registers fine; 2 chars is rejected.
            ok = client.post("/api/register",
                             json={"username": "abc", "password": "123"})
            self.assertEqual(ok.status_code, 200)
            short = client.post("/api/register",
                                json={"username": "abcd", "password": "12"})
            self.assertEqual(short.status_code, 422)

    def test_seed_is_idempotent_and_never_overwrites_workspace(self):
        with TestClient(main.app):
            pass
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT id FROM users WHERE username = 'ixi'").fetchall()
        self.assertEqual(len(rows), 1)
        user_id = rows[0]["id"]
        memory = memory_files.memory_path(user_id)
        skill = (memory_files.skills_dir(user_id)
                 / "responding-to-moods" / "SKILL.md")
        self.assertIn("get_mood_guidance", memory.read_text())
        self.assertIn("## Sad", skill.read_text())
        # Hand edits survive a re-seed; no duplicate user either.
        memory.write_text("- my own edit\n")
        skill.write_text(skill.read_text() + "\nMY EDIT\n")
        self.assertEqual(main.seed_default_user(), user_id)
        self.assertEqual(memory.read_text(), "- my own edit\n")
        self.assertIn("MY EDIT", skill.read_text())
        with db.connect() as conn:
            count = conn.execute(
                "SELECT COUNT(*) AS n FROM users WHERE username = 'ixi'"
            ).fetchone()["n"]
        self.assertEqual(count, 1)


class MoodGuidanceToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"MEMORY_DIR": self.tmp.name})
        self.env.start()
        memory_files.seed_mood_workspace(1)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_guidance_for_each_mood_and_aliases(self):
        for mood in ("angry", "sad", "fear", "disgust", "surprise",
                     "happy", "neutral"):
            text = memory_files.mood_guidance(1, mood)
            self.assertIn(mood.capitalize() + ":", text)
            self.assertIn("uncertain guess", text)  # general principles
        self.assertIn("Angry:", memory_files.mood_guidance(1, "anger"))
        self.assertIn("Happy:", memory_files.mood_guidance(1, "happiness"))
        self.assertIn("No specific guidance",
                      memory_files.mood_guidance(1, "confused"))

    def test_tool_available_on_check_in_and_prompt_instructs_use(self):
        tools = agent.build_tools(None, 1, check_in=True)
        self.assertIn("get_mood_guidance", tools)
        self.assertIn("stay_quiet", tools)
        out = tools["get_mood_guidance"].invoke({"expression": "sad"})
        self.assertIn("Sad:", out)
        chat_tools = agent.build_tools(None, 1)
        self.assertIn("get_mood_guidance", chat_tools)
        self.assertIn("get_mood_guidance", agent.RUDY_PERSONA)
        self.assertIn("without being asked", agent.RUDY_PERSONA)
        # Skill is discoverable in the index Rudy sees each turn.
        self.assertIn("Responding to moods", memory_files.context_block(1))


if __name__ == "__main__":
    unittest.main()
