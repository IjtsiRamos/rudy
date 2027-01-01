"""Agent-owned memory/skills: files, tools, migration, progressive disclosure."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app import agent, db, memory_files


def call(tool_name, **args):
    return AIMessage(content="", tool_calls=[{"name": tool_name, "args": args, "id": f"id-{tool_name}"}])


class AgentMemoryFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"MEMORY_DIR": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_remember_dedupes_recall_and_forget(self):
        self.assertTrue(memory_files.remember(1, "Interview on Friday"))
        self.assertFalse(memory_files.remember(1, "Interview on Friday"))
        memory_files.remember(1, "Cats are Eli and Lilith")
        self.assertIn("Interview", memory_files.recall(1, "interview"))
        removed = memory_files.forget(1, "interview")
        self.assertEqual(len(removed), 1)
        self.assertNotIn("Interview", memory_files.read_memory(1))
        self.assertIn("Eli", memory_files.read_memory(1))
        # Other user's workspace is separate.
        self.assertEqual(memory_files.read_memory(2), "")

    def test_skill_index_is_progressive_disclosure(self):
        memory_files.learn_skill(
            1, "Tiny first step",
            "Use when she feels overwhelmed",
            "Offer one tiny concrete step with a visible finish line. SECRET-DETAIL",
        )
        index = memory_files.skill_index(1)
        self.assertEqual(index[0]["name"], "Tiny first step")
        context = memory_files.context_block(1)
        self.assertIn("Tiny first step", context)
        self.assertIn("overwhelmed", context)
        self.assertNotIn("SECRET-DETAIL", context)  # full text only on demand
        self.assertIn("SECRET-DETAIL", memory_files.read_skill(1, "Tiny first step"))
        self.assertEqual(memory_files.read_skill(1, "nope"), "")

    def test_legacy_single_file_migrates_into_workspace(self):
        legacy = Path(self.tmp.name) / "user-3.md"
        legacy.write_text("- [2027-01-01] old check-in note\n")
        self.assertIn("old check-in", memory_files.read_memory(3))
        self.assertFalse(legacy.exists())
        self.assertTrue((Path(self.tmp.name) / "user-3" / "MEMORY.md").exists())


class AgentMemoryToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            "DATABASE_URL": f"sqlite:///{self.tmp.name}/test.db",
            "MEMORY_DIR": self.tmp.name,
        })
        self.env.start()
        db.initialize()
        with db.connect() as conn:
            conn.execute("INSERT INTO users (username, password_hash) VALUES ('a', 'x')")

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def run_with(self, replies, **kwargs):
        actions = []
        with patch("app.agent.ChatOpenAI") as llm, db.connect() as conn:
            model = llm.return_value
            model.bind_tools.return_value.invoke.side_effect = replies
            reply = agent.run_agent(conn, 1, actions=actions, **kwargs)
        return reply, actions, model

    def test_learn_skill_then_read_it_next_turn(self):
        reply, actions, _ = self.run_with(
            [call("learn_skill", name="Tiny first step",
                  description="Use when overwhelmed",
                  instructions="One tiny step, visible finish line."),
             AIMessage(content="Got it, I'll do that.")],
            prompt="When I'm overwhelmed, give me one tiny step first.",
        )
        self.assertEqual(reply, "Got it, I'll do that.")
        self.assertTrue(any("Learned a skill" in a for a in actions))

        reply, _, model = self.run_with(
            [call("read_skill", name="Tiny first step"),
             AIMessage(content="One tiny step: open the doc.")],
            prompt="I'm overwhelmed",
        )
        self.assertIn("tiny step", reply)
        # Skill index was in context; full instructions arrived via tool.
        first_messages = model.bind_tools.return_value.invoke.call_args_list[0][0][0]
        self.assertIn("Tiny first step", str(first_messages[0].content))
        second_messages = model.bind_tools.return_value.invoke.call_args_list[1][0][0]
        self.assertTrue(any("visible finish line" in str(m.content)
                            for m in second_messages))

    def test_forget_tool_removes_memory(self):
        memory_files.remember(1, "Interview on Friday")
        reply, actions, _ = self.run_with(
            [call("forget", query="Interview"), AIMessage(content="Forgotten.")],
            prompt="Forget the interview thing",
        )
        self.assertEqual(reply, "Forgotten.")
        self.assertNotIn("Interview", memory_files.read_memory(1))
        self.assertTrue(any("Forgot" in a for a in actions))


if __name__ == "__main__":
    unittest.main()
