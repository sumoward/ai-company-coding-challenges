import os
import sys
import tempfile
import unittest

from agent import (
    AgentAction,
    MiniDevinAgent,
    StepRecord,
    WorkspaceSecurityError,
    WorkspaceTools,
)


class _DeterministicBugfixPolicy:
    """
    Deterministic policy simulating an LLM that:
    1. Lists workspace files
    2. Runs tests to see the failure
    3. Reads the buggy module
    4. Patches the bug
    5. Re-runs tests and finishes
    """

    def next_action(self, task: str, history: list[StepRecord]) -> AgentAction:
        step = len(history)
        if step == 0:
            return AgentAction("list_files", {}, "Inspect repository layout")
        if step == 1:
            return AgentAction(
                "run_command",
                {"cmd": [sys.executable, "-m", "unittest", "discover"]},
                "Reproduce failing tests",
            )
        if step == 2:
            return AgentAction("read_file", {"path": "calc.py"}, "Read buggy implementation")
        if step == 3:
            return AgentAction(
                "edit_file",
                {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
                "Fix add() operator bug",
            )
        if step == 4:
            return AgentAction(
                "run_command",
                {"cmd": [sys.executable, "-m", "unittest", "discover"]},
                "Verify fix passes tests",
            )
        return AgentAction("finish", {"summary": "Fixed add() in calc.py; all tests pass."})


class _PrematureFinishPolicy:
    """Tries to finish before fixing, then fixes after verification rejects it."""

    def next_action(self, task: str, history: list[StepRecord]) -> AgentAction:
        if len(history) == 0:
            return AgentAction("finish", {"summary": "Done early!"})
        if len(history) == 1:
            return AgentAction(
                "edit_file",
                {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
                "Actually fix the bug after verification failed",
            )
        return AgentAction("finish", {"summary": "Now truly fixed."})


class TestMiniDevinAgent(unittest.TestCase):
    def _create_buggy_repo(self, tmpdir: str) -> None:
        with open(os.path.join(tmpdir, "calc.py"), "w", encoding="utf-8") as fh:
            fh.write("def add(a, b):\n    return a - b\n")
        with open(os.path.join(tmpdir, "test_calc.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import unittest\n"
                "from calc import add\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n"
            )

    def test_end_to_end_bugfix_loop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_buggy_repo(tmpdir)
            tools = WorkspaceTools(tmpdir)
            agent = MiniDevinAgent(
                tools=tools,
                policy=_DeterministicBugfixPolicy(),
                verify_cmd=[sys.executable, "-m", "unittest", "discover"],
                max_steps=10,
            )
            result = agent.run("Fix the failing unit test in calc.py")
            self.assertTrue(result.success)
            self.assertIn("return a + b", tools.read_file("calc.py"))
            self.assertEqual(len(result.steps), 6)

    def test_verification_gate_blocks_premature_finish(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_buggy_repo(tmpdir)
            tools = WorkspaceTools(tmpdir)
            agent = MiniDevinAgent(
                tools=tools,
                policy=_PrematureFinishPolicy(),
                verify_cmd=[sys.executable, "-m", "unittest", "discover"],
                max_steps=5,
            )
            result = agent.run("Fix calc.py")
            self.assertTrue(result.success)
            self.assertEqual(len(result.steps), 3)
            self.assertIn("Verification failed", result.steps[0].observation["error"])

    def test_sandbox_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tools = WorkspaceTools(tmpdir)
            with self.assertRaises(WorkspaceSecurityError):
                tools.read_file("../etc/passwd")


if __name__ == "__main__":
    unittest.main()
