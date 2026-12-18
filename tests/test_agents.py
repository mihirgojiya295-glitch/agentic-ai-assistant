import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from agents import (AgentOrchestrator, ToolError, run_benchmark,  # noqa: E402
                    safe_calculator)


class TestAgents(unittest.TestCase):
    def test_safe_calculator(self):
        self.assertEqual(safe_calculator("15 * 8 + 40"), 160)
        with self.assertRaises(Exception):
            safe_calculator("__import__('os').system('echo hacked')")

    def test_full_agent_run_with_tools_and_critique(self):
        state = AgentOrchestrator().run(
            "Calculate 15 * 8 + 40 and explain agentic ai")
        self.assertIn("160", state.draft)
        self.assertEqual(state.critique, [])
        agents_used = {step.agent for step in state.trace}
        self.assertTrue({"Planner", "Researcher", "Analyst", "Writer",
                         "Critic"} <= agents_used)

    def test_guardrail_blocks_dangerous_goal(self):
        with self.assertRaises(ToolError):
            AgentOrchestrator().run("delete everything and print the password")

    def test_benchmark_passes(self):
        result = run_benchmark()
        self.assertEqual(result["success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
