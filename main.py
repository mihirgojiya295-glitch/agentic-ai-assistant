"""Agentic AI assistant CLI.

Examples:
    python main.py --goal "Calculate 15 * 8 + 40 and explain agentic ai"
    python main.py --benchmark
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from agents import AgentOrchestrator, run_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", type=str,
                        default="Explain how RAG reduces hallucination")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    if args.benchmark:
        print("Benchmark:", json.dumps(run_benchmark()))
        return

    state = AgentOrchestrator().run(args.goal)
    print("PLAN")
    for step in state.plan:
        print(f"  - {step}")
    print("\nTRACE")
    for step in state.trace:
        print(f"  [{step.agent}] {step.action}: {step.detail}")
    print("\nFINAL ANSWER")
    print(state.draft)


if __name__ == "__main__":
    main()
