# Agentic AI Assistant — Multi-Agent System with Tools

A **multi-agent AI framework** built from scratch in pure Python, implementing the architecture behind modern agentic systems (planner → tools → critic → revision), with full execution traces and safety guardrails.

## Architecture

```
Goal → Planner ──► Researcher (knowledge_search tool)
              ──► Analyst    (safe calculator tool, AST-based, no eval)
              ──► Writer     (synthesis with citations; optional real LLM)
              ──► Critic     (checks citations, numbers, completeness)
              ──► Revision loop until critique passes
```

- **Tool registry** with argument validation and guardrails that block dangerous requests
- **Shared memory** across agents and a **ReAct-style** execution loop with a step limit
- **Observability**: every agent action is logged in a trace
- **Optional LLM adapter**: set `OPENAI_API_KEY` and the Writer uses a real OpenAI-compatible LLM; without a key, a local synthesis engine runs so the project works anywhere with zero dependencies
- **Benchmark harness** with success criteria per task

## Results

Benchmark: **3/3 tasks passed (100% success rate)**, including a combined calculate-and-explain task.

```
PLAN
  - research: gather relevant knowledge
  - analyse: run calculations with the calculator tool
  - write: draft the answer from evidence
  - critique: check coverage, numbers and clarity
  - revise: fix critique points and finalise

TRACE
  [Researcher] knowledge_search: found 3 sources: agentic ai, career, machine learning
  [Analyst] calculator: 15 * 8 + 40 = 160
  [Critic] critique: no issues found
```

## How to run

No dependencies — Python 3.10+ only.

```bash
python main.py --goal "Calculate 15 * 8 + 40 and explain agentic ai"
python main.py --benchmark
OPENAI_API_KEY=... python main.py --goal "Explain RAG"   # optional LLM writer
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover safe calculation (including code-injection attempts), the full agent loop, guardrail blocking, and the benchmark.

## Concepts used

Agentic AI · planning · ReAct · tool use / function calling · multi-agent roles · memory · guardrails · critic/revision loops · tracing · LLM integration

## Future improvements

- Web search and code-execution tools
- Long-term vector memory
- Human-in-the-loop approval for sensitive actions

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
