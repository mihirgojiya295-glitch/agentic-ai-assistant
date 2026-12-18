"""Agentic AI framework built from scratch.

Implements the architecture used by modern agent systems:
- a Planner that decomposes a goal into ordered tasks
- specialised agents (Researcher, Analyst, Writer, Critic)
- a Tool registry with input validation and guardrails
- short-term memory shared across agents
- a ReAct-style execution loop (reason -> act -> observe)
- a Critic that reviews the draft and triggers revision
- full execution traces for observability/debugging
- an optional OpenAI-compatible LLM adapter: set OPENAI_API_KEY and the
  Writer uses a real LLM; without a key a local reasoning engine is used,
  so the project runs anywhere with no dependencies.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import urllib.request
from dataclasses import dataclass, field

# ---------------------------------------------------------------- tools

KNOWLEDGE_BASE = {
    "machine learning": "Machine learning models learn patterns from data to "
                        "make predictions. Key ideas: training data, features, "
                        "loss functions, overfitting, and evaluation metrics.",
    "neural networks": "Neural networks are layers of neurons trained with "
                       "backpropagation and gradient descent. Transformers use "
                       "self-attention to model token relationships.",
    "rag": "Retrieval-augmented generation retrieves relevant document chunks "
           "and grounds the answer in those sources with citations, reducing "
           "hallucination.",
    "agentic ai": "Agentic AI systems plan steps, call tools, observe results, "
                  "and iterate toward a goal, often with planner, researcher, "
                  "writer, and critic roles.",
    "llm": "Large language models are transformers trained to predict the next "
           "token. Temperature controls generation randomness.",
    "career": "A strong AI portfolio shows clean code, tests, READMEs, honest "
              "metrics, and the ability to explain every project.",
}

BLOCKED_PATTERNS = [r"\bdelete\b.*\b(all|everything)\b", r"\bpassword\b",
                    r"\bapi[_ ]?key\b.*\b(send|share|print)\b"]


class ToolError(Exception):
    pass


def safe_calculator(expression: str) -> float:
    """Evaluate arithmetic safely via AST (no eval)."""
    operations = {ast.Add: operator.add, ast.Sub: operator.sub,
                  ast.Mult: operator.mul, ast.Div: operator.truediv,
                  ast.Pow: operator.pow, ast.USub: operator.neg,
                  ast.Mod: operator.mod}

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.operand))
        raise ToolError(f"Unsupported expression: {expression!r}")

    return evaluate(ast.parse(expression, mode="eval"))


def knowledge_search(query: str) -> list[dict]:
    query_tokens = set(re.findall(r"[a-z]+", query.lower()))
    results = []
    for topic, text in KNOWLEDGE_BASE.items():
        overlap = len(query_tokens & set(re.findall(r"[a-z]+", topic + " " + text.lower())))
        if overlap:
            results.append({"topic": topic, "text": text, "score": overlap})
    return sorted(results, key=lambda item: -item["score"])[:3]


def summarise(text: str, max_sentences: int = 2) -> str:
    sentences = [s.strip() for s in re.findall(r"[^.!?]+[.!?]", text)]
    if len(sentences) <= max_sentences:
        return text
    frequencies: dict[str, int] = {}
    for word in re.findall(r"[a-z]+", text.lower()):
        frequencies[word] = frequencies.get(word, 0) + 1
    scored = sorted(
        sentences,
        key=lambda s: -sum(frequencies.get(w, 0)
                           for w in re.findall(r"[a-z]+", s.lower())))
    chosen = [s for s in sentences if s in scored[:max_sentences]]
    return " ".join(chosen)


@dataclass
class Tool:
    name: str
    description: str
    function: object
    required_args: list[str]


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def call(self, name: str, **kwargs):
        if name not in self.tools:
            raise ToolError(f"Unknown tool: {name}")
        tool = self.tools[name]
        missing = [arg for arg in tool.required_args if arg not in kwargs]
        if missing:
            raise ToolError(f"Tool {name} missing arguments: {missing}")
        for value in kwargs.values():
            if isinstance(value, str):
                for pattern in BLOCKED_PATTERNS:
                    if re.search(pattern, value, flags=re.IGNORECASE):
                        raise ToolError("Guardrail blocked this tool call.")
        return tool.function(**kwargs)


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("calculator", "Evaluate arithmetic safely",
                           safe_calculator, ["expression"]))
    registry.register(Tool("knowledge_search", "Search the local knowledge base",
                           knowledge_search, ["query"]))
    registry.register(Tool("summarise", "Summarise text extractively",
                           summarise, ["text"]))
    return registry


# ---------------------------------------------------------------- agents

@dataclass
class TraceStep:
    agent: str
    action: str
    detail: str


@dataclass
class AgentState:
    goal: str
    plan: list[str] = field(default_factory=list)
    memory: dict = field(default_factory=dict)
    trace: list[TraceStep] = field(default_factory=list)
    draft: str = ""
    critique: list[str] = field(default_factory=list)

    def log(self, agent: str, action: str, detail: str) -> None:
        self.trace.append(TraceStep(agent, action, detail))


class PlannerAgent:
    def plan(self, state: AgentState) -> list[str]:
        goal = state.goal.lower()
        plan = ["research: gather relevant knowledge"]
        if re.search(r"\d+\s*[-+*/x]\s*\d+", goal) or "calculate" in goal:
            plan.append("analyse: run calculations with the calculator tool")
        plan += ["write: draft the answer from evidence",
                 "critique: check coverage, numbers and clarity",
                 "revise: fix critique points and finalise"]
        state.plan = plan
        state.log("Planner", "plan", " -> ".join(plan))
        return plan


class ResearcherAgent:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def run(self, state: AgentState) -> None:
        results = self.registry.call("knowledge_search", query=state.goal)
        state.memory["evidence"] = results
        state.log("Researcher", "knowledge_search",
                  f"found {len(results)} sources: "
                  + ", ".join(r["topic"] for r in results))


class AnalystAgent:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def run(self, state: AgentState) -> None:
        expressions = re.findall(r"\d+(?:\.\d+)?\s*[-+*/]\s*\d+(?:\.\d+)?"
                                 r"(?:\s*[-+*/]\s*\d+(?:\.\d+)?)*", state.goal)
        calculations = []
        for expression in expressions:
            value = self.registry.call("calculator", expression=expression)
            calculations.append(f"{expression.strip()} = {value:g}")
        state.memory["calculations"] = calculations
        state.log("Analyst", "calculator", "; ".join(calculations) or "no calculations")


class WriterAgent:
    """Uses a real LLM when OPENAI_API_KEY is set, else local synthesis."""

    def run(self, state: AgentState) -> None:
        evidence = state.memory.get("evidence", [])
        calculations = state.memory.get("calculations", [])
        if os.environ.get("OPENAI_API_KEY"):
            state.draft = self._llm_write(state.goal, evidence, calculations)
            state.log("Writer", "llm_write", "draft generated with LLM adapter")
            return
        paragraphs = [f"Goal: {state.goal}"]
        if evidence:
            paragraphs.append("Key findings:")
            paragraphs += [f"- {item['text']} (source: {item['topic']})"
                           for item in evidence]
        if calculations:
            paragraphs.append("Calculations: " + "; ".join(calculations))
        if not evidence and not calculations:
            paragraphs.append("No matching knowledge was found; more context "
                              "is needed to answer reliably.")
        paragraphs.append("Conclusion: the evidence above directly addresses "
                          "the goal, with sources cited for verification.")
        state.draft = "\n".join(paragraphs)
        state.log("Writer", "write", f"draft of {len(state.draft)} characters")

    @staticmethod
    def _llm_write(goal: str, evidence: list, calculations: list) -> str:
        context = "\n".join(item["text"] for item in evidence)
        payload = json.dumps({
            "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            "messages": [
                {"role": "system", "content": "Answer using only the evidence. Cite topics."},
                {"role": "user", "content": f"Goal: {goal}\nEvidence:\n{context}\n"
                                            f"Calculations: {calculations}"},
            ],
        }).encode()
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read())
        return data["choices"][0]["message"]["content"]


class CriticAgent:
    def run(self, state: AgentState) -> list[str]:
        issues = []
        if state.memory.get("evidence") and "source:" not in state.draft:
            issues.append("missing source citations")
        for calculation in state.memory.get("calculations", []):
            result = calculation.split("=")[-1].strip()
            if result not in state.draft:
                issues.append(f"calculation result {result} not in draft")
        if len(state.draft) < 120:
            issues.append("draft too short")
        state.critique = issues
        state.log("Critic", "critique", "; ".join(issues) or "no issues found")
        return issues


class AgentOrchestrator:
    """ReAct-style loop: plan -> act with tools -> observe -> critique -> revise."""

    def __init__(self, max_steps: int = 10):
        self.registry = default_registry()
        self.planner = PlannerAgent()
        self.researcher = ResearcherAgent(self.registry)
        self.analyst = AnalystAgent(self.registry)
        self.writer = WriterAgent()
        self.critic = CriticAgent()
        self.max_steps = max_steps

    def run(self, goal: str) -> AgentState:
        for pattern in BLOCKED_PATTERNS:
            if re.search(pattern, goal, flags=re.IGNORECASE):
                raise ToolError("Guardrail blocked this goal.")
        state = AgentState(goal=goal)
        self.planner.plan(state)
        steps = 0
        for task in state.plan:
            steps += 1
            if steps > self.max_steps:
                state.log("Orchestrator", "stop", "max steps reached")
                break
            if task.startswith("research"):
                self.researcher.run(state)
            elif task.startswith("analyse"):
                self.analyst.run(state)
            elif task.startswith("write"):
                self.writer.run(state)
            elif task.startswith("critique"):
                self.critic.run(state)
            elif task.startswith("revise"):
                if state.critique:
                    self.writer.run(state)  # regenerate with evidence/citations
                    self.critic.run(state)
                state.log("Orchestrator", "revise",
                          "final draft ready" if not state.critique
                          else f"remaining issues: {state.critique}")
        return state


BENCHMARK = [
    ("Explain how RAG reduces hallucination", ["rag", "source"]),
    ("Calculate 15 * 8 + 40 and explain agentic ai", ["160", "agent"]),
    ("How should a fresher build an AI career portfolio?", ["portfolio", "source"]),
]


def run_benchmark() -> dict:
    orchestrator = AgentOrchestrator()
    passed = 0
    for goal, keywords in BENCHMARK:
        state = orchestrator.run(goal)
        if all(keyword in state.draft.lower() for keyword in keywords) \
                and not state.critique:
            passed += 1
    return {"passed": passed, "total": len(BENCHMARK),
            "success_rate": round(passed / len(BENCHMARK), 3)}
