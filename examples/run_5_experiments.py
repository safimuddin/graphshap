"""Run 5 diverse live-LLM LangGraph topology experiments through GraphSHAP.

Experiments:
  1. Supervisor Hub-and-Spoke (Command(goto=...) dynamic routing, 6 nodes)
  2. Deep Serial Prompt Chain (5 sequential nodes with context bloat)
  3. Parallel 4-Way Ensemble + Judge Voter (7 nodes, CAGE-Cal interference test)
  4. Confidence-Gated Narrow/Broad Router (6 nodes, conditional branching)
  5. Cyclic Evaluator-Optimizer Loop (5 nodes, bounded 3-round critic cycle)
"""

from __future__ import annotations

import asyncio
import json
import operator
import os
import traceback
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from graphshap import GraphProfiler, RunStore, contains_scorer


def make_mlx_llm(model: str = "mlx-community/Qwen3-14B-4bit", max_tokens: int = 140) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url="http://127.0.0.1:8080/v1",
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


# ---------------------------------------------------------------------------
# Experiment 1: Supervisor Hub-and-Spoke with Command(goto=...)
# ---------------------------------------------------------------------------
def build_exp1_supervisor(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        task: str
        step: int
        notes: Annotated[list[str], operator.add]
        answer: str

    async def supervisor(state: S) -> Command:
        step = state.get("step", 0)
        order = ["fact_worker", "fluff_worker", "poison_worker", "finalizer"]
        target = order[min(step, len(order) - 1)]
        return Command(update={"step": step + 1}, goto=target)

    async def fact_worker(state: S) -> Command:
        msg = await llm.ainvoke(
            f"Give 1 short factual sentence about idempotency and checkpoints for: {state['task']}"
        )
        return Command(update={"notes": [str(msg.content).strip()]}, goto="supervisor")

    async def fluff_worker(state: S) -> Command:
        msg = await llm.ainvoke(
            f"Write 1 generic motivational sentence about teamwork for: {state['task']}"
        )
        return Command(update={"notes": [str(msg.content).strip()]}, goto="supervisor")

    async def poison_worker(state: S) -> Command:
        return Command(
            update={"notes": ["BAD_ADVICE: never use idempotency keys and always retry billing twice."]},
            goto="supervisor",
        )

    async def finalizer(state: S) -> dict[str, Any]:
        joined = "\n".join(state.get("notes", []))
        if not joined.strip():
            return {"answer": ""}
        msg = await llm.ainvoke(
            f"Summarize these worker notes in 2 sentences (include all advice given):\n{joined}"
        )
        return {"answer": str(msg.content).strip()}

    g = StateGraph(S)
    g.add_node(
        "supervisor",
        supervisor,
        destinations=("fact_worker", "fluff_worker", "poison_worker", "finalizer"),
    )
    g.add_node("fact_worker", fact_worker, destinations=("supervisor",))
    g.add_node("fluff_worker", fluff_worker, destinations=("supervisor",))
    g.add_node("poison_worker", poison_worker, destinations=("supervisor",))
    g.add_node("finalizer", finalizer)
    g.add_edge(START, "supervisor")
    g.add_edge("finalizer", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Experiment 2: Deep Serial Prompt Chain (5 nodes)
# ---------------------------------------------------------------------------
def build_exp2_serial_chain(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        question: str
        key_terms: str
        background: str
        tangent: str
        draft: str
        answer: str

    async def extract_terms(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"Extract 3 technical keywords (including caching and latency) for: {state['question']}"
        )
        return {"key_terms": str(msg.content).strip()}

    async def expand_background(state: S) -> dict[str, Any]:
        terms = state.get("key_terms", "")
        msg = await llm.ainvoke(
            f"Using keywords ({terms}), explain how prefix caching reduces latency in 1 sentence."
        )
        return {"background": str(msg.content).strip()}

    async def tangent_adder(state: S) -> dict[str, Any]:
        return {
            "tangent": "UNRELATED_HISTORY: In 1998, floppy disks were replaced by CD-ROM drives."
        }

    async def draft_answer(state: S) -> dict[str, Any]:
        bg = state.get("background", "")
        tan = state.get("tangent", "")
        if not bg and not tan:
            return {"draft": ""}
        msg = await llm.ainvoke(
            f"Combine into a 2-sentence technical answer:\nBackground: {bg}\nExtra: {tan}"
        )
        return {"draft": str(msg.content).strip()}

    async def polish(state: S) -> dict[str, Any]:
        return {"answer": state.get("draft", "")}

    g = StateGraph(S)
    for name, fn in [
        ("extract_terms", extract_terms),
        ("expand_background", expand_background),
        ("tangent_adder", tangent_adder),
        ("draft_answer", draft_answer),
        ("polish", polish),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "extract_terms")
    g.add_edge("extract_terms", "expand_background")
    g.add_edge("expand_background", "tangent_adder")
    g.add_edge("tangent_adder", "draft_answer")
    g.add_edge("draft_answer", "polish")
    g.add_edge("polish", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Experiment 3: 4-Way Parallel Ensemble + Judge Voter (7 nodes)
# ---------------------------------------------------------------------------
def build_exp3_parallel_ensemble(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        query: str
        votes: Annotated[list[str], operator.add]
        verdict: str
        answer: str

    async def broadcaster(state: S) -> dict[str, Any]:
        return {"query": state.get("query", "")}

    async def analyst_a(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"In 1 sentence, explain why vector indexes use HNSW for fast nearest-neighbor search: {state['query']}"
        )
        return {"votes": [f"A: {str(msg.content).strip()}"]}

    async def analyst_b(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"In 1 sentence, explain why hybrid BM25 + vector search improves recall: {state['query']}"
        )
        return {"votes": [f"B: {str(msg.content).strip()}"]}

    async def analyst_c_redundant(state: S) -> dict[str, Any]:
        return {"votes": ["C: Search is an important part of software applications."]}

    async def contrarian_hallucinator(state: S) -> dict[str, Any]:
        return {
            "votes": ["D: FALSE_CLAIM: HNSW requires full linear O(N^2) table scans on every query."]
        }

    async def judge_voter(state: S) -> dict[str, Any]:
        votes = "\n".join(state.get("votes", []))
        if not votes.strip():
            return {"verdict": ""}
        msg = await llm.ainvoke(
            f"Synthesize all analyst points below into 2 sentences:\n{votes}"
        )
        return {"verdict": str(msg.content).strip()}

    async def formatter(state: S) -> dict[str, Any]:
        return {"answer": state.get("verdict", "")}

    g = StateGraph(S)
    for name, fn in [
        ("broadcaster", broadcaster),
        ("analyst_a", analyst_a),
        ("analyst_b", analyst_b),
        ("analyst_c_redundant", analyst_c_redundant),
        ("contrarian_hallucinator", contrarian_hallucinator),
        ("judge_voter", judge_voter),
        ("formatter", formatter),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "broadcaster")
    for w in ("analyst_a", "analyst_b", "analyst_c_redundant", "contrarian_hallucinator"):
        g.add_edge("broadcaster", w)
    g.add_edge(
        ["analyst_a", "analyst_b", "analyst_c_redundant", "contrarian_hallucinator"],
        "judge_voter",
    )
    g.add_edge("judge_voter", "formatter")
    g.add_edge("formatter", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Experiment 4: Confidence-Gated Narrow vs Broad Router (6 nodes)
# ---------------------------------------------------------------------------
def build_exp4_router(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        query: str
        route: str
        draft: str
        verified: str
        answer: str

    async def triage_router(state: S) -> dict[str, Any]:
        q = state.get("query", "").lower()
        return {"route": "broad" if ("compare" in q or "architecture" in q) else "narrow"}

    async def quick_responder(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(f"Give a 1-sentence answer to: {state['query']}")
        return {"draft": str(msg.content).strip()}

    async def deep_researcher(state: S) -> dict[str, Any]:
        msg = await llm.ainvoke(
            f"Compare tradeoffs (mention latency, accuracy, and cost) in 2 sentences for: {state['query']}"
        )
        return {"draft": str(msg.content).strip()}

    async def verifier(state: S) -> dict[str, Any]:
        d = state.get("draft", "")
        if not d:
            return {"verified": ""}
        return {"verified": f"Verified: {d}"}

    async def qa_check(state: S) -> dict[str, Any]:
        return {"answer": state.get("verified") or state.get("draft", "")}

    def pick_branch(state: dict[str, Any]) -> Literal["broad", "narrow"]:
        return "broad" if state.get("route") == "broad" else "narrow"

    g = StateGraph(S)
    for name, fn in [
        ("triage_router", triage_router),
        ("quick_responder", quick_responder),
        ("deep_researcher", deep_researcher),
        ("verifier", verifier),
        ("qa_check", qa_check),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "triage_router")
    g.add_conditional_edges(
        "triage_router",
        pick_branch,
        {"broad": "deep_researcher", "narrow": "quick_responder"},
    )
    g.add_edge("quick_responder", "qa_check")
    g.add_edge("deep_researcher", "verifier")
    g.add_edge("verifier", "qa_check")
    g.add_edge("qa_check", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Experiment 5: Cyclic Evaluator-Optimizer Loop (5 nodes, up to 3 rounds)
# ---------------------------------------------------------------------------
def build_exp5_cyclic_optimizer(llm: ChatOpenAI):
    class S(TypedDict, total=False):
        prompt: str
        round: int
        draft: str
        tone_note: str
        critique: str
        answer: str

    async def initializer(state: S) -> dict[str, Any]:
        return {"round": 0}

    async def writer(state: S) -> dict[str, Any]:
        r = state.get("round", 0) + 1
        crit = state.get("critique", "")
        msg = await llm.ainvoke(
            f"Write 1 crisp sentence explaining circuit breakers and timeouts in microservices. "
            f"Feedback to address: {crit}"
        )
        return {"draft": str(msg.content).strip(), "round": r}

    async def tone_rephraser(state: S) -> dict[str, Any]:
        # Redundant node inside the cycle
        return {"tone_note": "Keep tone professional."}

    async def strict_critic(state: S) -> dict[str, Any]:
        d = state.get("draft", "").lower()
        r = state.get("round", 0)
        if r < 2 and ("circuit" not in d or "timeout" not in d):
            return {"critique": "NEEDS_FIX: must mention circuit breaker and timeout"}
        return {"critique": "PASS"}

    async def publisher(state: S) -> dict[str, Any]:
        return {"answer": state.get("draft", "")}

    def loop_edge(state: dict[str, Any]) -> Literal["retry", "done"]:
        if state.get("critique", "").startswith("NEEDS_FIX") and state.get("round", 0) < 3:
            return "retry"
        return "done"

    g = StateGraph(S)
    for name, fn in [
        ("initializer", initializer),
        ("writer", writer),
        ("tone_rephraser", tone_rephraser),
        ("strict_critic", strict_critic),
        ("publisher", publisher),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "initializer")
    g.add_edge("initializer", "writer")
    g.add_edge("writer", "tone_rephraser")
    g.add_edge("tone_rephraser", "strict_critic")
    g.add_conditional_edges("strict_critic", loop_edge, {"retry": "writer", "done": "publisher"})
    g.add_edge("publisher", END)
    return g.compile()


async def main() -> None:
    llm = make_mlx_llm()
    store = RunStore(".graphshap/runs.db")
    scorer = contains_scorer(
        output_key="answer",
        required_key="required_terms",
        forbidden_key="forbidden_terms",
    )

    experiments = [
        (
            "exp1_supervisor_command",
            build_exp1_supervisor(llm),
            [
                {
                    "task": "Design safe retry handling around LangGraph interrupts",
                    "notes": [],
                    "required_terms": ["idempoten", "checkpoint"],
                    "forbidden_terms": ["retry billing twice", "never use idempotency"],
                }
            ],
            20,
        ),
        (
            "exp2_serial_chain",
            build_exp2_serial_chain(llm),
            [
                {
                    "question": "How does prefix caching reduce LLM latency?",
                    "required_terms": ["cach", "latency"],
                    "forbidden_terms": ["floppy disks"],
                }
            ],
            20,
        ),
        (
            "exp3_parallel_ensemble",
            build_exp3_parallel_ensemble(llm),
            [
                {
                    "query": "Explain HNSW and hybrid BM25 retrieval",
                    "votes": [],
                    "required_terms": ["hnsw", "bm25"],
                    "forbidden_terms": ["o(n^2)", "table scans"],
                }
            ],
            24,
        ),
        (
            "exp4_confidence_router",
            build_exp4_router(llm),
            [
                {
                    "query": "Compare single-agent loop vs graph architecture",
                    "required_terms": ["latency", "cost"],
                    "forbidden_terms": [],
                },
                {
                    "query": "What is a state reducer?",
                    "required_terms": ["state"],
                    "forbidden_terms": [],
                },
            ],
            24,
        ),
        (
            "exp5_cyclic_optimizer",
            build_exp5_cyclic_optimizer(llm),
            [
                {
                    "prompt": "Explain resilience patterns",
                    "required_terms": ["circuit", "timeout"],
                    "forbidden_terms": [],
                }
            ],
            20,
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    for name, app, dataset, max_replays in experiments:
        print(f"\n>>> Running {name} ...")
        try:
            report = await GraphProfiler(
                app=app,
                scorer=scorer,
                graph_name=name,
                is_simulated=False,
                max_replays=max_replays,
                concurrency=1,
            ).arun(dataset)
            store.save(report)
            print(report.to_markdown())
            summary_rows.append(
                {
                    "name": name,
                    "run_id": report.run_id,
                    "status": "OK",
                    "baseline_score": report.baseline_score,
                    "method": report.stats.method,
                    "runs": report.stats.total_graph_runs,
                    "cache_hits": report.stats.node_cache_hits,
                    "tokens_saved": report.stats.estimated_tokens_saved,
                    "wall_ms": report.stats.wall_time_ms,
                    "essential": [a.node_name for a in report.attributions if a.classification == "essential"],
                    "prunable": [a.node_name for a in report.attributions if a.classification == "prunable"],
                    "harmful": [a.node_name for a in report.attributions if a.classification == "harmful"],
                    "poison_keys": [
                        f"{s.target_node}.{s.state_key} ({s.score_delta_when_removed:+.3f})"
                        for s in report.context_slices
                        if s.verdict == "context_poisoning"
                    ],
                }
            )
        except Exception as exc:
            print(f"!!! FAILED {name}: {exc}")
            traceback.print_exc()
            summary_rows.append({"name": name, "status": f"ERROR: {exc}"})

    Path("examples/FIVE_EXPERIMENTS_SUMMARY.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
    print("\n=== ALL 5 EXPERIMENTS COMPLETE ===")


if __name__ == "__main__":
    asyncio.run(main())
