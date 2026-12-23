"""Real-World Case Study: Profiling LangGraph's Corrective RAG (CRAG) Workflow.

Supports live LLM providers or a simulated dry-run:
    # 1. Free local Apple Silicon MLX / Ollama server (OpenAI-compatible)
    uv run python examples/corrective_rag_case_study.py --provider local --base-url http://localhost:8080/v1 --model mlx-community/Qwen2.5-7B-Instruct-4bit

    # 2. Gemini API
    export GEMINI_API_KEY="your_key"
    uv pip install langchain-google-genai
    uv run python examples/corrective_rag_case_study.py --provider gemini

    # 3. OpenAI API
    export OPENAI_API_KEY="your_key"
    uv pip install langchain-openai
    uv run python examples/corrective_rag_case_study.py --provider openai

    # 4. Simulated dry-run (verifies graph wiring without an API key)
    uv run python examples/corrective_rag_case_study.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from graphshap import GraphProfiler, RunStore, contains_scorer


class CRAGState(TypedDict, total=False):
    question: str
    documents: list[str]
    filtered_docs: list[str]
    web_snippets: list[str]
    rewritten_query: str
    needs_web_search: bool
    generation: str
    final_answer: str


# Small local knowledge base for reproducible CRAG evaluation
CORPUS: dict[str, list[str]] = {
    "reducer": [
        "In LangGraph, Annotated[list, operator.add] defines a state reducer that merges parallel branch writes instead of overwriting them.",
        "Off-topic blog snippet: 10 best productivity timers for remote developers in 2026.",
    ],
    "checkpoint": [
        "LangGraph checkpoints snapshot graph state at each super-step, enabling fault recovery and interrupt() human-in-the-loop pause/resume.",
        "Off-topic forum rumor: checkpoints automatically delete your database tables on restart.",
    ],
    "shapley": [
        "Shapley values from cooperative game theory assign each player their average marginal contribution across all coalitions.",
        "Off-topic snippet: unrelated JavaScript bundler benchmark from 2021.",
    ],
}

WEB_FALLBACK: dict[str, str] = {
    "reducer": "Official LangGraph docs: reducers prevent silent last-writer-wins overwrites during parallel fan-in.",
    "checkpoint": "Official LangGraph docs: pair checkpoints with thread_id and idempotent side effects around interrupts.",
    "shapley": "Cooperative game theory: Shapley values satisfy efficiency, symmetry, and dummy-player axioms.",
}


def _topic_for(question: str) -> str:
    q = question.lower()
    if "reducer" in q or "parallel" in q:
        return "reducer"
    if "checkpoint" in q or "interrupt" in q:
        return "checkpoint"
    return "shapley"


def _make_llm(provider: str, model: str | None, base_url: str | None) -> Any:
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or "gemini-2.5-flash",
            google_api_key=os.environ["GEMINI_API_KEY"],
            temperature=0.1,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model or "gpt-4o-mini",
            api_key=os.environ["OPENAI_API_KEY"],
            temperature=0.1,
        )
    if provider == "local":
        from langchain_openai import ChatOpenAI

        url = (base_url or "http://127.0.0.1:8080/v1").rstrip("/")
        return ChatOpenAI(
            model=model or "mlx-community/Qwen3-14B-4bit",
            api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
            base_url=url,
            temperature=0.0,
            max_tokens=200,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    raise ValueError(f"Unsupported provider: {provider}")


def build_crag_graph(llm: Any | None = None):
    """Build LangGraph's Corrective RAG (CRAG) workflow (live LLM or simulated dry-run)."""

    async def retrieve(state: CRAGState) -> dict[str, Any]:
        topic = _topic_for(state.get("question", ""))
        return {"documents": list(CORPUS[topic])}

    async def grade_documents(state: CRAGState) -> dict[str, Any]:
        docs = state.get("documents", [])
        if llm is None:
            kept = [d for d in docs if not d.startswith("Off-topic")]
            return {"filtered_docs": kept, "needs_web_search": len(kept) < len(docs)}

        kept: list[str] = []
        for doc in docs:
            msg = await llm.ainvoke(
                f"Question: {state.get('question', '')}\nDocument: {doc}\n"
                "Is this document relevant? Answer ONLY 'yes' or 'no'."
            )
            if "yes" in str(msg.content).lower():
                kept.append(doc)
        return {"filtered_docs": kept, "needs_web_search": len(kept) < len(docs)}

    async def rewrite_query(state: CRAGState) -> dict[str, Any]:
        q = state.get("question", "")
        if llm is None:
            return {"rewritten_query": f"{q} official technical documentation"}
        msg = await llm.ainvoke(
            f"Rewrite this question into a concise technical search query:\n{q}"
        )
        return {"rewritten_query": str(msg.content).strip()}

    async def web_search(state: CRAGState) -> dict[str, Any]:
        topic = _topic_for(state.get("rewritten_query") or state.get("question", ""))
        return {"web_snippets": [WEB_FALLBACK[topic]]}

    async def generate(state: CRAGState) -> dict[str, Any]:
        docs = state.get("filtered_docs") or state.get("documents", [])
        web = state.get("web_snippets", [])
        context = "\n".join(docs + web)
        if llm is None:
            return {"generation": context}
        msg = await llm.ainvoke(
            f"Answer concisely using ONLY this context.\nContext:\n{context}\n\n"
            f"Question: {state.get('question', '')}"
        )
        return {"generation": str(msg.content).strip()}

    async def hallucination_check(state: CRAGState) -> dict[str, Any]:
        gen = state.get("generation", "")
        if llm is None:
            # Strip off-topic noise if it leaked into generation
            clean_lines = [ln for ln in gen.splitlines() if "Off-topic" not in ln]
            return {"final_answer": "\n".join(clean_lines)}
        if not gen.strip():
            return {"final_answer": ""}
        msg = await llm.ainvoke(
            f"Remove any off-topic or unsupported claims and return the clean final answer:\n{gen}"
        )
        return {"final_answer": str(msg.content).strip()}

    def decide_to_search(state: CRAGState) -> Literal["rewrite_query", "generate"]:
        return "rewrite_query" if state.get("needs_web_search") else "generate"

    g = StateGraph(CRAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("web_search", web_search)
    g.add_node("generate", generate)
    g.add_node("hallucination_check", hallucination_check)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents",
        decide_to_search,
        {"rewrite_query": "rewrite_query", "generate": "generate"},
    )
    g.add_edge("rewrite_query", "web_search")
    g.add_edge("web_search", "generate")
    g.add_edge("generate", "hallucination_check")
    g.add_edge("hallucination_check", END)
    return g.compile()


CRAG_EVAL_DATASET: list[dict[str, Any]] = [
    {
        "question": "How do reducers handle parallel writes in LangGraph?",
        "required_terms": ["reducer", "parallel", "overwrit"],
        "forbidden_terms": ["productivity timers"],
    },
    {
        "question": "How do LangGraph checkpoints support human-in-the-loop interrupts?",
        "required_terms": ["checkpoint", "interrupt", "state"],
        "forbidden_terms": ["delete your database"],
    },
    {
        "question": "What do Shapley values measure in cooperative game theory?",
        "required_terms": ["marginal", "coalition", "shapley"],
        "forbidden_terms": ["javascript bundler"],
    },
]


async def run_case_study(args: argparse.Namespace) -> None:
    is_sim = args.dry_run
    llm = None if is_sim else _make_llm(args.provider, args.model, args.base_url)
    app = build_crag_graph(llm=llm)

    scorer = contains_scorer(
        output_key="final_answer",
        required_key="required_terms",
        forbidden_key="forbidden_terms",
    )
    profiler = GraphProfiler(
        app=app,
        scorer=scorer,
        graph_name="corrective_rag_crag" + ("_dry_run" if is_sim else f"_{args.provider}"),
        is_simulated=is_sim,
        max_replays=args.max_replays,
        trials=args.trials,
        concurrency=args.concurrency,
        convergence_tol=0.02,
    )
    report = await profiler.arun(CRAG_EVAL_DATASET)
    RunStore(args.db).save(report)

    md = report.to_markdown()
    out_path = Path(args.out)
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved run {report.run_id} to {args.db} and Markdown report to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile LangGraph Corrective RAG with GraphSHAP.")
    parser.add_argument("--provider", choices=["gemini", "openai", "local"], default="local")
    parser.add_argument("--model", help="Model name for the selected provider.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="Base URL for --provider local (MLX/Ollama).")
    parser.add_argument("--dry-run", action="store_true", help="Run simulated dry-run without API calls.")
    parser.add_argument("--max-replays", type=int, default=32)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--db", default=".graphshap/runs.db")
    parser.add_argument("--out", default="examples/CRAG_CASE_STUDY.md")
    args = parser.parse_args()
    asyncio.run(run_case_study(args))


if __name__ == "__main__":
    main()
