"""Example: Profiling a live Gemini-powered LangGraph with GraphSHAP.

Usage:
    export GEMINI_API_KEY="your_key"
    uv pip install langchain-google-genai
    uv run python examples/live_gemini_graph.py
"""

from __future__ import annotations

import os
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from graphshap import GraphProfiler, RunStore, contains_scorer


class ResearchState(TypedDict, total=False):
    question: str
    outline: str
    draft: str
    critique: str
    final_answer: str


def build_live_graph():
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.environ["GEMINI_API_KEY"],
        temperature=0.2,
    )

    def planner(state: ResearchState) -> dict[str, Any]:
        msg = llm.invoke(f"List 3 concise technical criteria to answer: {state['question']}")
        return {"outline": str(msg.content)}

    def writer(state: ResearchState) -> dict[str, Any]:
        msg = llm.invoke(
            f"Question: {state['question']}\nCriteria: {state.get('outline', '')}\nWrite a crisp 4-sentence answer."
        )
        return {"draft": str(msg.content)}

    def skeptic(state: ResearchState) -> dict[str, Any]:
        msg = llm.invoke(
            f"Identify any missing nuance or unsupported claim in this draft:\n{state.get('draft', '')}"
        )
        return {"critique": str(msg.content)}

    def editor(state: ResearchState) -> dict[str, Any]:
        msg = llm.invoke(
            f"Draft:\n{state.get('draft', '')}\nCritique:\n{state.get('critique', '')}\nProduce the final improved answer."
        )
        return {"final_answer": str(msg.content)}

    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("writer", writer)
    g.add_node("skeptic", skeptic)
    g.add_node("editor", editor)
    g.add_edge(START, "planner")
    g.add_edge("planner", "writer")
    g.add_edge("writer", "skeptic")
    g.add_edge("skeptic", "editor")
    g.add_edge("editor", END)
    return g.compile()


if __name__ == "__main__":
    dataset = [
        {
            "question": "When should you use a reducer in LangGraph?",
            "required_terms": ["parallel", "overwrite", "annotated"],
        },
        {
            "question": "Why do evaluator-optimizer loops need stopping rules?",
            "required_terms": ["repetition", "max", "converge"],
        },
    ]
    app = build_live_graph()
    scorer = contains_scorer(output_key="final_answer", required_key="required_terms")
    report = GraphProfiler(
        app=app,
        scorer=scorer,
        graph_name="live_gemini_research_graph",
        is_simulated=False,
        max_replays=16,
        trials=2,
    ).run(dataset)
    RunStore().save(report)
    print(report.to_markdown())
