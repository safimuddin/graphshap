"""3-second zero-API-key quickstart demonstrating GraphSHAP's safety guardrails.

Shows:
  - A mandatory `approval_gate` protected by dominator analysis + `protected_nodes`
  - An `audit_trail` state key protected by `protected_keys`
  - A `retry_hint` key flagged `unexercised_in_replay` (statically read by an unexecuted error route)
  - An `orphan_tag` key flagged `statically_dead` (never read anywhere)
  - A `dead_branch` node flagged `prunable` on a 10-query dataset (`pruning_safe=True`)

Run:
    uv run python examples/quickstart_demo.py
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from graphshap import GraphProfiler


class State(TypedDict, total=False):
    query: str
    draft: str
    approved: bool
    answer: str
    audit_trail: str
    orphan_tag: str
    retry_hint: str


def build_demo_graph():
    def draft_writer(s: State) -> dict[str, Any]:
        return {
            "draft": f"answer:{s.get('query', '')}",
            "audit_trail": "policy_check=v2",
            "orphan_tag": "legacy_v0",
            "retry_hint": "backoff=2s",
        }

    def approval_gate(s: State) -> dict[str, Any]:
        # Mandatory gate every run passes through before finalizing; does not change happy-path score
        return {"approved": True}

    def dead_branch(s: State) -> dict[str, Any]:
        # Burns state/work with zero effect on the scored output
        return {"orphan_tag": "still_unused"}

    def error_handler(s: State) -> dict[str, Any]:
        # Conditional fallback route never exercised on the happy-path dataset
        _ = s.get("retry_hint")
        return {"answer": "fallback"}

    def finalizer(s: State) -> dict[str, Any]:
        _ = (s.get("audit_trail"), s.get("orphan_tag"), s.get("retry_hint"))
        return {"answer": s.get("draft", "")}

    g = StateGraph(State)
    for name, fn in [
        ("draft_writer", draft_writer),
        ("approval_gate", approval_gate),
        ("dead_branch", dead_branch),
        ("error_handler", error_handler),
        ("finalizer", finalizer),
    ]:
        g.add_node(name, fn)

    g.set_entry_point("draft_writer")
    g.add_edge("draft_writer", "approval_gate")
    g.add_edge("approval_gate", "dead_branch")
    g.add_edge("approval_gate", "finalizer")
    g.add_conditional_edges(
        "approval_gate",
        lambda s: "ok" if s.get("approved", True) else "err",
        {"ok": "finalizer", "err": "error_handler"},
    )
    g.add_edge("dead_branch", END)
    g.add_edge("error_handler", END)
    g.add_edge("finalizer", END)
    return g.compile()


def main() -> None:
    app = build_demo_graph()
    dataset = [{"query": f"refund policy q{i}"} for i in range(10)]
    report = GraphProfiler(
        app=app,
        scorer=lambda ex, out: 1.0 if out.get("answer") == f"answer:{ex['query']}" else 0.0,
        graph_name="quickstart_approval_gate_demo",
        is_simulated=True,
        mode="exact",
        protected_nodes={"approval_gate"},
        protected_keys={"audit_trail"},
        static_key_readers={
            "draft": {"finalizer"},
            "retry_hint": {"error_handler"},
            # orphan_tag intentionally has zero static readers
        },
        run_context_slicer=True,
        run_consensus_check=False,
        min_pruning_queries=10,
    ).run(dataset)
    print(report.to_markdown())


if __name__ == "__main__":
    main()
