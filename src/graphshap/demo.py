"""Built-in real LangGraph showcase: Startup Due-Diligence Graph (v1 bloated vs v2 pruned)."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph


class DiligenceState(TypedDict, total=False):
    question: str
    pillars: list[str]
    evidence: Annotated[list[str], operator.add]
    competitor_notes: str
    raw_forum_dump: str
    skeptic_notes: str
    recommendation: str
    grounded_facts: list[str]
    hallucinated_claims: list[str]


def _planner(state: DiligenceState) -> dict[str, Any]:
    q = state.get("question", "")
    return {"pillars": [f"pain:{q[:24]}", "willingness_to_pay", "distribution"]}


def _market_researcher(state: DiligenceState) -> dict[str, Any]:
    pillars = state.get("pillars", [])
    if not pillars:
        return {"evidence": ["weak_unscoped_signal"]}
    return {
        "evidence": [
            "verified_wtp_49_mo",
            "verified_reconciliation_pain",
            "verified_shopify_app_channel",
        ]
    }


def _competitor_researcher(state: DiligenceState) -> dict[str, Any]:
    # Dead-weight node: writes verbose generic text that does not improve grounded accuracy
    _ = state.get("pillars", [])
    return {
        "competitor_notes": (
            "Generic competitor overview: there are several accounting tools in the market "
            "with various pricing tiers, dashboards, integrations, and onboarding flows. " * 6
        )
    }


def _noise_scraper(state: DiligenceState) -> dict[str, Any]:
    # Context-poisoning node: injects noisy, unverified forum rumors that mislead downstream merge
    _ = state.get("question", "")
    return {
        "raw_forum_dump": (
            "UNVERIFIED_RUMOR_FREE_SHOPIFY_NATIVE_BOOKKEEPING "
            "UNVERIFIED_RUMOR_ZERO_WTP_MERCHANTS "
            "noisy_thread_tangent_crypto_tax_2022 " * 8
        )
    }


def _skeptic(state: DiligenceState) -> dict[str, Any]:
    evidence = state.get("evidence", [])
    verified = [e for e in evidence if e.startswith("verified_")]
    if verified:
        return {"skeptic_notes": f"PASS: {len(verified)} verified claims confirmed."}
    return {"skeptic_notes": "WARN: missing primary evidence."}


def _merger(state: DiligenceState) -> dict[str, Any]:
    evidence = state.get("evidence", [])
    competitor_notes = state.get("competitor_notes", "")
    raw_forum_dump = state.get("raw_forum_dump", "")
    skeptic_notes = state.get("skeptic_notes", "")

    grounded: list[str] = [e for e in evidence if e.startswith("verified_")]
    if skeptic_notes.startswith("PASS:"):
        grounded.append("skeptic_verified")

    hallucinated: list[str] = []
    if "UNVERIFIED_RUMOR" in raw_forum_dump:
        hallucinated.extend(["rumor_native_free", "rumor_zero_wtp"])

    # Touch competitor_notes so IDG records that merger read it even though it adds no signal
    _note_len = len(competitor_notes)
    summary = (
        f"Recommendation ({len(grounded)} grounded, {len(hallucinated)} unverified, "
        f"comp_chars={_note_len})"
    )
    return {
        "recommendation": summary,
        "grounded_facts": grounded,
        "hallucinated_claims": hallucinated,
    }


def build_demo_graph_v1() -> CompiledStateGraph:
    """Build the 6-node Startup Due-Diligence LangGraph (contains prunable + poisoning nodes)."""
    g = StateGraph(DiligenceState)
    g.add_node("planner", _planner)
    g.add_node("market_researcher", _market_researcher)
    g.add_node("competitor_researcher", _competitor_researcher)
    g.add_node("noise_scraper", _noise_scraper)
    g.add_node("skeptic", _skeptic)
    g.add_node("merger", _merger)

    g.add_edge(START, "planner")
    g.add_edge("planner", "market_researcher")
    g.add_edge("planner", "competitor_researcher")
    g.add_edge("planner", "noise_scraper")
    g.add_edge("market_researcher", "skeptic")
    g.add_edge(["competitor_researcher", "noise_scraper", "skeptic"], "merger")
    g.add_edge("merger", END)
    return g.compile()


def build_demo_graph_v2_pruned() -> CompiledStateGraph:
    """Build the pruned 4-node graph after removing dead-weight & context-poisoning nodes."""
    g = StateGraph(DiligenceState)
    g.add_node("planner", _planner)
    g.add_node("market_researcher", _market_researcher)
    g.add_node("skeptic", _skeptic)
    g.add_node("merger", _merger)

    g.add_edge(START, "planner")
    g.add_edge("planner", "market_researcher")
    g.add_edge("market_researcher", "skeptic")
    g.add_edge("skeptic", "merger")
    g.add_edge("merger", END)
    return g.compile()


def demo_dataset() -> list[dict[str, Any]]:
    return [
        {"question": "Should we build an AI bookkeeping tool for Shopify merchants?", "evidence": []},
        {"question": "Should we build automated payout reconciliation for Stripe sellers?", "evidence": []},
        {"question": "Should we build tax-ready COGS tracking for DTC ecommerce brands?", "evidence": []},
    ]


def demo_scorer(_example: dict[str, Any], output: dict[str, Any]) -> float:
    """Groundedness scorer in [0.0, 1.0]: rewards verified facts, penalizes rumor contamination."""
    grounded = output.get("grounded_facts", [])
    hallucinated = output.get("hallucinated_claims", [])
    score = 0.20 * len(grounded) - 0.18 * len(hallucinated)
    return max(0.0, min(1.0, score))
