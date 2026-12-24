"""Comprehensive tests for GraphSHAP engine, async, Command routing, scorers, benchmarks, API, and CLI."""

from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

import pytest

from graphshap import (
    DictDAGAdapter,
    GraphProfiler,
    RunStore,
    composite_scorer,
    contains_scorer,
    create_app,
    diff_reports,
    exact_match_scorer,
    json_schema_scorer,
    main,
    run_fault_localization_benchmark,
)
from graphshap.demo import (
    build_demo_graph_v1,
    build_demo_graph_v2_pruned,
    demo_dataset,
    demo_scorer,
)


def test_exact_shapley_satisfies_efficiency_axiom_and_identifies_roles() -> None:
    app = build_demo_graph_v1()
    profiler = GraphProfiler(
        app=app,
        scorer=demo_scorer,
        graph_name="v1_exact",
        is_simulated=True,
        mode="exact",
        use_memo=True,
        max_replays=64,
    )
    report = profiler.run(demo_dataset())

    assert report.stats.method == "exact"
    assert report.stats.node_cache_hits > 0
    assert report.stats.estimated_tokens_saved > 0
    assert report.is_simulated is True
    assert len(report.coalition_scores) == 64

    phi_sum = sum(a.shapley_value for a in report.attributions)
    expected_gain = report.baseline_score - report.empty_coalition_score
    assert abs(phi_sum - expected_gain) < 1e-2

    by_node = report.node_map()
    assert by_node["market_researcher"].classification == "essential"
    assert by_node["skeptic"].classification == "essential"
    assert by_node["competitor_researcher"].classification == "prunable_on_sample"
    assert report.pruning_safe is False
    assert any("LOW_QUERY_COVERAGE" in w for w in report.coverage_warnings)
    assert by_node["noise_scraper"].classification == "harmful"
    assert by_node["noise_scraper"].shapley_value < 0


def test_context_slicer_pinpoints_poisoning_key_and_dead_weight() -> None:
    report = GraphProfiler(
        app=build_demo_graph_v1(),
        scorer=demo_scorer,
        max_replays=64,
    ).run(demo_dataset())

    merger_slices = {
        s.state_key: s for s in report.context_slices if s.target_node == "merger"
    }
    assert merger_slices["raw_forum_dump"].verdict == "context_poisoning"
    assert merger_slices["raw_forum_dump"].score_delta_when_removed > 0.2
    assert merger_slices["competitor_notes"].verdict == "dead_weight"
    assert merger_slices["evidence"].verdict == "essential"


def test_cage_cal_detects_cross_branch_interference() -> None:
    report = GraphProfiler(
        app=build_demo_graph_v1(),
        scorer=demo_scorer,
        max_replays=64,
    ).run(demo_dataset())

    merger_consensus = [c for c in report.consensus_findings if c.convergent_node == "merger"]
    assert len(merger_consensus) == 1
    assert merger_consensus[0].echo_or_interference_risk is True
    assert merger_consensus[0].synergy_score < 0


def test_monte_carlo_shapley_uses_budget_and_recovers_signs() -> None:
    report = GraphProfiler(
        app=build_demo_graph_v1(),
        scorer=demo_scorer,
        mode="monte_carlo",
        max_replays=20,
        seed=7,
    ).run(demo_dataset())

    assert report.stats.method == "monte_carlo"
    assert report.stats.permutations_evaluated >= 2
    by_node = report.node_map()
    assert by_node["noise_scraper"].shapley_value < 0
    assert by_node["market_researcher"].shapley_value > 0


def test_async_graph_and_real_aimessage_token_extraction() -> None:
    class AsyncState(TypedDict, total=False):
        prompt: str
        messages: list[Any]
        answer: str

    async def node_a(state: AsyncState) -> dict[str, Any]:
        msg = AIMessage(
            content="verified_answer",
            usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
        )
        return {"messages": [msg], "answer": "verified_answer"}

    async def node_b(state: AsyncState) -> dict[str, Any]:
        return {"answer": state.get("answer", "")}

    g = StateGraph(AsyncState)
    g.add_node("node_a", node_a)
    g.add_node("node_b", node_b)
    g.add_edge(START, "node_a")
    g.add_edge("node_a", "node_b")
    g.add_edge("node_b", END)

    scorer = exact_match_scorer(output_key="answer", expected_key="expected")
    report = asyncio.run(
        GraphProfiler(app=g.compile(), scorer=scorer, max_replays=16).arun(
            [{"prompt": "hi", "expected": "verified_answer"}]
        )
    )
    by_node = report.node_map()
    assert by_node["node_a"].avg_tokens == 150.0
    assert by_node["node_a"].avg_cost_usd > 0
    assert by_node["node_a"].classification == "essential"


def test_builtin_scorers() -> None:
    class OutputSchema(BaseModel):
        status: str

    s_exact = exact_match_scorer("ans")
    assert s_exact({"expected": "yes"}, {"ans": " YES "}) == 1.0

    s_contains = contains_scorer("text")
    assert s_contains(
        {"required_terms": ["reducer", "parallel"], "forbidden_terms": ["rumor"]},
        {"text": "Use a reducer for parallel writes."},
    ) == 1.0

    s_schema = json_schema_scorer("payload", OutputSchema)
    assert s_schema({}, {"payload": '{"status": "ok"}'}) == 1.0
    assert s_schema({}, {"payload": '{"bad": 1}'}) == 0.0

    s_comp = composite_scorer([(0.5, s_exact), (0.5, s_schema)])
    assert s_comp({"expected": "yes"}, {"ans": "yes", "payload": '{"status": "ok"}'}) == 1.0


def test_who_and_when_fault_localization_benchmark() -> None:
    summary = run_fault_localization_benchmark(max_replays=64)
    assert summary.total_scenarios == 4
    assert summary.shapley_top1_accuracy == 1.0
    assert summary.shapley_mrr == 1.0


def test_original_user_graph_is_not_mutated() -> None:
    original = build_demo_graph_v1()
    sample = demo_dataset()[0]
    before = original.invoke(sample)
    GraphProfiler(app=original, scorer=demo_scorer, max_replays=16).run([sample])
    assert original.invoke(sample) == before


def test_store_diff_markdown_and_fastapi_ui_endpoints(tmp_path) -> None:
    db_path = tmp_path / "runs.db"
    store = RunStore(db_path)

    r1 = GraphProfiler(build_demo_graph_v1(), demo_scorer, graph_name="v1", max_replays=64).run(
        demo_dataset()
    )
    r2 = GraphProfiler(
        build_demo_graph_v2_pruned(), demo_scorer, graph_name="v2_pruned", max_replays=64
    ).run(demo_dataset())

    store.save(r1)
    store.save(r2)

    d = diff_reports(r1, r2)
    assert d["score_delta"] > 0.2
    assert d["token_delta_pct"] < 0

    client = TestClient(create_app(db_path))
    resp_html = client.get("/")
    assert resp_html.status_code == 200
    assert "GraphSHAP" in resp_html.text

    resp_md = client.get(f"/api/runs/{r1.run_id}/markdown")
    assert resp_md.status_code == 200
    assert "## GraphSHAP Report:" in resp_md.text

    resp_diff = client.get(f"/api/diff/{r1.run_id}/{r2.run_id}")
    assert resp_diff.status_code == 200
    assert resp_diff.json()["score_delta"] == d["score_delta"]


def test_cli_demo_check_export_and_benchmark(tmp_path, capsys) -> None:
    db_path = tmp_path / "cli.db"
    assert main(["demo", "--with-pruned", "--db", str(db_path)]) == 0
    runs = RunStore(db_path).list_runs()
    assert len(runs) == 2

    pruned_id = next(r["run_id"] for r in runs if "pruned" in r["graph_name"])
    bloated_id = next(r["run_id"] for r in runs if "bloated" in r["graph_name"])

    # CI gate fails on bloated (has harmful node) and passes on pruned
    assert main(["check", bloated_id, "--max-harmful", "0", "--db", str(db_path)]) == 1
    assert main(["check", pruned_id, "--max-harmful", "0", "--min-score", "0.7", "--db", str(db_path)]) == 0

    md_path = tmp_path / "PR_REPORT.md"
    assert main(["export", pruned_id, "--out", str(md_path), "--db", str(db_path)]) == 0
    assert "startup_diligence_v2_pruned" in md_path.read_text(encoding="utf-8")

    assert main(["benchmark"]) == 0
    bench_out = capsys.readouterr().out
    assert "GraphSHAP Top-1: 100.0%" in bench_out


def test_dict_dag_adapter_sync_async_and_cycle_rejection() -> None:
    def fetch(state: dict[str, Any]) -> dict[str, Any]:
        return {"evidence": ["verified_fact"]}

    def noise(state: dict[str, Any]) -> dict[str, Any]:
        return {"bad_note": "POISON"}

    async def synth(state: dict[str, Any]) -> dict[str, Any]:
        ev = state.get("evidence", [])
        bad = state.get("bad_note", "")
        return {"out": f"{','.join(ev)}|{bad}"}

    def sync_synth(state: dict[str, Any]) -> dict[str, Any]:
        ev = state.get("evidence", [])
        bad = state.get("bad_note", "")
        return {"out": f"{','.join(ev)}|{bad}"}

    def score(_ex: dict[str, Any], out: dict[str, Any]) -> float:
        text = out.get("out", "")
        val = 1.0 if "verified_fact" in text else 0.0
        if "POISON" in text:
            val -= 0.6
        return max(0.0, val)

    sync_adapter = DictDAGAdapter(
        nodes={"fetch": fetch, "noise": noise, "synth": sync_synth},
        edges=[("fetch", "synth"), ("noise", "synth")],
        append_keys={"evidence"},
    )
    report = GraphProfiler(app=sync_adapter, scorer=score, max_replays=16).run([{"evidence": []}])
    by_node = report.node_map()
    assert by_node["fetch"].classification == "essential"
    assert by_node["noise"].classification == "harmful"

    async_adapter = DictDAGAdapter(
        nodes={"fetch": fetch, "noise": noise, "synth": synth},
        edges=[("fetch", "synth"), ("noise", "synth")],
        append_keys={"evidence"},
    )
    areport = asyncio.run(
        GraphProfiler(app=async_adapter, scorer=score, max_replays=16).arun([{"evidence": []}])
    )
    assert areport.node_map()["noise"].classification == "harmful"
    assert any(s.state_key == "bad_note" and s.verdict == "context_poisoning" for s in areport.context_slices)

    with pytest.raises(ValueError, match="cycle"):
        DictDAGAdapter(nodes={"a": fetch, "b": noise}, edges=[("a", "b"), ("b", "a")])

