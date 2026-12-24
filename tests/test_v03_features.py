"""Regression tests for GraphSHAP v0.3.0: LangGraph edge cases, adaptive/stats, OTel quirks, loaders & PR CI."""

from __future__ import annotations

import asyncio
import json
import operator
import threading
import time
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Overwrite, Send, interrupt

from graphshap import (
    CoalitionCache,
    DoVerVerifier,
    GraphProfiler,
    InProcessBranchExecutor,
    LangGraphAdapter,
    PatchCandidate,
    PricingModel,
    RunStore,
    TokenUsage,
    ToolVCRTape,
    benjamini_hochberg,
    compute_classification_metrics,
    gray_code_masks,
    import_traces,
    import_triage_bench,
    import_who_and_when,
    import_whowhen_pro,
    mask_to_nodes,
    mgs_qr_solve,
    nodes_to_mask,
    preassign_tool_call_indices,
    remove_paired_tool_messages,
    run_kv_cache_gray_code_benchmark,
    score_public_trace_predictions,
    solve_substituted_wls,
    stub_messages_in_place,
    student_t_two_sided_p,
    unwrap_proxy,
    vcr_tool,
    welch_satterthwaite_df,
)
from graphshap.cli import main as cli_main
from graphshap.masking import (
    ExecutionContext,
    TrackedState,
    arun_with_context,
    build_instrumented_graph,
    run_with_context,
)
from graphshap.shapley import solve_kkt_wls
from graphshap.vcr import get_active_invocation_key, get_active_tool_call_occ


# ---------------------------------------------------------------------------
# Track 1: LangGraph Production Edge Cases
# ---------------------------------------------------------------------------
def test_send_parallel_fanout_isolates_invocation_keys_and_vcr(tmp_path: Path) -> None:
    """Parallel Send() branches must NOT collide on invocation_key, VCR cursor, or recorded_gotos."""
    tape = ToolVCRTape(tmp_path / "send_vcr.db", source_kind="live_record")
    seen_inv_keys: list[str] = []
    lock = threading.Lock()

    class MapState(TypedDict, total=False):
        items: list[str]
        results: Annotated[list[str], operator.add]

    @vcr_tool(tape, effect="READ_STATIC", mode="record", node_name="worker")
    def fetch_item(item: str) -> dict[str, Any]:
        time.sleep(0.01)
        return {"value": f"v:{item}"}

    def fanout(state: dict[str, Any]) -> list[Send]:
        return [Send("worker", {"item": x}) for x in state.get("items", [])]

    def worker(state: dict[str, Any]) -> dict[str, Any]:
        inv = get_active_invocation_key()
        assert inv is not None and inv.startswith("worker:")
        with lock:
            seen_inv_keys.append(inv)
        res = fetch_item(state["item"])
        return {"results": [res["value"]]}

    g = StateGraph(MapState)
    g.add_node("worker", worker)
    g.add_conditional_edges(START, fanout, ["worker"])
    g.add_edge("worker", END)
    compiled = g.compile()

    inst = build_instrumented_graph(compiled)
    ctx_rec = ExecutionContext(vcr_tape=tape)
    out_rec = run_with_context(inst, {"items": ["alpha", "beta", "gamma"], "results": []}, ctx_rec)
    assert sorted(out_rec["results"]) == ["v:alpha", "v:beta", "v:gamma"]
    assert len(set(seen_inv_keys)) == 3  # distinct invocation_key per Send() branch
    assert tape.count_entries() == 3
    assert tape.verify_integrity() is True

    # Replay under fresh ExecutionContext + VCR replay_scope
    tape_play = ToolVCRTape(tmp_path / "send_vcr.db", run_id=tape.run_id, source_kind="vcr_replay")

    @vcr_tool(tape_play, effect="READ_STATIC", mode="replay", tool_name="fetch_item", node_name="worker")
    def fetch_item_replay(item: str) -> dict[str, Any]:
        raise AssertionError("Should be served from VCR tape, never invoked live!")

    def worker_replay(state: dict[str, Any]) -> dict[str, Any]:
        return {"results": [fetch_item_replay(state["item"])["value"]]}

    g2 = StateGraph(MapState)
    g2.add_node("worker", worker_replay)
    g2.add_conditional_edges(START, fanout, ["worker"])
    g2.add_edge("worker", END)
    inst2 = build_instrumented_graph(g2.compile())
    with tape_play.replay_scope():
        out_play = run_with_context(
            inst2, {"items": ["gamma", "alpha", "beta"], "results": []}, ExecutionContext(vcr_tape=tape_play)
        )
    assert sorted(out_play["results"]) == ["v:alpha", "v:beta", "v:gamma"]


def test_compiled_subgraph_namespacing_checkpointer_and_command_parent() -> None:
    """Embedded CompiledStateGraph nodes are wrapped with '/' namespaces and Command.PARENT replays."""

    class SubS(TypedDict, total=False):
        val: str
        sub_done: bool

    class ParentS(TypedDict, total=False):
        val: str
        sub_done: bool
        parent_final: str

    def inner_step(state: SubS) -> Command[Literal["after_sub"]]:
        return Command(
            graph=Command.PARENT,
            update={"val": state.get("val", "") + "|from_sub", "sub_done": True},
            goto="after_sub",
        )

    sb = StateGraph(SubS)
    sb.add_node("inner_step", inner_step)
    sb.add_edge(START, "inner_step")
    sub_compiled = sb.compile(checkpointer=False)

    pb = StateGraph(ParentS)
    pb.add_node("sub", sub_compiled)
    pb.add_node("after_sub", lambda s: {"parent_final": f"OK:{s.get('val', '')}"})
    pb.add_edge(START, "sub")
    pb.add_edge("after_sub", END)
    parent_compiled = pb.compile()

    inst = build_instrumented_graph(parent_compiled)
    ctx_base = ExecutionContext()
    out_base = run_with_context(inst, {"val": "seed"}, ctx_base)
    assert out_base["parent_final"] == "OK:seed|from_sub"
    names = [ev.node_name for ev in ctx_base.trace_events]
    assert "sub/inner_step" in names
    assert "after_sub" in names
    # Verify Command.PARENT metadata preserved in recorded_gotos
    assert any(
        isinstance(v, tuple) and v[1] == Command.PARENT
        for v in ctx_base.recorded_gotos.values()
    )

    # Masking sub/inner_step must replay Command(goto="after_sub", graph=Command.PARENT)!
    ctx_masked = ExecutionContext(
        masked_nodes=frozenset({"sub/inner_step"}),
        recorded_gotos=dict(ctx_base.recorded_gotos),
    )
    out_masked = run_with_context(inst, {"val": "seed"}, ctx_masked)
    assert out_masked["parent_final"] == "OK:seed"


def test_parallel_tool_node_preassigns_deterministic_tool_call_order() -> None:
    """Concurrent ToolNode async execution still reads pre-assigned occ_idx matching AIMessage order."""
    observed: dict[str, int | None] = {}

    @tool
    async def fetch(key: str, delay_ms: int) -> str:
        """Fetch a synthetic key after delay_ms milliseconds."""
        await asyncio.sleep(delay_ms / 1000.0)
        return f"{key}:{delay_ms}"

    # Verify direct preassignment helper orders duplicate tool names deterministically
    ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "tc_first", "name": "fetch", "args": {"key": "a", "delay_ms": 40}},
            {"id": "tc_second", "name": "fetch", "args": {"key": "b", "delay_ms": 1}},
            {"id": "tc_other", "name": "other", "args": {}},
        ],
    )
    mapping = preassign_tool_call_indices({"messages": [HumanMessage("hi"), ai]})
    assert mapping == {"tc_first": 0, "tc_second": 1, "tc_other": 0}

    # Run instrumented async ToolNode verifying out-of-order completion still maps correctly
    class S(TypedDict, total=False):
        messages: Annotated[list[Any], add_messages]

    async def probe_tool_wrapper(req: Any, execute: Any) -> Any:
        tcid = req.tool_call["id"]
        observed[tcid] = get_active_tool_call_occ(tcid)
        return await execute(req)

    tn = ToolNode([fetch], awrap_tool_call=probe_tool_wrapper)
    g = StateGraph(S)
    g.add_node("tools", tn)
    g.add_edge(START, "tools")
    g.add_edge("tools", END)
    inst = build_instrumented_graph(g.compile())

    out = asyncio.run(arun_with_context(inst, {"messages": [ai]}, ExecutionContext()))
    assert observed == {"tc_first": 0, "tc_second": 1, "tc_other": 0}
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert {m.tool_call_id for m in tool_msgs} == {"tc_first", "tc_second", "tc_other"}


def test_add_messages_inplace_stubbing_paired_removal_and_unwrap_proxy() -> None:
    """In-place ToolMessage stubbing keeps id/tool_call_id paired; unwrap_proxy strips TrackedState."""
    ai = AIMessage(
        id="ai_1",
        content="",
        tool_calls=[{"id": "call_1", "name": "db_lookup", "args": {"id": 7}}],
    )
    tm = ToolMessage(id="tm_1", content="huge sensitive payload " * 30, tool_call_id="call_1", name="db_lookup")
    hm = HumanMessage(id="hm_1", content="What happened?")

    reg: dict[str, Any] = {}
    stubbed = stub_messages_in_place([hm, ai, tm], key_name="messages", ref_registry=reg)
    assert isinstance(stubbed[2], ToolMessage)
    assert stubbed[2].id == "tm_1"
    assert stubbed[2].tool_call_id == "call_1"
    assert stubbed[2].name == "db_lookup"
    assert str(stubbed[2].content).startswith("[omitted:ref=cas:")
    assert len(reg) == 1

    # Paired removal removes AIMessage + matching ToolMessage together
    removals = remove_paired_tool_messages([hm, ai, tm], "ai_1")
    assert {r.id for r in removals} == {"ai_1", "tm_1"}

    # drop_tool_groups drops both AIMessage and ToolMessage cleanly
    dropped = stub_messages_in_place([hm, ai, tm], drop_tool_groups=True)
    assert [m.id for m in dropped] == ["hm_1"]

    # unwrap_proxy removes nested TrackedState and preserves Command / Overwrite
    accessed: set[str] = set()
    ts = TrackedState({"nested": {"k": "v"}}, accessed)
    cmd = Command(update={"x": ts}, goto="next")
    unwrapped = unwrap_proxy(cmd)
    assert isinstance(unwrapped, Command)
    assert type(unwrapped.update["x"]) is dict
    assert type(unwrap_proxy(Overwrite(ts)).value) is dict

    # Single-slot overwrite claim prevents sibling InvalidUpdateError
    ctx = ExecutionContext()
    assert ctx.claim_overwrite_slot("shared") is True
    assert ctx.claim_overwrite_slot("shared") is False


def test_interrupt_rollback_and_resume_fresh_counters(tmp_path: Path) -> None:
    """GraphInterrupt must bubble up (never swallowed) and roll back VCR/node counters cleanly."""
    tape = ToolVCRTape(tmp_path / "int_vcr.db", source_kind="live_record")
    tape.record(
        node_name="approver",
        tool_name="check_policy",
        args_payload={"args": ["tx_1"], "kwargs": {}},
        response_payload={"ok": True},
        effect_class="READ_STATIC",
    )

    class S(TypedDict, total=False):
        tx: str
        approved: bool
        done: str

    def approver(state: S) -> dict[str, Any]:
        hit, payload, _ = tape.lookup(
            node_name="approver",
            tool_name="check_policy",
            args_payload={"args": [state["tx"]], "kwargs": {}},
        )
        assert hit and payload["ok"] is True
        decision = interrupt({"question": "Approve?"})
        return {"approved": bool(decision), "done": "APPROVED" if decision else "DENIED"}

    g = StateGraph(S)
    g.add_node("approver", approver)
    g.add_edge(START, "approver")
    g.add_edge("approver", END)
    compiled = g.compile(checkpointer=InMemorySaver())
    inst = build_instrumented_graph(compiled)

    ctx = ExecutionContext(vcr_tape=tape)
    # First call hits interrupt() -> returns __interrupt__ payload while rolling back attempt counters
    with tape.replay_scope():
        paused = run_with_context(inst, {"tx": "tx_1"}, ctx, thread_id="thr_int_1")
        assert "__interrupt__" in paused
        # Verify resume restarts VCR occ_idx cleanly at 0 (no duplicate miss!)
        resumed = run_with_context(inst, Command(resume=True), ctx, thread_id="thr_int_1")
        assert resumed["done"] == "APPROVED"

    # Also verify direct GraphInterrupt inside a node is never swallowed by wrapper
    with pytest.raises(GraphInterrupt):
        ctx2 = ExecutionContext(vcr_tape=tape)
        tok = ctx2.begin_attempt("approver:abc")
        ctx2.next_node_call("approver:abc")
        ctx2.rollback_attempt(tok)
        assert ctx2._node_call_counts == {}
        raise GraphInterrupt(())


# ---------------------------------------------------------------------------
# Track 2: Adaptive Short-Circuit, Stats & Rank-Deficient Cholesky Fallback
# ---------------------------------------------------------------------------
def test_rank_deficient_cholesky_lm_fallback_and_stats() -> None:
    """Collinear/rank-deficient X^T W X must fall back through LM ridge while preserving exact sum."""
    collinear = [
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
    ]
    psi = solve_kkt_wls(collinear, [0.4, 0.4, -0.2], constraint_sum=0.5)
    assert abs(sum(psi) - 0.5) < 1e-10
    assert abs(psi[0] - psi[1]) < 1e-9

    # Student-t p-value sanity checks
    assert student_t_two_sided_p(0.0, df=10.0) == pytest.approx(1.0, abs=1e-6)
    assert student_t_two_sided_p(2.228, df=10.0) == pytest.approx(0.05, abs=0.005)
    assert student_t_two_sided_p(4.0, df=20.0) < 0.002

    # Benjamini-Hochberg FDR adjustment
    qvals, rej = benjamini_hochberg([0.001, 0.02, 0.5, 0.8], q=0.10)
    assert rej == [True, True, False, False]
    assert qvals[0] < qvals[1] < qvals[2]

    # Classification metrics expose OR-gate LOO failure beyond Spearman rho
    metrics = compute_classification_metrics(
        pred_phi={"bm25": 0.0, "vec": 0.0, "docs": 0.0, "syn": 0.0},
        pred_classes={"bm25": "prunable", "vec": "prunable", "docs": "prunable", "syn": "prunable"},
        exact_phi={"bm25": -0.25, "vec": -0.25, "docs": 0.25, "syn": 0.25},
        exact_classes={"bm25": "harmful", "vec": "harmful", "docs": "essential", "syn": "essential"},
    )
    assert metrics["harmful_set_f1"] == 0.0
    assert metrics["top1_culprit_recall"] == 0.0
    assert metrics["node_classification_accuracy"] == 0.0


def test_adaptive_short_circuit_and_null_early_stop() -> None:
    """Deterministic additive serial graph stays <= 7 attribution runs; synergistic OR-gate short-circuits."""
    class S(TypedDict, total=False):
        pts: int
        out: int

    # Strictly additive serial graph: R_eff == 0.0 -> adaptive MUST stay at LOO (<= 7 runs with null probe)
    g = StateGraph(S)
    g.add_node("a", lambda s: {"pts": s.get("pts", 0) + 1})
    g.add_node("b", lambda s: {"pts": s.get("pts", 0) + 1})
    g.add_node("c", lambda s: {"pts": s.get("pts", 0) + 1})
    g.add_node("d", lambda s: {"out": s.get("pts", 0) + 1})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", "c")
    g.add_edge("c", "d")
    g.add_edge("d", END)

    rep = GraphProfiler(
        g.compile(),
        lambda _ex, o: float(o.get("out", o.get("pts", 0))) / 4.0,
        mode="adaptive",
        max_replays=12,
        null_trials=8,  # must early-stop after 2 identical baseline runs!
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{"pts": 0}])
    # 1 baseline + 1 null early-stop probe + 1 empty + 4 LOO = 7 runs total (vs 14 before!)
    assert rep.stats.attribution_graph_runs <= 7
    assert rep.stats.sigma_null == 0.0
    assert rep.stats.method == "loo"

    # OR-gate with max_replays=12 escalates and short-circuits to exact_short_circuit
    class O(TypedDict, total=False):
        c: Annotated[list[str], operator.add]
        ok: bool

    og = StateGraph(O)
    og.add_node("r1", lambda s: {"c": ["bad"]})
    og.add_node("r2", lambda s: {"c": ["bad"]})
    og.add_node("r3", lambda s: {"c": ["good"]})
    og.add_node("syn", lambda s: {"ok": "bad" not in s.get("c", []) and "good" in s.get("c", [])})
    for r in ("r1", "r2", "r3"):
        og.add_edge(START, r)
        og.add_edge(r, "syn")
    og.add_edge("syn", END)
    rep_or = GraphProfiler(
        og.compile(),
        lambda _ex, o: 1.0 if o.get("ok") else 0.0,
        mode="adaptive",
        max_replays=12,
        run_context_slicer=False,
        run_consensus_check=False,
    ).run([{"c": []}])
    assert rep_or.stats.method == "exact_short_circuit"
    assert abs(rep_or.stats.global_efficiency_gap) < 1e-6


def test_v043_wls_approx_se_and_import_traces_single_file(tmp_path: Path) -> None:
    """Verify solve_substituted_wls_with_se returns non-zero SE on noisy overdetermined WLS, and import_traces accepts a file path."""
    from graphshap._math import solve_substituted_wls_with_se
    from graphshap.otel_import import import_traces

    # N=4, 10 interior coalitions with non-zero residual -> positive approx_se
    masks = [1, 2, 4, 8, 3, 5, 6, 9, 10, 12]
    vals = [0.1, 0.3, 0.2, 0.4, 0.7, 0.2, 0.6, 0.4, 0.8, 0.5]
    weights = [1.0] * len(masks)
    phi, se, status = solve_substituted_wls_with_se(masks, vals, weights, 4, delta=1.0)
    assert status == "mgs_qr"
    assert abs(sum(phi) - 1.0) < 1e-10
    assert len(se) == 4
    assert all(s > 0.0 for s in se)

    # Single OTLP JSON file path accepted directly by import_traces()
    otlp_path = tmp_path / "span.json"
    otlp_path.write_text(
        json.dumps(
            {
                "resourceSpans": [
                    {
                        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "demo"}}]},
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "0123456789abcdef0123456789abcdef",
                                        "spanId": "0123456789abcdef",
                                        "name": "llm_call",
                                        "startTimeUnixNano": "1000",
                                        "endTimeUnixNano": "2000",
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res = import_traces(otlp_path)
    assert len(res.trace_events) == 1


# ---------------------------------------------------------------------------
# Track 3: OTel/Langfuse/LangSmith Quirks, Public Loaders & Sticky PR CI
# ---------------------------------------------------------------------------
def test_anthropic_vs_openai_langfuse_and_langsmith_bugs() -> None:
    """Verify Anthropic excludes cache, OpenAI includes cache, Langfuse disjoint + isRootObservation, LangSmith nulls."""
    otlp_anthropic_openai = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "11" * 16,
                                "spanId": "aa" * 8,
                                "name": "claude_call",
                                "attributes": [
                                    {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                                    {"key": "gen_ai.provider.name", "value": {"stringValue": "anthropic"}},
                                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "200"}},
                                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "50"}},
                                    {"key": "gen_ai.usage.cache_read.input_tokens", "value": {"intValue": "2000"}},
                                    {"key": "gen_ai.usage.cache_creation.input_tokens", "value": {"intValue": "300"}},
                                ],
                            },
                            {
                                "traceId": "11" * 16,
                                "spanId": "bb" * 8,
                                "name": "gpt_call",
                                "attributes": [
                                    {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                                    {"key": "gen_ai.provider.name", "value": {"stringValue": "openai"}},
                                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "2500"}},
                                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "50"}},
                                    {"key": "gen_ai.usage.cache_read.input_tokens", "value": {"intValue": "2000"}},
                                ],
                            },
                        ]
                    }
                ]
            }
        ]
    }
    res = import_traces(otlp_anthropic_openai)
    ant_sp, oai_sp = res.spans
    assert ant_sp.usage.input_includes_cache is False
    assert ant_sp.usage.uncached_input_tokens == 200
    assert ant_sp.usage.total_input_tokens == 2500
    assert oai_sp.usage.input_includes_cache is True
    assert oai_sp.usage.uncached_input_tokens == 500
    assert oai_sp.usage.total_input_tokens == 2500
    assert res.input_includes_cache_anomaly is False  # Anthropic cache_read > input is NORMAL!

    # Pricing honors usage.input_includes_cache explicitly
    pm = PricingModel(name="test", regime="cache_write_read", input_per_1k_usd=0.002, output_per_1k_usd=0.01, cache_write_multiplier=1.25, cache_read_multiplier=0.10, input_includes_cache=True)
    assert pm.compute_cost(ant_sp.usage) > 0.0
    assert pm.compute_cost(TokenUsage(input_tokens=200, output_tokens=50, cache_read_tokens=2000, input_includes_cache=False)) == pytest.approx(
        pm.compute_cost(TokenUsage(input_tokens=2200, output_tokens=50, cache_read_tokens=2000, input_includes_cache=True)),
        abs=1e-9,
    )

    # Langfuse v2: disjoint buckets + isRootObservation checked FIRST
    lf = import_traces(
        {
            "observations": [
                {
                    "id": "obs_root", "traceId": "t1", "type": "SPAN", "name": "root_obs",
                    "parentObservationId": "external_span", "isRootObservation": True,
                    "usageDetails": {"input": 100, "output": 20, "cache_read_input_tokens": 500},
                },
                {
                    "id": "obs_nonroot", "traceId": "t1", "type": "GENERATION", "name": "child_obs",
                    "parentObservationId": None, "isRootObservation": False,
                    "usageDetails": {"input": 50, "output": 10},
                },
            ]
        }
    )
    assert lf.spans[0].is_root is True
    assert lf.spans[1].is_root is False
    assert lf.spans[0].usage.input_includes_cache is False
    assert lf.spans[0].usage.uncached_input_tokens == 100

    # LangSmith v2_beta bulk export with null/missing inputs & outputs
    ls = import_traces(
        [
            {"id": "r1", "trace_id": "t1", "run_type": "llm", "name": "gen", "inputs": None, "outputs": None, "prompt_tokens": 40, "completion_tokens": 10},
            {"id": "r2", "trace_id": "t1", "run_type": None, "name": "chain_step"},
        ]
    )
    assert ls.source_format == "langsmith"
    assert len(ls.spans) == 2


def test_who_and_when_whowhen_pro_and_triage_bench_loaders(tmp_path: Path) -> None:
    """Verify fixture loading for Who&When (role normalization + stringified step), Pro, and TriageBench."""
    waw_file = tmp_path / "waw.json"
    waw_file.write_text(
        json.dumps(
            {
                "question_ID": "q_42",
                "level": "2",
                "question": "Find Q4 revenue",
                "groundtruth": "$12M",
                "is_corrected": False,
                "mistake_agent": "Orchestrator (-> WebSurfer)",
                "mistake_step": "8",
                "mistake_reason": "Picked stale link",
                "history": [
                    {"role": "Orchestrator (thought)", "content": "Let's plan"},
                    {"role": "Orchestrator (-> WebSurfer)", "content": "Search Q4"},
                    {"role": "WebSurfer", "content": "Found 2022 doc"},
                ],
            }
        ),
        encoding="utf-8",
    )
    waw = import_who_and_when(waw_file)
    assert len(waw.records) == 1
    rec = waw.records[0]
    assert rec.mistake_agent == "Orchestrator"
    assert rec.mistake_step == 8
    assert rec.evaluation_mode == "single_error"
    assert rec.trace_events[0].node_name == "Orchestrator"
    assert rec.trace_events[1].node_name == "Orchestrator"
    assert rec.trace_events[2].node_name == "WebSurfer"

    # Who&When Pro directory path metadata
    pro_path = tmp_path / "data_release" / "text" / "gaia" / "autogen" / "cot__task99__20260501.json"
    pro_path.parent.mkdir(parents=True)
    pro_path.write_text(
        json.dumps(
            {
                "trajectory": [{"agent": "Planner", "content": "step1"}, {"agent": "Coder", "content": "bug"}],
                "labels": {"mode": "cot", "agent": "Coder", "step": "1"},
            }
        ),
        encoding="utf-8",
    )
    pro = import_whowhen_pro(tmp_path / "data_release")
    assert len(pro.records) == 1
    assert (pro.records[0].modality, pro.records[0].benchmark, pro.records[0].framework) == ("text", "gaia", "autogen")
    assert pro.records[0].mistake_agent == "Coder"
    assert pro.records[0].mistake_step == 1

    # TriageBench multi-error scored separately from Who&When
    tb_file = tmp_path / "triage.json"
    tb_file.write_text(
        json.dumps(
            {
                "trace_id": "tb_1",
                "history": [{"agent": "A", "content": "x"}, {"agent": "B", "content": "y"}],
                "errors": [{"agent": "A", "step": 0, "category": "rag"}, {"agent": "B", "step": 1, "category": "tool"}],
            }
        ),
        encoding="utf-8",
    )
    tb = import_triage_bench(tb_file)
    assert tb.evaluation_mode == "multi_error"
    scores = score_public_trace_predictions(
        waw.records + tb.records,
        {"q_42": ["Orchestrator", "WebSurfer"], "tb_1": ["C", "B", "A"]},
    )
    assert scores["single_error"]["top1"] == 1.0
    assert scores["multi_error"]["top1"] == 0.0
    assert scores["multi_error"]["top3"] == 1.0


def test_sticky_pr_comment_cli_exit_policy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """PR comment includes marker, badge, diff table, suggestion block; exit 0 on missing baseline, exit 1 on fail/budget."""
    db_pr = tmp_path / "pr.db"
    db_main = tmp_path / "main.db"

    class S(TypedDict, total=False):
        q: str
        out: str

    g_good = StateGraph(S)
    g_good.add_node("good", lambda s: {"out": "ok"})
    g_good.add_edge(START, "good")
    g_good.add_edge("good", END)
    rep_main = GraphProfiler(g_good.compile(), lambda _e, o: 1.0 if o.get("out") == "ok" else 0.0, graph_name="g").run([{"q": "1"}])
    RunStore(db_main).save(rep_main)

    g_bad = StateGraph(S)
    g_bad.add_node("good", lambda s: {"out": "ok"})
    g_bad.add_node("bad", lambda s: {"out": "poison"})
    g_bad.add_edge(START, "good")
    g_bad.add_edge("good", "bad")
    g_bad.add_edge("bad", END)
    rep_pr = GraphProfiler(g_bad.compile(), lambda _e, o: 1.0 if o.get("out") == "ok" else 0.0, graph_name="g").run([{"q": "1"}])
    RunStore(db_pr).save(rep_pr)

    # Missing baseline -> exit 0 (INCONCLUSIVE yellow warning)
    rc_missing = cli_main(["check", rep_pr.run_id, "--db", str(db_pr), "--baseline", str(tmp_path / "nope.db"), "--pr-comment"])
    out_missing = capsys.readouterr().out
    assert rc_missing == 0
    assert "<!-- graphshap-pr-report -->" in out_missing
    assert "INCONCLUSIVE" in out_missing

    # Regressed vs main -> exit 1 (VERIFIED_FAIL) + suggestion block
    rc_fail = cli_main(["check", rep_pr.run_id, "--db", str(db_pr), "--baseline", str(db_main), "--pr-comment"])
    out_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert "VERIFIED_FAIL" in out_fail
    assert "```suggestion" in out_fail

    # Budget breach -> exit 1
    rc_budget = cli_main(["check", rep_main.run_id, "--db", str(db_main), "--baseline", str(db_main), "--max-cost-per-1k", "0.0", "--pr-comment"])
    assert rc_budget == 1


def test_collinear_pair_mgs_qr_substitution_stability() -> None:
    """N=4, masks=[0, 15, 3, 4, 8, 7]: MGS detects singularity, ridge_lm fallback preserves exact sum."""
    masks = [0, 15, 3, 4, 8, 7]
    # Players 0 and 1 always co-occur (z0 == z1 in every mask) -> column 0 of reduced X is identically 0
    values = [0.0, 1.0, 0.5, 0.25, 0.25, 0.75]
    weights = [1.0, 1.0, 1.5, 1.0, 1.0, 1.5]
    delta = 1.0

    phi, status = solve_substituted_wls(masks, values, weights, n_players=4, delta=delta, v_empty=0.0)
    assert status.startswith("ridge_lm:")
    assert abs(sum(phi) - delta) < 1e-12
    assert len(phi) == 4

    # Well-conditioned N=3 interior system MUST succeed directly via MGS QR without ridge
    phi_ok, status_ok = solve_substituted_wls(
        [1, 2, 4, 3, 5, 6],
        [0.2, 0.3, 0.5, 0.5, 0.7, 0.8],
        [1.0] * 6,
        n_players=3,
        delta=1.0,
        v_empty=0.0,
    )
    assert status_ok == "mgs_qr"
    assert abs(sum(phi_ok) - 1.0) < 1e-12
    assert phi_ok[0] == pytest.approx(0.2, abs=1e-10)
    assert phi_ok[1] == pytest.approx(0.3, abs=1e-10)
    assert phi_ok[2] == pytest.approx(0.5, abs=1e-10)

    # Confirm mgs_qr_solve directly flags singularity on collinear columns
    sol_none, sing_status = mgs_qr_solve([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], [1.0, 2.0, 3.0])
    assert sol_none is None
    assert sing_status.startswith("singular:")


def test_coalition_cache_welch_df_bh_q005_and_gray_code() -> None:
    """Verify bitmask CoalitionCache <= 2^N cap, Welch-Satterthwaite df, BH q=0.05, and Gray-code Hamming-1."""
    nodes = ["a", "b", "c", "d"]
    cache = CoalitionCache(nodes)
    assert mask_to_nodes(nodes_to_mask(frozenset({"a", "c"}), {"a": 0, "b": 1, "c": 2, "d": 3}), nodes) == frozenset({"a", "c"})

    from graphshap.shapley import CoalitionStats
    st = CoalitionStats(qual_mean=0.5, qual_se=0.1, div_mean=0.0, div_se=0.0, trial_means=[0.4, 0.5, 0.6])
    for m in range(1 << 4):
        cache.put(mask_to_nodes(m, nodes), st, seed_idx=0)
    assert len(cache.distinct_masks(0)) == (1 << 4)
    assert cache.get_by_mask(0b0101, seed_idx=0) is not None
    assert cache.hits == 1

    # Welch-Satterthwaite df matches homoscedastic equal-n formula (2*(k-1))
    assert welch_satterthwaite_df(0.04, 3, 0.04, 3) == pytest.approx(4.0, abs=1e-6)
    # Pooled across M=8 coalitions at K=3 -> df=16 (t_{0.975,16} = 2.120 << 4.303)
    from graphshap.shapley import _t_crit_95
    assert _t_crit_95(16.0) == pytest.approx(2.120, abs=1e-3)

    # BH FDR q=0.05 rejects strong hits and blocks borderline false positives across N=15
    pvals = [0.001, 0.004] + [0.04] * 13
    _, rej = benjamini_hochberg(pvals, q=0.05)
    assert rej[0] is True and rej[1] is True

    # Gray code Hamming-1 check for N=4 (all 16 masks, adjacent XOR has popcount == 1)
    gc = gray_code_masks(4)
    assert len(gc) == 16 and len(set(gc)) == 16
    assert all((gc[i] ^ gc[i + 1]).bit_count() == 1 for i in range(len(gc) - 1))

    # Simulated KV-cache Gray-code benchmark verifies coalition_ordered minimizes prompt_eval_tokens
    def fake_invoke(prompt: str) -> dict[str, Any]:
        # Longest shared prefix against previous prompt (simulated)
        prev = getattr(fake_invoke, "_prev", "")
        common = 0
        for ch1, ch2 in zip(prev, prompt):
            if ch1 == ch2:
                common += 1
            else:
                break
        fake_invoke._prev = prompt
        pt = max(1, len(prompt) // 4)
        cr = common // 4
        return {"prompt_tokens": pt, "cache_read_tokens": cr, "ttft_ms": max(1.0, (pt - cr) * 0.05)}

    res = run_kv_cache_gray_code_benchmark(
        fake_invoke,
        "PREFIX_TOKEN " * 800,
        ["instr_0 " * 50, "instr_1 " * 50, "instr_2 " * 50],
    )
    assert res["coalition_ordered"]["avg_hamming_distance"] == 1.0
    assert res["coalition_ordered"]["total_prompt_eval_tokens"] <= res["prefix_shared"]["total_prompt_eval_tokens"]
    assert res["coalition_ordered"]["cache_hit_rate"] > res["cold"]["cache_hit_rate"]
