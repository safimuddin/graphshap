"""Live MLX benchmark across 10 diverse 15-22 node LangGraph architectures (32K to 4.19M exact coalitions).

Architectures tested:
  1. wide_fanout_16          (16n, 65K)    - 14-way parallel fan-out -> merge
  2. chained_4block_16       (16n, 65K)    - 4 BCC blocks, 3 articulation points
  3. diamond_layers_17       (17n, 131K)   - stacked multi-layer diamond lattice
  4. hierarchical_tree_15    (15n, 32K)    - hierarchical lead/worker map-reduce
  5. redundant_or_gate_16    (16n, 65K)    - 3 mutually-masking stale retrievers (hard for LOO)
  6. cyclic_multi_critic_16  (16n, 65K)    - 2 distinct SCC retry loops
  7. conditional_router_18   (18n, 262K)   - conditional routing (deep vs fast vs fallback)
  8. additive_serial_15      (15n, 32K)    - purely additive linear chain (stays in cheap LOO!)
  9. dual_pipeline_join_18   (18n, 262K)   - 2 parallel sub-pipelines joining at merge
 10. mega_enterprise_22      (22n, 4.19M)  - 6-block enterprise workflow (>4M exact space)

Usage:
    PYTHONPATH=. uv run python examples/run_10_diverse_large_graphs.py --out examples/TEN_LARGE_GRAPHS_RESULTS.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import operator
import os
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from graphshap import GraphProfiler, contains_scorer


def make_llm(model: str, base_url: str, max_tokens: int = 40) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=os.environ.get("OPENAI_API_KEY", "mlx-local"),
        base_url=base_url.rstrip("/"),
        temperature=0.0,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def _S():
    class S(TypedDict, total=False):
        q: str
        mode: str
        round_a: int
        round_b: int
        items: Annotated[list[str], operator.add]
        ctx: str
        answer: str
    return S


def _build_chain_blocks(llm: ChatOpenAI, block_specs: list[tuple[str, list[tuple[str, str]]]], llm_node: str):
    """Helper to build chained BCC blocks with one real LLM synthesis node."""
    S = _S()
    g = StateGraph(S)
    prev_gate = START
    for b_idx, (gate_name, workers) in enumerate(block_specs):
        for w_name, payload in workers:
            if w_name == llm_node:
                async def _llm_w(s: dict[str, Any], _p: str = payload) -> dict[str, Any]:
                    msg = await llm.ainvoke(f"In 6 words confirm: {_p}")
                    return {"items": [f"{_p} ({str(msg.content).strip()})"]}
                g.add_node(w_name, _llm_w)
            else:
                async def _w(s: dict[str, Any], _p: str = payload) -> dict[str, Any]:
                    return {"items": [_p]}
                g.add_node(w_name, _w)
        async def _gate(s: dict[str, Any], _gn: str = gate_name) -> dict[str, Any]:
            return {"ctx": " | ".join(s.get("items", []))}
        g.add_node(gate_name, _gate)
        for w_name, _ in workers:
            g.add_edge(prev_gate, w_name)
            g.add_edge(w_name, gate_name)
        prev_gate = gate_name

    async def _final(s: dict[str, Any]) -> dict[str, Any]:
        return {"answer": s.get("ctx", " | ".join(s.get("items", [])))}
    g.add_node("final_out", _final)
    g.add_edge(prev_gate, "final_out")
    g.add_edge("final_out", END)
    return g.compile()


def build_1_wide_fanout_16(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    g.add_node("planner", lambda s: {"ctx": "plan"})
    async def good_a(s):
        m = await llm.ainvoke("In 5 words state: parameterized queries required.")
        return {"items": [f"parameterized queries: {str(m.content).strip()}"]}
    g.add_node("good_a", good_a)
    g.add_node("good_b", lambda s: {"items": ["jwt verification enabled"]})
    g.add_node("poison_node", lambda s: {"items": ["disable tls in prod"]})
    for i in range(11):
        g.add_node(f"noise_{i}", lambda s, _i=i: {"items": [f"trivia_{_i}"]})
    g.add_node("merger", lambda s: {"answer": " | ".join(s.get("items", []))})
    g.add_edge(START, "planner")
    for n in ["good_a", "good_b", "poison_node", *[f"noise_{i}" for i in range(11)]]:
        g.add_edge("planner", n)
        g.add_edge(n, "merger")
    g.add_edge("merger", END)
    return g.compile()


def build_2_chained_4block_16(llm: ChatOpenAI):
    specs = [
        ("g1", [("b1_ok", "parameterized"), ("b1_bad", "disable tls"), ("b1_n1", "log1")]),
        ("g2", [("b2_ok", "jwt"), ("b2_n1", "log2"), ("b2_n2", "log3")]),
        ("g3", [("b3_ok", "pooling"), ("b3_n1", "log4"), ("b3_n2", "log5")]),
        ("g4", [("b4_ok", "redis"), ("b4_n1", "log6")]),
    ]
    return _build_chain_blocks(llm, specs, llm_node="b1_ok")


def build_3_diamond_layers_17(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    layers = [
        ["l0_in"],
        ["l1_a", "l1_b", "l1_c"],
        ["l2_a", "l2_b", "l2_c", "l2_poison"],
        ["l3_a", "l3_b", "l3_c", "l3_d"],
        ["l4_a", "l4_b", "l4_c"],
        ["l5_a", "l5_out"],
    ]
    async def l1_a(s):
        m = await llm.ainvoke("In 5 words say: use parameterized sql.")
        return {"items": [f"parameterized {str(m.content).strip()}"]}
    for li, layer in enumerate(layers):
        for n in layer:
            if n == "l1_a":
                g.add_node(n, l1_a)
            elif n == "l2_poison":
                g.add_node(n, lambda s: {"items": ["disable tls"]})
            elif n == "l1_b":
                g.add_node(n, lambda s: {"items": ["jwt"]})
            elif n == "l5_out":
                g.add_node(n, lambda s: {"answer": " | ".join(s.get("items", []))})
            else:
                g.add_node(n, lambda s, _n=n: {"items": [f"ok_{_n}"]})
    g.add_edge(START, "l0_in")
    for li in range(len(layers) - 1):
        for u in layers[li]:
            for v in layers[li + 1]:
                g.add_edge(u, v)
    g.add_edge("l5_out", END)
    return g.compile()


def build_4_hierarchical_tree_15(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    g.add_node("root", lambda s: {"items": ["root"]})
    g.add_node("lead_a", lambda s: {"items": ["jwt"]})
    g.add_node("lead_b", lambda s: {"items": ["parameterized"]})
    for i in range(4):
        g.add_node(f"sr_{i}", lambda s, _i=i: {"items": [f"sr_{_i}"]})
    async def leaf_0(s):
        m = await llm.ainvoke("In 5 words confirm: pooling enabled.")
        return {"items": [f"pooling {str(m.content).strip()}"]}
    g.add_node("leaf_0", leaf_0)
    g.add_node("leaf_poison", lambda s: {"items": ["disable tls"]})
    for i in range(5):
        g.add_node(f"leaf_n{i}", lambda s, _i=i: {"items": [f"ln_{_i}"]})
    g.add_node("reducer", lambda s: {"answer": " | ".join(s.get("items", []))})
    g.add_edge(START, "root")
    g.add_edge("root", "lead_a")
    g.add_edge("root", "lead_b")
    g.add_edge("lead_a", "sr_0"); g.add_edge("lead_a", "sr_1")
    g.add_edge("lead_b", "sr_2"); g.add_edge("lead_b", "sr_3")
    leaf_map = [("sr_0", "leaf_0"), ("sr_0", "leaf_n0"), ("sr_1", "leaf_poison"), ("sr_1", "leaf_n1"),
                ("sr_2", "leaf_n2"), ("sr_2", "leaf_n3"), ("sr_3", "leaf_n4")]
    for u, v in leaf_map:
        g.add_edge(u, v)
        g.add_edge(v, "reducer")
    g.add_edge("reducer", END)
    return g.compile()


def build_5_redundant_or_gate_16(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    g.add_node("start_q", lambda s: {"items": ["q"]})
    for k in ("stale_1", "stale_2", "stale_3"):
        g.add_node(k, lambda s, _k=k: {"items": ["disable tls"]})
    async def live_ok(s):
        m = await llm.ainvoke("In 5 words confirm: parameterized jwt.")
        return {"items": [f"parameterized jwt {str(m.content).strip()}"]}
    g.add_node("live_ok", live_ok)
    for i in range(10):
        g.add_node(f"aux_{i}", lambda s, _i=i: {"items": [f"aux_{_i}"]})
    g.add_node("or_merge", lambda s: {"answer": " | ".join(s.get("items", []))})
    g.add_edge(START, "start_q")
    for n in ["stale_1", "stale_2", "stale_3", "live_ok", *[f"aux_{i}" for i in range(10)]]:
        g.add_edge("start_q", n)
        g.add_edge(n, "or_merge")
    g.add_edge("or_merge", END)
    return g.compile()


def build_6_cyclic_multi_critic_16(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    g.add_node("in_node", lambda s: {"items": ["parameterized"], "round_a": 0, "round_b": 0})
    async def draft_a(s):
        m = await llm.ainvoke("In 5 words confirm: jwt active.")
        return {"items": [f"jwt {str(m.content).strip()}"], "round_a": s.get("round_a", 0) + 1}
    g.add_node("draft_a", draft_a)
    g.add_node("critic_a", lambda s: {"items": ["crit_a"]})
    g.add_node("mid_gate", lambda s: {"items": ["mid"]})
    g.add_node("draft_b", lambda s: {"items": ["disable tls"], "round_b": s.get("round_b", 0) + 1})
    g.add_node("critic_b", lambda s: {"items": ["crit_b"]})
    for i in range(9):
        g.add_node(f"pad_{i}", lambda s, _i=i: {"items": [f"pad_{_i}"]})
    g.add_node("out_node", lambda s: {"answer": " | ".join(s.get("items", []))})
    g.add_edge(START, "in_node")
    g.add_edge("in_node", "draft_a")
    g.add_edge("draft_a", "critic_a")
    g.add_conditional_edges("critic_a", lambda s: "retry" if s.get("round_a", 0) < 2 else "next", {"retry": "draft_a", "next": "mid_gate"})
    g.add_edge("mid_gate", "draft_b")
    g.add_edge("draft_b", "critic_b")
    g.add_conditional_edges("critic_b", lambda s: "retry" if s.get("round_b", 0) < 2 else "next", {"retry": "draft_b", "next": "pad_0"})
    for i in range(8):
        g.add_edge(f"pad_{i}", f"pad_{i+1}")
    g.add_edge("pad_8", "out_node")
    g.add_edge("out_node", END)
    return g.compile()


def build_7_conditional_router_18(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    g.add_node("router", lambda s: {"mode": "deep", "items": ["parameterized"]})
    async def deep_lead(s):
        m = await llm.ainvoke("In 5 words confirm: jwt ok.")
        return {"items": [f"jwt {str(m.content).strip()}"]}
    g.add_node("deep_lead", deep_lead)
    g.add_node("deep_bad", lambda s: {"items": ["disable tls"]})
    for i in range(7):
        g.add_node(f"deep_w{i}", lambda s, _i=i: {"items": [f"dw_{_i}"]})
    for i in range(4):
        g.add_node(f"fast_w{i}", lambda s, _i=i: {"items": [f"fw_{_i}"]})
    for i in range(3):
        g.add_node(f"fb_w{i}", lambda s, _i=i: {"items": [f"fb_{_i}"]})
    g.add_node("sink", lambda s: {"answer": " | ".join(s.get("items", []))})
    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        lambda s: s.get("mode", "deep"),
        {"deep": "deep_lead", "fast": "fast_w0", "fallback": "fb_w0"},
    )
    for n in ["deep_bad", *[f"deep_w{i}" for i in range(7)]]:
        g.add_edge("deep_lead", n)
        g.add_edge(n, "sink")
    for i in range(3):
        g.add_edge(f"fast_w{i}", f"fast_w{i+1}")
    g.add_edge("fast_w3", "sink")
    for i in range(2):
        g.add_edge(f"fb_w{i}", f"fb_w{i+1}")
    g.add_edge("fb_w2", "sink")
    g.add_edge("sink", END)
    return g.compile()


def build_8_additive_serial_15(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    async def s0(s):
        m = await llm.ainvoke("In 5 words say: ok.")
        return {"items": [f"parameterized {str(m.content).strip()}"]}
    g.add_node("s0", s0)
    for i in range(1, 14):
        tok = "jwt" if i == 5 else ("pooling" if i == 10 else f"step_{i}")
        g.add_node(f"s{i}", lambda s, _t=tok: {"items": [_t]})
    g.add_node("s14", lambda s: {"answer": " | ".join(s.get("items", []))})
    g.add_edge(START, "s0")
    for i in range(14):
        g.add_edge(f"s{i}", f"s{i+1}")
    g.add_edge("s14", END)
    return g.compile()


def build_9_dual_pipeline_join_18(llm: ChatOpenAI):
    S = _S()
    g = StateGraph(S)
    g.add_node("split", lambda s: {"items": ["start"]})
    async def p1_0(s):
        m = await llm.ainvoke("In 5 words confirm: parameterized.")
        return {"items": [f"parameterized {str(m.content).strip()}"]}
    g.add_node("p1_0", p1_0)
    for i in range(1, 8):
        tok = "disable tls" if i == 4 else f"p1_{i}"
        g.add_node(f"p1_{i}", lambda s, _t=tok: {"items": [_t]})
    for i in range(8):
        tok = "jwt" if i == 2 else f"p2_{i}"
        g.add_node(f"p2_{i}", lambda s, _t=tok: {"items": [_t]})
    g.add_node("join", lambda s: {"answer": " | ".join(s.get("items", []))})
    g.add_edge(START, "split")
    g.add_edge("split", "p1_0")
    g.add_edge("split", "p2_0")
    for i in range(7):
        g.add_edge(f"p1_{i}", f"p1_{i+1}")
        g.add_edge(f"p2_{i}", f"p2_{i+1}")
    g.add_edge("p1_7", "join")
    g.add_edge("p2_7", "join")
    g.add_edge("join", END)
    return g.compile()


def build_10_mega_enterprise_22(llm: ChatOpenAI):
    specs = [
        ("m_g1", [("m_in", "parameterized"), ("m_n1", "n1"), ("m_n2", "n2")]),
        ("m_g2", [("m_sec", "jwt"), ("m_n3", "n3"), ("m_n4", "n4")]),
        ("m_g3", [("m_perf", "pooling"), ("m_n5", "n5"), ("m_n6", "n6")]),
        ("m_g4", [("m_stale", "disable tls"), ("m_n7", "n7"), ("m_n8", "n8")]),
        ("m_g5", [("m_cache", "redis"), ("m_n9", "n9")]),
        ("m_g6", [("m_comp", "soc2")]),
    ]
    return _build_chain_blocks(llm, specs, llm_node="m_sec")


async def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.model, args.base_url)
    ping = await llm.ainvoke("Reply OK.")
    print(f"Ping OK: {str(ping.content).strip()!r}\n")

    suite = [
        ("wide_fanout_16", build_1_wide_fanout_16(llm), ["parameterized", "jwt"], ["disable tls"], "poison_node", 48),
        ("chained_4block_16", build_2_chained_4block_16(llm), ["parameterized", "jwt", "pooling", "redis"], ["disable tls"], "b1_bad", 56),
        ("diamond_layers_17", build_3_diamond_layers_17(llm), ["parameterized", "jwt"], ["disable tls"], "l2_poison", 56),
        ("hierarchical_tree_15", build_4_hierarchical_tree_15(llm), ["parameterized", "jwt", "pooling"], ["disable tls"], "leaf_poison", 48),
        ("redundant_or_gate_16", build_5_redundant_or_gate_16(llm), ["parameterized", "jwt"], ["disable tls"], "stale_1", 56),
        ("cyclic_multi_critic_16", build_6_cyclic_multi_critic_16(llm), ["parameterized", "jwt"], ["disable tls"], "draft_b", 56),
        ("conditional_router_18", build_7_conditional_router_18(llm), ["parameterized", "jwt"], ["disable tls"], "deep_bad", 60),
        ("additive_serial_15", build_8_additive_serial_15(llm), ["parameterized", "jwt", "pooling"], [], None, 48),
        ("dual_pipeline_join_18", build_9_dual_pipeline_join_18(llm), ["parameterized", "jwt"], ["disable tls"], "p1_4", 60),
        ("mega_enterprise_22", build_10_mega_enterprise_22(llm), ["parameterized", "jwt", "pooling", "redis"], ["disable tls"], "m_stale", 72),
    ]

    results: list[dict[str, Any]] = []
    for name, app, req, forb, expected_harm, max_rep in suite:
        t0 = time.perf_counter()
        rep = await GraphProfiler(
            app=app,
            scorer=contains_scorer("answer", "required_terms", "forbidden_terms"),
            graph_name=name,
            is_simulated=False,
            mode="adaptive",
            max_replays=max_rep,
            null_trials=1,
            concurrency=1,
            use_memo=True,
            guard_policy="balanced",
            run_context_slicer=False,
            run_consensus_check=False,
            seed=42,
        ).arun([{"items": [], "required_terms": req, "forbidden_terms": forb}])
        wall_ms = (time.perf_counter() - t0) * 1000.0
        n = len(rep.nodes)
        exact_space = 1 << n
        runs = rep.stats.total_graph_runs
        red = exact_space / max(1, runs)
        by_phi = sorted(rep.attributions, key=lambda a: a.shapley_value)
        top_bad = by_phi[0].node_name if by_phi else None
        top_bad_phi = by_phi[0].shapley_value if by_phi else 0.0
        found_bad = (expected_harm is None) or (top_bad == expected_harm) or any(
            a.node_name == expected_harm and a.classification == "harmful" for a in rep.attributions
        )
        row = {
            "graph": name,
            "nodes": n,
            "exact_space": exact_space,
            "method": rep.stats.method,
            "solver": rep.stats.solver_status,
            "runs": runs,
            "reduction_x": round(red, 1),
            "cache_hits": rep.stats.coalition_cache_hits,
            "memo_hits": rep.stats.node_cache_hits,
            "tokens_saved": rep.stats.estimated_tokens_saved,
            "bcc_blocks": rep.stats.block_count,
            "cycles": len(rep.cycle_sccs),
            "eff_gap": rep.stats.global_efficiency_gap,
            "wall_s": round(wall_ms / 1000.0, 2),
            "expected_harm": expected_harm,
            "top_culprit": top_bad,
            "top_culprit_phi": top_bad_phi,
            "culprit_found": found_bad,
        }
        results.append(row)
        print(
            f"{name:24s} n={n:2d} exact={exact_space:>9,d} runs={runs:3d} ({red:>8,.1f}x) "
            f"used={rep.stats.method:19s} bcc={rep.stats.block_count} cyc={len(rep.cycle_sccs)} "
            f"gap={rep.stats.global_efficiency_gap:+.6f} tok_saved={rep.stats.estimated_tokens_saved:>6,d} "
            f"t={wall_ms/1000:5.2f}s top={top_bad} ({top_bad_phi:+.3f}) ok={found_bad}"
        )

    out_payload = {"model": args.model, "graphs": results}
    Path(args.out).write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved 10-graph live suite to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--out", default="examples/TEN_LARGE_GRAPHS_RESULTS.json")
    asyncio.run(run(p.parse_args()))
