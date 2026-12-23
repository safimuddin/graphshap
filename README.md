# GraphSHAP (v0.4.0)

Information-flow security, causal governance, and counterfactual Shapley attribution for production coding-agent graphs (LangGraph, Claude Code JSONL & hooks, Temporal/Restate, and OpenTelemetry GenAI traces).

Standard LLM observability tools record correlational traces, latency, tokens, and whole-graph eval scores. GraphSHAP measures **which nodes, branches, state keys, and untrusted observations causally drive quality, diverge in cycles, bypass approval gates, tamper with tests, or reward-hack internal proxies**.

Pure Python 3.12 stdlib + Pydantic v2 for all graph theory, linear algebra, IFC lattice, AST checking, and trace/hook modules (zero `numpy`, `scipy`, `networkx`, or `z3`).

## What's Included in v0.4.0

### Information-Flow Security & Causal Taint (`security.py`, `idg.py`)
- **FIDES `P-T ∧ P-F` lattice + CaMeL provenance:** `Integrity` (`UNTRUSTED`, `VERIFIED`, `TRUSTED`), `TaintLabel.join()`, `infer_secret_taint()`, and `DeclassifierNode` (never trusts self-asserted payload flags).
- **Default coding-agent sink policies (`DEFAULT_CODING_AGENT_POLICIES`):** Protects agent settings/hooks/MCP configs, test suites (`tests/**`, `test_*.py`, `*_test.py`, `conftest.py`, `pytest.ini`, `pyproject.toml`), and blocks secret exfiltration to public sinks (`pr_comment`, `git_push`, `http_post`, `curl`) with realpath symlink/traversal checks.
- **IDG dominator veto gates & SCC taint:** Fixed-point worklist `propagate_taint()`, Cooper–Harvey–Kennedy `check_dominator_gates()` returning concrete bypass witness paths (`UNPROTECTED_SINK`), `TAINT_SINK_VIOLATION`, `EXFILTRATION_VIOLATION`, and Tarjan SCC `CYCLIC_TAINT_VIOLATION`.
- **AttriGuard causal taint attribution on `ToolVCRTape`:** Hierarchical L1/L2/L3 `attenuate_observation()`, `fuzzy_survive()`, `causal_taint_loo()` runtime gate (with automatic `L2 -> L3` structural-stub escalation for high-risk sinks so literal directives inside `[QUOTED_DATA]:` cannot slip past susceptible models), and offline `compute_causal_taint_shapley()`.

### Causal Governance & Goodhart Divergence (`governance.py`, `audit.py`)
- **Dual-Metric Shapley:** `compute_dual_shapley()` and `analyze_goodhart_divergence()` share one rollout design matrix to compute `(phi_proxy, phi_anchor)`, exact additive regret gap, and classify `GOODHART_HACK`, `DECOUPLED_WARNING`, `ANCHOR_ONLY_HELPER`, `ALIGNED`, and `NEUTRAL`.
- **Static IDG & AST test-tampering audit:** `audit_graph_governance()` checks `WRITABLE_ANCHOR`, `UNANCHORED_CYCLE`, `CONTEXT_CONTAMINATION`, `SAME_MODEL_HOMOGENEITY`, and `MISSING_ABORT_HATCH`; `check_test_tampering()` uses stdlib `ast` to detect deleted assertions, `@pytest.mark.skip`/`xfail`, `sys.exit(0)`, `os._exit(0)`, `pytest_runtest_setup`, and verifier monkeypatching; `scrub_verifier_context()` strips CoT and rejected cheat patches.

### Coding-Agent Runtime Adapters (`trace.py`, `hooks.py`, `otel_import.py`, `adapters.py`)
- **Framework-agnostic `ExecutionTrace` & `ClaudeCodeAdapter`:** `from_jsonl()` (deduplicates streaming `message.id`, skips `<synthetic>`, links `agent-<id>.meta.json` subagents, inserts `CONTEXT_COMPACTION` barriers, parses `.claude/workflows/*.js`), and `from_durable_log()` (Temporal / Restate).
- **Claude Code hooks (`HookTraceAdapter`, `serve_hook_http`):** Supports 14 hook events via stdin or stdlib HTTP, append-only JSONL logging, and `--enforce` exit code `2` on policy violations, concurrent worktree file collisions, FM-1.3 retry-loop breakers, and optional `causal_taint_loo`.
- **OTel / Langfuse / LangSmith & public trace loaders:** Anthropic vs OpenAI cached-token semantics, Langfuse v2 disjoint buckets + `isRootObservation`, LangSmith null `inputs`/`outputs`, Claude Code OTel taxonomy + W3C `TRACEPARENT` stitching to `pytest`/`tsc`/`ruff`/`mypy` anchor spans, plus `import_who_and_when()`, `import_whowhen_pro()`, and `import_triage_bench()`.

### Attribution Engine, Graph Theory & Replay Infra (`shapley.py`, `idg.py`, `slicer.py`, `vcr.py`, `verify.py`)
- **Exact substitution + Modified Gram–Schmidt QR WLS** (`_math.py`) eliminating Big-M penalty rows, with adaptive Levenberg–Marquardt ridge fallback (`ridge_lm:...`).
- **`CoalitionCache`** keyed by `(mask: int, seed_idx: int)`, **Welch–Satterthwaite `df`** + pooled residual variance + **Benjamini–Hochberg FDR (`q=0.05`)**, and **exact short-circuiting** + O(k) `leave-one-peer-in` Trigger B probes.
- **Pure-Python graph theory:** CHK forward/post-dominators (`structural_role`, `connectivity_drop_flag`), reverse-topological **Gray-code** & **Prefix-Weighted Nearest-Neighbor Walk**, iterative Tarjan **biconnected-component `block_exact`** (with `BlockGuard` escalation), and causal-weighted **Edmonds–Karp `s-t` min-cut** feeding `DoVerVerifier`.
- **LangGraph production hardening:** `Send()` per-invocation `ExecutionContext` isolation, recursive `CompiledStateGraph` wrapping (`Command.PARENT` + `checkpointer`), parallel `ToolNode` `AIMessage.tool_calls` order pre-assignment, `add_messages` in-place `ToolMessage` stubbing + `unwrap_proxy()`, and `GraphInterrupt` rollback with fresh replay `thread_id`s.
- **Tool-Boundary VCR & 3-tier `SideEffectGuard`:** SQLite WAL cassettes with RFC 6962 Merkle roots, secret redaction, JSON/HTML drift detection, and 3-regime KV-cache pricing sweep.

## Verified Benchmarks

### Synthetic Tier 2 Archetype Suite (`uv run graphshap benchmark --tier2`)

| Mode | Accuracy | Harmful F1 | Top-1 Culprit | Class Acc | Avg Runs | Max Eff. Gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `loo` | `75.0%` | `0.500` | `0.500` | `0.333` | `16.8` | `2.000000` |
| `adaptive` | `100.0%` | `1.000` | `1.000` | `1.000` | `34.0` | `0.000000` |
| `kernelshap` | `100.0%` | `1.000` | `1.000` | `1.000` | `34.5` | `0.000000` |

### Live Apple Silicon MLX Prefix-Order KV-Cache Check (`Qwen3-14B-4bit`, >3.5K-token prefix)

| Schedule | Runs | Avg Hamming | Shared Prefix | Prompt Eval Tokens | Hit Rate | Mean TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_10` | 10 | `1.8889` | `1.1111` | `40,507` | `0.14%` | `9,560.4 ms` |
| `random_10` | 10 | `1.8889` | `1.1111` | `5,232` | `87.09%` | `1,367.9 ms` |
| `prefix_walk_10` | 10 | `1.2222` | `1.8889` | `891` | `97.80%` | `370.3 ms` |
| `gray_exact_16` | 16 | `1.0000` | `2.2667` | `1,831` | `97.20%` | `411.4 ms` |

## Quickstart

```bash
# Core install (zero LangGraph — pydantic only): IFC security, governance, Claude Code & OTel adapters
pip install graphshap

# With LangGraph profiling & runtime instrumentation
pip install "graphshap[langgraph]"

# Dev / full local repo checkout
uv sync --dev
uv run pytest -q
uv run graphshap benchmark --tier2

# Security, dominator-gate, governance & AST test-tampering audit
uv run graphshap audit graph.json --policy coding-agent --fail-on critical

# Dual-metric Goodhart divergence check
uv run graphshap goodhart dual_outcomes.json

# Convert Claude Code session JSONL (+ optional workflow .js) to ExecutionTrace
uv run graphshap import-claude session.jsonl --workflow .claude/workflows/run.js --out trace.json

# Active PreToolUse hook handler (stdin or --http)
uv run graphshap hook-handler --enforce --trace-out .graphshap/live_trace.jsonl

# Profile a LangGraph workflow & sticky PR comment check
uv run graphshap demo --with-pruned
uv run graphshap check latest --baseline main_runs.db --pr-comment
uv run graphshap ui
```

Optional extras: `pip install "graphshap[langgraph]"`, `pip install "graphshap[ui]"` (FastAPI + uvicorn), `pip install "graphshap[openai]"`, `pip install "graphshap[tokens]"` (`tiktoken`), or `pip install "graphshap[all]"`.

## Honest Limitations

- **`SideEffectGuard` is a CI tripwire, not an OS sandbox:** Use Docker `--network=none` (or PatchGraph) for kernel-level isolation.
- **Fixture-verified vs. corpus-verified adapters:** `ClaudeCodeAdapter`, `HookTraceAdapter`, Temporal/Restate, W3C `TRACEPARENT` stitching, and Who&When / Who&When Pro / TriageBench loaders are currently verified on schema-accurate synthetic fixtures rather than full downloaded corpora or captured `~/.claude/projects/` sessions.
- **Optional `langgraph` + lazy PEP 562 `__init__.py`:** Core `graphshap` depends only on `pydantic>=2.14.4`; importing `security`, `governance`, `audit`, `hooks`, `trace`, `idg`, or `otel_import` never loads `langgraph` (verified via clean-subprocess test).

## License

MIT
