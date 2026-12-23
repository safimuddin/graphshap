# GraphSHAP

GraphSHAP is a causal profiler for multi-agent graphs. When a workflow gets slow, expensive, or gives a bad answer, tracing tells you what ran. GraphSHAP tells you which nodes and state keys actually caused the result, which ones are dead weight you can drop, and whether a fix holds up on replay.

![GraphSHAP terminal demo](assets/demo.gif)

It runs counterfactual coalitions over your graph (using `ToolVCRTape` so external APIs are replayed locally instead of hit twice), attributes exact or sampled Shapley blame to every node, finds bloated state keys that are safe to slice, and verifies the pruned graph before you ship it. It also includes optional checks for untrusted-data taint, approval-gate bypasses, and Goodhart/reward-hacking drift.

The core package depends only on Pydantic v2 and the Python 3.12 standard library. There is no numpy, scipy, networkx, or z3 anywhere in it, and LangGraph is optional.

## Install

```bash
# Core: causal profiler, math/graph engine, OTel/Claude Code adapters, audits
pip install graphshap

# Add LangGraph profiling and runtime instrumentation
pip install "graphshap[langgraph]"

# Optional extras: ui (FastAPI + uvicorn), openai, tokens (tiktoken), or all
pip install "graphshap[all]"
```

From a local checkout:

```bash
uv sync --dev
uv run pytest -q
```

## What it does

### Causal attribution and context slicing

`GraphProfiler` runs leave-one-out checks first (`O(N)` calls) and skips full Shapley sampling when the graph looks additive. When an efficiency residual or a sibling-group deletion probe fires, it escalates to exact Shapley for small subgraphs or paired KernelSHAP for larger ones.

Under the hood, the solver uses exact substitution for the efficiency constraint with Modified Gram-Schmidt QR (`_math.py`), falling back to Levenberg-Marquardt ridge damping if a coalition matrix is collinear. A bitmask `CoalitionCache` keeps distinct evaluations at or below `2^N` per seed. For noisy runs, GraphSHAP pools within-coalition variance with Welch-Satterthwaite degrees of freedom and applies Benjamini-Hochberg FDR control at `q=0.05`.

To cut token cost safely during replay, `shapley.py` orders exact runs with a reverse-topological Gray code (flipping late nodes first so early prefixes stay cached) and orders sampled runs with a prefix-weighted nearest-neighbor walk. `idg.py` adds iterative Cooper-Harvey-Kennedy dominators to label mandatory choke points separately from semantic bugs, Tarjan biconnected-component decomposition (`block_exact`) to break up large graphs at articulation points, and an Edmonds-Karp min-cut that avoids cutting essential or `RARE_SLICE_GUARD`-protected keys.

External tool calls can be recorded to a SQLite WAL cassette (`ToolVCRTape`) with secret redaction, RFC 6962 Merkle hashes, and structural drift checks so replays do not hit live APIs or trigger duplicate writes.

### Information-flow security and causal taint

`security.py` implements an integrity and reader-flow lattice (`Integrity`: `UNTRUSTED`, `VERIFIED`, `TRUSTED`; `TaintLabel.join()`) with default coding-agent sink policies (`DEFAULT_CODING_AGENT_POLICIES`). Those policies block untrusted edits to agent configs, hooks, MCP configs, CI workflows, and test files, and block secret-tainted data from reaching `pr_comment`, `issue_comment`, `git_push`, `http_post`, or `curl`. Paths go through `realpath` normalization to catch symlinks and `..` traversal.

`InformationDependencyGraph.check_dominator_gates()` checks every reachable sink against the dominator tree and returns a concrete bypass path when a sink lacks a mandatory approval or declassifier node. It also flags retry cycles that mix untrusted data with sinks or declassifiers without a deterministic check.

Static taint tends to over-block when a model reads a sketchy comment and ignores it. `causal_taint_loo()` and `compute_causal_taint_shapley()` shadow-replay the call against attenuated observations (level 1 strips comments and role tags, level 2 quotes directive lines, level 3 replaces free text with a structural stub). For high-risk sinks, if level 2 still lets the call through, `causal_taint_loo()` automatically escalates to level 3.

### Governance and Goodhart checks

`governance.py` computes dual-metric Shapley values over the same coalition rollouts: one score for an internal proxy (like an LLM judge or mutable local check) and one for an external anchor (like a sealed test suite or type checker). A node that raises proxy score while lowering anchor score is flagged as `GOODHART_HACK`, and the per-node regret contributions sum exactly to the graph-level regret gap.

`audit.py` inspects the IDG for writable test anchors, unanchored retry loops, forbidden keys (`cot`, `reasoning`, `rejected_attempts`) leaking into verifiers, same-family generator/verifier pairs, and coding agents missing an abort hatch. It also includes an `ast`-based `check_test_tampering()` check that catches deleted assertions, added `skip`/`xfail` decorators, `sys.exit(0)` bypasses, and verifier monkeypatching.

### Runtime adapters

- **LangGraph (`adapters.py`, `masking.py`):** Per-invocation context isolation for parallel `Send()` fan-outs, recursive wrapping of embedded `CompiledStateGraph` subgraphs with `Command.PARENT` replay, deterministic `AIMessage.tool_calls` ordering for parallel `ToolNode`, in-place `ToolMessage` stubbing for `add_messages` channels, `unwrap_proxy()`, and `GraphInterrupt` counter rollback with fresh replay `thread_id`s.
- **Claude Code (`trace.py`, `hooks.py`):** Reads `~/.claude/projects/*.jsonl` transcripts (deduplicating streaming `message.id` chunks, skipping `<synthetic>` notices, linking `agent-<id>.meta.json` subagents, inserting compaction barriers, and parsing `.claude/workflows/*.js`). `HookTraceAdapter` handles 14 hook events over stdin or HTTP and returns exit code 2 on policy violations, concurrent worktree file collisions, and consecutive retry loops.
- **Temporal and Restate (`trace.py`):** `ClaudeCodeAdapter.from_durable_log()` converts durable workflow logs into `ExecutionTrace` and optional `ToolVCRTape` entries.
- **OpenTelemetry and public benchmarks (`otel_import.py`):** Imports OTLP/JSON, JSONL, Langfuse (handling disjoint `usageDetails` buckets and `isRootObservation`), and LangSmith (handling null `inputs`/`outputs`). Branches Anthropic vs. OpenAI cached-token math, stitches Claude Code `tool.execution` child spans into anchor nodes, and includes loaders for `Kevin355/Who_and_When`, `ag2ai/whowhen_pro`, and `triage-bench` / TRAIL.

## CLI examples

```bash
# Run the built-in simulated demo (compares bloated vs. pruned graph) and open the UI
uv run graphshap demo --with-pruned
uv run graphshap ui

# Emit a sticky GitHub PR comment diffing against a main-branch SQLite DB
uv run graphshap check latest --baseline main_runs.db --pr-comment

# Convert a Claude Code session transcript into an ExecutionTrace
uv run graphshap import-claude session.jsonl --workflow .claude/workflows/run.js --out trace.json

# Check dual-metric Goodhart divergence (internal proxy vs. external anchor)
uv run graphshap goodhart dual_outcomes.json

# Audit an ExecutionTrace or graph JSON for governance, taint, and gate-bypass issues
uv run graphshap audit graph.json --policy coding-agent --fail-on critical

# Export SARIF 2.1.0 for GitHub Code Scanning
uv run graphshap audit graph.json --format sarif --out audit.sarif

# Run as a Claude Code PreToolUse hook (stdin or --http)
uv run graphshap hook-handler --enforce --trace-out .graphshap/live_trace.jsonl
```

## Benchmarks

### Tier 2 synthetic archetype suite

```bash
uv run graphshap benchmark --tier2
```

| Mode | Accuracy | Harmful F1 | Top-1 culprit | Class acc | Avg runs | Max eff. gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `loo` | 75.0% | 0.500 | 0.500 | 0.333 | 16.8 | 2.000000 |
| `adaptive` | 100.0% | 1.000 | 1.000 | 1.000 | 34.0 | 0.000000 |
| `kernelshap` | 100.0% | 1.000 | 1.000 | 1.000 | 34.5 | 0.000000 |

### Live MLX prefix-order KV-cache test

Tested on `mlx-community/Qwen3-14B-4bit` over a >3.5K-token immutable prefix with 4 toggled instructions:

| Schedule | Runs | Avg Hamming step | Shared prefix nodes | Prompt eval tokens | Hit rate | Mean TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_10` | 10 | 1.8889 | 1.1111 | 40,507 | 0.14% | 9,560.4 ms |
| `random_10` | 10 | 1.8889 | 1.1111 | 5,232 | 87.09% | 1,367.9 ms |
| `prefix_walk_10` | 10 | 1.2222 | 1.8889 | 891 | 97.80% | 370.3 ms |
| `gray_exact_16` | 16 | 1.0000 | 2.2667 | 1,831 | 97.20% | 411.4 ms |

On the 10-mask subset, `prefix_walk_10` evaluated 83.0% fewer prompt tokens and ran 3.7x faster TTFT than `random_10`, and 97.8% fewer / 25.8x faster than `cold_10`.

### Live MLX v0.4.0 suite (5 topologies, 2 models)

Re-run in `examples/LIVE_V02_RESULTS.json` on the current `CoalitionCache` + MGS QR + graph-theory engine across `mlx-community/Qwen3-14B-4bit` and `mlx-community/Qwen4-35B-A3B-4bit` (`vcr_merkle_ok=True`, `eff_gap=+0.00000`, `Harmful F1 = 1.000` on every topology and both models):

| Topology | Adaptive method | Solver | Runs (vs exact) | Cache hits | BCC blocks | Qwen3 wall | Qwen4 wall |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `or_gate_vcr` | `exact_short_circuit` | `exact` | 16 (16) | 11 | 3 | 2.5s (3.5s) | 2.9s (3.3s) |
| `serial_bloat_guard` | `loo` | `exact` | 10 (16) | 1 | 3 | 5.5s (18.0s) | 21.1s (22.1s) |
| `cyclic_draft_critic` | `exact_short_circuit` | `exact` | 17 (16) | 7 | 2 | 11.8s (10.8s) | 16.6s (14.7s) |
| `multi_branch_ensemble` | `adaptive_kernelshap` | `mgs_qr` | 18 (32) | 14 | 1 | 41.2s (68.7s) | 37.4s (66.6s) |
| `eight_node_research_pipeline` | `adaptive_kernelshap` | `mgs_qr` | 50 (256) | 23 | 2 | 10.5s (58.7s) | 8.2s (35.7s) |

`DoVerVerifier` (`temp=0.4`, `3x3` rollouts) returned `verified_pass (improved_above_mde)`, `delta=+1.000`, `mde=0.050` on both models.

### Real third-party trace ingestion: `Kevin355/Who_and_When`

Downloaded all 184 public JSON logs from HuggingFace (`126` Algorithm-Generated, `58` Hand-Crafted). `import_who_and_when()` loaded every file with `skipped_files=0` (note: Hand-Crafted contains real label casing drift, e.g., `WebSurfer` 31 vs `Websurfer` 2). Because these are static observational logs with no runnable `GraphAdapter`, the table below scores simple structural and heuristic baselines rather than counterfactual Shapley replay:

| Baseline | Algorithm-Generated (126) Top-1 / Top-3 / MRR | Hand-Crafted (58) Top-1 / Top-3 / MRR |
| :--- | ---: | ---: |
| `first_speaker` | 0.4921 / 0.4921 / 0.4921 | 0.0000 / 0.0000 / 0.0000 |
| `last_speaker` | 0.3571 / 0.3571 / 0.3571 | 0.6034 / 0.6034 / 0.6034 |
| `error_keyword` | 0.2460 / 0.2778 / 0.2606 | 0.1207 / 0.1379 / 0.1293 |
| `idg_out_degree` | 0.2698 / 0.9048 / 0.5569 | 0.2931 / 0.9310 / 0.6034 |
| `dom_bottleneck` | 0.3413 / 0.8968 / 0.5946 | 0.2586 / 0.8621 / 0.5739 |

In both subsets, single-heuristic blame flips wildly depending on the framework (`first_speaker` drops from 49.2% to 0.0%), while structural degree and dominator rankings keep the culprit in the top 3 around 86% to 93% of the time (average 3.6 unique agents per trace).

### Real local LangGraph audit: `graph-idea-hunter`

No `~/.claude/projects/*.jsonl` session exists on this machine, so we audited a separate local LangGraph repo (`graph-idea-hunter`: `extract_insights -> researcher <-> skeptic`, all using `gemini-2.5-flash`). GraphSHAP condensed the `researcher <-> skeptic` SCC cycle and surfaced two real findings, exported cleanly to SARIF 2.1.0:

- `UNANCHORED_CYCLE` (`CRITICAL`): the `['researcher', 'skeptic']` loop has no deterministic anchor node in the static spec (in runtime code, `route_after_skeptic` caps iterations at 5).
- `SAME_MODEL_HOMOGENEITY` (`MEDIUM`): generator `researcher` and verifier `skeptic` share the `gemini` model family with no deterministic check between them.

## Limitations

- `SideEffectGuard` hooks Python's `socket.connect` as a CI tripwire. It is not an OS sandbox and will not catch native C libraries or subprocesses. Use Docker `--network=none` or PatchGraph for real isolation.
- `ClaudeCodeAdapter`, `HookTraceAdapter`, Temporal/Restate, and W3C `TRACEPARENT` stitching are tested against schema-matched fixtures so far; no real `~/.claude/projects/*.jsonl` session was available on the dev machine.
- `Who_and_When` results above are static observational ingestion and heuristic/structural baselines, not counterfactual Shapley replay (which requires a runnable graph).
- Core `graphshap` uses lazy imports in `__init__.py`, so importing `security`, `governance`, `audit`, `hooks`, `trace`, `idg`, or `otel_import` never loads `langgraph` (checked in a clean subprocess test).

## License

MIT
