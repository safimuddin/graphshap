# GraphSHAP

GraphSHAP profiles multi-agent workflows and tells you which nodes, state keys, or untrusted inputs actually caused a failure or wasted tokens. It works with LangGraph, Claude Code logs and hooks, OpenTelemetry traces, and Temporal or Restate event logs.

Tracing tools like LangSmith and Langfuse show you what happened in a run. GraphSHAP reruns masked or attenuated versions of a graph to measure causal impact per node, checks whether untrusted data can reach sensitive tools without an approval gate, and catches agents that game an internal judge while breaking real tests.

The core package depends only on Pydantic v2 and the Python 3.12 standard library. There is no numpy, scipy, networkx, or z3 anywhere in it, and LangGraph is optional.

## Install

```bash
# Core: IFC security, governance audits, Claude Code and OTel adapters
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
# Audit an ExecutionTrace or graph JSON for taint, gate bypasses, and governance issues
uv run graphshap audit graph.json --policy coding-agent --fail-on critical

# Check dual-metric Goodhart divergence
uv run graphshap goodhart dual_outcomes.json

# Convert a Claude Code session transcript into an ExecutionTrace
uv run graphshap import-claude session.jsonl --workflow .claude/workflows/run.js --out trace.json

# Run as a Claude Code PreToolUse hook (stdin or --http)
uv run graphshap hook-handler --enforce --trace-out .graphshap/live_trace.jsonl

# Run the built-in simulated demo and open the local UI
uv run graphshap demo --with-pruned
uv run graphshap ui

# Emit a sticky GitHub PR comment diffing against a main-branch SQLite DB
uv run graphshap check latest --baseline main_runs.db --pr-comment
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

## Limitations

- `SideEffectGuard` hooks Python's `socket.connect` as a CI tripwire. It is not an OS sandbox and will not catch native C libraries or subprocesses. Use Docker `--network=none` or PatchGraph for real isolation.
- `ClaudeCodeAdapter`, `HookTraceAdapter`, Temporal/Restate, W3C `TRACEPARENT` stitching, and the Who&When / Who&When Pro / TriageBench loaders have only been tested against schema-matched fixtures so far, not full downloaded corpora or captured `~/.claude/projects/` sessions.
- `examples/LIVE_V02_RESULTS.json` was recorded just before the `CoalitionCache`, MGS QR, and graph-theory refactor. The newer paths are covered by `uv run pytest` and the live prefix-order run above.
- Core `graphshap` uses lazy imports in `__init__.py`, so importing `security`, `governance`, `audit`, `hooks`, `trace`, `idg`, or `otel_import` never loads `langgraph` (checked in a clean subprocess test).

## License

MIT
