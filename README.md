# GraphSHAP

GraphSHAP is a causal profiler for agent graphs. When a workflow gets slow, expensive, or gives a bad answer, tracing tells you what ran. GraphSHAP tells you which nodes and state keys caused the result, which ones are dead weight you can drop, and whether a fix holds up when you replay it.

![GraphSHAP terminal demo](assets/demo.gif)

It reruns masked combinations of your graph (using `ToolVCRTape` so external APIs replay locally instead of getting hit twice), scores each node with Shapley attribution, spots bloated state keys that are safe to slice, and checks the pruned graph before you ship it. It also ships with optional checks for tainted input, missing approval gates, and reward hacking.

The core package only needs Pydantic v2 and the Python 3.12 standard library. There is no numpy, scipy, networkx, or z3, and LangGraph is optional. Core modules (`security`, `governance`, `audit`, `hooks`, `trace`, `idg`, and `otel_import`) use lazy imports in `__init__.py` and never load `langgraph` (checked in a clean subprocess test).

## Install

```bash
# Core package (math and graph engine, OTel and Claude Code adapters, audits)
pip install graphshap

# With LangGraph profiling and runtime hooks
pip install "graphshap[langgraph]"

# With optional extras: ui (FastAPI + uvicorn), openai, tokens (tiktoken), or all
pip install "graphshap[all]"

# Or try the demo instantly without installing
uvx graphshap demo --with-pruned
```

From a local checkout:

```bash
uv sync --dev
uv run pytest -q
```

## Quickstart: run it on your graph

Drop `GraphProfiler` onto any compiled LangGraph `app` to see which nodes help, hurt, or waste tokens:

```python
from graphshap import GraphProfiler, contains_scorer

report = GraphProfiler(
    app=your_compiled_graph,
    scorer=contains_scorer("answer", "required_terms", "forbidden_terms"),
    mode="adaptive",
    use_memo=True,
).run([
    {"question": "What is the refund window?", "required_terms": ["5 days"], "forbidden_terms": ["no refunds"]}
])

for attr in sorted(report.attributions, key=lambda a: a.shapley_value):
    print(f"{attr.node_name:20s} phi={attr.shapley_value:+.4f} class={attr.classification}")
```

Or try the demo without wiring up a graph:

```bash
uvx graphshap demo --with-pruned
```

Want your coding agent to set all of this up in your repo automatically? Copy and paste [AGENT_SETUP_SPEC.md](AGENT_SETUP_SPEC.md) into Claude Code, Cursor, Codex, or Antigravity.

## What it does

![How GraphSHAP works step by step](assets/pipeline.svg)

![Before, attribution, and after on the demo graph](assets/before_after_graph.svg)

### Causal attribution and context slicing

`GraphProfiler` starts with leave-one-out checks (`O(N)` calls) and skips full Shapley sampling when the graph behaves additively. If an efficiency residual or a peer group probe fires, it escalates to exact Shapley for small subgraphs or paired KernelSHAP for larger ones.

The solver enforces the efficiency constraint by direct substitution with Modified Gram-Schmidt QR (`_math.py`), falling back to Levenberg-Marquardt ridge damping if a coalition matrix is collinear. A bitmask `CoalitionCache` caps distinct evaluations at `2^N` per seed. On noisy runs, GraphSHAP pools variance across coalitions with Welch-Satterthwaite degrees of freedom and applies Benjamini-Hochberg FDR control at `q=0.05`.

During replay, `shapley.py` orders exact runs in reverse topological Gray code order (flipping late nodes first so early prefixes stay cached) and orders sampled runs with a nearest neighbor walk weighted by shared prefix length. `idg.py` adds iterative Cooper-Harvey-Kennedy dominators to separate required choke points from actual bugs, Tarjan biconnected components (`block_exact`) to split large graphs at articulation points, and an Edmonds-Karp min cut that refuses to drop essential or `RARE_SLICE_GUARD` keys.

External tool calls record to a local SQLite WAL cassette (`ToolVCRTape`) with secret redaction, RFC 6962 Merkle hashes, and structural drift checks so replays stay offline and do not duplicate writes.

### Taint checks and causal security

`security.py` tracks integrity (`UNTRUSTED`, `VERIFIED`, `TRUSTED`) and allowed readers (`TaintLabel.join()`). `DEFAULT_CODING_AGENT_POLICIES` blocks untrusted edits to agent configs, hooks, MCP configs, CI workflows, and test files, and blocks secrets from reaching `pr_comment`, `issue_comment`, `git_push`, `http_post`, or `curl`. Paths are normalized with `realpath` to catch symlinks and `..` traversal.

`InformationDependencyGraph.check_dominator_gates()` checks every reachable sink against the dominator tree and returns a bypass path if an approval or declassifier node is missing. It also flags retry cycles that mix untrusted input with sinks or declassifiers without a deterministic check.

Static taint blocks too much when a model reads a bad comment and ignores it. `causal_taint_loo()` and `compute_causal_taint_shapley()` shadow replay the call with attenuated observations (level 1 strips comments and role tags, level 2 quotes directive lines, level 3 replaces free text with a structural stub). For sensitive sinks, if level 2 still lets the call through, `causal_taint_loo()` automatically escalates to level 3.

### Governance and Goodhart checks

`governance.py` runs dual Shapley attribution over the same coalition rollouts: one score for an internal proxy (like an LLM judge or mutable local check) and one for an external anchor (like a sealed test suite or type checker). A node that boosts the proxy while hurting the anchor is flagged as `GOODHART_HACK`, and the per node regret terms sum exactly to the graph regret gap.

`audit.py` scans the graph for writable test anchors, unanchored retry loops, forbidden keys (`cot`, `reasoning`, `rejected_attempts`) leaking into verifiers, verifiers sharing a model family with the generator, and coding agents missing an abort path. It also includes an `ast` based `check_test_tampering()` check that catches deleted assertions, added `skip` or `xfail` decorators, `sys.exit(0)` bypasses, and verifier monkeypatching.

### Runtime adapters

- **LangGraph (`adapters.py`, `masking.py`):** Isolates context per invocation on parallel `Send()` fan outs, wraps nested `CompiledStateGraph` subgraphs with `Command.PARENT` replay, keeps deterministic `AIMessage.tool_calls` ordering inside parallel `ToolNode` calls, stubs `ToolMessage` rows in place for `add_messages` channels, unwraps proxies before returning state, and rolls back `GraphInterrupt` counters with fresh replay `thread_id` values.
- **Claude Code (`trace.py`, `hooks.py`):** Reads `~/.claude/projects/*.jsonl` transcripts (deduplicates streaming `message.id` chunks, skips `<synthetic>` notices, links `agent-<id>.meta.json` subagents, adds compaction barriers, and parses `.claude/workflows/*.js`). `HookTraceAdapter` handles 14 hook events over stdin or HTTP and returns exit code 2 on policy violations, concurrent file collisions, and consecutive retry loops.
- **Temporal and Restate (`trace.py`):** `ClaudeCodeAdapter.from_durable_log()` converts durable workflow logs into `ExecutionTrace` and optional `ToolVCRTape` entries.
- **OpenTelemetry and public benchmarks (`otel_import.py`):** Imports OTLP/JSON, JSONL, Langfuse (disjoint `usageDetails` buckets and `isRootObservation`), and LangSmith (handles null `inputs` and `outputs`). Separates Anthropic and OpenAI cached token math, stitches Claude Code `tool.execution` spans into anchor nodes, and includes loaders for `Kevin355/Who_and_When`, `ag2ai/whowhen_pro`, and `triage-bench` / TRAIL.

## CLI examples

```bash
# Run the built in demo (bloated vs. pruned graph) and open the local UI
uv run graphshap demo --with-pruned
uv run graphshap ui

# Emit a sticky GitHub PR comment diffing against a main branch SQLite DB
uv run graphshap check latest --baseline main_runs.db --pr-comment

# Convert a Claude Code session transcript into an ExecutionTrace
uv run graphshap import-claude session.jsonl --workflow .claude/workflows/run.js --out trace.json

# Check Goodhart divergence (internal proxy vs. external anchor)
uv run graphshap goodhart dual_outcomes.json

# Audit a graph JSON for governance, taint, and gate bypass issues
uv run graphshap audit graph.json --policy coding-agent --fail-on critical

# Export SARIF 2.1.0 for GitHub Code Scanning
uv run graphshap audit graph.json --format sarif --out audit.sarif

# Run as a Claude Code PreToolUse hook (stdin or --http)
uv run graphshap hook-handler --enforce --trace-out .graphshap/live_trace.jsonl
```

## Benchmarks

![Empirical proof: live MLX scaling and 50 repo GitHub study](assets/scaling_and_study.svg)

### Tier 2 synthetic suite

```bash
uv run graphshap benchmark --tier2
```

| Mode | Accuracy | Harmful F1 | Top-1 culprit | Class acc | Avg runs | Max eff. gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `loo` | 75.0% | 0.500 | 0.500 | 0.333 | 16.8 | 2.000000 |
| `adaptive` | 100.0% | 1.000 | 1.000 | 1.000 | 34.0 | 0.000000 |
| `kernelshap` | 100.0% | 1.000 | 1.000 | 1.000 | 34.5 | 0.000000 |

### Live MLX KV cache order test

Tested on `mlx-community/Qwen3-14B-4bit` with an immutable prefix over 3.5K tokens and 4 toggled instructions:

| Schedule | Runs | Avg Hamming step | Shared prefix nodes | Prompt eval tokens | Hit rate | Mean TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_10` | 10 | 1.8889 | 1.1111 | 40,507 | 0.14% | 9,560.4 ms |
| `random_10` | 10 | 1.8889 | 1.1111 | 5,232 | 87.09% | 1,367.9 ms |
| `prefix_walk_10` | 10 | 1.2222 | 1.8889 | 891 | 97.80% | 370.3 ms |
| `gray_exact_16` | 16 | 1.0000 | 2.2667 | 1,831 | 97.20% | 411.4 ms |

On the 10 mask subset, `prefix_walk_10` evaluated 83.0% fewer prompt tokens and ran 3.7x faster TTFT than `random_10`, and 97.8% fewer / 25.8x faster than `cold_10`.

### Live MLX v0.4.0 suite (5 topologies, 2 models)

Recorded in `examples/LIVE_V02_RESULTS.json` on the current `CoalitionCache` + MGS QR + graph theory engine across `mlx-community/Qwen3-14B-4bit` and `mlx-community/Qwen4-35B-A3B-4bit` (`vcr_merkle_ok=True`, `eff_gap=+0.00000`, `Harmful F1 = 1.000` on every topology and both models):

| Topology | Adaptive method | Solver | Runs (vs exact) | Cache hits | BCC blocks | Qwen3 wall | Qwen4 wall |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `or_gate_vcr` | `exact_short_circuit` | `exact` | 16 (16) | 11 | 3 | 2.5s (3.5s) | 2.9s (3.3s) |
| `serial_bloat_guard` | `loo` | `exact` | 10 (16) | 1 | 3 | 5.5s (18.0s) | 21.1s (22.1s) |
| `cyclic_draft_critic` | `exact_short_circuit` | `exact` | 17 (16) | 7 | 2 | 11.8s (10.8s) | 16.6s (14.7s) |
| `multi_branch_ensemble` | `adaptive_kernelshap` | `mgs_qr` | 18 (32) | 14 | 1 | 41.2s (68.7s) | 37.4s (66.6s) |
| `eight_node_research_pipeline` | `adaptive_kernelshap` | `mgs_qr` | 50 (256) | 23 | 2 | 10.5s (58.7s) | 8.2s (35.7s) |

`DoVerVerifier` (`temp=0.4`, `3x3` rollouts) returned `verified_pass (improved_above_mde)`, `delta=+1.000`, `mde=0.050` on both models.

### Large live graphs (11 and 12 nodes on Qwen3-14B-4bit)

Recorded in `examples/LARGE_GRAPH_RESULTS.json` via `examples/run_large_graph_bench.py`:

| Graph | Nodes (exact space) | Method (solver) | Runs | Cache hits | Tokens saved | BCC blocks / APs | Wall time | Eff. gap | Top harmful culprit(s) |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `enterprise_11node` | 11 (`2,048`) | `adaptive_kernelshap` (`mgs_qr`) | 52 | 27 | 0 (`use_memo=False`) | 1 / none | 192.0s | `+0.000000` | `rumor_aggregator` (`-0.3528`), `perf_profiler` (`-0.1632`), `style_nitpicker` (`-0.0654`) |
| `chained_12node_multiblock` | 12 (`4,096`) | `adaptive_kernelshap` (`mgs_qr`) | 136 | 45 | 0 (`use_memo=False`) | 3 / `gate_1`, `gate_2` | 97.0s | `+0.000000` | `noise_blog` (`-0.2391`) |
| `support_triage_16node` | 16 (`65,536`) | `adaptive_kernelshap` (`mgs_qr`) | 143 | 52 | 85,864 (`848` memo hits) | 4 / `route_gate`, `merge_gate`, `qa_gate` | 43.3s | `+0.000000` | `stale_policy` (`-0.3583`) |
| `research_pipeline_20node` | 20 (`1,048,576`) | `adaptive_kernelshap` (`mgs_qr`) | 186 | 61 | 190,174 (`1,418` memo hits) | 5 / `gate_1`..`gate_4` | 27.4s | `+0.000000` | `rumor_x` (`-0.4023`) |

On the 16-node and 20-node live runs (`examples/LARGE_16_20_RESULTS.json`, with `use_memo=True`), GraphSHAP cut the search space by **458x** (`143` vs `65,536`) and **5,637x** (`186` vs `1,048,576`), kept `eff_gap=+0.000000` on both, saved **85.9K** and **190.2K** tokens via node memoization, and pinned `stale_policy` and `rumor_x` as the top harmful culprits. Both runs also exposed one small jitter edge case where `intake` (`phi=-0.0295`) and `ingest` (`phi=-0.0536`) slipped past the initial `phi >= 0` bottleneck guard; that check has been tightened in `shapley.py` so non-harmful bottlenecks always emit `structural_bottleneck`.

### Ten diverse 15 to 22 node live architectures (Qwen3-14B-4bit)

Recorded in `examples/TEN_LARGE_GRAPHS_RESULTS.json` via `examples/run_10_diverse_large_graphs.py` (`use_memo=True`, `mode="adaptive"`, 10/10 hit `eff_gap=+0.000000` in **9.5s total**):

| Architecture | Nodes (exact space) | Runs (reduction) | BCC blocks / cycles | Tokens saved | Wall | Top culprit (`phi`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `wide_fanout_16` | 16 (`65,536`) | 43 (`1,524x`) | 1 / 0 | 4,454 | 0.48s | `poison_node` (`-0.324`) |
| `chained_4block_16` | 16 (`65,536`) | 115 (`570x`) | 7 / 0 | 36,585 | 0.69s | `b1_bad` (`-0.376`) |
| `diamond_layers_17` | 17 (`131,072`) | 48 (`2,731x`) | 1 / 0 | 5,009 | 0.55s | `l2_poison` (`-0.393`) |
| `hierarchical_tree_15` | 15 (`32,768`) | 43 (`762x`) | 1 / 0 | 3,211 | 1.64s | `leaf_poison` (`-0.367`) |
| `redundant_or_gate_16` | 16 (`65,536`) | 50 (`1,311x`) | 1 / 0 | 4,158 | 0.47s | `stale_3` (`-0.042`)* |
| `cyclic_multi_critic_16` | 16 (`65,536`) | 71 (`923x`) | 13 / 2 | 20,452 | 1.63s | `critic_b` (`-0.113`)* |
| `conditional_router_18` | 18 (`262,144`) | 54 (`4,855x`) | 1 / 0 | 5,372 | 0.45s | `deep_bad` (`-0.346`) |
| `additive_serial_15` | 15 (`32,768`) | 56 (`585x`) | 14 / 0 | 5,820 | 0.44s | none (clean additive) |
| `dual_pipeline_join_18` | 18 (`262,144`) | 54 (`4,855x`) | 1 / 0 | 6,457 | 0.59s | `p1_4` (`-0.376`) |
| `mega_enterprise_22` | 22 (`4,194,304`) | 159 (`26,379x`) | 10 / 0 | 71,869 | 2.60s | `m_stale` (`-0.354`) |

*\*On `redundant_or_gate_16`, `stale_3` is one of three symmetric bad retrievers (`stale_1`, `stale_2`, `stale_3`). On `cyclic_multi_critic_16`, GraphSHAP detected both retry cycles and blamed `critic_b` inside the `draft_b <-> critic_b` loop.*

On the 12-node chained graph, Tarjan decomposition detected all 3 blocks and both articulation points (`gate_1`, `gate_2`), automatically escalated (`block_esc=True`) when `noise_blog` interacted with the global forbidden-term scorer across block boundaries, reused 45 cached coalitions, finished **30x fewer runs than exact** (`136` vs `4,096`), hit `eff_gap=+0.000000`, and correctly labeled `planner`, `gate_1`, `gate_2`, and `formatter` as structural bottlenecks.

On the 11-node enterprise graph, GraphSHAP ran **39x fewer runs than exact** (`52` vs `2,048`), hit `eff_gap=+0.000000` after `SubsetEffGuard` escalated cleanly, and caught `rumor_aggregator`, `perf_profiler`, and `style_nitpicker` as harmful while labeling `intake_classifier` and `executive_formatter` as bottlenecks.

### Third party trace loading: `Kevin355/Who_and_When`

Downloaded all 184 public JSON logs from HuggingFace (`126` Algorithm Generated, `58` Hand Crafted). `import_who_and_when()` loaded every file with `skipped_files=0` (Hand Crafted has real label casing drift, such as `WebSurfer` 31 vs `Websurfer` 2). Because these are static logs with no runnable `GraphAdapter`, the table below scores simple structural and heuristic baselines instead of counterfactual Shapley replay:

| Baseline | Algorithm Generated (126) Top-1 / Top-3 / MRR | Hand Crafted (58) Top-1 / Top-3 / MRR |
| :--- | ---: | ---: |
| `first_speaker` | 0.4921 / 0.4921 / 0.4921 | 0.0000 / 0.0000 / 0.0000 |
| `last_speaker` | 0.3571 / 0.3571 / 0.3571 | 0.6034 / 0.6034 / 0.6034 |
| `error_keyword` | 0.2460 / 0.2778 / 0.2606 | 0.1207 / 0.1379 / 0.1293 |
| `idg_out_degree` | 0.2698 / 0.9048 / 0.5569 | 0.2931 / 0.9310 / 0.6034 |
| `dom_bottleneck` | 0.3413 / 0.8968 / 0.5946 | 0.2586 / 0.8621 / 0.5739 |

Simple heuristics swing wildly between frameworks (`first_speaker` drops from 49.2% to 0.0%), while degree and dominator rankings keep the culprit in the top 3 around 86% to 93% of the time (average 3.6 unique agents per trace).

### Local LangGraph audit: `graph-idea-hunter`

No `~/.claude/projects/*.jsonl` session exists on this machine, so we audited a separate local LangGraph repo (`graph-idea-hunter`: `extract_insights -> researcher <-> skeptic`, all running `gemini-2.5-flash`). GraphSHAP condensed the `researcher <-> skeptic` cycle and reported two findings, exported to SARIF 2.1.0:

- `UNANCHORED_CYCLE` (`CRITICAL`): the `['researcher', 'skeptic']` loop has no deterministic anchor node in the static spec (at runtime, `route_after_skeptic` caps iterations at 5).
- `SAME_MODEL_HOMOGENEITY` (`MEDIUM`): generator `researcher` and verifier `skeptic` share the `gemini` model family with no deterministic check between them.

### Real public GitHub LangGraph audits

AST-extracted real `StateGraph` topologies (including `Command(goto=...)` and `Send(...)` transitions) from 5 public GitHub files and ran GraphSHAP's SCC, dominator, biconnected component, and governance audits (`examples/REAL_GITHUB_AUDITS.json`). These are static topology audits (we did not execute third party repo code or APIs):

| Repo & file | Nodes | Edges (static + `Command`/`Send`) | BCC blocks / APs | Cycle SCCs | Findings |
| :--- | ---: | :--- | :--- | ---: | ---: |
| `langchain-ai/open_deep_research` (`deep_researcher.py`) | 9 | 8 (`1 + 7`) | 5 / `research_supervisor`, `write_research_brief` | 2 | 2 `UNANCHORED_CYCLE` |
| `langchain-ai/open_deep_research` (`src/legacy/graph.py`) | 9 | 8 (`5 + 3`) | 4 / `build_section_with_web_research` | 2 | 2 `UNANCHORED_CYCLE` |
| `Chrisolande/MedReportAI` (`app.py`) | 8 | 9 (`9 + 0`) | 4 / `compile_final_report`, `gather_sections` | 1 | 1 `UNANCHORED_CYCLE` |
| `ZhangJinHaHaHa/FinchainAgent` (`main.py`) | 6 | 8 (`8 + 0`) | 1 / none | 1 (5-node) | 1 `UNANCHORED_CYCLE`, 3 `SAME_MODEL_HOMOGENEITY`* |
| `PovedaAqui/cybertrace-ai` (`app.py`) | 3 | 3 (`3 + 0`) | 1 / none | 1 | 1 `UNANCHORED_CYCLE` |

In `deep_researcher.py`, 7 of the 8 edges live inside `Command(goto=...)` or `Send(...)` calls rather than `add_edge()`. \*`SAME_MODEL_HOMOGENEITY` assumes a single shared model when the static spec omits per-node model names.

A second batch of 9 larger public GitHub LangGraph repos (`6` to `35` nodes, `examples/REAL_GITHUB_AUDITS_V2.json`) tested `v0.4.3` AST loop bound detection and biconnected decomposition in the wild:

| Repo & file | Nodes | Edges | BCC blocks (max size) | APs | Cycles | Loop bound | Findings |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- |
| `SAMAR-CODE404/backend` (`Main.py`) | 35 | 36 | 34 (`2`) | 33 | 0 | yes | `SAME_MODEL_HOMOGENEITY`* |
| `24mlight/A_Share_investment_Agent` (`src/main.py`) | 12 | 7 | 10 (`2`) | 2 | 0 | no | none |
| `Pranjulchaurasiya/PIMpulse-AI` (`graph.py`) | 11 | 11 | 4 (`8`) | 8 | 1 | no | `UNBOUNDED_CYCLE`, `UNANCHORED_CYCLE`, `SAME_MODEL_HOMOGENEITY`* |
| `USC-FORTIS/AD-AGENT` (`main.py`) | 9 | 8 | 5 (`4`) | 5 | 1 | yes | `UNANCHORED_CYCLE`, `SAME_MODEL_HOMOGENEITY`* |
| `kargarisaac/telegram_link_summarizer_agent` (`agent.py`) | 8 | 11 | 2 (`7`) | 1 | 0 | yes | none |
| `shiyeshu/Autopt` (`graph.py`) | 7 | 7 | 4 (`3`) | 2 | 1 | no | `UNBOUNDED_CYCLE`, `UNANCHORED_CYCLE` |
| `Akanksha23-cyber/BloodIQ` (`app.py`) | 6 | 9 | 1 (`6`) | 0 | 1 | no | `UNBOUNDED_CYCLE`, `UNANCHORED_CYCLE` |
| `PanasonicConnect/DIVE` (`main.py`) | 6 | 6 | 3 (`4`) | 4 | 1 | yes | `UNANCHORED_CYCLE` |
| `imanoop7/AI-Agents-as-Personal-Trainers` (`main.py`) | 6 | 5 | 5 (`2`) | 4 | 0 | no | none |

On the 35 node `SAMAR-CODE404/backend` graph (`2^35 = 34.4B` exact coalition space), Tarjan biconnected decomposition splits the entire graph into 34 blocks of max size 2, making block level analysis tractable without touching billions of coalitions. AST loop bound detection also eliminated `UNBOUNDED_CYCLE` false positives on `AD-AGENT` and `DIVE`.

### 50 repo open source LangGraph study

![Real repo discovery on Pranjulchaurasiya/PIMpulse-AI](assets/pimpulse_discovery.svg)

Static AST and graph theory audit across **50 public GitHub LangGraph apps** (`5` to `11` nodes in this sample, mean `6.48`; `examples/STUDY_50_REAL_GRAPHS.json`):

| Metric | Count | Share |
| :--- | ---: | ---: |
| Graphs with cycles (SCC size > 1) | 21 / 50 | 42.0% |
| Cyclic graphs lacking an explicit AST loop bound in file | 14 / 21 | 66.7% |
| 7+ node graphs decomposing into BCC blocks of max size <= 5 | 15 / 18 | **83.3%** |
| Graphs with candidate parallel join race (writer to `END` read elsewhere) | 7 / 50 | 14.0% |
| Graphs with edges hidden in `Command(goto=...)` / `Send(...)` | 3 / 50 | 6.0% |
| Graphs with bare `except:` (can swallow `GraphInterrupt`) | 3 / 50 | 6.0% |
| Graphs calling `os.system(...)` inside a node | 1 / 50 | 2.0% |

Notable examples: `Open-Probe/Open-Probe` had **11 of 11 edges** hidden in `Command`/`Send`; `taozhan18/MooseAgent` had 5 of 9; `AT1URI/GraphForge` had 5 of 10 and 3 cycles. *(Static findings are triage signals and should be verified manually before opening issues, since loop caps or ordering may live in imported modules.)*

### Live counterfactual Shapley on `ZhangJinHaHaHa/FinchainAgent`

![FinchainAgent real GitHub repo graph and GraphSHAP finding](assets/finchain_real_repo.svg)

Ran `ZhangJinHaHaHa/FinchainAgent`'s 6-node cyclic graph live on `mlx-community/Qwen3-14B-4bit` (`examples/run_finchain_live_shapley.py`, `examples/FINCHAIN_LIVE_SHAPLEY.json`, `use_memo=True`, stubbed Tavily/blockchain tools):

- **Method:** `adaptive_kernelshap` (`mgs_qr`, `23 / 64` runs, `38.7s`, `14` cache hits, `307` memo hits / `35,632` tokens saved, `eff_gap=+0.000000`).
- **Result:** `analyst_a` (`+0.4025`, `loo=+0.6667`) and `auditor` (`+0.4065`, `loo=+0.6667`) came out `essential`, while `dispatcher`, `analyst_b`, `analyst_c`, and `blockchain` all had `loo=0.0000` and were cleanly labeled `structural_bottleneck` (not `prunable`). Because `FinchainAgent`'s auditor judge/fallback heavily favors `Analyst_A`, both `analyst_b` and `analyst_c` contributed zero to the final scored report while still burning tokens inside the 5-node cycle.

### Live MLX Shapley on 5 MIT/Apache/BSD GitHub topologies

Preserved each repo's real nodes, edges, and conditional routing with local `Qwen3-14B-4bit` and deterministic local data stubs (`examples/run_5_real_repos_mlx.py`, `examples/FIVE_REAL_REPOS_MLX.json`, `use_memo=True`; **5/5 hit `eff_gap=+0.000000` in 28.2s total**, saving **20,788 tokens**):

| Repo | License | Nodes | Runs (vs exact) | Tokens saved | Wall | Eff. gap | Top essential (`phi`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `vamsigudipati/Multi-Agent-Legal-RAG` | MIT | 6 | 31 (64) | 4,772 | 11.32s | `+0.000000` | `Replanner` (`+0.474`) |
| `USC-FORTIS/AD-AGENT` | BSD-2-Clause | 6 | 31 (64) | 5,199 | 8.58s | `+0.000000` | `reviewer` (`+0.348`) |
| `Adityagupta930/Recruiter-agency-workflow` | Apache-2.0 | 5 | 20 (32) | 649 | 0.62s | `+0.000000` | `assess_skill_set` (`+0.631`) |
| `Chrisolande/MedReportAI` | MIT | 7 | 42 (128) | 6,042 | 5.34s | `+0.000000` | `tools` (`+0.583`) |
| `Pranjulchaurasiya/PIMpulse-AI` | MIT | 11 | 49 (2,048) | 4,126 | 2.30s | `+0.000000` | `confidence_and_report` (`+0.730`) |

## Verified integrations

- **Claude Code transcripts (`ClaudeCodeAdapter`):** Tested against 5 external Claude Code `.jsonl` files from GitHub (`tobyilee/ccmonitor`, `wibus-wee/huihua`, `Kostakurta8/roundtable`, `motif-Labs/motif`; `examples/EXTERNAL_CC_TESTS.json`), parsing 5/5 cleanly with metadata records filtered out by default (`include_metadata=False`).
- **Durable workflow logs (`from_durable_log`):** Tested on 2 real Temporal history JSONs from GitHub (`indeedeng/iwf`: `32/32` steps; `harvard-edge/cs249r_book`: `19/19` steps) and on Restate `sys_journal_events` payloads matching the upstream `EntryType` schema in `restatedev/restate`.
- **OpenTelemetry and W3C trace stitching (`import_trace_file`):** Tested on real OTLP exports (`BerriAI/litellm`: `3` events, `2` edges; `jaegertracing/jaeger`: `1` event; `open-telemetry/opentelemetry-proto`) and multi-service W3C `TRACEPARENT` stitching linking child verifier spans under `tool.execution` into anchor nodes.
- **Claude Code hooks (`graphshap hook-handler --enforce`):** Tested end to end over stdin (`exit=2` on tainted `.claude/settings.json` write, `exit=0` on benign `src/app.py` edit) and live over loopback HTTP (`127.0.0.1` with `X-GraphSHAP-Token` auth, 2 MB payload cap returning `413`, and concurrent JSONL writes with file locking).
- **Cycles vs. missing safety rails:** Cycles are normal and useful in agent graphs (ReAct loops, self-correction, retrieve and grade). Static audit findings flag missing safety rails (`UNBOUNDED_CYCLE`, `UNANCHORED_CYCLE`) rather than cycles themselves, and `detect_ast_loop_bound_with_imports()` follows simple local imports so caps in helper modules are recognized.

## Limitations

- `SideEffectGuard` hooks Python's `socket.connect` as a CI tripwire. It is not an OS sandbox and will not catch native C libraries or subprocesses. For hard network isolation, run any command through `graphshap sandbox --build -- audit graph.json` (wraps `Dockerfile.sandbox` with `--network=none --read-only --tmpfs /tmp`).
- Full counterfactual Shapley replay was tested on runnable 4 to 22 node LangGraph topologies above (including real `FinchainAgent` and 5 MIT/Apache/BSD GitHub repos). Only the external `Who_and_When` dataset is static log ingestion and baseline scoring, because those HuggingFace files are saved chat logs with no runnable graph attached. All 184 `Who_and_When` logs are failure trajectories, so false accusation rate cannot be measured on that dataset, and shared question groups appear across subsets.
- Live Anthropic and OpenAI prompt cache billing headers (`cache_read_input_tokens`, `cached_tokens`) require paid API credits; local MLX KV cache benchmarks are already recorded above.

## License

MIT
