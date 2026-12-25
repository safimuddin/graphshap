# GraphSHAP

*Causal attribution, replay verification, and governance for multi-agent LLM workflows (distinct from GNN motif explainability papers of the same name).*

GraphSHAP is a causal profiler for agent graphs. Tracing tells you what ran. GraphSHAP tells you which nodes and state keys actually caused the result, which ones are dead weight you can drop, and whether a fix holds up on replay.

![GraphSHAP terminal demo](assets/demo.gif)

It replays masked combinations of your graph (using `ToolVCRTape` so external APIs replay locally instead of getting hit twice), scores each node with Shapley attribution, spots bloated state keys you can slice, and verifies the pruned graph before you ship it. It also includes optional checks for tainted input, missing approval gates, and reward hacking.

Core dependencies: Pydantic v2 and the Python 3.12 standard library. No numpy, scipy, networkx, or z3, and LangGraph is optional.

> **What it found in the wild:**
> - **50 repo GitHub study:** 83.3% (15/18) of 7+ node LangGraph apps decompose into Tarjan biconnected blocks of size <= 5; 66.7% (14/21) of cyclic graphs lack an explicit loop bound in the graph file; 14% have candidate parallel join races.
> - **Live replay on real repos:** Across 10 diverse queries on `FinchainAgent` (`examples/FINCHAIN_10QUERY_LIVE.json`), `analyst_a` (`+0.1703`) and `analyst_b` (`+0.1395`) both came out essential while `analyst_c` contributed `0.0000` (`328,647` tokens saved). On `PIMpulse-AI`, it flagged 3 prunable nodes burning 603 tokens/run and a dead weight state key (`37,491` tokens saved).
> - **Scaling:** Cut a 22 node graph (`4.19M` exact coalitions) down to 159 runs (`26,379x` reduction) with `0.000000` efficiency gap.

## Install

```bash
# Core package (math and graph engine, OTel and Claude Code adapters, audits)
pip install graphshap

# With LangGraph profiling and runtime hooks
pip install "graphshap[langgraph]"

# Optional extras: ui (FastAPI + uvicorn), openai, tokens (tiktoken), or all
pip install "graphshap[all]"

# Try the demo without installing
uvx --from "graphshap[langgraph]" graphshap demo --with-pruned
```

From a local checkout:

```bash
uv sync --dev
uv run pytest -q
```

## Per trace debugging (`n=1`) vs. dataset level pruning (`n >= 10`)

Shapley attribution is always relative to the query set and scorer you pass in. A single query (`n=1`) explains *that* trace; permanently deleting a node requires a diverse dataset (`n >= 10`) plus held out verification.

On `FinchainAgent`, running a single fundamentals query made `analyst_b` (balance sheet risk) look flat (`phi=-0.0046`, `loo=0.0000`). On a balanced 10 query held out set, dropping `analyst_b` caused a **`-0.1500`** score regression—while `v0.4.4`'s `min_pruning_queries=10` guardrail blocked premature deletion (`+0.0000`). Across 10 diverse queries, `analyst_b` scored `+0.1395` (`essential`), leaving only the noisy `analyst_c` branch at `loo=0.0000`.

## Replay Budget & Convergence

Exact Shapley scales as `2^N`, so GraphSHAP relies on three levers to stay tractable without silently misleading you:

* **Graph decomposition:** Across 50 public LangGraph repos (`STUDY_50_REAL_GRAPHS.json`), 83.3% (15/18) of graphs with 7+ nodes decompose into Tarjan biconnected blocks of size `<= 5`, letting `block_exact` run inside small blocks instead of the full global space.
* **KV cache prefix reuse:** Scheduling coalitions in reverse topological Gray code order (`prefix_walk_10` on `Qwen3-14B-4bit`) evaluated 83.0% fewer prompt tokens with a 97.80% cache hit rate (3.7x faster TTFT than random ordering).
* **Sample size before pruning:** In the live `FinchainAgent` held out curve (`examples/FALSE_PRUNING_CURVE_RESULTS.json`), pruning off `n=1` query falsely dropped `analyst_b` and lost `-0.1500` on 10 unseen queries; `v0.4.4`'s `min_pruning_queries=10` guardrail blocked it (`+0.0000`), and `analyst_b` recovered as `essential` from `n=3` onward (`+0.1252` at `n=10`, `pruning_safe=True`).

## Quickstart

Drop `GraphProfiler` onto any compiled LangGraph `app`:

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

Want your coding agent to wire this up automatically? Copy and paste [AGENT_SETUP_SPEC.md](AGENT_SETUP_SPEC.md) into Claude Code, Cursor, Codex, or Antigravity.

### Zero API key quickstart (approval gate + protected keys)

Run `uv run python examples/quickstart_demo.py` (under 1 second, no API keys needed) to see `PROTECTED`, `unexercised`, `unexercised_in_replay`, `statically_dead`, and `prunable` in one report:

```markdown
| Node | Shapley | 95% CI | LOO | Avg Tokens | Class |
| :--- | ---: | :---: | ---: | ---: | :--- |
| `draft_writer` [structural bottleneck] [connectivity drop] | `+0.5000` | `[+0.500, +0.500]` | `+1.0000` | 37.0 | essential |
| `finalizer` | `+0.5000` | `[+0.500, +0.500]` | `+1.0000` | 49.0 | essential |
| `approval_gate` [structural bottleneck] | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 40.0 | PROTECTED |
| `dead_branch` | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 47.0 | prunable |
| `error_handler` | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 0.0 | unexercised |

- [PROTECTED] approval_gate: [structural bottleneck] PROTECTED (listed in protected_nodes): excluded from pruning candidates regardless of replay attribution (phi=+0.000).
- [PRUNABLE] dead_branch: Candidate to prune: near-zero or statistically insignificant causal lift (phi=+0.000) while costing ~47 tokens (0.5ms).
- [UNEXERCISED] error_handler: Ran on 0/10 queries; do not prune without branch-covering inputs.
- [PROTECTED] finalizer.audit_trail: PROTECTED (listed in protected_keys): audit-trail or mandatory key `audit_trail` entering `finalizer` is excluded from pruning.
- [UNEXERCISED_IN_REPLAY] finalizer.retry_hint: Unexercised in replay: `retry_hint` is statically read by ['error_handler'] (e.g., retry, error, or conditional route) that did not fire in this trace. Low coverage — do NOT delete without branch-covering inputs.
- [DEAD_WEIGHT] finalizer.orphan_tag: Statically dead: `orphan_tag` is never read by any node or conditional edge in the graph definition; safe to trim (14 bytes).
```

## How it works

![How GraphSHAP works step by step](assets/pipeline.svg)

![Before, attribution, and after on the demo graph](assets/before_after_graph.svg)

* **Causal attribution and context slicing:** Starts with leave one out checks (`O(N)` calls) and skips full Shapley sampling when the graph behaves additively. If an efficiency residual or peer probe fires, it escalates to exact Shapley for small subgraphs or paired KernelSHAP for larger ones, solved with Modified Gram-Schmidt QR (`_math.py`) and Levenberg-Marquardt damping on collinear matrices. A bitmask `CoalitionCache` caps evaluations at `2^N` per seed. Noisy runs use Welch-Satterthwaite variance pooling and Benjamini-Hochberg FDR control at `q=0.05`.
* **Replay speed and graph structure:** Orders exact runs in reverse topological Gray code order and sampled runs with a nearest neighbor walk weighted by shared prefix length to maximize KV cache hits. `idg.py` uses Cooper-Harvey-Kennedy dominators to separate required choke points from bugs, Tarjan biconnected components (`block_exact`) to split large graphs at articulation points, and Edmonds-Karp min cut to protect essential and `RARE_SLICE_GUARD` keys. `ToolVCRTape` records tool calls to SQLite WAL with secret redaction and RFC 6962 Merkle hashes.
* **Security, taint, and governance (optional):** `security.py` tracks integrity (`UNTRUSTED`, `VERIFIED`, `TRUSTED`) and reader flow (`TaintLabel.join()`) with `realpath` normalization and `DEFAULT_CODING_AGENT_POLICIES`. `check_dominator_gates()` checks reachable sinks for missing approval or declassifier gates. `causal_taint_loo()` shadow replays calls under attenuated observations (levels 1 to 3) so benign reads do not get overblocked. `governance.py` runs dual Shapley attribution to catch `GOODHART_HACK` nodes that boost an internal proxy while hurting an external anchor. `audit.py` checks for writable test anchors, forbidden keys leaking into verifiers, shared model families, missing abort paths, missing cycle safety rails, and AST test tampering (`check_test_tampering()`).
* **Adapters:** Supports **LangGraph** (`adapters.py`, `masking.py`), **Claude Code** transcripts and 14 hook events (`trace.py`, `hooks.py`), **Temporal and Restate** durable logs (`from_durable_log()`), and **OpenTelemetry / Langfuse / LangSmith** plus public benchmark loaders (`otel_import.py`).

Note on cycles: cycles are normal and useful in agent graphs (ReAct loops, self correction, retrieve and grade). Static audit findings flag missing safety rails (`UNBOUNDED_CYCLE`, `UNANCHORED_CYCLE`) rather than cycles themselves, and `detect_ast_loop_bound_with_imports()` follows simple local imports so caps in helper modules count.

## CLI

```bash
uv run graphshap demo --with-pruned                                # simulated bloated vs pruned demo
uv run graphshap ui                                                # local workbench UI
uv run graphshap check latest --baseline main_runs.db --pr-comment # sticky GitHub PR diff comment
uv run graphshap import-claude session.jsonl --out trace.json      # Claude Code JSONL to trace
uv run graphshap goodhart dual_outcomes.json                       # proxy vs anchor Goodhart check
uv run graphshap audit graph.json --policy coding-agent            # taint, gate, and governance audit
uv run graphshap audit graph.json --format sarif --out audit.sarif # SARIF 2.1.0 for GitHub Code Scanning
uv run graphshap hook-handler --enforce                            # Claude Code PreToolUse hook (stdin or --http)
uv run graphshap sandbox --build -- audit graph.json               # run inside Docker (--network=none)
```

## Key results

![Empirical proof: live MLX scaling and 50 repo GitHub study](assets/scaling_and_study.svg)

| Experiment | Model / setup | Result |
| :--- | :--- | :--- |
| Tier 2 synthetic suite | 4 archetypes (`loo` / `adaptive` / `kernelshap`) | `adaptive` hit 100.0% accuracy, 1.000 Harmful F1, 0.000000 max eff. gap (`loo`: 75.0%, 0.500 F1) |
| Live MLX KV cache order | `Qwen3-14B-4bit`, >3.5K shared prefix | `prefix_walk_10`: 83.0% fewer prompt eval tokens and 3.7x faster TTFT than `random_10` (97.8% / 25.8x vs `cold_10`) |
| Live MLX v0.4.0 suite | 5 topologies, Qwen3-14B & Qwen4-35B-A3B | `vcr_merkle_ok=True`, `eff_gap=+0.00000`, Harmful F1 = 1.000 on every topology and both models |
| Large live graphs (11 to 22 nodes) | `Qwen3-14B-4bit`, `use_memo=True` | `eff_gap=+0.000000` on all 14 runs; `mega_enterprise_22`: 159 / 4,194,304 runs (26,379x reduction) in 2.60s |
| Real repo: `FinchainAgent` | 6 node cyclic graph, 10 queries, live `Qwen3-14B-4bit` | 230 runs (3,059 memo hits, 328,647 tok saved, `eff_gap=+0.000000`); `analyst_a` (`+0.1703`) & `analyst_b` (`+0.1395`) essential, `analyst_c` `0.0000` |
| Real repo: `PIMpulse-AI` | 11 node MIT graph, 10 SKUs, `pruning_safe=True` | 550 runs (2,137 memo hits, 301,605 tok saved, `eff_gap=+0.000000`); `hyde` flagged `harmful` (`loo=-0.0650`), `reconcile_vision` (`+0.4144`) essential |
| Held out false pruning curve | `FinchainAgent`, `n=1,3,5,10` vs 10 unseen queries | Naive `n=1` rule falsely pruned `B` (`-0.1500` drop); `v0.4.4` guardrail blocked it (`+0.0000`); `B` recovered as `essential` at `n>=3` |
| 5 MIT/Apache/BSD GitHub repos | Live `Qwen3-14B-4bit`, local stubs (`n=1` exploratory) | 5/5 `eff_gap=+0.000000` in 28.2s total, saving 20,788 tokens |
| 50 repo GitHub study | Static AST + graph theory (5 to 11 nodes) | 83.3% (15/18) of 7+ node graphs decompose into BCC blocks <= 5; 21/50 cyclic (14/21 no bound in file) |

![FinchainAgent real GitHub repo graph and GraphSHAP finding](assets/finchain_real_repo.svg)

![Real repo discovery on Pranjulchaurasiya/PIMpulse-AI](assets/pimpulse_discovery.svg)

On messy unrigged exploratory inputs (`examples/REAL_DISCOVERY_MLX.json`, `n=1–2`, live `Qwen3-14B-4bit`, `eff_gap=+0.000000`), GraphSHAP surfaced 3 sample level pruning candidates burning 603 tokens/run and `dead_weight` state keys in `PIMpulse-AI` (saving 37,491 tokens), and saved 38,657 tokens in `Multi-Agent-Legal-RAG`. Treat `n=1–2` runs as debugging leads until re-run on `n >= 10` queries.

<details>
<summary><strong>Held out false pruning curve</strong> (<code>examples/FALSE_PRUNING_CURVE_RESULTS.json</code>)</summary>

Swept `n=1, 3, 5, 10` fundamentals first training queries on `FinchainAgent` (`Qwen3-14B-4bit`) against a balanced 10 query held out set (`full = 0.8000`, removing `analyst_b` drops to `0.6500` / `-0.1500`, removing `analyst_c` stays `0.8000` / `+0.0000`):

| `n` | `pruning_safe` | `analyst_b` (`phi` / `loo` / class) | Naive held out delta | `v0.4.4` guardrail delta | `eff_gap` | Wall |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `False` | `-0.0046` / `+0.0000` / `structural_bottleneck` | **`-0.1500`** | **`+0.0000`** | `+0.000000` | 35.6s |
| 3 | `False` | `+0.1162` / `+0.1667` / `essential` | `+0.0000` | `+0.0000` | `+0.000000` | 116.0s |
| 5 | `False` | `+0.0721` / `+0.1000` / `essential` | `+0.0000` | `+0.0000` | `+0.000000` | 199.5s |
| 10 | `True` | `+0.1252` / `+0.1833` / `essential` | `+0.0000` | `+0.0000` | `+0.000000` | 426.7s |

</details>

<details>
<summary><strong>Detailed benchmark tables</strong> (Tier 2, MLX KV cache, 5 topologies, 11 to 22 nodes)</summary>

### Tier 2 synthetic suite (`uv run graphshap benchmark --tier2`)

| Mode | Accuracy | Harmful F1 | Top-1 culprit | Class acc | Avg runs | Max eff. gap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `loo` | 75.0% | 0.500 | 0.500 | 0.333 | 16.8 | 2.000000 |
| `adaptive` | 100.0% | 1.000 | 1.000 | 1.000 | 34.0 | 0.000000 |
| `kernelshap` | 100.0% | 1.000 | 1.000 | 1.000 | 34.5 | 0.000000 |

### Live MLX KV cache order (`mlx-community/Qwen3-14B-4bit`)

| Schedule | Runs | Avg Hamming step | Shared prefix nodes | Prompt eval tokens | Hit rate | Mean TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_10` | 10 | 1.8889 | 1.1111 | 40,507 | 0.14% | 9,560.4 ms |
| `random_10` | 10 | 1.8889 | 1.1111 | 5,232 | 87.09% | 1,367.9 ms |
| `prefix_walk_10` | 10 | 1.2222 | 1.8889 | 891 | 97.80% | 370.3 ms |
| `gray_exact_16` | 16 | 1.0000 | 2.2667 | 1,831 | 97.20% | 411.4 ms |

### Live MLX v0.4.0 suite (`examples/LIVE_V02_RESULTS.json`)

| Topology | Adaptive method | Solver | Runs (vs exact) | Cache hits | BCC blocks | Qwen3 wall | Qwen4 wall |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `or_gate_vcr` | `exact_short_circuit` | `exact` | 16 (16) | 11 | 3 | 2.5s (3.5s) | 2.9s (3.3s) |
| `serial_bloat_guard` | `loo` | `exact` | 10 (16) | 1 | 3 | 5.5s (18.0s) | 21.1s (22.1s) |
| `cyclic_draft_critic` | `exact_short_circuit` | `exact` | 17 (16) | 7 | 2 | 11.8s (10.8s) | 16.6s (14.7s) |
| `multi_branch_ensemble` | `adaptive_kernelshap` | `mgs_qr` | 18 (32) | 14 | 1 | 41.2s (68.7s) | 37.4s (66.6s) |
| `eight_node_research_pipeline` | `adaptive_kernelshap` | `mgs_qr` | 50 (256) | 23 | 2 | 10.5s (58.7s) | 8.2s (35.7s) |

`DoVerVerifier` (`temp=0.4`, `3x3` rollouts) returned `verified_pass (improved_above_mde)`, `delta=+1.000`, `mde=0.050` on both models.

### Large live graphs (`examples/LARGE_GRAPH_RESULTS.json`, `examples/LARGE_16_20_RESULTS.json`)

| Graph | Nodes (exact space) | Runs | Cache hits | Tokens saved | BCC blocks / APs | Wall | Eff. gap | Top culprit(s) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `enterprise_11node` | 11 (`2,048`) | 52 | 27 | 0 (`use_memo=False`) | 1 / none | 192.0s | `+0.000000` | `rumor_aggregator` (`-0.3528`), `perf_profiler` (`-0.1632`), `style_nitpicker` (`-0.0654`) |
| `chained_12node_multiblock` | 12 (`4,096`) | 136 | 45 | 0 (`use_memo=False`) | 3 / `gate_1`, `gate_2` | 97.0s | `+0.000000` | `noise_blog` (`-0.2391`) |
| `support_triage_16node` | 16 (`65,536`) | 143 | 52 | 85,864 (`848` memo hits) | 4 / `route_gate`, `merge_gate`, `qa_gate` | 43.3s | `+0.000000` | `stale_policy` (`-0.3583`) |
| `research_pipeline_20node` | 20 (`1,048,576`) | 186 | 61 | 190,174 (`1,418` memo hits) | 5 / `gate_1`..`gate_4` | 27.4s | `+0.000000` | `rumor_x` (`-0.4023`) |

### Ten diverse 15 to 22 node architectures (`examples/TEN_LARGE_GRAPHS_RESULTS.json`)

10/10 hit `eff_gap=+0.000000` in **9.5s total**. Each topology in `examples/run_10_diverse_large_graphs.py` wires 1 live `Qwen3-14B-4bit` node alongside deterministic Python routing and worker nodes, with `use_memo=True` skipping redundant LLM calls across coalitions (compare `enterprise_11node` above, which runs multiple LLM nodes with `use_memo=False` in `192.0s`):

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

*\*On `redundant_or_gate_16`, `stale_3` is one of three symmetric bad retrievers (`stale_1`, `stale_2`, `stale_3`). On `cyclic_multi_critic_16`, GraphSHAP detected both retry cycles and blamed `critic_b` inside `draft_b <-> critic_b`.*

</details>

<details>
<summary><strong>Public GitHub repo audits & 50 repo study</strong> (static AST + live MLX)</summary>

### 5 MIT/Apache/BSD GitHub repos on live MLX (`examples/FIVE_REAL_REPOS_MLX.json`)

| Repo | License | Nodes | Runs (vs exact) | Tokens saved | Wall | Eff. gap | Top essential (`phi`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `vamsigudipati/Multi-Agent-Legal-RAG` | MIT | 6 | 31 (64) | 4,772 | 11.32s | `+0.000000` | `Replanner` (`+0.474`) |
| `USC-FORTIS/AD-AGENT` | BSD-2-Clause | 6 | 31 (64) | 5,199 | 8.58s | `+0.000000` | `reviewer` (`+0.348`) |
| `Adityagupta930/Recruiter-agency-workflow` | Apache-2.0 | 5 | 20 (32) | 649 | 0.62s | `+0.000000` | `assess_skill_set` (`+0.631`) |
| `Chrisolande/MedReportAI` | MIT | 7 | 42 (128) | 6,042 | 5.34s | `+0.000000` | `tools` (`+0.583`) |
| `Pranjulchaurasiya/PIMpulse-AI` | MIT | 11 | 49 (2,048) | 4,126 | 2.30s | `+0.000000` | `confidence_and_report` (`+0.730`) |

### Static AST audits (`examples/REAL_GITHUB_AUDITS.json`, `examples/REAL_GITHUB_AUDITS_V2.json`)

* **Batch 1 (5 repos):** `langchain-ai/open_deep_research` (`deep_researcher.py`, 7 of 8 edges hidden in `Command`/`Send`; `src/legacy/graph.py`, 3 of 8), `Chrisolande/MedReportAI`, `ZhangJinHaHaHa/FinchainAgent`, and `PovedaAqui/cybertrace-ai`.
* **Batch 2 (9 larger repos, 6 to 35 nodes):** `SAMAR-CODE404/backend` (35 nodes, `34.4B` exact coalition space) splits into **34 BCC blocks of max size 2**. AST loop bound detection also eliminated `UNBOUNDED_CYCLE` false positives on `AD-AGENT` and `DIVE`.
* **Local audit (`graph-idea-hunter`):** `extract_insights -> researcher <-> skeptic` (`gemini-2.5-flash`) exported cleanly to SARIF 2.1.0 with `UNANCHORED_CYCLE` (static spec) and `SAME_MODEL_HOMOGENEITY`.

### 50 repo open source LangGraph study (`examples/STUDY_50_REAL_GRAPHS.json`)

5 to 11 nodes (mean 6.48). Static findings are triage signals and should be verified manually:

| Metric | Count | Share |
| :--- | ---: | ---: |
| Graphs with cycles (SCC size > 1) | 21 / 50 | 42.0% |
| Cyclic graphs lacking an explicit AST loop bound in file | 14 / 21 | 66.7% |
| 7+ node graphs decomposing into BCC blocks of max size <= 5 | 15 / 18 | **83.3%** |
| Candidate parallel join race (writer to `END` read elsewhere) | 7 / 50 | 14.0% |
| Edges hidden in `Command(goto=...)` / `Send(...)` | 3 / 50 | 6.0% |
| Bare `except:` (can swallow `GraphInterrupt`) | 3 / 50 | 6.0% |
| `os.system(...)` inside a node | 1 / 50 | 2.0% |

</details>

<details>
<summary><strong>Static trace loading: <code>Kevin355/Who_and_When</code></strong> (184 HuggingFace logs)</summary>

Loaded all 184 JSON logs with `skipped_files=0` (126 Algorithm Generated, 58 Hand Crafted). Because these are static chat logs with no runnable `GraphAdapter`, the table scores simple structural and heuristic baselines rather than counterfactual Shapley replay:

| Baseline | Algorithm Generated (126) Top-1 / Top-3 / MRR | Hand Crafted (58) Top-1 / Top-3 / MRR |
| :--- | ---: | ---: |
| `first_speaker` | 0.4921 / 0.4921 / 0.4921 | 0.0000 / 0.0000 / 0.0000 |
| `last_speaker` | 0.3571 / 0.3571 / 0.3571 | 0.6034 / 0.6034 / 0.6034 |
| `error_keyword` | 0.2460 / 0.2778 / 0.2606 | 0.1207 / 0.1379 / 0.1293 |
| `idg_out_degree` | 0.2698 / 0.9048 / 0.5569 | 0.2931 / 0.9310 / 0.6034 |
| `dom_bottleneck` | 0.3413 / 0.8968 / 0.5946 | 0.2586 / 0.8621 / 0.5739 |

Simple heuristics swing wildly between frameworks (`first_speaker` drops from 49.2% to 0.0%), while degree and dominator rankings keep the culprit in the top 3 around 86% to 93% of the time (average 3.6 unique agents per trace).

</details>

## Verified integrations

* **Claude Code transcripts (`ClaudeCodeAdapter`):** Tested on 5 external GitHub `.jsonl` files (`examples/EXTERNAL_CC_TESTS.json`), parsing 5/5 cleanly with metadata records filtered out by default (`include_metadata=False`).
* **Durable workflow logs (`from_durable_log`):** Tested on 2 real Temporal histories (`indeedeng/iwf`: 32/32; `harvard-edge/cs249r_book`: 19/19) and Restate `sys_journal_events` payloads matching the upstream `EntryType` schema in `restatedev/restate`.
* **OpenTelemetry and W3C stitching (`import_trace_file`):** Tested on real OTLP exports (`BerriAI/litellm`, `jaegertracing/jaeger`, `open-telemetry/opentelemetry-proto`) and multi service W3C `TRACEPARENT` stitching under `claude_code.tool.execution` into anchor nodes.
* **Claude Code hooks (`graphshap hook-handler --enforce`):** Tested end to end over stdin (`exit=2` block / `exit=0` allow) and live over loopback HTTP (`127.0.0.1`, `X-GraphSHAP-Token` auth, 2 MB cap returning `413`, concurrent JSONL writes with file locking).

## Limitations

* **Query coverage and pruning safety:** Shapley attribution is always relative to the query set and scorer you pass in. A single query (`n=1`) is valid for root cause debugging of *that* trace, not for permanently deleting a node. `GraphProfiler` defaults to `min_pruning_queries=10`, emits `LOW_QUERY_COVERAGE` and `UNEXERCISED_BRANCH` warnings, refuses to label unexercised branches `prunable`, and marks low sample candidates `prunable_on_sample`. The 5 MIT/Apache/BSD repo runs (`FIVE_REAL_REPOS_MLX.json`), messy discovery runs (`REAL_DISCOVERY_MLX.json`), and large synthetic scaling runs (`LARGE_GRAPH_RESULTS.json`, `LARGE_16_20_RESULTS.json`, `TEN_LARGE_GRAPHS_RESULTS.json`) used `n=1–2` queries, so treat them as per trace attribution or solver scaling runs rather than standalone production pruning verdicts.
* `SideEffectGuard` hooks Python's `socket.connect` as a CI tripwire; it is not an OS sandbox. For hard network isolation, use `graphshap sandbox --build -- audit graph.json` (`--network=none --read-only --tmpfs /tmp`).
* Counterfactual Shapley replay is tested on runnable 4 to 22 node LangGraph topologies (including `FinchainAgent` and 5 MIT/Apache/BSD GitHub repos). `Who_and_When` is static log ingestion only because those HuggingFace files have no runnable graph, and all 184 logs are failures (so false accusation rate cannot be measured on it, and shared question groups appear across subsets).
* Paid Anthropic and OpenAI prompt cache billing headers (`cache_read_input_tokens`, `cached_tokens`) require paid API credits; local MLX KV cache benchmarks are already recorded above.

## License

MIT
