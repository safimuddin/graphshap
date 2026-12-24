# GraphSHAP Agent Setup Spec

Copy and paste the prompt block below into your coding agent (Claude Code, Cursor, Codex, or Antigravity) inside any Python project that uses LangGraph, Claude Code logs/hooks, OpenTelemetry, or Temporal/Restate.

```text
Integrate GraphSHAP (`pip install graphshap` or `pip install "graphshap[langgraph]"`) into this repository without changing core runtime behavior or modifying existing business logic.

GOALS
1. Inspect the repository first and detect what runtime it uses:
   - LangGraph (`StateGraph` / `CompiledStateGraph`)
   - Claude Code transcripts (`~/.claude/projects/*.jsonl`) or hooks (`PreToolUse`)
   - OpenTelemetry / Langfuse / LangSmith trace exports
   - Temporal / Restate event logs
2. Install only the minimal package needed:
   - Core (no LangGraph): `pip install graphshap`
   - LangGraph integration: `pip install "graphshap[langgraph]"`
   - Optional UI: `pip install "graphshap[ui]"`
   - Quick sanity check with zero setup: `uvx --from "graphshap[langgraph]" graphshap demo --with-pruned`
3. Do NOT hardcode, print, or commit any API keys. Read credentials strictly from environment variables. Keep `.graphshap/` and `*.db` in `.gitignore`.
4. Add a minimal, non-invasive integration script `scripts/profile_graph.py` (adapt to the repo's real compiled graph and scorer):

   a) For LangGraph repos:
      - Import the repo's existing compiled graph (`app`) and build a deterministic scorer returning a float in `[0.0, 1.0]` (prefer real unit tests, schema checks, or `contains_scorer` over loose LLM judges).
      - Run `GraphProfiler`:
        ```python
        from graphshap import GraphProfiler, RunStore, contains_scorer

        report = GraphProfiler(
            app=app,
            scorer=scorer,  # replace with your real evaluator
            graph_name="<repo_name>",
            mode="adaptive",
            use_memo=True,
            run_context_slicer=True,
        ).run(eval_dataset)

        RunStore(".graphshap/runs.db").save(report)
        print(report.to_markdown())
        ```
      - For external API or side-effecting tools, wrap them with `ToolVCRTape` so counterfactual replays stay offline and never trigger duplicate writes or repeat API charges.
      - Never delete a node labeled `structural_bottleneck`, `required_sink`, or `unexercised`; pass at least `n >= 10` diverse queries before pruning (`pruning_safe=True`) and confirm with `DoVerVerifier` / tests.

   b) For non-LangGraph repos (static audit / CI):
      - Export the graph topology JSON (`entry`, `nodes`, `edges`, `node_roles`, optional `node_taint`, `node_paths`).
      - Run:
        ```bash
        graphshap audit graph.json --policy coding-agent --format sarif --out audit.sarif
        ```
      - For Claude Code transcripts:
        ```bash
        graphshap import-claude path/to/session.jsonl --out .graphshap/trace.json
        graphshap audit .graphshap/trace.json --format sarif --out .graphshap/audit.sarif
        ```
      - For Claude Code `PreToolUse` hooks (blocks untrusted writes to configs/hooks/tests and secrets leaving via PR comments/curl with exit code 2):
        ```bash
        graphshap hook-handler --enforce --trace-out .graphshap/live_trace.jsonl
        ```
      - For hard network isolation during offline replay, run via `graphshap sandbox --build -- audit graph.json`.

5. Optionally add a CI check (`.github/workflows/graphshap.yml`) running:
   ```bash
   graphshap check latest --baseline main_runs.db --pr-comment
   ```
   (Exit 1 only on verified regression or budget breach; exit 0 on inconclusive or missing baseline.)

6. Run the new script once on a small evaluation slice, verify all existing tests still pass, and report:
   - What runtime and graph topology were detected (nodes, cycles, articulation points)
   - `eff_gap` (must be `0.000000` or near zero), `total_graph_runs`, `tokens_saved`
   - Any `harmful` nodes, `dead_weight` state keys, `UNBOUNDED_CYCLE` / `UNANCHORED_CYCLE` findings, or `structural_bottleneck` nodes
   - Any files added and exact commands to reproduce
```

## Notes

- Core `graphshap` uses only Pydantic v2 and the Python 3.12 standard library (zero `numpy`, `scipy`, `networkx`, or `z3`, and `langgraph` is optional via lazy imports).
- Also works via `python -m graphshap <subcommand>`.
- Package page: https://pypi.org/project/graphshap/
- Full documentation and benchmarks: https://github.com/safimuddin/graphshap
