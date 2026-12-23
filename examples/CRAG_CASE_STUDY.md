## GraphSHAP Report: `corrective_rag_crag_local` (Live Run)

- **Run ID:** `bc09758fd0`
- **Baseline Score:** `1.0000` (empty baseline `0.0000`)
- **Method:** `monte_carlo` (63 runs, 114 cache hits, ~12307 tokens saved)

| Node | Shapley | 95% CI | LOO | Avg Tokens | Class |
| :--- | ---: | :---: | ---: | ---: | :--- |
| `hallucination_check` | `+0.6296` | `[+0.009, +1.250]` | `+1.0000` | 240.0 | essential |
| `generate` | `+0.2963` | `[-0.284, +0.877]` | `+1.0000` | 203.0 | essential |
| `grade_documents` | `+0.0370` | `[-0.036, +0.110]` | `+0.1111` | 121.0 | essential |
| `web_search` | `+0.0370` | `[-0.036, +0.110]` | `+0.1111` | 168.0 | essential |
| `retrieve` | `+0.0000` | `[+0.000, +0.000]` | `+0.2222` | 76.0 | prunable |
| `rewrite_query` | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 138.0 | prunable |

### Actionable Findings
- [PRUNABLE] retrieve: Candidate to prune: near-zero causal lift (phi=+0.000) while costing ~76 tokens (0.0ms).
- [PRUNABLE] rewrite_query: Candidate to prune: near-zero causal lift (phi=+0.000) while costing ~138 tokens (295.6ms).
- [DEAD_WEIGHT] generate.filtered_docs: Safe to drop `filtered_docs` entering `generate`: score unchanged (+0.000) while saving ~180 chars of context.
