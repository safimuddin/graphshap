## GraphSHAP Report: `enterprise_11node_review_local` (Live Run)

- **Run ID:** `48b662fe1b`
- **Baseline Score:** `0.1250` (empty baseline `0.0000`)
- **Method:** `monte_carlo` (134 runs, 638 cache hits, ~236352 tokens saved)

| Node | Shapley | 95% CI | LOO | Avg Tokens | Class |
| :--- | ---: | :---: | ---: | ---: | :--- |
| `security_auditor` | `+0.1875` | `[-0.025, +0.400]` | `+0.1250` | 248.0 | essential |
| `risk_scorer` | `+0.0312` | `[-0.030, +0.092]` | `+0.1250` | 1106.0 | essential |
| `executive_formatter` | `+0.0312` | `[-0.030, +0.092]` | `+0.1250` | 1536.0 | essential |
| `intake_classifier` | `+0.0000` | `[+0.000, +0.000]` | `+0.1250` | 41.0 | essential |
| `fast_responder` | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 0.0 | prunable |
| `style_nitpicker` | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 236.0 | prunable |
| `rumor_aggregator` | `+0.0000` | `[+0.000, +0.000]` | `-0.5000` | 79.0 | harmful |
| `compliance_checker` | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 684.0 | prunable |
| `draft_report` | `+0.0000` | `[+0.000, +0.000]` | `+0.1250` | 1323.0 | essential |
| `adversarial_critic` | `+0.0000` | `[+0.000, +0.000]` | `+0.0000` | 1328.0 | prunable |
| `perf_profiler` | `-0.1250` | `[-0.267, +0.017]` | `-0.2500` | 245.0 | harmful |

### Actionable Findings
- [HARMFUL] perf_profiler: Prune or isolate: degrades output quality (phi=-0.125) while spending ~245 tokens (4046.8ms). Inspect Context Slicer for poisoning keys.
- [PRUNABLE] fast_responder: Candidate to prune: near-zero causal lift (phi=+0.000) while costing ~0 tokens (0.0ms).
- [PRUNABLE] style_nitpicker: Candidate to prune: near-zero causal lift (phi=+0.000) while costing ~236 tokens (4046.5ms).
- [HARMFUL] rumor_aggregator: Prune or isolate: harmful under Leave-One-Out (LOO=-0.500, MC phi=+0.000; increase max_replays for tighter Shapley confidence).
- [PRUNABLE] compliance_checker: Candidate to prune: near-zero causal lift (phi=+0.000) while costing ~684 tokens (0.0ms).
- [PRUNABLE] adversarial_critic: Candidate to prune: near-zero causal lift (phi=+0.000) while costing ~1328 tokens (0.0ms).
- [CONTEXT_POISONING] risk_scorer.unverified_rumors: Slice out `unverified_rumors` before `risk_scorer`: removing it improves score by +0.500 and trims ~150 chars of noisy context.
- [CONTEXT_POISONING] risk_scorer.perf_findings: Slice out `perf_findings` before `risk_scorer`: removing it improves score by +0.250 and trims ~180 chars of noisy context.
- [DEAD_WEIGHT] adversarial_critic.draft: Safe to drop `draft` entering `adversarial_critic`: score unchanged (+0.000) while saving ~180 chars of context.
- [DEAD_WEIGHT] adversarial_critic.revision_count: Safe to drop `revision_count` entering `adversarial_critic`: score unchanged (+0.000) while saving ~223 chars of context.
- [DEAD_WEIGHT] compliance_checker.security_findings: Safe to drop `security_findings` entering `compliance_checker`: score unchanged (+0.000) while saving ~180 chars of context.
- [DEAD_WEIGHT] compliance_checker.style_notes: Safe to drop `style_notes` entering `compliance_checker`: score unchanged (+0.000) while saving ~180 chars of context.
- [DEAD_WEIGHT] draft_report.compliance_status: Safe to drop `compliance_status` entering `draft_report`: score unchanged (+0.000) while saving ~51 chars of context.
- [DEAD_WEIGHT] draft_report.revision_count: Safe to drop `revision_count` entering `draft_report`: score unchanged (+0.000) while saving ~43 chars of context.
- [DEAD_WEIGHT] executive_formatter.critic_feedback: Safe to drop `critic_feedback` entering `executive_formatter`: score unchanged (+0.000) while saving ~41 chars of context.
