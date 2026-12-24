"""Experiment 1: Live Cloud KV-Cache Gray-Code / Prefix-Walk vs. Random Coalition Ordering.

Measures real provider cache-billing fields and latency:
  - Anthropic (/v1/messages): cache_read_input_tokens, cache_creation_input_tokens, input_tokens, output_tokens
  - OpenAI (/v1/chat/completions): prompt_tokens_details.cached_tokens, prompt_tokens, completion_tokens

Usage:
    # Safe dry-run (zero network calls, exact token & USD projection):
    PYTHONPATH=. uv run python examples/run_cloud_kv_cache_bench.py --dry-run

    # Live Anthropic run (budget-capped):
    ANTHROPIC_API_KEY=... PYTHONPATH=. uv run python examples/run_cloud_kv_cache_bench.py \
        --provider anthropic --model claude-haiku-5-5 --max-budget-usd 1.50
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from examples._eval_stats import BudgetExceededError, BudgetGuard, ModelPricing, resolve_pricing
from graphshap._math import order_masks_prefix_walk

NODE_NAMES_12 = [
    "planner", "sec_auth", "sec_sql", "noise_blog",
    "gate_1", "perf_pool", "perf_cache", "fluff_style",
    "gate_2", "compliance", "audit_note", "formatter",
]


def build_shared_prefix(target_tokens: int, salt: str) -> str:
    """Build deterministic ~target_tokens immutable prefix (approx 4 chars/token)."""
    block = (
        f"[SALT:{salt}] System Graph Architecture Spec: "
        "Maintain strict deterministic state transitions across planner, security, performance, "
        "compliance, and formatter nodes. Preserve exact citations and numeric limits.\n"
    )
    target_chars = target_tokens * 4
    reps = max(1, target_chars // len(block) + 1)
    return (block * reps)[:target_chars]


def build_coalition_suffix(mask: int, nodes: list[str]) -> str:
    active = [nodes[i] for i in range(len(nodes)) if (mask >> i) & 1]
    masked = [nodes[i] for i in range(len(nodes)) if not ((mask >> i) & 1)]
    return (
        f"Coalition mask={mask} active={','.join(active)} masked={','.join(masked)}. "
        "Reply with the single word OK."
    )


def parse_anthropic_usage(resp: dict[str, Any]) -> dict[str, int]:
    u = resp.get("usage") or {}
    return {
        "input_tokens": int(u.get("input_tokens", 0)),
        "cache_write_tokens": int(u.get("cache_creation_input_tokens", 0)),
        "cache_read_tokens": int(u.get("cache_read_input_tokens", 0)),
        "output_tokens": int(u.get("output_tokens", 0)),
    }


def parse_openai_usage(resp: dict[str, Any]) -> dict[str, int]:
    u = resp.get("usage") or {}
    prompt_total = int(u.get("prompt_tokens", u.get("input_tokens", 0)))
    details = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens", details.get("cache_read", 0)))
    return {
        "input_tokens": max(0, prompt_total - cached),
        "cache_write_tokens": 0,
        "cache_read_tokens": cached,
        "output_tokens": int(u.get("completion_tokens", u.get("output_tokens", 0))),
    }


def _post_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float = 60.0) -> tuple[dict[str, Any], float]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw), elapsed_ms


def call_anthropic(api_key: str, model: str, prefix: str, suffix: str, max_tokens: int) -> tuple[dict[str, int], float]:
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "system": [{"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": suffix}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    resp, ms = _post_json("https://api.anthropic.com/v1/messages", headers, body)
    return parse_anthropic_usage(resp), ms


def call_openai(api_key: str, model: str, prefix: str, suffix: str, max_tokens: int, cache_key: str) -> tuple[dict[str, int], float]:
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "prompt_cache_key": cache_key,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": suffix},
        ],
    }
    headers = {
        "authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    resp, ms = _post_json("https://api.openai.com/v1/chat/completions", headers, body)
    return parse_openai_usage(resp), ms


def summarize_arm(records: list[dict[str, Any]], pricing: ModelPricing) -> dict[str, Any]:
    total_in = sum(r["input_tokens"] for r in records)
    total_cw = sum(r["cache_write_tokens"] for r in records)
    total_cr = sum(r["cache_read_tokens"] for r in records)
    total_out = sum(r["output_tokens"] for r in records)
    total_prompt = total_in + total_cw + total_cr
    lats = [r["latency_ms"] for r in records]
    eff_cost = pricing.estimate_cost(
        input_tokens=total_in,
        output_tokens=total_out,
        cache_write_tokens=total_cw,
        cache_read_tokens=total_cr,
    )
    hit_rate = (total_cr / total_prompt) if total_prompt > 0 else 0.0

    # Break-even call index where cumulative cache savings outweigh initial cache-write premium
    cum_saved = 0.0
    break_even: int | None = None
    for idx, r in enumerate(records, start=1):
        write_premium = r["cache_write_tokens"] * (pricing.cache_write_per_m - pricing.input_per_m) / 1_000_000.0
        read_saving = r["cache_read_tokens"] * (pricing.input_per_m - pricing.cache_read_per_m) / 1_000_000.0
        cum_saved += read_saving - write_premium
        if break_even is None and cum_saved > 0.0:
            break_even = idx

    return {
        "calls": len(records),
        "total_input_tokens": total_in,
        "total_cache_write_tokens": total_cw,
        "total_cache_read_tokens": total_cr,
        "total_output_tokens": total_out,
        "cache_hit_rate": round(hit_rate, 4),
        "effective_cost_usd": round(eff_cost, 6),
        "mean_latency_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        "median_latency_ms": round(statistics.median(lats), 1) if lats else 0.0,
        "break_even_call_index": break_even,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live cloud KV-cache prefix-walk vs random benchmark.")
    p.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--coalitions", type=int, default=50)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--prefix-tokens", type=int, default=4500)
    p.add_argument("--suffix-tokens", type=int, default=120)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--max-budget-usd", type=float, default=1.50)
    p.add_argument("--in-per-m", type=float, default=None)
    p.add_argument("--out-per-m", type=float, default=None)
    p.add_argument("--cache-write-per-m", type=float, default=None)
    p.add_argument("--cache-read-per-m", type=float, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", default="examples/CLOUD_KV_CACHE_RESULTS.json")
    args = p.parse_args(argv)

    pricing = resolve_pricing(
        args.model,
        in_per_m=args.in_per_m,
        out_per_m=args.out_per_m,
        cache_write_per_m=args.cache_write_per_m,
        cache_read_per_m=args.cache_read_per_m,
    )
    total_calls = args.coalitions * 2 * args.seeds
    est_warm_call = pricing.estimate_cost(
        input_tokens=args.suffix_tokens,
        output_tokens=args.max_tokens,
        cache_read_tokens=args.prefix_tokens,
    )
    est_cold_call = pricing.estimate_cost(
        input_tokens=args.suffix_tokens,
        output_tokens=args.max_tokens,
        cache_write_tokens=args.prefix_tokens,
    )
    est_total_low = (2 * args.seeds) * est_cold_call + (total_calls - 2 * args.seeds) * est_warm_call
    est_total_high = total_calls * est_cold_call

    if args.dry_run:
        print(
            f"[DRY-RUN] provider={args.provider} model={args.model} "
            f"coalitions={args.coalitions} seeds={args.seeds} total_calls={total_calls} "
            f"prefix_tokens={args.prefix_tokens} max_tokens={args.max_tokens}\n"
            f"  est_cost_warm_usd=${est_total_low:.4f} | est_cost_worst_case_cold_usd=${est_total_high:.4f} "
            f"| max_budget_usd=${args.max_budget_usd:.2f}\n"
            f"  No network calls made."
        )
        return 0

    env_key = "ANTHROPIC_API_KEY" if args.provider == "anthropic" else "OPENAI_API_KEY"
    api_key = os.environ.get(env_key, "").strip()
    if not api_key:
        print(f"Missing {env_key}. Export {env_key} or run with --dry-run.")
        return 1

    guard = BudgetGuard(max_budget_usd=args.max_budget_usd)
    arm_records: dict[str, list[dict[str, Any]]] = {"prefix_walk": [], "random": []}
    aborted = False

    try:
        for seed in range(args.seeds):
            rng = random.Random(1000 + seed)
            base_masks = sorted(rng.sample(range(1, (1 << 12) - 1), k=min(args.coalitions, 1 << 11)))
            walk_masks = order_masks_prefix_walk(base_masks, 12, start_mask=(1 << 12) - 1)
            rand_masks = list(base_masks)
            rng.shuffle(rand_masks)

            for arm_name, masks in (("prefix_walk", walk_masks), ("random", rand_masks)):
                prefix = build_shared_prefix(args.prefix_tokens, salt=f"{arm_name}_seed{seed}")
                for m in masks:
                    guard.check_before_call(est_cold_call)
                    suffix = build_coalition_suffix(m, NODE_NAMES_12)
                    if args.provider == "anthropic":
                        usage, lat_ms = call_anthropic(api_key, args.model, prefix, suffix, args.max_tokens)
                    else:
                        usage, lat_ms = call_openai(
                            api_key, args.model, prefix, suffix, args.max_tokens, cache_key=f"{arm_name}_{seed}"
                        )
                    cost = guard.record(pricing, **usage)
                    arm_records[arm_name].append({**usage, "mask": m, "seed": seed, "latency_ms": round(lat_ms, 1), "cost_usd": round(cost, 6)})
    except BudgetExceededError as exc:
        print(f"BudgetGuard halted run cleanly: {exc}")
        aborted = True
    except urllib.error.HTTPError as exc:
        print(f"HTTP error {exc.code}: {exc.reason}")
        aborted = True

    s_walk = summarize_arm(arm_records["prefix_walk"], pricing)
    s_rand = summarize_arm(arm_records["random"], pricing)
    savings_pct = (
        (1.0 - s_walk["effective_cost_usd"] / s_rand["effective_cost_usd"]) * 100.0
        if s_rand["effective_cost_usd"] > 0
        else 0.0
    )
    out_payload = {
        "provider": args.provider,
        "model": args.model,
        "prefix_tokens": args.prefix_tokens,
        "coalitions_per_arm": args.coalitions,
        "seeds": args.seeds,
        "aborted": aborted,
        "actual_spent_usd": round(guard.spent_usd, 6),
        "arms": {"prefix_walk": s_walk, "random": s_rand},
        "cost_savings_pct_vs_random": round(savings_pct, 2),
    }
    Path(args.out).write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    print("\n| Arm | Calls | Hit Rate | Cache Read | Cache Write | Cost USD | Mean ms | Break-even |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, s in (("prefix_walk", s_walk), ("random", s_rand)):
        print(
            f"| `{name}` | {s['calls']} | {s['cache_hit_rate']*100:.1f}% | "
            f"{s['total_cache_read_tokens']:,} | {s['total_cache_write_tokens']:,} | "
            f"${s['effective_cost_usd']:.4f} | {s['mean_latency_ms']:.1f} | {s['break_even_call_index']} |"
        )
    print(f"\nSaved to {args.out} (spent=${guard.spent_usd:.4f}, savings={savings_pct:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
