"""Token counting, usage_metadata extraction, and 3-regime KV-cache pricing models."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

TokenSource = Literal["provider_usage", "tiktoken", "heuristic_utf8"]
PricingRegime = Literal["uncached", "cache_write_read", "storage_ttl", "local_compute"]


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized token usage breakdown including cache and reasoning tokens."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    source: TokenSource = "heuristic_utf8"
    input_includes_cache: bool | None = None
    provider: str | None = None

    @property
    def uncached_input_tokens(self) -> int:
        if self.input_includes_cache is True:
            return max(0, self.input_tokens - self.cache_read_tokens - self.cache_creation_tokens)
        return max(0, self.input_tokens)

    @property
    def total_input_tokens(self) -> int:
        if self.input_includes_cache is True:
            return max(self.input_tokens, self.cache_read_tokens + self.cache_creation_tokens)
        return max(0, self.input_tokens) + self.cache_read_tokens + self.cache_creation_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens if self.input_includes_cache is False else self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class PricingModel:
    """Provider pricing profile supporting uncached, cache write/read, storage TTL, and local compute."""

    name: str
    regime: PricingRegime
    input_per_1k_usd: float = 0.003
    output_per_1k_usd: float = 0.015
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.10
    storage_per_mtok_hour_usd: float = 0.0
    ttl_hours: float = 1.0
    expected_reuses: float = 5.0
    min_cacheable_prefix: int = 1024
    input_includes_cache: bool = True
    long_context_threshold: int = 0
    long_context_multiplier: float = 1.0
    local_prefill_ms_per_1k: float = 0.0

    def compute_cost(
        self,
        usage: TokenUsage,
        *,
        cache_miss_penalty: bool = False,
        miss_rate_override: float | None = None,
    ) -> float:
        """Compute USD cost for a single call (0.0 for local_compute)."""
        if self.regime == "local_compute":
            return 0.0

        includes_cache = (
            usage.input_includes_cache
            if usage.input_includes_cache is not None
            else self.input_includes_cache
        )
        # Honor explicit provider semantics (Anthropic excludes cache; OpenAI includes cached_tokens)
        if includes_cache and (
            usage.cache_read_tokens + usage.cache_creation_tokens <= usage.input_tokens
        ):
            uncached_in = max(
                0,
                usage.input_tokens - usage.cache_read_tokens - usage.cache_creation_tokens,
            )
        else:
            uncached_in = max(0, usage.input_tokens)

        cache_read = usage.cache_read_tokens
        cache_write = usage.cache_creation_tokens
        total_in = uncached_in + cache_read + cache_write

        tier_mult = (
            self.long_context_multiplier
            if (self.long_context_threshold > 0 and total_in > self.long_context_threshold)
            else 1.0
        )
        r_in = self.input_per_1k_usd * tier_mult
        r_out = self.output_per_1k_usd * tier_mult

        if miss_rate_override is not None and cache_read > 0:
            miss_toks = int(round(cache_read * max(0.0, min(1.0, miss_rate_override))))
            cache_read -= miss_toks
            cache_write += miss_toks

        if cache_miss_penalty and cache_read > 0:
            cache_write += cache_read
            cache_read = 0

        if self.regime == "uncached":
            return (
                (uncached_in + cache_read + cache_write) / 1000.0 * r_in
                + (usage.output_tokens + usage.reasoning_tokens) / 1000.0 * r_out
            )

        eligible = (uncached_in + cache_read + cache_write) >= self.min_cacheable_prefix
        if not eligible:
            base_in = (uncached_in + cache_read + cache_write) / 1000.0 * r_in
            return base_in + (usage.output_tokens + usage.reasoning_tokens) / 1000.0 * r_out

        cost = (
            uncached_in / 1000.0 * r_in
            + cache_write / 1000.0 * (r_in * self.cache_write_multiplier)
            + cache_read / 1000.0 * (r_in * self.cache_read_multiplier)
            + (usage.output_tokens + usage.reasoning_tokens) / 1000.0 * r_out
        )
        if self.regime == "storage_ttl" and (cache_read + cache_write) > 0:
            cached_mtok = (cache_read + cache_write) / 1_000_000.0
            cost += (
                cached_mtok
                * self.ttl_hours
                * self.storage_per_mtok_hour_usd
                / max(1.0, self.expected_reuses)
            )
        return cost


DEFAULT_PRICING_REGIMES: dict[str, PricingModel] = {
    "anthropic_cache_1.25x_0.10x": PricingModel(
        name="anthropic_cache_1.25x_0.10x",
        regime="cache_write_read",
        input_per_1k_usd=0.003,
        output_per_1k_usd=0.015,
        cache_write_multiplier=1.25,
        cache_read_multiplier=0.10,
        input_includes_cache=False,
    ),
    "openai_gpt5_1.0x_0.10x": PricingModel(
        name="openai_gpt5_1.0x_0.10x",
        regime="cache_write_read",
        input_per_1k_usd=0.0025,
        output_per_1k_usd=0.010,
        cache_write_multiplier=1.0,
        cache_read_multiplier=0.10,
        input_includes_cache=True,
    ),
    "openai_gpt4o_1.0x_0.50x": PricingModel(
        name="openai_gpt4o_1.0x_0.50x",
        regime="cache_write_read",
        input_per_1k_usd=0.0025,
        output_per_1k_usd=0.010,
        cache_write_multiplier=1.0,
        cache_read_multiplier=0.50,
        input_includes_cache=True,
    ),
    "local_mlx": PricingModel(
        name="local_mlx",
        regime="local_compute",
        input_per_1k_usd=0.0,
        output_per_1k_usd=0.0,
        local_prefill_ms_per_1k=45.0,
    ),
}


def sweep_pricing_regimes(
    usages: list[TokenUsage],
    *,
    regimes: dict[str, PricingModel] | None = None,
    warm_miss_rate: float = 0.35,
) -> dict[str, dict[str, float]]:
    """Compute realized $/trace across all pricing regimes plus a 35% warm-streak cache-miss sweep."""
    active = regimes or {
        k: v for k, v in DEFAULT_PRICING_REGIMES.items() if v.regime != "local_compute"
    }
    out: dict[str, dict[str, float]] = {}
    for name, model in active.items():
        base_cost = sum(model.compute_cost(u) for u in usages)
        miss_cost = sum(model.compute_cost(u, miss_rate_override=warm_miss_rate) for u in usages)
        uncached = PricingModel(
            name=f"{name}_uncached",
            regime="uncached",
            input_per_1k_usd=model.input_per_1k_usd,
            output_per_1k_usd=model.output_per_1k_usd,
            input_includes_cache=model.input_includes_cache,
        )
        uncached_cost = sum(uncached.compute_cost(u) for u in usages)
        out[name] = {
            "cached_usd": round(base_cost, 6),
            "warm_miss_sweep_usd": round(miss_cost, 6),
            "uncached_usd": round(uncached_cost, 6),
        }
    return out


class TokenCounter(Protocol):
    """Protocol returning (token_count, source)."""

    def count(self, value: Any) -> tuple[int, TokenSource]: ...


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize any Python value to compact UTF-8 JSON bytes for exact byte accounting."""
    if isinstance(value, bytes):
        return value
    if hasattr(value, "model_dump"):
        try:
            value = value.model_dump()
        except Exception:
            value = str(value)
    try:
        text = json.dumps(value, default=str, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        text = str(value)
    return text.encode("utf-8", errors="replace")


def payload_byte_size(value: Any) -> int:
    """Return exact UTF-8 byte length of compact canonical serialization."""
    if value is None:
        return 0
    return len(canonical_json_bytes(value))


def heuristic_utf8_tokens(value: Any) -> int:
    """Zero-dependency offline token estimate accounting for ASCII vs multi-byte UTF-8 density."""
    if value is None:
        return 0
    raw = canonical_json_bytes(value)
    if not raw:
        return 0
    ascii_chars = sum(1 for b in raw if b < 128)
    non_ascii_bytes = len(raw) - ascii_chars
    est = ascii_chars / 4.0 + non_ascii_bytes / 3.0
    return max(1, int(round(est)))


class DefaultTokenCounter:
    """Offline-safe token counter using cached tiktoken when available, else UTF-8 heuristic."""

    def __init__(self, *, allow_tiktoken: bool = False, encoding_name: str = "cl100k_base") -> None:
        self._enc: Any = None
        if allow_tiktoken and importlib.util.find_spec("tiktoken") is not None:
            try:
                import tiktoken  # type: ignore[import-not-found]

                # Only load if already available locally without raising network errors
                self._enc = tiktoken.get_encoding(encoding_name)
            except Exception:
                self._enc = None

    def count(self, value: Any) -> tuple[int, TokenSource]:
        if value is None:
            return 0, "heuristic_utf8"
        if self._enc is not None:
            try:
                text = canonical_json_bytes(value).decode("utf-8", errors="replace")
                return len(self._enc.encode(text)), "tiktoken"
            except Exception:
                pass
        return heuristic_utf8_tokens(value), "heuristic_utf8"


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _extract_single_message_usage(msg: Any) -> TokenUsage | None:
    meta = getattr(msg, "usage_metadata", None)
    if not isinstance(meta, dict):
        return None
    inp = meta.get("input_tokens")
    out = meta.get("output_tokens")
    if not (_is_real_int(inp) and _is_real_int(out)):
        return None
    in_details = meta.get("input_token_details") or {}
    out_details = meta.get("output_token_details") or {}
    cache_read = in_details.get("cache_read", 0) if isinstance(in_details, dict) else 0
    cache_create = in_details.get("cache_creation", 0) if isinstance(in_details, dict) else 0
    reasoning = out_details.get("reasoning", 0) if isinstance(out_details, dict) else 0
    return TokenUsage(
        input_tokens=int(inp),
        output_tokens=int(out),
        cache_read_tokens=int(cache_read) if _is_real_int(cache_read) else 0,
        cache_creation_tokens=int(cache_create) if _is_real_int(cache_create) else 0,
        reasoning_tokens=int(reasoning) if _is_real_int(reasoning) else 0,
        source="provider_usage",
    )


def _iter_messages(value: Any) -> list[Any]:
    found: list[Any] = []
    if hasattr(value, "usage_metadata") and isinstance(getattr(value, "usage_metadata"), dict):
        found.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            found.extend(_iter_messages(v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(_iter_messages(item))
    elif hasattr(value, "model_dump") and hasattr(value.__class__, "model_fields"):
        for fname in value.__class__.model_fields:
            found.extend(_iter_messages(getattr(value, fname, None)))
    return found


def extract_llm_token_usage(
    payload: Any,
    prior_state: Any | None = None,
) -> TokenUsage | None:
    """Extract new provider TokenUsage from `payload`, skipping messages already in `prior_state`.

    Prevents double-counting when LangGraph nodes return accumulated `messages` lists.
    """
    prior_ids: set[Any] = set()
    if prior_state is not None:
        for pm in _iter_messages(prior_state):
            mid = getattr(pm, "id", None)
            prior_ids.add(mid if mid is not None else id(pm))

    in_sum = 0
    out_sum = 0
    cr_sum = 0
    cc_sum = 0
    rs_sum = 0
    seen: set[Any] = set()
    found_any = False

    for msg in _iter_messages(payload):
        mid = getattr(msg, "id", None)
        key = mid if mid is not None else id(msg)
        if key in prior_ids or key in seen:
            continue
        seen.add(key)
        usage = _extract_single_message_usage(msg)
        if usage is not None:
            in_sum += usage.input_tokens
            out_sum += usage.output_tokens
            cr_sum += usage.cache_read_tokens
            cc_sum += usage.cache_creation_tokens
            rs_sum += usage.reasoning_tokens
            found_any = True

    if not found_any:
        return None
    return TokenUsage(
        input_tokens=in_sum,
        output_tokens=out_sum,
        cache_read_tokens=cr_sum,
        cache_creation_tokens=cc_sum,
        reasoning_tokens=rs_sum,
        source="provider_usage",
    )
