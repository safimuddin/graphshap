"""Built-in scoring functions for deterministic, schema, composite, and LLM-as-judge evals."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from graphshap.shapley import ScorerFn

# Strict bounded numeric score matcher: rejects substrings inside "10", "0-1", etc.
_SCORE_RE = re.compile(r"(?<![\d.\-])(?:1(?:\.0+)?|0(?:\.\d+)?)(?![\d.\-])")


def exact_match_scorer(output_key: str, expected_key: str = "expected") -> ScorerFn:
    """Return 1.0 if normalized output[output_key] equals example[expected_key], else 0.0."""

    def _score(example: dict[str, Any], output: dict[str, Any]) -> float:
        got = str(output.get(output_key, "")).strip().lower()
        want = str(example.get(expected_key, "")).strip().lower()
        return 1.0 if (want and got == want) else 0.0

    return _score


def contains_scorer(
    output_key: str,
    required_key: str = "required_terms",
    forbidden_key: str | None = "forbidden_terms",
) -> ScorerFn:
    """Score output based on fraction of required terms present minus penalty for forbidden terms."""

    def _score(example: dict[str, Any], output: dict[str, Any]) -> float:
        text = str(output.get(output_key, "")).lower()
        required: list[str] = list(example.get(required_key, []))
        forbidden: list[str] = list(example.get(forbidden_key, [])) if forbidden_key else []
        if not required and not forbidden:
            return 0.0
        pos = (
            sum(1 for term in required if term.lower() in text) / len(required)
            if required
            else 1.0
        )
        neg = (
            sum(1 for term in forbidden if term.lower() in text) / len(forbidden)
            if forbidden
            else 0.0
        )
        return max(0.0, min(1.0, pos - 0.5 * neg))

    return _score


def json_schema_scorer(output_key: str, schema: type[BaseModel]) -> ScorerFn:
    """Return 1.0 if output[output_key] validates against a Pydantic BaseModel, else 0.0."""

    def _score(_example: dict[str, Any], output: dict[str, Any]) -> float:
        raw = output.get(output_key)
        if raw is None:
            return 0.0
        try:
            if isinstance(raw, schema):
                return 1.0
            if isinstance(raw, str):
                schema.model_validate(json.loads(raw))
                return 1.0
            schema.model_validate(raw)
            return 1.0
        except (ValidationError, json.JSONDecodeError, TypeError):
            return 0.0

    return _score


def composite_scorer(weighted_scorers: list[tuple[float, ScorerFn]]) -> ScorerFn:
    """Combine multiple scorers using normalized positive weights."""
    total_w = sum(w for w, _ in weighted_scorers)
    if total_w <= 0:
        raise ValueError("Total weight in composite_scorer must be positive.")

    def _score(example: dict[str, Any], output: dict[str, Any]) -> float:
        acc = sum(w * float(fn(example, output)) for w, fn in weighted_scorers)
        return max(0.0, min(1.0, acc / total_w))

    return _score


def parse_judge_score(text: str) -> float | None:
    """Extract a standalone bounded score in [0.0, 1.0] or return None if ambiguous/missing."""
    stripped = text.strip()
    try:
        val = float(stripped)
        if 0.0 <= val <= 1.0:
            return val
        return None
    except ValueError:
        pass
    matches = _SCORE_RE.findall(stripped)
    if len(matches) == 1:
        return max(0.0, min(1.0, float(matches[0])))
    return None


def llm_judge_scorer(
    model: Any,
    rubric: str,
    output_key: str = "answer",
    *,
    retries: int = 1,
) -> ScorerFn:
    """Create a 0.0-1.0 LLM-as-a-judge scorer rejecting out-of-range parses like '10'."""

    def _score(example: dict[str, Any], output: dict[str, Any]) -> float:
        prompt = (
            "You are a strict evaluator. Return ONLY a single decimal number between 0.0 and 1.0.\n"
            f"Rubric: {rubric}\n"
            f"Input: {json.dumps(example, default=str)}\n"
            f"Model Output: {json.dumps(output.get(output_key, output), default=str)}\n"
            "Score:"
        )
        for _ in range(max(1, retries + 1)):
            resp = model.invoke([("human", prompt)])
            parsed = parse_judge_score(str(getattr(resp, "content", resp)))
            if parsed is not None:
                return parsed
        return 0.0

    return _score
