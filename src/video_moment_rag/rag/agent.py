"""Bounded, deterministic planning and one-pass refinement for video queries."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

_COMPARISON = re.compile(r"^(?:compare\s+|contrast\s+|(?:what is|what's) the difference between\s+)", re.I)
_TEMPORAL = re.compile(r"\s+(before|after|followed by|then)\s+", re.I)
_QUESTION_PREFIX = re.compile(r"^(?:show me|find|where is|when does|what happens|when did)\s+", re.I)


@dataclass(frozen=True)
class QueryPlan:
    parts: list[str]
    relation: str | None = None


def plan_query(question: str) -> QueryPlan:
    phrase = question.strip(" ?")
    comparison = _COMPARISON.sub("", phrase)
    if comparison != phrase:
        parts = [part.strip() for part in re.split(r"\s+(?:and|versus|vs\.?)\s+", comparison, maxsplit=2, flags=re.I)]
        if len(parts) > 1 and all(parts):
            return QueryPlan(parts, "compare")
    parts = _TEMPORAL.split(phrase, maxsplit=1)
    if len(parts) == 3 and _QUESTION_PREFIX.sub("", parts[0] + " ").strip() and all(parts):
        return QueryPlan([parts[0], parts[2]], parts[1].lower())
    clauses = re.split(r",?\s+and\s+(?=(?:what|when|where|how|which|who)\b)", phrase, maxsplit=2, flags=re.I)
    if len(clauses) > 1:
        return QueryPlan(clauses)
    return QueryPlan([question])


def rewrite(part: str) -> str:
    simplified = _QUESTION_PREFIX.sub("", part.strip(" ?"))
    keywords = re.sub(r"(?<=\w)[-.:](?=\w)", " ", simplified)
    if re.search(r"\b(?:plate|banner|text|slide|sign|code|serial|label)\b", keywords, re.I):
        return f"{keywords} visible on-screen text"
    return f"{keywords} scene event"


def retrieve_plan(plan: QueryPlan, retrieve: Callable[[str], dict],
                  gate: Callable[[dict], bool], on_stage: Callable[..., Any]) -> tuple[list[dict], list[int], list[str]]:
    def accepted(result: dict) -> bool:
        return bool(result.get("citations")) and gate(result)

    on_stage("retrieving", f"{len(plan.parts)} search queries")
    with ThreadPoolExecutor(max_workers=len(plan.parts)) as executor:
        results = list(executor.map(retrieve, plan.parts))
        on_stage("verifying", "Checking evidence for each query")
        rewrites = {i: rewrite(part) for i, part in enumerate(plan.parts) if not accepted(results[i])}
        for index, retry in zip(rewrites, executor.map(retrieve, rewrites.values()), strict=True):
            if accepted(retry):
                results[index] = retry
    return results, [i for i, result in enumerate(results) if accepted(result)], list(rewrites.values())


def temporal_evidence(plan: QueryPlan, results: list[dict], found: list[int]) -> list[dict] | None:
    """Choose the best same-video pair that satisfies the requested order."""
    if plan.relation not in {"before", "after", "followed by", "then"} or found != [0, 1]:
        return None
    pairs = []
    for a, first in enumerate(results[0]["citations"]):
        for b, second in enumerate(results[1]["citations"]):
            if first["video_id"] != second["video_id"] or first.get("owner") != second.get("owner"):
                continue
            ordered = first["ms"] > second["ms"] if plan.relation == "after" else first["ms"] < second["ms"]
            if ordered:
                pairs.append((a + b, a, b, first, second))
    if not pairs:
        return None
    _, _, _, left, right = min(pairs, key=lambda row: row[:3])
    return [{**left, "parts": [1]}, {**right, "parts": [2]}]
