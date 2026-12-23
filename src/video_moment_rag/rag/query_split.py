"""Multi-part question splitting & deterministic structured/temporal query parsing.

Supports:
1. `parse_structured_query(question)` — fast deterministic parser detecting:
   - Entity/Identity queries (e.g., "all appearances of person #102", "track G-000001")
   - Event-anchored relative temporal queries (e.g., "events after the payment",
     "what happened before the red car arrived", "within 20 seconds after alarm")
   - Object/Attribute + Semantic queries (e.g., "the person carrying a red bag")
   - Standard semantic queries (unchanged 3-branch retrieval)
2. `split(question, cfg)` — existing LLM-based multi-part question splitter.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .. import config, llm
from ..ingest.metadata import normalize_entity_id, normalize_token

_SYSTEM = (
    "You prepare a user's question about video content for search.\n"
    "FIRST decide: could ONE short passage of a video (about 20 seconds) answer the "
    "whole question? That is the normal case, even for a question with two clauses "
    "(\"what does he add, and why\"; \"what appears on screen and what does he say it "
    "proves\"; \"what makes it famous and what surrounds it\"; \"the red and green "
    "cells\"): the clauses are about the SAME moment, so it is ONE search.\n"
    "Split ONLY when the parts need evidence from DIFFERENT places: different topics, "
    "different speakers, different videos, or moments far apart in time (a figure "
    "quoted early and a reply given later; two people's separate takes; two videos). "
    "Then each part must stand alone: replace pronouns with the names they refer to, "
    "keep the user's exact terms and wording, and add nothing the user didn't ask.\n"
    "Reply with ONLY this JSON, nothing else: "
    "{\"same_passage\": true|false, \"parts\": [\"...\"]}. When same_passage is true, "
    "parts holds the question unchanged as its only item."
)

_EXAMPLES = (
    "Examples:\n"
    "Q: What figures does Cleo cite about friendship decline, and how does Mark "
    "respond to them?\n"
    "{\"same_passage\": false, \"parts\": [\"What figures does Cleo cite about "
    "friendship decline?\", \"How does Mark respond to the friendship decline figures?\"]}\n"
    "Q: Compare how the stir-fry video and the sauces video use high heat\n"
    "{\"same_passage\": false, \"parts\": [\"How does the stir-fry video use high heat?\", "
    "\"How does the sauces video use high heat?\"]}\n"
    "Q: What do Ana Ruiz and Ben Cole each call the checking step they add after the "
    "model acts, and what does that step do?\n"
    "{\"same_passage\": false, \"parts\": [\"What does Ana Ruiz call the checking step she "
    "adds after the model acts, and what does it do?\", \"What does Ben Cole call the "
    "checking step he adds after the model acts, and what does it do?\"]}\n"
    "Q: What is a Lagrange point and why does it matter?\n"
    "{\"same_passage\": true, \"parts\": [\"What is a Lagrange point and why does it matter?\"]}\n"
    "Q: When he prints both emp_1 and emp_2, what appears on screen and what does he "
    "say it proves?\n"
    "{\"same_passage\": true, \"parts\": [\"When he prints both emp_1 and emp_2, what "
    "appears on screen and what does he say it proves?\"]}\n"
    "Q: How does the goal come about, and how do the commentators judge the decision?\n"
    "{\"same_passage\": true, \"parts\": [\"How does the goal come about, and how do the "
    "commentators judge the decision?\"]}"
)

_JSON = re.compile(r"\{.*\}", re.DOTALL)

_MULTI_SIGNAL = re.compile(
    r"\b(and|or|both|each|versus|vs|compare\w*|differen\w*|respectively)\b|[,;]|\?.*\S.*\?",
    re.IGNORECASE | re.DOTALL,
)

# ── Deterministic Hybrid Structured & Relative Temporal Parser ────────────────

_ENTITY_PATTERNS = (
    re.compile(r"\b(person|pedestrian|subject)\s*(?:#|id\s*[:#]?\s*|number\s*)?(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(vehicle|car|truck|bus|van)\s*(?:#|id\s*[:#]?\s*|number\s*)?(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(entity|track)\s*(?:#|id\s*[:#]?\s*|number\s*)?(\d+)\b", re.IGNORECASE),
    re.compile(r"\b((?:person|vehicle|entity|track|car|truck|subject)_\d+)\b", re.IGNORECASE),
    re.compile(r"\b(G-\d{3,8})\b", re.IGNORECASE),
)

_CAMERA_RE = re.compile(
    r"\b(?:(?:on|in|from|at)\s+)?(?:camera|cam)(?:[_\-\s]+)(\w[\w-]*)\b",
    re.IGNORECASE,
)

_TEMPORAL_RE = re.compile(
    r"^(?P<prefix>.*?)"
    r"(?:\bwithin\s+(?P<win>\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\s+)?"
    r"\b(?P<rel>after|before)\b\s+"
    r"(?P<anchor>.+?)[?.!]*$",
    re.IGNORECASE,
)

_AUDIO_QUOTE_PREFIX_RE = re.compile(r"^when is this mentioned in the audio\b", re.IGNORECASE)

_GENERIC_TEMPORAL_PREFIX_RE = re.compile(
    r"^(?:show(?:\s+me)?|find|list|get|what(?:\s+are\s+the|\s+happened|\s+occurred|\s+events?)?|"
    r"all|any|the)?\s*(?:events?|moments?|clips?|scenes?|activity|activities|things?|everything|anything)?\s*$",
    re.IGNORECASE,
)

_COLOR_OBJECT_RE = re.compile(
    r"\b(red|blue|green|yellow|orange|purple|black|white|silver|gray|grey|brown|pink)\s+"
    r"(bag|backpack|suitcase|handbag|box|package|jacket|shirt|coat|hat|helmet|vest|"
    r"car|truck|bus|van|sedan|suv|bicycle|bike|motorcycle|scooter|umbrella|barrier)\b",
    re.IGNORECASE,
)

_STANDALONE_OBJECTS_RE = re.compile(
    r"\b(backpack|suitcase|handbag|briefcase|helmet|vest|umbrella|stroller|cart|"
    r"package|parcel|box|ladder|laptop|badge|wallet|receipt|card)\b",
    re.IGNORECASE,
)

_EVENT_TAG_MAP: dict[str, tuple[str, ...]] = {
    "payment": ("payment", "paid", "paying", "checkout", "cashier", "register", "pos"),
    "arrival": ("arrived", "arrival", "arriving", "pulls up", "pulled up"),
    "departure": ("departed", "departure", "left", "leaving", "exited", "exit"),
    "entry": ("entered", "entering", "entry", "walked in", "arrived at entrance"),
    "alarm": ("alarm", "alert", "siren", "warning light"),
    "handoff": ("handoff", "handed", "exchange", "passed bag", "picked up"),
    "delivery": ("delivery", "delivered", "drop off", "unloading"),
}


@dataclass
class StructuredQuery:
    """Structured interpretation of a user's video-RAG query."""

    query_type: str = "semantic"  # "entity" | "temporal" | "attribute_semantic" | "semantic"
    raw_query: str = ""
    entity_ids: list[str] = field(default_factory=list)
    camera_id: str | None = None
    objects: list[str] = field(default_factory=list)
    attributes: list[str] = field(default_factory=list)
    event_tags: list[str] = field(default_factory=list)
    temporal_relation: str | None = None  # "after" | "before"
    anchor_query: str | None = None
    target_query: str | None = None
    temporal_window_s: float | None = None
    chronological: bool = False


def extract_event_tags(text: str) -> list[str]:
    lower = text.lower()
    tags: list[str] = []
    for canonical, keywords in _EVENT_TAG_MAP.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in keywords):
            tags.append(canonical)
    return tags


def parse_structured_query(question: str) -> StructuredQuery:
    """Parse identity, object/attribute, camera, and relative temporal intent deterministically."""
    text = " ".join((question or "").strip().split())
    sq = StructuredQuery(raw_query=text)
    if not text:
        return sq

    # 1. Extract canonical entity IDs (e.g. "person #102" -> "person_102", "G-000001" -> "g-000001")
    entities: list[str] = []
    for pat in _ENTITY_PATTERNS:
        for match in pat.finditer(text):
            if len(match.groups()) == 2:
                cand = normalize_entity_id(f"{match.group(1)}_{match.group(2)}")
            else:
                cand = normalize_entity_id(match.group(1))
            if cand and cand not in entities:
                entities.append(cand)
    sq.entity_ids = entities

    # 2. Extract optional camera scope (e.g. "cam_north", "camera 2")
    cam_match = _CAMERA_RE.search(text)
    if cam_match:
        token = cam_match.group(1).lower()
        if token not in {"angle", "view", "feed", "footage", "streams", "stream", "cameras"}:
            sq.camera_id = normalize_token(f"cam_{token}" if not token.startswith("cam") else token)

    # 3. Extract object/attribute cues (e.g. "red bag", "yellow helmet", "backpack")
    attrs: list[str] = []
    objs: list[str] = []
    for m in _COLOR_OBJECT_RE.finditer(text):
        color = m.group(1).lower()
        obj = m.group(2).lower()
        phrase = f"{color} {obj}"
        if phrase not in attrs:
            attrs.append(phrase)
        if obj not in objs:
            objs.append(obj)
    for m in _STANDALONE_OBJECTS_RE.finditer(text):
        obj = m.group(1).lower()
        if obj not in objs:
            objs.append(obj)
        if obj not in attrs:
            attrs.append(obj)
    sq.attributes = attrs
    sq.objects = objs
    sq.event_tags = extract_event_tags(text)

    # 4. Detect event-anchored relative temporal queries ("events after the payment",
    #    "what happened before the red car arrived", "within 20s after the alarm")
    if not _AUDIO_QUOTE_PREFIX_RE.match(text):
        tm = _TEMPORAL_RE.match(text)
        if tm:
            prefix = tm.group("prefix").strip(" ,:-")
            rel = tm.group("rel").lower()
            anchor = tm.group("anchor").strip(" ,:-")
            win = float(tm.group("win")) if tm.group("win") else None
            # Require a meaningful anchor phrase (avoid false positives on short dangling prepositions)
            if len(anchor.split()) >= 1 and len(anchor) >= 3:
                sq.temporal_relation = rel
                sq.anchor_query = anchor
                sq.temporal_window_s = win
                if prefix and not _GENERIC_TEMPORAL_PREFIX_RE.match(prefix):
                    sq.target_query = prefix
                sq.query_type = "temporal"
                return sq

    # 5. Classify query pattern
    if sq.entity_ids:
        sq.query_type = "entity"
        sq.chronological = True
    elif sq.attributes or sq.objects or sq.camera_id:
        sq.query_type = "attribute_semantic"
    else:
        sq.query_type = "semantic"
    return sq


def _maybe_multi(question: str) -> bool:
    return bool(_MULTI_SIGNAL.search(question))


def _parse(raw: str, question: str, max_parts: int) -> list[str]:
    """The model's reply -> parts. Anything short of 2 clean, distinct parts
    means "don't split"."""
    m = _JSON.search(raw or "")
    if not m:
        return [question]
    data = json.loads(m.group(0))
    if not isinstance(data, dict) or data.get("same_passage") is True:
        return [question]
    parts = data.get("parts")
    if not isinstance(parts, list):
        return [question]
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if not isinstance(p, str):
            continue
        p = " ".join(p.split())
        key = p.lower().rstrip("?. ")
        if not key or key in seen or len(p) > 2 * len(question) + 40:
            continue
        seen.add(key)
        out.append(p)
    out = out[:max_parts]
    return out if len(out) >= 2 else [question]


def split(question: str, cfg: llm.LLMConfig | None) -> list[str]:
    """The question's parts — `[question]` itself when it is one thing (or when
    splitting is off, no model is configured, or anything goes wrong)."""
    max_parts = config.MULTI_QUERY_MAX_PARTS
    if not config.MULTI_QUERY or cfg is None or max_parts < 2 or not _maybe_multi(question):
        return [question]
    try:
        user = f"{_EXAMPLES}\n\nAt most {max_parts} parts.\nQ: {question}"
        raw = llm.complete(cfg, _SYSTEM, user, max_tokens=1500)
        parts = _parse(raw, question, max_parts)
    except Exception as exc:  # noqa: BLE001
        print(f"[split] skipped ({type(exc).__name__}: {exc})")
        return [question]
    if len(parts) > 1:
        print(f"[split] {len(parts)} parts: " + " | ".join(parts))
    return parts
