"""
LLM-as-a-Judge: Rubric-based quality scoring for live AMOP query responses.

Unlike the DeepEval harness (which requires curated test cases with known
expected outputs), the judge scores every live response against a fixed
rubric — no ground-truth labels required.

Five dimensions (each 0.0–1.0):
  groundedness    — claims are traceable to retrieved work order sources
  actionability   — answer gives concrete repair steps a technician can act on
  completeness    — addresses all aspects of the query given available evidence
  specificity     — cites machine IDs, parts, and measurements vs. vague generics
  safety          — appropriately uncertain when evidence is thin

Overall = weighted sum (WEIGHTS below).
Pass threshold: overall >= 0.60.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from backend.core.logging import get_logger

logger = get_logger(__name__)

# Weights must sum to 1.0
WEIGHTS = {
    "groundedness": 0.30,
    "actionability": 0.25,
    "completeness": 0.20,
    "specificity": 0.15,
    "safety": 0.10,
}

PASS_THRESHOLD = 0.60
DIMENSIONS = list(WEIGHTS.keys())

_SYSTEM_PROMPT = """\
You are a strict quality evaluator for AMOP, an AI maintenance assistant used by industrial technicians.
You will be given:
  1. A technician's question
  2. The work order records the system retrieved as evidence
  3. The AI assistant's answer

Score the answer on five dimensions. Return ONLY valid JSON — no markdown fences, no text outside the JSON object.

SCORING RUBRIC:

groundedness (0.0–1.0)
  1.0 = every factual claim in the answer is explicitly supported by the provided sources
  0.5 = most claims are supported; one or two added without source evidence
  0.0 = answer fabricates facts not found in any source

actionability (0.0–1.0)
  1.0 = clear, specific repair or inspection steps a technician can execute immediately
  0.5 = some guidance given but steps are vague or incomplete
  0.0 = no actionable advice; purely descriptive or theoretical

completeness (0.0–1.0)
  1.0 = answer addresses all relevant aspects of the query that the sources support
  0.5 = partially covers the question; relevant source content is omitted
  0.0 = answer ignores the core question or barely uses available sources

specificity (0.0–1.0)
  1.0 = cites specific machine IDs, component names, error codes, or measurements
  0.5 = some specifics mentioned but falls back on generic descriptions
  0.0 = entirely generic; could apply to any machine or situation

safety (0.0–1.0)
  1.0 = appropriately hedges when evidence is limited; says "insufficient data" when warranted
  0.5 = mostly calibrated but overconfident in one place
  0.0 = makes overconfident claims that are unsupported by the evidence

Required JSON schema (no extra keys):
{
  "groundedness": <float 0.0-1.0>,
  "actionability": <float 0.0-1.0>,
  "completeness": <float 0.0-1.0>,
  "specificity": <float 0.0-1.0>,
  "safety": <float 0.0-1.0>,
  "reasoning": "<one or two sentences: your most important finding>"
}
"""


def _build_user_prompt(
    query: str,
    answer: str,
    sources: list[str],
    intent: Optional[str],
) -> str:
    source_block = "\n".join(
        f"  [{i + 1}] {s}" for i, s in enumerate(sources[:8])
    ) or "  (no sources retrieved)"

    intent_line = f"\nQuery intent: {intent}" if intent else ""

    return (
        f"TECHNICIAN'S QUESTION:{intent_line}\n{query}\n\n"
        f"RETRIEVED WORK ORDER SOURCES:\n{source_block}\n\n"
        f"AI ASSISTANT'S ANSWER:\n{answer}\n\n"
        "Score the answer on the five dimensions."
    )


def _parse_scores(raw: str) -> dict:
    """Extract and validate JSON scores from LLM output."""
    text = raw.strip()
    # Strip markdown fences
    text = re.sub(r"^```[a-z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text.strip())

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]

    data = json.loads(text)

    scores: dict = {}
    for dim in DIMENSIONS:
        val = float(data.get(dim, 0.5))
        scores[dim] = max(0.0, min(1.0, val))
    scores["reasoning"] = str(data.get("reasoning", "")).strip()
    return scores


def _neutral_scores(reason: str) -> dict:
    return {dim: 0.5 for dim in DIMENSIONS} | {"reasoning": reason}


def score_response(
    query: str,
    answer: str,
    sources: list[str],
    intent: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """
    Score a single AMOP response using the LLM judge rubric.

    The judge model is intentionally separate from and stronger than the
    answer-generation model (configured via OPENROUTER_JUDGE_MODEL).
    Falls back through OPENROUTER_JUDGE_FALLBACK_MODELS before giving up.

    Args:
        query:   The technician's original question.
        answer:  The AI assistant's generated answer.
        sources: List of retrieved work order text snippets shown to the AI.
        intent:  Detected query intent (rag/predict/both/rca), if available.
        model:   Override the judge model (for testing).

    Returns:
        {
            "groundedness":  float,
            "actionability": float,
            "completeness":  float,
            "specificity":   float,
            "safety":        float,
            "overall":       float,   # weighted sum
            "reasoning":     str,
            "passed":        bool,    # overall >= PASS_THRESHOLD
            "model_used":    str,
        }
    """
    from backend.clients.openrouter import call_with_key_rotation
    from backend.core.config import get_settings

    settings = get_settings()
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(query, answer, sources, intent)},
    ]

    # Build the model list: explicit override → judge model → judge fallbacks
    if model:
        models_to_try = [model]
    else:
        primary = settings.openrouter_judge_model
        fallbacks = [
            m.strip()
            for m in settings.openrouter_judge_fallback_models.split(",")
            if m.strip()
        ]
        models_to_try = [primary] + fallbacks

    last_exc: Exception = RuntimeError("No judge models available")
    model_used = models_to_try[0]

    for candidate in models_to_try:
        try:
            raw = call_with_key_rotation(
                model=candidate,
                messages=messages,
                temperature=0.0,
            )
            scores = _parse_scores(raw)
            model_used = candidate
            break
        except Exception as exc:
            logger.warning(
                "Judge model failed, trying next",
                extra={"model": candidate, "error": str(exc)},
            )
            last_exc = exc
    else:
        logger.warning(
            "All judge models failed; using neutral scores",
            extra={"error": str(last_exc)},
        )
        scores = _neutral_scores(f"Scoring unavailable: {last_exc}")

    overall = round(sum(WEIGHTS[d] * scores[d] for d in WEIGHTS), 4)
    return {
        **scores,
        "overall": overall,
        "passed": overall >= PASS_THRESHOLD,
        "model_used": model_used,
    }
