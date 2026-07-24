"""Provider switcher for explanation services.

Uses `LLM_PROVIDER` env var to route to `openai` or `gemini` implementations.
Expose `explain_prediction(...)` with same signature as existing services.
"""
from __future__ import annotations

import logging
import os
from typing import Optional, List, Dict

logger = logging.getLogger("fake-news-ai-service")

# Lazy imports
_openai = None
_gemini = None


def _load_providers():
    global _openai, _gemini
    if _openai is None:
        try:
            from . import openai_service as _openai
        except Exception:
            _openai = None
    if _gemini is None:
        try:
            from . import gemini_service as _gemini
        except Exception:
            _gemini = None


def explain_prediction(original_text: str, prediction: str, confidence: Optional[float], retrieved: Optional[List[Dict]] = None) -> str:
    """Call the selected provider to produce an explanation.

    Environment:
      LLM_PROVIDER=openai|gemini  (default: gemini)
    """
    _load_providers()

    provider = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()

    # prefer explicit openai
    if provider == "openai" and _openai is not None:
        try:
            return _openai.explain_prediction(original_text, prediction, confidence, retrieved)
        except Exception:
            logger.exception("OpenAI provider failed; falling back to gemini or rule-based")

    if provider == "gemini" and _gemini is not None:
        try:
            return _gemini.explain_prediction(original_text, prediction, confidence, retrieved)
        except Exception:
            logger.exception("Gemini provider failed; falling back to other providers")

    # Try other available provider automatically
    if _openai is not None:
        try:
            return _openai.explain_prediction(original_text, prediction, confidence, retrieved)
        except Exception:
            logger.exception("OpenAI fallback failed")

    if _gemini is not None:
        try:
            return _gemini.explain_prediction(original_text, prediction, confidence, retrieved)
        except Exception:
            logger.exception("Gemini fallback failed")

    # Final fallback: simple rule-based explanation (same as other modules)
    reasons = []
    text_l = (original_text or "").lower()
    if any(word in text_l for word in ["shocking", "viral", "guaranteed"]):
        reasons.append("Contains sensational language")
    if any(word in text_l for word in ["allegedly", "reportedly", "insiders"]):
        reasons.append("Uses vague sourcing language")
    if any(char.isupper() for char in original_text.split() if len(char) > 1):
        reasons.append("Some ALL-CAPS words detected")

    suggestions = [
        "Cross-check the claim on two trusted outlets.",
        "Search for original reporting and author info.",
        "Run a reverse image search if the input was an image.",
    ]

    expl = f"Explanation: Model predicted {prediction} with confidence {confidence}. "
    if reasons:
        expl += "Indicators: " + ", ".join(reasons) + ". "
    expl += "Verification suggestions: " + " ".join(suggestions)
    return expl
