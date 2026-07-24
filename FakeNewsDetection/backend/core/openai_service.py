"""Wrapper to call OpenAI for explanation prompts.

Exposes `explain_prediction(...)` compatible with existing callers.
Falls back to rule-based explanation when OpenAI isn't configured or fails.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

logger = logging.getLogger("fake-news-openai")


def _fallback_explanation(
    original_text: str,
    prediction: str,
    confidence: Optional[float],
) -> str:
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


def explain_prediction(
    original_text: str,
    prediction: str,
    confidence: Optional[float],
    retrieved: Optional[List[Dict]] = None,
) -> str:
    prompt_parts = [
        "You are an assistant that explains why a piece of news text is likely REAL or FAKE.",
        f"Original text: {original_text}",
        f"Model prediction: {prediction}",
        f"Model confidence: {confidence if confidence is not None else 'unknown'}",
    ]

    if retrieved:
        prompt_parts.append("Retrieved evidence:")
        for doc in retrieved[:3]:
            score = doc.get("score")
            score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "unknown"
            prompt_parts.append(
                f"Source: {doc.get('source')} (score={score_text}) — {doc.get('excerpt')}"
            )

    prompt_parts.append(
        "Provide a concise explanation for the prediction, list possible misinformation indicators found in the text, and give 3 short verification suggestions the user can follow."
    )

    prompt = "\n\n".join(prompt_parts)

    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("No OpenAI API key configured")

        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You explain model predictions concisely."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=300,
        )

        content = response.choices[0].message.content
        if content and content.strip():
            return content.strip()

        return str(response)
    except Exception:
        logger.exception("OpenAI explanation failed; returning fallback explanation.")

    return _fallback_explanation(original_text, prediction, confidence)
