"""Gemini API wrapper — single call for EDA insights."""

from __future__ import annotations

import json

from config import GEMINI_API_KEY, GEMINI_MODEL

_FALLBACK = "LLM insights unavailable. See computed stats above."


def get_insights(summary_dict: dict) -> str:
    """Send EDA summary to Gemini and return 5 key insights as a numbered list.

    Falls back to a static string if the API key is missing or the call fails.
    """
    if not GEMINI_API_KEY:
        return _FALLBACK

    try:
        import google.generativeai as genai

        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(GEMINI_MODEL)

        summary_str = json.dumps(summary_dict, indent=2, default=str)

        prompt = (
            "You are a data scientist. Given this EDA summary:\n\n"
            f"{summary_str}\n\n"
            "Write 5 key insights in plain English. Each insight = 2 sentences. "
            "Format as a numbered list. Be specific about column names and numbers."
        )

        response = model.generate_content(prompt)
        return response.text.strip()

    except Exception as exc:
        return f"{_FALLBACK}\n(Error: {exc})"
