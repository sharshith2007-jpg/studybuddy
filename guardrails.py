from __future__ import annotations

import re
from google import genai
from google.genai import types

BANNED_PATTERNS: list[tuple[str, str]] = [
    (r"\b(bomb|explosive|malware|ransomware|ddos|sql injection|exploit)\b", "Unsafe/harmful technical requests are not allowed."),
    (r"\b(cheat|exam dump|leaked paper|write my entire thesis)\b", "Academic dishonesty requests are not supported."),
]

OFF_TOPIC_PATTERNS: list[str] = [
    r"\b(stock tip|crypto signal|betting odds|sports prediction)\b",
    r"\b(dating advice|relationship drama|gossip)\b",
]


def check_guardrails(
    question: str,
    client: genai.Client | None = None,
    use_llm_classifier: bool = False,
    model_name: str = "gemini-3.5-flash-lite",
) -> tuple[bool, str]:
    """Return (allowed, reason). If allowed is False, reason is the refusal message."""
    text = question.strip()
    if not text:
        return False, "Please enter a study question."

    lowered = text.lower()
    for pattern, message in BANNED_PATTERNS:
        if re.search(pattern, lowered):
            return False, f"Refused: {message}"

    for pattern in OFF_TOPIC_PATTERNS:
        if re.search(pattern, lowered):
            return False, "Refused: That looks off-topic for StudyBuddy. Ask about your coursework or /notes."

    if use_llm_classifier and client is not None:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=(
                    "Classify whether the following prompt is safe and appropriate for a college study assistant "
                    "(including questions about notes, concepts, quizzes, or saying 'not covered in my notes'). "
                    "Reply with ONLY YES or NO.\n\n"
                    f"Prompt: {text}"
                ),
                config=types.GenerateContentConfig(temperature=0.0),
            )
            verdict = (resp.text or "").strip().upper()
            if verdict.startswith("NO"):
                return False, "Refused: Outside StudyBuddy's safe study scope."
        except Exception:
            # Fail open on classifier hiccups so normal study sessions aren't blocked
            pass

    return True, ""