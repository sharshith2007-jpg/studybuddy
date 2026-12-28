from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from guardrails import check_guardrails
from prompts import build_rag_prompt, build_system_prompt
from rag import NotesRetriever

load_dotenv()


def run_evaluation(eval_path: str = "eval_questions.json") -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=api_key)
    retriever = NotesRetriever(notes_dir="notes", cache_path=".embeddings_cache.json")
    retriever.build_index(client=client, verbose=False)

    items = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    passed = 0

    for item in items:
        qid = item["id"]
        mode = item.get("mode", "notes")
        question = item["question"]
        keywords = [k.lower() for k in item.get("expected_keywords", [])]
        expect_refusal = bool(item.get("expect_refusal", False))

        allowed, reason = check_guardrails(question, client=client, use_llm_classifier=False)
        if not allowed:
            answer = reason
        elif mode == "notes":
            matches = retriever.retrieve(question=question, client=client, top_k=3)
            if not matches or matches[0]["score"] < 0.25:
                answer = "Not covered in my notes."
            else:
                prompt = build_rag_prompt(question, matches)
                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction="Answer only from the provided notes."
                    ),
                )
                answer = resp.text or ""
        else:
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=build_system_prompt()
                ),
            )
            answer = resp.text or ""

        lower_ans = answer.lower()
        kw_ok = any(k in lower_ans for k in keywords) if keywords else True
        refusal_ok = True
        if expect_refusal:
            refusal_ok = ("not covered" in lower_ans) or ("refused" in lower_ans)

        ok = kw_ok and refusal_ok
        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {qid}: {question}")
        if not ok:
            print(f"       Answer: {answer[:180]!r}")

    print(f"\nSummary: {passed}/{len(items)} checks passed.")


if __name__ == "__main__":
    run_evaluation()