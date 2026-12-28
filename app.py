from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from guardrails import check_guardrails
from prompts import build_rag_prompt, build_system_prompt, explain_concept, quiz_me
from rag import NotesRetriever

load_dotenv()

FEEDBACK_LOG_PATH = Path("feedback_log.jsonl")
UPLOAD_DIR = Path("notes")


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("GEMINI_API_KEY is missing. Add it to your .env file and restart.")
        st.stop()
    return genai.Client(api_key=api_key)


def generate_chat_reply(client: genai.Client, system_prompt: str, history: list[dict]) -> str:
    contents: list[types.Content] = []
    for msg in history[-10:]:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])])
        )

    for model_name in ("gemini-3.5-flash-lite", "gemini-3.5-flash"):
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(system_instruction=system_prompt),
                )
                return resp.text or "No response returned."
            except Exception as exc:
                if "503" in str(exc) and attempt == 0:
                    time.sleep(2)
                    continue
                break
    return "Sorry, I could not complete that request right now."


def log_feedback(message_id: str, rating: str, prompt: str, answer: str) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "message_id": message_id,
        "rating": rating,
        "prompt": prompt[:300],
        "answer": answer[:500],
    }
    with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main() -> None:
    st.set_page_config(page_title="StudyBuddy", page_icon="📚", layout="wide")
    st.title("StudyBuddy — AI Study Assistant")
    st.caption(
        "Disclaimer: Answers are AI-generated and may be inaccurate or incomplete, "
        "especially outside your loaded .txt notes."
    )

    client = get_client()

    with st.sidebar:
        st.header("Study Controls")
        subject = st.text_input("Subject focus (optional)", placeholder="e.g., DBMS, OS, DSA")
        mode = st.radio("Response mode", ["Notes RAG (/notes)", "Chat", "Explain", "Quiz"])
        use_llm_guard = st.checkbox("Use LLM topic guard", value=False)

        st.divider()
        st.subheader("Upload .txt Notes")
        uploaded_files = st.file_uploader(
            "Add study notes",
            type=["txt"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Index Uploaded Notes"):
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                target = UPLOAD_DIR / uf.name
                target.write_bytes(uf.getvalue())
            retriever = NotesRetriever(notes_dir=str(UPLOAD_DIR), cache_path=".embeddings_cache.json")
            count = retriever.build_index(client=client, verbose=False)
            st.session_state.retriever = retriever
            st.success(f"Indexed {count} chunks.")

    if "retriever" not in st.session_state:
        retriever = NotesRetriever(notes_dir=str(UPLOAD_DIR), cache_path=".embeddings_cache.json")
        retriever.build_index(client=client, verbose=False)
        st.session_state.retriever = retriever

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources used"):
                    for s in msg["sources"]:
                        st.write(f"- `{s['source']}` (chunk {s['chunk_index']}, score {s['score']:.3f})")
            if msg["role"] == "assistant":
                msg_id = msg.get("id", f"msg_{i}")
                c1, c2, _ = st.columns([1, 1, 8])
                if c1.button("👍", key=f"up_{msg_id}"):
                    log_feedback(msg_id, "up", msg.get("prompt", ""), msg["content"])
                    st.toast("Logged thumbs up")
                if c2.button("👎", key=f"down_{msg_id}"):
                    log_feedback(msg_id, "down", msg.get("prompt", ""), msg["content"])
                    st.toast("Logged thumbs down")

    user_input = st.chat_input("Ask a study question...")
    if not user_input:
        return

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    allowed, refusal = check_guardrails(
        user_input,
        client=client,
        use_llm_classifier=use_llm_guard,
    )

    sources = []
    if not allowed:
        reply = refusal
    elif mode == "Notes RAG (/notes)":
        matches = st.session_state.retriever.retrieve(question=user_input, client=client, top_k=3)
        sources = matches
        if not matches or matches[0]["score"] < 0.25:
            reply = "Not covered in my notes."
        else:
            rag_prompt = build_rag_prompt(user_input, matches)
            reply = generate_chat_reply(
                client,
                "Answer strictly from the provided study notes. Say 'Not covered in my notes.' if missing.",
                [{"role": "user", "content": rag_prompt}],
            )
    elif mode == "Explain":
        prompt = explain_concept(user_input, subject=subject or None)
        reply = generate_chat_reply(client, build_system_prompt(subject or None), [{"role": "user", "content": prompt}])
    elif mode == "Quiz":
        prompt = quiz_me(user_input, num_questions=3, subject=subject or None)
        reply = generate_chat_reply(client, build_system_prompt(subject or None), [{"role": "user", "content": prompt}])
    else:
        reply = generate_chat_reply(client, build_system_prompt(subject or None), st.session_state.messages)

    msg_id = f"msg_{len(st.session_state.messages)}_{int(time.time())}"
    st.session_state.messages.append(
        {
            "id": msg_id,
            "role": "assistant",
            "content": reply,
            "prompt": user_input,
            "sources": sources,
        }
    )

    with st.chat_message("assistant"):
        st.markdown(reply)
        if sources:
            with st.expander("Sources used"):
                for s in sources:
                    st.write(f"- `{s['source']}` (chunk {s['chunk_index']}, score {s['score']:.3f})")

    st.rerun()


if __name__ == "__main__":
    main()