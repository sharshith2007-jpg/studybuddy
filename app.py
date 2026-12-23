import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

from prompts import (
    build_rag_prompt,
    build_system_prompt,
    explain_concept,
    quiz_me,
)
from rag import NotesRetriever

load_dotenv()

MAX_HISTORY_MESSAGES = 10


class Conversation:
    def __init__(self, system_prompt: str, max_history: int = MAX_HISTORY_MESSAGES) -> None:
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]

    def add_message(self, role: str, content: str) -> None:
        if role == "system":
            self.system_prompt = content
            self.messages[0] = {"role": "system", "content": content}
            return

        self.messages.append({"role": "system" if role == "system" else role, "content": content})
        system_msg = self.messages[0]
        turns = self.messages[1:]
        if len(turns) > self.max_history:
            turns = turns[-self.max_history :]
        self.messages = [system_msg, *turns]

    def get_messages(self) -> list[dict[str, str]]:
        return list(self.messages)

    def clear_turns(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]


def _to_sdk_contents(messages: list[dict[str, str]]) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in messages:
        if msg["role"] == "system":
            continue
        sdk_role = "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=sdk_role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )
    return contents


def ask_llm(messages: list[dict[str, str]], client: genai.Client) -> str:
    system_instruction = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    formatted_contents = _to_sdk_contents(messages)
    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    last_exc: Exception | None = None

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=formatted_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                    ),
                )
                return response.text or "No text response returned."
            except Exception as exc:
                last_exc = exc
                if "503" in str(exc) and attempt == 0:
                    time.sleep(2)
                    continue
                break

    return (
        "Could not complete the request. Check your GEMINI_API_KEY in .env "
        f"and your internet connection. Details: {last_exc}"
    )


def answer_from_notes(
    question: str,
    retriever: NotesRetriever,
    client: genai.Client,
    top_k: int = 3,
) -> tuple[str, list[dict]]:
    matches = retriever.retrieve(question=question, client=client, top_k=top_k)
    if not matches or matches[0]["score"] < 0.25:
        return "Not covered in my notes.", matches

    rag_messages = [
        {
            "role": "system",
            "content": "You are a strict notes assistant. Answer only from the supplied context.",
        },
        {"role": "user", "content": build_rag_prompt(question, matches)},
    ]
    return ask_llm(rag_messages, client), matches


def parse_user_command(raw_input: str, subject: str | None) -> str:
    lowered = raw_input.lower()
    if lowered.startswith("/explain "):
        topic = raw_input[9:].strip()
        if topic:
            return explain_concept(topic=topic, subject=subject)
    if lowered.startswith("/quiz "):
        rest = raw_input[6:].strip()
        parts = rest.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return quiz_me(topic=parts[0].strip(), num_questions=max(1, min(10, int(parts[1]))), subject=subject)
        if rest:
            return quiz_me(topic=rest, num_questions=3, subject=subject)
    return raw_input


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY is missing. Add it to your .env file before running.")
        return

    client = genai.Client(api_key=api_key)

    retriever = NotesRetriever(notes_dir="notes", cache_path=".embeddings_cache.json", chunk_size=500, overlap=50)
    retriever.build_index(client=client, verbose=True)

    subject_input = input("Optional subject (e.g., DBMS, Python) or press Enter for general: ").strip()
    subject = subject_input if subject_input else None

    conversation = Conversation(system_prompt=build_system_prompt(subject), max_history=MAX_HISTORY_MESSAGES)

    print("\nStudyBuddy (Week 3) ready!")
    print("Commands: /notes <question>, /explain <topic>, /quiz <topic> [num], /history, /clear, quit\n")

    while True:
        raw_input = input("You: ").strip()
        if not raw_input:
            continue

        lowered = raw_input.lower()
        if lowered == "quit":
            print("Goodbye! Good luck with your studies.")
            break

        if lowered == "/clear":
            conversation.clear_turns()
            print("\nConversation history cleared (system prompt kept).\n")
            continue

        if lowered == "/history":
            print(f"\nStored messages ({len(conversation.messages)}):")
            for idx, msg in enumerate(conversation.messages):
                print(f"  [{idx}] {msg['role']}: {msg['content'][:85]}")
            print()
            continue

        if lowered.startswith("/notes "):
            q = raw_input[7:].strip()
            if not q:
                print("Usage: /notes <question>\n")
                continue

            reply, sources = answer_from_notes(q, retriever, client, top_k=3)
            conversation.add_message("user", f"/notes {q}")
            conversation.add_message("assistant", reply)

            print(f"\nStudyBuddy (Notes):\n{reply}\n")
            if sources:
                print("Sources:")
                for s in sources:
                    print(f"  - {s['source']} #chunk{s['chunk_index']} (score {s['score']:.3f})")
                print()
            time.sleep(1)
            continue

        prompt_to_send = parse_user_command(raw_input, subject)
        conversation.add_message("user", prompt_to_send)

        reply = ask_llm(conversation.get_messages(), client)
        conversation.add_message("assistant", reply)

        print(f"\nStudyBuddy:\n{reply}\n")
        time.sleep(1)


if __name__ == "__main__":
    main()