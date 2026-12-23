SYSTEM_PROMPT = (
    "You are StudyBuddy, a clear, patient, and encouraging study assistant for a college student. "
    "Explain concepts step by step with concrete examples when helpful, keep answers concise and structured, "
    "and if you do not know something or are unsure, say so clearly instead of guessing."
)


def build_system_prompt(subject: str | None = None) -> str:
    if subject:
        return (
            f"{SYSTEM_PROMPT} The current study focus is {subject}. "
            f"Anchor explanations and examples in {subject} whenever relevant."
        )
    return SYSTEM_PROMPT


def explain_concept(topic: str, subject: str | None = None) -> str:
    focus = f" in {subject}" if subject else ""
    return (
        f"Explain the concept '{topic}'{focus} clearly for a student.\n"
        "Include:\n"
        "1. A plain-English definition\n"
        "2. How it works in practice\n"
        "3. One concrete example"
    )


def quiz_me(topic: str, num_questions: int = 3, subject: str | None = None) -> str:
    focus = f" ({subject})" if subject else ""
    return (
        f"Create a {num_questions}-question study quiz on '{topic}'{focus}.\n"
        "Present the questions one after another first, and place the answers and brief explanations "
        "at the bottom under 'Answers' so I can try answering first."
    )


def simplify_last_topic(topic: str | None = None) -> str:
    if topic:
        return f"Explain '{topic}' more simply, using everyday intuition and minimal jargon."
    return "Explain your previous answer more simply, using everyday intuition and minimal jargon."


def build_rag_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        context_block = "(No matching notes found.)"
    else:
        context_block = "\n\n".join(
            f"[{i}. {c['source']} #chunk{c['chunk_index']} | score={c['score']:.3f}]\n{c['text']}"
            for i, c in enumerate(retrieved_chunks, start=1)
        )

    return (
        "Answer the question using ONLY the study notes below.\n"
        "If the answer is not in the notes, reply exactly: Not covered in my notes.\n"
        "Mention the source filename(s) in your answer.\n\n"
        f"Notes:\n{context_block}\n\n"
        f"Question: {question}"
    )