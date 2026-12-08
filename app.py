import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def build_system_instruction(subject: str | None = None) -> str:
    base = "You are a helpful, clear, and encouraging study assistant for a college student."
    if subject:
        return f"{base} Focus specifically on {subject} and keep explanations aligned with {subject} concepts."
    return base


def ask_llm(prompt: str, client: genai.Client, system_instruction: str) -> str:
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
            ),
        )
        return response.text or "No text response returned."
    except Exception as exc:
        return (
            "Could not complete the request. Check your GEMINI_API_KEY in .env "
            f"and your internet connection. Details: {exc}"
        )


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY is missing. Add it to your .env file before running.")
        return

    client = genai.Client(api_key=api_key)

    subject = input("Optional subject (e.g., DBMS, Python) or press Enter for general: ").strip()
    system_instruction = build_system_instruction(subject if subject else None)

    print("\nStudyBuddy ready! Ask a study question, or type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() == "quit":
            print("Goodbye! Good luck with your studies.")
            break

        answer = ask_llm(question, client, system_instruction)
        print(f"\nStudyBuddy:\n{answer}\n")
        time.sleep(1)


if __name__ == "__main__":
    main()