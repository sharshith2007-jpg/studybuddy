# StudyBuddy — AI Study Assistant (CLI)

A terminal-based AI study assistant built in Python using the Google Gen AI SDK (`google-genai`) and `python-dotenv`. StudyBuddy helps college students ask study questions one at a time, supports an optional subject focus at startup, keeps API keys safe in `.env`, and handles API or network errors gracefully without crashing.

## Features

- **Safe API Key Management:** Loads `GEMINI_API_KEY` from a local `.env` file excluded via `.gitignore`.
- **Subject-Focused System Prompt:** Lets you pick a subject at startup (e.g., `DBMS`, `Python`) to keep explanations on-topic, or press `Enter` for general study help.
- **Resilient Error Handling:** Catches invalid API keys, network drops, and temporary server spikes (`503`) with clear messages and automatic fallback between `gemini-3.5-flash-lite` and `gemini-3.5-flash`.
- **Clean Terminal Loop:** Answers questions continuously until you type `quit`.

## Prerequisites

- Python 3.10 or higher
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com)

## Setup & Installation

1. **Clone the repository and open the project folder:**
   ```bash
   git clone [https://github.com/](https://github.com/)
   https://github.com/sharshith2007-jpg/studybuddy.git
   cd studybuddy