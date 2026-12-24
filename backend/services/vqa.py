"""Streaming Clinical VQA with offline fallback."""
import os
def answer(question: str, context: str = "") -> str:
    key = os.getenv("VQA_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        return "Offline fallback: unable to answer without API key. " + context[:100]
    return f"VQA (key present) echo: {question}"