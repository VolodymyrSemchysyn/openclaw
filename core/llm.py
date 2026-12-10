import json
import os
import re

import ollama

MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
MAX_RETRIES = 3


class LLMError(Exception):
    """Raised when Ollama is unreachable or the model keeps returning bad output."""


def _extract_json(text: str) -> dict:
    """Parse JSON even if the model wrapped it in prose or code fences."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*}", text, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise json.JSONDecodeError("No JSON object found", text, 0)


def chat(messages: list[dict], model: str | None = None) -> str:
    """Plain chat call, returns the assistant text."""
    try:
        resp = ollama.chat(model=model or MODEL, messages=messages)
    except Exception as e:
        raise LLMError(
            f"Ollama error: {e}. Is Ollama running and is the model pulled "
            f"(`ollama pull {model or MODEL}`)?"
        ) from e
    return resp["message"]["content"]


def chat_json(
    messages: list[dict],
    required_keys: tuple[str, ...] = (),
    model: str | None = None,
) -> dict:
    """Chat call that must return a JSON object. Retries with a correction hint."""
    msgs = list(messages)
    last_err = None
    for _ in range(MAX_RETRIES):
        try:
            resp = ollama.chat(model=model or MODEL, messages=msgs, format="json")
        except Exception as e:
            raise LLMError(
                f"Ollama error: {e}. Is Ollama running and is the model pulled "
                f"(`ollama pull {model or MODEL}`)?"
            ) from e

        raw = resp["message"]["content"]
        try:
            data = _extract_json(raw)
            missing = [k for k in required_keys if k not in data]
            if missing:
                raise ValueError(f"missing keys: {missing}")
            return data
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            msgs = msgs + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Your reply was invalid ({e}). Reply again with ONLY a valid "
                        f"JSON object containing keys: {list(required_keys)}."
                    ),
                },
            ]
    raise LLMError(f"Model failed to return valid JSON after {MAX_RETRIES} tries: {last_err}")


def embed(text: str) -> list[float]:
    """Embedding vector for long-term memory."""
    try:
        return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]
    except Exception as e:
        raise LLMError(
            f"Embedding error: {e}. Run `ollama pull {EMBED_MODEL}`."
        ) from e
