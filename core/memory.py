import json
import math
import time
from pathlib import Path

from core.llm import embed

MEMORY_PATH = Path(__file__).resolve().parent.parent / "data" / "memory.json"

DUPLICATE_THRESHOLD = 0.92
MIN_SCORE = 0.6
TOP_K = 3


def _load() -> list[dict]:
    if not MEMORY_PATH.exists():
        return []
    try:
        return json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save(items: list[dict]) -> None:
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEMORY_PATH.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def save_memory(text: str) -> str:
    """Save a fact to long-term memory. Also works as an agent tool (returns a string)."""
    text = str(text).strip()
    if not text:
        return "Error: empty memory text."
    vector = embed(text)
    items = _load()
    for item in items:
        if _cosine(vector, item["embedding"]) >= DUPLICATE_THRESHOLD:
            return f"Already remembered: {item['text']}"
    items.append({
        "id": max((i["id"] for i in items), default=0) + 1,
        "text": text,
        "embedding": vector,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    _save(items)
    return f"Saved to memory: {text}"


def search_memory(query: str, k: int = TOP_K, min_score: float = MIN_SCORE) -> list[dict]:
    """Return up to k most relevant memories: [{id, text, score, created_at}], best first."""
    query = str(query).strip()
    items = _load()
    if not items or not query:
        return []
    query_vector = embed(query)
    scored = [
        {
            "id": i["id"],
            "text": i["text"],
            "score": round(_cosine(query_vector, i["embedding"]), 3),
            "created_at": i["created_at"],
        }
        for i in items
    ]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return [r for r in scored[:k] if r["score"] >= min_score]


def get_all_memories() -> list[dict]:
    """All stored chunks without vectors (for the UI)."""
    return [{"id": i["id"], "text": i["text"], "created_at": i["created_at"]} for i in _load()]
