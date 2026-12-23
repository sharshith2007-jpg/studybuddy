import hashlib
import json
import math
from pathlib import Path
from typing import Any

from google import genai

EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CACHE_PATH = ".embeddings_cache.json"


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    if size <= 0:
        raise ValueError("size must be greater than 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    step = size - overlap
    start = 0
    while start < len(cleaned):
        chunk = cleaned[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def _chunk_hash(source: str, text: str) -> str:
    payload = f"{source}\n{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def embed_text(text: str, client: genai.Client, model: str = EMBEDDING_MODEL) -> list[float]:
    response = client.models.embed_content(
        model=model,
        contents=text,
    )
    if not response.embeddings or not response.embeddings[0].values:
        raise RuntimeError("No embedding vector returned by the API.")
    return list(response.embeddings[0].values)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y

    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom == 0.0:
        return 0.0
    return dot / denom


class NotesRetriever:
    def __init__(
        self,
        notes_dir: str = "notes",
        cache_path: str = DEFAULT_CACHE_PATH,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> None:
        self.notes_dir = Path(notes_dir)
        self.cache_path = Path(cache_path)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.records: list[dict[str, Any]] = []

    def _load_cache(self) -> dict[str, list[float]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): [float(v) for v in vals] for k, vals in data.items()}
        except (OSError, ValueError, TypeError):
            return {}
        return {}

    def _save_cache(self, cache: dict[str, list[float]]) -> None:
        self.cache_path.write_text(json.dumps(cache), encoding="utf-8")

    def build_index(self, client: genai.Client, verbose: bool = True) -> int:
        self.records = []
        if not self.notes_dir.exists():
            if verbose:
                print(f"[RAG] Folder '{self.notes_dir}' not found.")
            return 0

        files = sorted(self.notes_dir.glob("*.txt"))
        if not files:
            if verbose:
                print(f"[RAG] No .txt files found in '{self.notes_dir}'.")
            return 0

        cache = self._load_cache()
        cache_dirty = False
        total_chunks = 0
        newly_embedded = 0

        for path in files:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            chunks = chunk_text(raw_text, size=self.chunk_size, overlap=self.overlap)
            total_chunks += len(chunks)

            for idx, chunk in enumerate(chunks):
                key = _chunk_hash(path.name, chunk)
                if key in cache:
                    vector = cache[key]
                else:
                    vector = embed_text(chunk, client=client)
                    cache[key] = vector
                    cache_dirty = True
                    newly_embedded += 1

                self.records.append(
                    {
                        "source": path.name,
                        "chunk_index": idx,
                        "text": chunk,
                        "embedding": vector,
                    }
                )

        if cache_dirty:
            self._save_cache(cache)

        if verbose:
            print(
                f"[RAG] {total_chunks} chunks across {len(files)} file(s) "
                f"({newly_embedded} embedded, {total_chunks - newly_embedded} cached)."
            )
        return len(self.records)

    def retrieve(self, question: str, client: genai.Client, top_k: int = 3) -> list[dict[str, Any]]:
        if not self.records:
            return []

        q_vec = embed_text(question, client=client)
        scored = [
            (cosine_similarity(q_vec, rec["embedding"]), rec)
            for rec in self.records
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)

        return [
            {
                "score": score,
                "source": rec["source"],
                "chunk_index": rec["chunk_index"],
                "text": rec["text"],
            }
            for score, rec in scored[:top_k]
        ]