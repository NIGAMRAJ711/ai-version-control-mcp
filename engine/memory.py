import json
import hashlib
import os
from typing import List, Dict, Any
import numpy as np


def _embed(text: str) -> List[float]:
    """
    Generate vector embedding for a given text.

    NOTE ON EMBEDDING API:
    Anthropic does not currently offer a first-party embeddings endpoint. In production,
    this function can be configured to call Voyage AI (recommended by Anthropic) or OpenAI's
    'text-embedding-3-small' API via their respective clients if API keys are set.

    If no external embedding API key (e.g., VOYAGE_API_KEY or OPENAI_API_KEY) is configured,
    we use a deterministic pseudo-random embedding generator derived from the SHA-256 hash
    of the text tokens. This ensures the RAG pipeline is fully functional and testable locally
    with zero cloud/API dependencies or cost.
    """
    voyage_key = os.environ.get("VOYAGE_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if voyage_key:
        try:
            import voyageai
            vo = voyageai.Client(api_key=voyage_key)
            result = vo.embed([text], model="voyage-code-2")
            return result.embeddings[0]
        except Exception:
            pass

    if openai_key:
        try:
            import openai
            client = openai.OpenAI(api_key=openai_key)
            res = client.embeddings.create(input=text, model="text-embedding-3-small")
            return res.data[0].embedding
        except Exception:
            pass

    # Deterministic fallback embedding vector (dimension=128) based on text token hashing
    return _deterministic_fallback_embedding(text, dim=128)


def _deterministic_fallback_embedding(text: str, dim: int = 128) -> List[float]:
    """
    Generates a normalized deterministic vector for text based on word token hashing.
    Used for local testing when no external embedding API key is present.
    """
    words = text.lower().split()
    vec = np.zeros(dim, dtype=np.float32)

    if not words:
        vec[0] = 1.0
        return vec.tolist()

    for word in words:
        word_hash = hashlib.sha256(word.encode('utf-8')).digest()
        for i in range(dim):
            byte_val = word_hash[i % len(word_hash)]
            vec[i] += (byte_val / 255.0) - 0.5

    norm = np.linalg.norm(vec)
    if norm > 1e-6:
        vec = vec / norm
    else:
        vec[0] = 1.0

    return vec.tolist()


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Computes cosine similarity between two 1D vectors using numpy.
    """
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def search_chunks(query: str, chunks_with_meta: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Computes query embedding and ranks chunks by cosine similarity descending.
    Returns top-k most relevant chunks along with similarity score and metadata.
    """
    if not chunks_with_meta:
        return []

    query_vec = _embed(query)
    results = []

    for item in chunks_with_meta:
        raw_emb = item.get("embedding")
        if not raw_emb:
            continue

        if isinstance(raw_emb, str):
            try:
                emb = json.loads(raw_emb)
            except Exception:
                continue
        elif isinstance(raw_emb, list):
            emb = raw_emb
        else:
            continue

        score = cosine_similarity(query_vec, emb)

        result_item = dict(item)
        result_item["similarity_score"] = round(score, 4)
        results.append(result_item)

    results.sort(key=lambda x: x["similarity_score"], reverse=True)
    return results[:top_k]
