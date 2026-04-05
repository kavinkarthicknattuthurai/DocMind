"""
Ollama Client — Async wrapper for embedding and chat streaming.

Connects to the local Ollama server at localhost:11434.
Supports:
  - Embedding via qwen3-embedding:0.6b
  - Streaming chat via qwen3.5:0.8b
"""

import httpx
import json
from typing import AsyncGenerator, Optional

OLLAMA_BASE = "http://localhost:11434"
EMBED_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3.5:0.8b"


async def get_embedding(text: str) -> list[float]:
    """Embed a single text string. Returns the vector as a list of floats."""
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{OLLAMA_BASE}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
        )
        resp.raise_for_status()
        data = resp.json()
        # Ollama returns {"embeddings": [[...], ...]}
        return data["embeddings"][0]


async def get_embedding_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts in one call."""
    async with httpx.AsyncClient(timeout=300.0) as client:
        resp = await client.post(
            f"{OLLAMA_BASE}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["embeddings"]


async def detect_embedding_dimension() -> int:
    """Embed a test string to detect the model's output dimension."""
    vec = await get_embedding("dimension test")
    dim = len(vec)
    print(f"  ✅ Detected embedding dimension: {dim}")
    return dim


async def stream_chat(
    question: str,
    context_chunks: list[dict],
    system_prompt: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Stream a RAG answer from the LLM.

    Args:
        question: The user's question
        context_chunks: List of dicts with 'text', 'filename', 'page' keys
        system_prompt: Optional system instruction
    """
    # Build the context block
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = f"{chunk.get('filename', 'unknown')}"
        page = chunk.get('page', '?')
        context_parts.append(
            f"[Source {i}: {source}, Page {page}]\n{chunk['text']}"
        )
    context_block = "\n\n---\n\n".join(context_parts)

    if not system_prompt:
        system_prompt = (
            "You are DocMind, a helpful AI assistant. Answer the user's question "
            "based ONLY on the provided context. If the context doesn't contain "
            "enough information, say so honestly. Always cite which source and "
            "page your answer comes from. Be concise but thorough."
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Context:\n{context_block}\n\n"
                f"---\n\n"
                f"Question: {question}\n\n"
                f"Answer based on the context above. Cite sources."
            ),
        },
    ]

    async with httpx.AsyncClient(timeout=300.0) as client:
        async with client.stream(
            "POST",
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": CHAT_MODEL,
                "messages": messages,
                "stream": True,
                "think": False,  # Disable chain-of-thought for RAG (faster + direct)
                "options": {"temperature": 0.3, "num_predict": 1024},
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.strip():
                    try:
                        data = json.loads(line)
                        if "message" in data:
                            msg = data["message"]
                            # Try content first, fall back to thinking field
                            token = msg.get("content") or msg.get("thinking") or ""
                            if token:
                                yield token
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue


async def check_ollama_health() -> bool:
    """Check if Ollama is running and responsive."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{OLLAMA_BASE}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False
