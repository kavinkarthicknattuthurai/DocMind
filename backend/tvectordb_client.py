"""
T-VectorDB REST Client — Connects to our own vector database.

Talks to T-VectorDB over HTTP REST (port 3000).
Handles insert, search, stats, and batch operations.
"""

import httpx
from typing import Optional

TVDB_BASE = "http://localhost:3000"


async def insert_vector(
    vector_id: int,
    vector: list[float],
    metadata: Optional[dict] = None,
) -> dict:
    """Insert a single vector with optional metadata."""
    payload = {
        "id": vector_id,
        "vector": vector,
        "metadata": metadata or {},
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(f"{TVDB_BASE}/insert", json=payload)
        resp.raise_for_status()
        return resp.json()


async def insert_batch(
    vectors: list[dict],
) -> dict:
    """Insert multiple vectors at once.

    Each dict should have 'id', 'vector', and optionally 'metadata'.
    """
    payload = {"vectors": vectors}
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(f"{TVDB_BASE}/insert_batch", json=payload)
        resp.raise_for_status()
        return resp.json()


async def search(
    query_vector: list[float],
    top_k: int = 5,
    exact: bool = False,
    metadata_filter: Optional[dict] = None,
) -> list[dict]:
    """Search for similar vectors.

    Returns list of {id, score} dicts sorted by relevance.
    """
    payload = {
        "vector": query_vector,
        "top_k": top_k,
        "exact": exact,
    }
    if metadata_filter:
        payload["filter"] = metadata_filter
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(f"{TVDB_BASE}/search", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("results", [])


async def get_stats() -> dict:
    """Get database statistics."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(f"{TVDB_BASE}/stats")
        resp.raise_for_status()
        return resp.json()


async def delete_vector(vector_id: int) -> dict:
    """Delete a vector by ID."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.delete(f"{TVDB_BASE}/vectors/{vector_id}")
        resp.raise_for_status()
        return resp.json()


async def check_health() -> bool:
    """Check if T-VectorDB is running."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{TVDB_BASE}/")
            return resp.status_code == 200
    except Exception:
        return False
