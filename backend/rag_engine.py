"""
RAG Engine — The core intelligence pipeline.

Orchestrates the full flow:
  Upload: Document → Chunk → Embed → Store in T-VectorDB
  Chat:   Question → Embed → Search T-VectorDB → LLM Generate → Stream
"""

from . import ollama_client
from . import tvectordb_client
from . import database as db
from .document_loader import load_document
from .chunker import chunk_pages
from typing import AsyncGenerator


async def process_document(filepath: str, filename: str, file_size: int) -> dict:
    """Process a document through the full RAG ingestion pipeline.

    1. Extract text from file (PDF/TXT/DOCX)
    2. Split into overlapping chunks
    3. Embed each chunk via Ollama
    4. Store vectors in T-VectorDB with metadata
    5. Save chunk text to SQLite

    Returns a status dict with counts.
    """
    # Step 1: Extract text
    pages = load_document(filepath)
    if not pages:
        raise ValueError(f"No text could be extracted from {filename}")

    # Step 2: Chunk
    chunks = chunk_pages(pages, chunk_size=400, chunk_overlap=60)
    if not chunks:
        raise ValueError(f"No chunks generated from {filename}")

    # Register document in SQLite
    doc_id = db.add_document(
        filename=filename,
        filepath=filepath,
        file_size=file_size,
        num_pages=len(pages),
    )

    # Step 3: Embed all chunks (batch for efficiency)
    texts = [c.text for c in chunks]

    # Batch in groups of 16 to avoid overwhelming Ollama
    batch_size = 16
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        embeddings = await ollama_client.get_embedding_batch(batch)
        all_embeddings.extend(embeddings)

    # Step 4 & 5: Store in T-VectorDB and SQLite
    next_id = db.get_next_vector_id()
    vectors_to_insert = []

    for i, (chunk, embedding) in enumerate(zip(chunks, all_embeddings)):
        vector_id = next_id + i
        vectors_to_insert.append({
            "id": vector_id,
            "vector": embedding,
            "metadata": {
                "filename": chunk.filename,
                "page": str(chunk.page_number),
            },
        })

        # Store text in SQLite
        db.add_chunk(
            vector_id=vector_id,
            document_id=doc_id,
            text=chunk.text,
            filename=chunk.filename,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
        )

    # Batch insert into T-VectorDB
    batch_size = 50
    for i in range(0, len(vectors_to_insert), batch_size):
        batch = vectors_to_insert[i:i + batch_size]
        await tvectordb_client.insert_batch(batch)

    # Mark document as ready
    db.update_document_status(doc_id, "ready", len(chunks))

    return {
        "document_id": doc_id,
        "filename": filename,
        "pages": len(pages),
        "chunks": len(chunks),
        "status": "ready",
    }


async def ask_question(
    question: str,
    top_k: int = 5,
    exact: bool = False,
    conversation_id: int = None,
) -> AsyncGenerator[dict, None]:
    """Ask a question and stream the answer with source citations.

    1. Embed the question
    2. Search T-VectorDB for relevant chunks
    3. Fetch chunk text from SQLite
    4. Stream the LLM response

    Yields dicts: {"type": "source", "data": [...]} then {"type": "token", "data": "..."}
    """
    # Step 1: Embed the question
    query_vector = await ollama_client.get_embedding(question)

    # Step 2: Search T-VectorDB
    search_results = await tvectordb_client.search(
        query_vector=query_vector,
        top_k=top_k,
        exact=exact,
    )

    if not search_results:
        yield {"type": "token", "data": "I couldn't find any relevant information in your documents. Please upload some documents first."}
        return

    # Step 3: Fetch chunk text from SQLite
    vector_ids = [int(r["id"]) for r in search_results]
    chunks = db.get_chunks_by_vector_ids(vector_ids)

    if not chunks:
        yield {"type": "token", "data": "I found matching vectors but couldn't retrieve the source text. This might be a sync issue."}
        return

    # Build source citations with scores
    sources = []
    for i, (chunk, result) in enumerate(zip(chunks, search_results)):
        sources.append({
            "index": i + 1,
            "filename": chunk["filename"],
            "page": chunk["page_number"],
            "text": chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""),
            "score": result.get("score", 0),
            "full_text": chunk["text"],
        })

    # Yield sources first so the UI can display them
    yield {"type": "sources", "data": sources}

    # Save user message to conversation
    if conversation_id:
        db.add_message(conversation_id, "user", question)

    # Step 4: Stream the LLM response
    context_chunks = [
        {"text": c["text"], "filename": c["filename"], "page": c["page_number"]}
        for c in chunks
    ]

    full_response = ""
    async for token in ollama_client.stream_chat(question, context_chunks):
        full_response += token
        yield {"type": "token", "data": token}

    # Save assistant message
    if conversation_id:
        db.add_message(conversation_id, "assistant", full_response, sources)

    yield {"type": "done", "data": None}


async def delete_document_full(doc_id: int) -> dict:
    """Delete a document and all its vectors from T-VectorDB."""
    vector_ids = db.delete_document(doc_id)

    # Delete from T-VectorDB
    for vid in vector_ids:
        try:
            await tvectordb_client.delete_vector(vid)
        except Exception:
            pass  # Best effort — tombstones handle this gracefully

    return {"deleted": True, "vectors_removed": len(vector_ids)}
