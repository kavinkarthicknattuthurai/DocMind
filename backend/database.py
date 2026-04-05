"""
SQLite Database — Tracks documents, chunks, and conversations.

Stores the actual text of chunks (T-VectorDB only stores vectors).
This is the bridge between vector IDs and human-readable text.
"""

import sqlite3
import os
import json
from typing import Optional
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "docmind.db")


def get_connection() -> sqlite3.Connection:
    """Get a SQLite connection, creating the database if needed."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # Better concurrent reads
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            file_size INTEGER,
            num_pages INTEGER,
            num_chunks INTEGER DEFAULT 0,
            status TEXT DEFAULT 'processing',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vector_id INTEGER UNIQUE NOT NULL,
            document_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            filename TEXT NOT NULL,
            page_number INTEGER,
            chunk_index INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (document_id) REFERENCES documents(id)
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id)
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_vector_id ON chunks(vector_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
    """)
    conn.commit()
    conn.close()


# =========================================================================
# Document Operations
# =========================================================================

def add_document(filename: str, filepath: str, file_size: int, num_pages: int) -> int:
    """Register a new document. Returns the document ID."""
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO documents (filename, filepath, file_size, num_pages) VALUES (?, ?, ?, ?)",
        (filename, filepath, file_size, num_pages),
    )
    doc_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return doc_id


def update_document_status(doc_id: int, status: str, num_chunks: int = 0):
    """Update document processing status."""
    conn = get_connection()
    conn.execute(
        "UPDATE documents SET status = ?, num_chunks = ? WHERE id = ?",
        (status, num_chunks, doc_id),
    )
    conn.commit()
    conn.close()


def get_all_documents() -> list[dict]:
    """Get all documents."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM documents ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_document(doc_id: int) -> list[int]:
    """Delete a document and its chunks. Returns the vector IDs to delete."""
    conn = get_connection()
    # Get vector IDs for cleanup
    vector_ids = [
        row["vector_id"]
        for row in conn.execute(
            "SELECT vector_id FROM chunks WHERE document_id = ?", (doc_id,)
        ).fetchall()
    ]
    conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()
    return vector_ids


# =========================================================================
# Chunk Operations
# =========================================================================

def add_chunk(
    vector_id: int,
    document_id: int,
    text: str,
    filename: str,
    page_number: int,
    chunk_index: int,
):
    """Store a chunk's text, linked to its vector ID in T-VectorDB."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO chunks (vector_id, document_id, text, filename, page_number, chunk_index)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (vector_id, document_id, text, filename, page_number, chunk_index),
    )
    conn.commit()
    conn.close()


def get_chunks_by_vector_ids(vector_ids: list[int]) -> list[dict]:
    """Fetch chunk text for a list of vector IDs (from T-VectorDB search results)."""
    if not vector_ids:
        return []
    conn = get_connection()
    placeholders = ",".join("?" * len(vector_ids))
    rows = conn.execute(
        f"SELECT * FROM chunks WHERE vector_id IN ({placeholders})",
        vector_ids,
    ).fetchall()
    conn.close()

    # Preserve the original order from T-VectorDB (relevance order)
    result_map = {row["vector_id"]: dict(row) for row in rows}
    return [result_map[vid] for vid in vector_ids if vid in result_map]


def get_next_vector_id() -> int:
    """Get the next available vector ID."""
    conn = get_connection()
    row = conn.execute("SELECT MAX(vector_id) as max_id FROM chunks").fetchone()
    conn.close()
    return (row["max_id"] or 0) + 1


# =========================================================================
# Conversation Operations
# =========================================================================

def create_conversation(title: str = "New Chat") -> int:
    """Create a new conversation. Returns the conversation ID."""
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO conversations (title) VALUES (?)", (title,)
    )
    conv_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return conv_id


def add_message(conversation_id: int, role: str, content: str, sources: list = None):
    """Add a message to a conversation."""
    conn = get_connection()
    conn.execute(
        "INSERT INTO messages (conversation_id, role, content, sources) VALUES (?, ?, ?, ?)",
        (conversation_id, role, content, json.dumps(sources) if sources else None),
    )
    conn.commit()
    conn.close()


def get_conversation_messages(conversation_id: int) -> list[dict]:
    """Get all messages in a conversation."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at",
        (conversation_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_stats() -> dict:
    """Get overall stats."""
    conn = get_connection()
    docs = conn.execute("SELECT COUNT(*) as c FROM documents WHERE status = 'ready'").fetchone()["c"]
    chunks = conn.execute("SELECT COUNT(*) as c FROM chunks").fetchone()["c"]
    convos = conn.execute("SELECT COUNT(*) as c FROM conversations").fetchone()["c"]
    conn.close()
    return {"documents": docs, "chunks": chunks, "conversations": convos}
