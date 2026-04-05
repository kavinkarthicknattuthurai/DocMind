"""
DocMind — FastAPI Server

The main entry point. Auto-starts T-VectorDB, serves the UI,
and exposes the RAG API endpoints.

One command to rule them all:
  python main.py
"""

import os
import sys
import json
import signal
import asyncio
import subprocess
import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from backend import database as db
from backend import rag_engine
from backend import ollama_client
from backend import tvectordb_client

# =========================================================================
# Configuration
# =========================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DATA_DIR = os.path.join(BASE_DIR, "data")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# T-VectorDB path (compiled binary)
TVDB_BINARY = None  # Will be detected
TVDB_PROCESS = None
EMBEDDING_DIM = None

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# =========================================================================
# T-VectorDB Auto-Start
# =========================================================================

def find_tvdb_binary() -> Optional[str]:
    """Find the T-VectorDB binary."""
    # Check if it's in the parent project's target directory
    parent = os.path.dirname(BASE_DIR)
    candidates = [
        os.path.join(parent, "target", "release", "tvectordb.exe"),
        os.path.join(parent, "target", "release", "tvectordb"),
        os.path.join(parent, "target", "debug", "tvectordb.exe"),
        os.path.join(parent, "target", "debug", "tvectordb"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


async def start_tvectordb(dim: int):
    """Start T-VectorDB as a background subprocess."""
    global TVDB_PROCESS, TVDB_BINARY

    # Check if already running
    if await tvectordb_client.check_health():
        print("  ✅ T-VectorDB is already running")
        return

    TVDB_BINARY = find_tvdb_binary()
    if not TVDB_BINARY:
        print("  ⚠️  T-VectorDB binary not found. Please build it first:")
        print("     cd .. && cargo build --release")
        print("  ⚠️  Or start T-VectorDB manually in another terminal:")
        print(f"     cargo run --release -- --dim {dim} --bits 4")
        return

    tvdb_data = os.path.join(DATA_DIR, "tvectordb")
    os.makedirs(tvdb_data, exist_ok=True)

    print(f"  🚀 Starting T-VectorDB (dim={dim}, bits=4)...")
    TVDB_PROCESS = subprocess.Popen(
        [TVDB_BINARY, "--dim", str(dim), "--bits", "4", "--data", tvdb_data],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Wait for it to become healthy
    for i in range(30):
        await asyncio.sleep(1)
        if await tvectordb_client.check_health():
            print("  ✅ T-VectorDB is ready!")
            return

    print("  ❌ T-VectorDB failed to start within 30 seconds")


def stop_tvectordb():
    """Stop the T-VectorDB subprocess."""
    global TVDB_PROCESS
    if TVDB_PROCESS:
        print("  🛑 Stopping T-VectorDB...")
        TVDB_PROCESS.terminate()
        try:
            TVDB_PROCESS.wait(timeout=10)
        except subprocess.TimeoutExpired:
            TVDB_PROCESS.kill()
        TVDB_PROCESS = None


# =========================================================================
# App Lifecycle
# =========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    global EMBEDDING_DIM

    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║                                              ║")
    print("  ║   ██████╗  ██████╗  ██████╗                  ║")
    print("  ║   ██╔══██╗██╔═══██╗██╔════╝                  ║")
    print("  ║   ██║  ██║██║   ██║██║                        ║")
    print("  ║   ██║  ██║██║   ██║██║                        ║")
    print("  ║   ██████╔╝╚██████╔╝╚██████╗                  ║")
    print("  ║   ╚═════╝  ╚═════╝  ╚═════╝  MIND            ║")
    print("  ║                                              ║")
    print("  ║   Local-First RAG · Powered by T-VectorDB    ║")
    print("  ║   100% Private · Zero Cloud · Your Data      ║")
    print("  ║                                              ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()

    # Initialize SQLite
    db.init_db()
    print("  ✅ SQLite database initialized")

    # Check Ollama
    if not await ollama_client.check_ollama_health():
        print("  ❌ Ollama is not running! Please start it:")
        print("     ollama serve")
        sys.exit(1)
    print("  ✅ Ollama is running")

    # Detect embedding dimension
    try:
        EMBEDDING_DIM = await ollama_client.detect_embedding_dimension()
    except Exception as e:
        print(f"  ❌ Failed to get embedding from Ollama: {e}")
        print(f"     Make sure the model is pulled: ollama pull {ollama_client.EMBED_MODEL}")
        sys.exit(1)

    # Start T-VectorDB
    await start_tvectordb(EMBEDDING_DIM)

    print()
    print(f"  🧠 Embedding: {ollama_client.EMBED_MODEL} (dim={EMBEDDING_DIM})")
    print(f"  💬 LLM:       {ollama_client.CHAT_MODEL}")
    print(f"  📦 VectorDB:  T-VectorDB (4-bit TurboQuant)")
    print()
    print("  🌐 Open http://localhost:8888 in your browser")
    print()

    yield  # App runs here

    # Shutdown
    stop_tvectordb()
    print("  👋 DocMind shut down gracefully")


# =========================================================================
# FastAPI App
# =========================================================================

app = FastAPI(
    title="DocMind",
    description="Local-First RAG powered by T-VectorDB",
    lifespan=lifespan,
)


# =========================================================================
# Request/Response Models
# =========================================================================

class ChatRequest(BaseModel):
    question: str
    top_k: int = 5
    exact: bool = False
    conversation_id: Optional[int] = None


# =========================================================================
# API Endpoints
# =========================================================================

@app.get("/api/health")
async def health():
    """Health check."""
    tvdb_ok = await tvectordb_client.check_health()
    ollama_ok = await ollama_client.check_ollama_health()
    return {
        "status": "ok" if (tvdb_ok and ollama_ok) else "degraded",
        "tvectordb": tvdb_ok,
        "ollama": ollama_ok,
        "embedding_dim": EMBEDDING_DIM,
    }


@app.get("/api/stats")
async def stats():
    """Get overall system stats."""
    local_stats = db.get_stats()
    try:
        tvdb_stats = await tvectordb_client.get_stats()
    except Exception:
        tvdb_stats = {}
    return {**local_stats, "tvectordb": tvdb_stats}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document (PDF, TXT, DOCX, MD)."""
    # Validate file type
    ext = os.path.splitext(file.filename)[1].lower()
    supported = [".pdf", ".txt", ".docx", ".md"]
    if ext not in supported:
        raise HTTPException(400, f"Unsupported file type: {ext}. Supported: {supported}")

    # Save to disk
    filepath = os.path.join(UPLOAD_DIR, file.filename)
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)

    # Process through RAG pipeline
    try:
        result = await rag_engine.process_document(
            filepath=filepath,
            filename=file.filename,
            file_size=len(content),
        )
        return result
    except Exception as e:
        raise HTTPException(500, f"Failed to process document: {str(e)}")


@app.get("/api/documents")
async def list_documents():
    """List all uploaded documents."""
    return db.get_all_documents()


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: int):
    """Delete a document and all its vectors."""
    return await rag_engine.delete_document_full(doc_id)


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Ask a question — streams the answer via SSE."""
    async def event_stream():
        async for event in rag_engine.ask_question(
            question=request.question,
            top_k=request.top_k,
            exact=request.exact,
            conversation_id=request.conversation_id,
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =========================================================================
# Serve Frontend
# =========================================================================

# Serve static frontend files
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
async def serve_index():
    """Serve the main UI."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "DocMind API is running. Frontend not found."}


# =========================================================================
# Entry Point
# =========================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8888,
        reload=False,
        log_level="info",
    )
