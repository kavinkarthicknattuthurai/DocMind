# DocMind 🧠

**Chat with your documents. Entirely on your machine. Zero cloud. Zero data leaks.**

DocMind is a local-first AI document intelligence system. Drop in PDF, TXT, DOCX, or Markdown files — then have a natural conversation with them. Every answer comes with exact source citations showing which document and page the LLM read to generate it.

Built on top of **[T-VectorDB](https://github.com/kavinkarthicknattuthurai/T-VectorDB)** — an ultra-fast, 4-bit quantized vector database written in pure Rust.

![DocMind UI](https://img.shields.io/badge/UI-Dark%20Mode-7C3AED?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20Local-orange?style=for-the-badge)

---

## ✨ What Makes DocMind Different

Most RAG apps are either:
- **Cloud-dependent** — your documents are uploaded to OpenAI/Cohere servers
- **Slow** — they use heavy frameworks like LlamaIndex that add layers of abstraction
- **Leaky** — your private data leaves your machine

DocMind is none of those things.

| Feature | DocMind | Typical RAG App |
|---------|:-------:|:---------------:|
| 100% Local (Zero Cloud) | ✅ | ❌ |
| Sub-ms Vector Search | ✅ T-VectorDB | ❌ FAISS/Chroma |
| 4-bit Compressed RAM | ✅ TurboQuant | ❌ Float32 |
| Source Citations with Page Numbers | ✅ | ⚠️ Sometimes |
| Streaming LLM Responses | ✅ SSE | ⚠️ Sometimes |
| One-Command Start | ✅ | ❌ |
| No API Keys Needed | ✅ | ❌ |
| DOCX + PDF + MD support | ✅ | ⚠️ |

---

## 🏗️ Architecture — How It Works

DocMind uses a clean **two-database** architecture that separates concerns correctly:

```
┌─────────────────────────────────────────────────────────────────┐
│                        Your Browser                              │
│          Premium Dark UI · Streaming Chat · Source Panel         │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP (SSE streaming)
┌───────────────────────────▼─────────────────────────────────────┐
│                   FastAPI Backend (Python)                        │
│                                                                   │
│  ┌─────────────────┐  ┌──────────────────┐  ┌────────────────┐  │
│  │  Document Loader │  │   RAG Engine     │  │  Chat API      │  │
│  │  PDF/TXT/DOCX/MD │  │  Chunk→Embed     │  │  (SSE Stream)  │  │
│  │  Page-aware split│  │  →Search→Stream  │  │                │  │
│  └────────┬─────────┘  └──────┬───────┬──┘  └────────────────┘  │
│           │                   │       │                           │
└───────────┼───────────────────┼───────┼───────────────────────────┘
            │                   │       │
    ┌───────▼──────┐   ┌────────▼──┐  ┌▼──────────────┐
    │    Ollama     │   │T-VectorDB │  │    SQLite      │
    │  (localhost:  │   │(localhost:│  │  (docmind.db)  │
    │    11434)     │   │  3000)    │  │                │
    │               │   │           │  │ • Chunk text   │
    │ qwen3-        │   │ 4-bit     │  │ • Filenames    │
    │ embedding:0.6b│   │ TurboQuant│  │ • Page numbers │
    │ → Embeddings  │   │ HNSW Graph│  │ • Doc metadata │
    │               │   │ → Vector  │  │                │
    │ qwen3.5:0.8b  │   │   IDs     │  │ SQLite stores  │
    │ → LLM Answers │   │           │  │ actual text;   │
    └───────────────┘   └───────────┘  │ T-VectorDB     │
                                       │ stores math    │
                                       └────────────────┘
```

### The Two-Database Design (Why?)

**T-VectorDB** stores mathematical GPS coordinates (vectors) compressed to 4-bit integers. It is extraordinarily fast at finding "which chunk is conceptually closest to this question" — but it doesn't store the actual text. It returns IDs.

**SQLite** stores the actual human-readable text of each chunk alongside the vector ID. Once T-VectorDB finds the top-5 most relevant vector IDs, we knock on SQLite's door: "give me the text for IDs 42, 89, 103..." and SQLite hands us the paragraphs that get sent to the LLM.

This is the same architecture used by companies like OpenAI and Anthropic at scale.

---

## 🔄 Full Data Flow

### Document Upload Pipeline
```
1. User drops "research_paper.pdf"
2. FastAPI accepts the file → saved to uploads/
3. document_loader.py extracts text using PyPDF2 (page-aware)
4. chunker.py splits into ~400 word overlapping chunks (80 word overlap)
5. For each chunk:
   a. ollama_client.py → POST /api/embed → Qwen embedding (1024-dim float32)
   b. tvectordb_client.py → POST /insert → Compress to 4-bit, store in HNSW graph
   c. database.py → INSERT INTO chunks → Store text + page + vector_id in SQLite
6. UI shows "✅ 34 chunks indexed from research_paper.pdf"
```

### Chat / Question-Answer Pipeline
```
1. User types: "What is the difference between TurboQuant and PQ?"
2. ollama_client.py → Embed the question → 1024-dim query vector
3. tvectordb_client.py → POST /search → T-VectorDB searches HNSW graph in O(log n)
   → Returns: [{id: 42, score: 0.87}, {id: 19, score: 0.81}, ...]
4. database.py → SELECT text FROM chunks WHERE vector_id IN (42, 19, ...)
   → Returns the actual paragraphs from the right pages
5. ollama_client.py → Build RAG prompt → Stream to Qwen 3.5 LLM
6. Frontend renders tokens live via SSE as they arrive
7. Source panel slides open showing: filename + page + relevance score
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.ai)** running locally
- **T-VectorDB** compiled binary (from the parent project)

### 1. Install Ollama Models

```bash
# The embedding model (turns text into vectors)
ollama pull qwen3-embedding:0.6b

# The LLM (reads context and answers your questions)
ollama pull qwen3.5:0.8b
```

### 2. Build T-VectorDB

```bash
git clone https://github.com/kavinkarthicknattuthurai/T-VectorDB.git
cd T-VectorDB
cargo build --release
```

### 3. Clone DocMind

```bash
git clone https://github.com/kavinkarthicknattuthurai/DocMind.git
cd DocMind
```

### 4. Install Python Dependencies

```bash
pip install -r backend/requirements.txt
```

### 5. Configure T-VectorDB Path

DocMind will look for the T-VectorDB binary automatically in these locations:
```
../T-VectorDB/target/release/tvectordb.exe   (Windows)
../T-VectorDB/target/release/tvectordb       (Linux/Mac)
```

Make sure you cloned both repos side-by-side:
```
your-folder/
├── T-VectorDB/    ← the engine
└── DocMind/       ← this app
```

### 6. Launch

```bash
python main.py
```

That's it. DocMind will:
1. ✅ Detect your Ollama embedding dimension automatically
2. ✅ Start T-VectorDB as a background process (no second terminal needed)
3. ✅ Initialize the SQLite database
4. ✅ Serve the UI at **http://localhost:8888**

---

## 📁 Project Structure

```
DocMind/
├── main.py                     # Entry point: FastAPI server + T-VectorDB auto-start
├── backend/
│   ├── __init__.py
│   ├── ollama_client.py        # Async Ollama wrapper (embed + streaming chat)
│   ├── tvectordb_client.py     # T-VectorDB REST client (insert/search/delete)
│   ├── document_loader.py      # PDF/TXT/DOCX/MD text extraction (page-aware)
│   ├── chunker.py              # Smart overlapping text chunker
│   ├── database.py             # SQLite layer (chunks, docs, conversations)
│   ├── rag_engine.py           # Core RAG pipeline (ingest + query)
│   └── requirements.txt        # Python dependencies
├── frontend/
│   ├── index.html              # Single-page app
│   ├── style.css               # Premium dark mode UI
│   └── app.js                  # Upload, streaming chat, source citations
├── uploads/                    # Uploaded documents (git-ignored)
└── data/                       # SQLite + T-VectorDB data (git-ignored)
```

---

## 🔧 Configuration

All configuration is in `backend/ollama_client.py`:

```python
OLLAMA_BASE = "http://localhost:11434"   # Ollama server
EMBED_MODEL = "qwen3-embedding:0.6b"     # Embedding model
CHAT_MODEL  = "qwen3.5:0.8b"            # LLM model
```

And in `main.py`:
```python
# DocMind auto-detects the embedding dimension from Ollama at startup.
# You do NOT need to set this manually.
# It works with any Ollama model: Qwen, Nomic, MXbai, etc.
```

**Supported embedding models and their dimensions:**

| Model | Dimension | Speed |
|-------|-----------|-------|
| `qwen3-embedding:0.6b` | 1024 | Fast ⚡ |
| `nomic-embed-text` | 768 | Fast ⚡ |
| `mxbai-embed-large` | 1024 | Medium 🔄 |
| `bge-large-en` | 1024 | Medium 🔄 |

---

## 📡 REST API

DocMind exposes a clean API you can call from any other application:

### Upload a Document
```bash
curl -X POST http://localhost:8888/api/upload \
  -F "file=@your_document.pdf"
```
**Response:**
```json
{"document_id": 1, "filename": "your_document.pdf", "pages": 12, "chunks": 34, "status": "ready"}
```

### Ask a Question (Streaming)
```bash
curl -N http://localhost:8888/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main conclusion?", "top_k": 5}'
```
**Response (SSE stream):**
```
data: {"type": "sources", "data": [{"filename": "paper.pdf", "page": 3, "score": 0.87, "text": "..."}]}
data: {"type": "token", "data": "The"}
data: {"type": "token", "data": " main"}
data: {"type": "token", "data": " conclusion"}
...
data: {"type": "done", "data": null}
```

### List Documents
```bash
curl http://localhost:8888/api/documents
```

### Delete a Document
```bash
curl -X DELETE http://localhost:8888/api/documents/1
```

### System Stats
```bash
curl http://localhost:8888/api/stats
```
**Response:**
```json
{"documents": 3, "chunks": 142, "conversations": 7, "tvectordb": {"vectors": 142, "memory_mb": 1.2}}
```

---

## 🧩 Build Your Own App on Top of DocMind

DocMind's backend is designed to be extensible. You can call its API from any language:

### Python
```python
import httpx

# Upload a document
with open("my_doc.pdf", "rb") as f:
    resp = httpx.post("http://localhost:8888/api/upload", files={"file": f})
    print(resp.json())  # {"chunks": 42, "status": "ready"}

# Ask a question
import json
with httpx.stream("POST", "http://localhost:8888/api/chat",
                  json={"question": "Summarize this paper", "top_k": 5}) as r:
    for line in r.iter_lines():
        if line.startswith("data: "):
            event = json.loads(line[6:])
            if event["type"] == "token":
                print(event["data"], end="", flush=True)
```

### JavaScript
```javascript
const response = await fetch('http://localhost:8888/api/chat', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({question: 'What are the key findings?', top_k: 5})
});

const reader = response.body.getReader();
while (true) {
  const {done, value} = await reader.read();
  if (done) break;
  const lines = new TextDecoder().decode(value).split('\n');
  for (const line of lines) {
    if (line.startsWith('data: ')) {
      const event = JSON.parse(line.slice(6));
      if (event.type === 'token') process.stdout.write(event.data);
    }
  }
}
```

---

## 🔬 Why T-VectorDB (Not ChromaDB or FAISS)?

This is the honest technical answer:

**ChromaDB** uses HNSW from `hnswlib` (C++) underneath. It stores full Float32 vectors in RAM. 1 million 1024-dim vectors = ~4GB RAM. ChromaDB needs training data for its quantization.

**T-VectorDB** uses TurboQuant (data-oblivious 4-bit quantization). The same 1 million vectors = ~512MB RAM — an 8x reduction — with zero training phase. Every vector is compressed the instant it arrives.

For a local laptop RAG app where you might eventually index 100,000 document chunks, the difference is the gap between:
- ChromaDB: 400MB RAM for 100K chunks (still manageable)
- T-VectorDB: 50MB RAM for 100K chunks (runs on a Raspberry Pi)

The real win for local apps is **zero warmup** — T-VectorDB compresses and indexes instantly, so DocMind becomes usable the second you upload your first document.

---

## 🗺️ Roadmap

- [ ] Multi-collection support (organize docs into projects)
- [ ] Re-rank with exact mode (`"exact": true` hybrid search)
- [ ] DOCX advanced table extraction
- [ ] Web URL ingestion (crawl + chunk a webpage)
- [ ] Conversation history persistence
- [ ] Export answers to Markdown
- [ ] Docker Compose for one-command setup

---

## 📜 License

MIT License — use freely in personal and commercial projects.

---

## 🙏 Built On

- **[T-VectorDB](https://github.com/kavinkarthicknattuthurai/T-VectorDB)** — the vector engine powering all search
- **[TurboQuant](https://arxiv.org/)** — Google Research, ICLR 2026 quantization paper
- **[Ollama](https://ollama.ai)** — local LLM inference
- **[FastAPI](https://fastapi.tiangolo.com)** — Python async web framework
- **[Axum](https://github.com/tokio-rs/axum)** — Rust async HTTP (inside T-VectorDB)
