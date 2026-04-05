/* ==========================================================================
   DocMind — Frontend Application Logic
   Handles: File upload, streaming chat, source citations, document management
   ========================================================================== */

const API = '';  // Same origin

// =========================================================================
// State
// =========================================================================

let isStreaming = false;
let currentSources = [];

// =========================================================================
// Initialization
// =========================================================================

document.addEventListener('DOMContentLoaded', () => {
    setupUpload();
    loadDocuments();
    loadStats();
    document.getElementById('chatInput').focus();
});

// =========================================================================
// File Upload
// =========================================================================

function setupUpload() {
    const zone = document.getElementById('uploadZone');
    const input = document.getElementById('fileInput');

    zone.addEventListener('click', () => input.click());

    // Drag & Drop
    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.classList.add('dragover');
    });

    zone.addEventListener('dragleave', () => {
        zone.classList.remove('dragover');
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('dragover');
        const files = Array.from(e.dataTransfer.files);
        files.forEach(f => uploadFile(f));
    });

    input.addEventListener('change', () => {
        Array.from(input.files).forEach(f => uploadFile(f));
        input.value = '';
    });
}

async function uploadFile(file) {
    const progress = document.getElementById('uploadProgress');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');

    progress.style.display = 'block';
    progressFill.style.width = '20%';
    progressText.textContent = `Processing ${file.name}...`;

    const formData = new FormData();
    formData.append('file', file);

    try {
        progressFill.style.width = '50%';
        progressText.textContent = `Embedding chunks...`;

        const resp = await fetch(`${API}/api/upload`, {
            method: 'POST',
            body: formData,
        });

        if (!resp.ok) {
            const err = await resp.json();
            throw new Error(err.detail || 'Upload failed');
        }

        const result = await resp.json();
        progressFill.style.width = '100%';
        progressText.textContent = `✅ ${result.chunks} chunks indexed from ${file.name}`;

        // Refresh docs and stats
        loadDocuments();
        loadStats();

        // Hide progress after 3 seconds
        setTimeout(() => {
            progress.style.display = 'none';
            progressFill.style.width = '0%';
        }, 3000);

    } catch (err) {
        progressFill.style.width = '100%';
        progressFill.style.background = 'var(--accent-red)';
        progressText.textContent = `❌ ${err.message}`;
        setTimeout(() => {
            progress.style.display = 'none';
            progressFill.style.width = '0%';
            progressFill.style.background = '';
        }, 4000);
    }
}

// =========================================================================
// Documents List
// =========================================================================

async function loadDocuments() {
    try {
        const resp = await fetch(`${API}/api/documents`);
        const docs = await resp.json();
        renderDocuments(docs);
    } catch (err) {
        console.error('Failed to load documents:', err);
    }
}

function renderDocuments(docs) {
    const list = document.getElementById('docsList');
    const empty = document.getElementById('emptyDocs');

    if (docs.length === 0) {
        list.innerHTML = '';
        list.appendChild(empty);
        empty.style.display = 'block';
        return;
    }

    const icons = { '.pdf': '📕', '.txt': '📄', '.docx': '📘', '.md': '📝' };

    list.innerHTML = docs.map(doc => {
        const ext = doc.filename.substring(doc.filename.lastIndexOf('.')).toLowerCase();
        const icon = icons[ext] || '📄';
        const size = doc.file_size > 1048576
            ? `${(doc.file_size / 1048576).toFixed(1)} MB`
            : `${(doc.file_size / 1024).toFixed(0)} KB`;

        return `
            <div class="doc-item" data-id="${doc.id}">
                <span class="doc-icon">${icon}</span>
                <div class="doc-info">
                    <div class="doc-name" title="${doc.filename}">${doc.filename}</div>
                    <div class="doc-meta">${doc.num_chunks || 0} chunks · ${size}</div>
                </div>
                <span class="doc-status ${doc.status}">${doc.status}</span>
                <button class="doc-delete" onclick="deleteDocument(${doc.id})" title="Delete">🗑</button>
            </div>
        `;
    }).join('');
}

async function deleteDocument(docId) {
    if (!confirm('Delete this document and all its vectors?')) return;

    try {
        await fetch(`${API}/api/documents/${docId}`, { method: 'DELETE' });
        loadDocuments();
        loadStats();
    } catch (err) {
        console.error('Delete failed:', err);
    }
}

// =========================================================================
// Stats
// =========================================================================

async function loadStats() {
    try {
        const resp = await fetch(`${API}/api/stats`);
        const stats = await resp.json();
        document.getElementById('statDocs').textContent = stats.documents || 0;
        document.getElementById('statChunks').textContent = stats.chunks || 0;
    } catch (err) {
        console.error('Failed to load stats:', err);
    }
}

// =========================================================================
// Chat
// =========================================================================

function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
}

function autoResize(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

function setQuestion(text) {
    const input = document.getElementById('chatInput');
    input.value = text;
    input.focus();
    autoResize(input);
}

async function sendMessage() {
    const input = document.getElementById('chatInput');
    const question = input.value.trim();
    if (!question || isStreaming) return;

    // Hide welcome screen
    const welcome = document.getElementById('welcomeScreen');
    if (welcome) welcome.style.display = 'none';

    // Add user message
    addMessage('user', question);
    input.value = '';
    input.style.height = 'auto';

    // Add assistant placeholder with typing indicator
    const assistantMsg = addMessage('assistant', '');
    const contentEl = assistantMsg.querySelector('.message-text');
    contentEl.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';

    isStreaming = true;
    document.getElementById('sendBtn').disabled = true;

    try {
        const resp = await fetch(`${API}/api/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, top_k: 5 }),
        });

        if (!resp.ok) throw new Error('Chat request failed');

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let fullText = '';
        let sourcesData = null;
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const jsonStr = line.slice(6).trim();
                if (!jsonStr) continue;

                try {
                    const event = JSON.parse(jsonStr);

                    if (event.type === 'sources') {
                        sourcesData = event.data;
                        currentSources = event.data;
                    } else if (event.type === 'token') {
                        fullText += event.data;
                        contentEl.innerHTML = formatMarkdown(fullText);
                        scrollToBottom();
                    } else if (event.type === 'done') {
                        // Add sources button if we have sources
                        if (sourcesData && sourcesData.length > 0) {
                            const srcBtn = document.createElement('button');
                            srcBtn.className = 'sources-btn';
                            srcBtn.innerHTML = `📄 ${sourcesData.length} sources used`;
                            srcBtn.onclick = () => showSources(sourcesData);
                            contentEl.parentElement.appendChild(srcBtn);
                        }
                    }
                } catch (e) {
                    // Skip malformed JSON
                }
            }
        }

    } catch (err) {
        contentEl.innerHTML = `<p style="color: var(--accent-red)">❌ Error: ${err.message}</p>`;
    } finally {
        isStreaming = false;
        document.getElementById('sendBtn').disabled = false;
        input.focus();
    }
}

function addMessage(role, text) {
    const messages = document.getElementById('messages');
    const avatar = role === 'user' ? '👤' : '🧠';

    const div = document.createElement('div');
    div.className = `message ${role}`;
    div.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">
            <div class="message-text">${text ? formatMarkdown(text) : ''}</div>
        </div>
    `;
    messages.appendChild(div);
    scrollToBottom();
    return div;
}

function scrollToBottom() {
    const container = document.getElementById('chatContainer');
    container.scrollTop = container.scrollHeight;
}

// =========================================================================
// Markdown-lite formatting
// =========================================================================

function formatMarkdown(text) {
    return text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.*?)\*/g, '<em>$1</em>')
        .replace(/`(.*?)`/g, '<code>$1</code>')
        .replace(/\n/g, '<br>');
}

// =========================================================================
// Sources Panel
// =========================================================================

function showSources(sources) {
    const panel = document.getElementById('sourcesPanel');
    const list = document.getElementById('sourcesList');

    list.innerHTML = sources.map((s, i) => `
        <div class="source-card">
            <div class="source-card-header">
                <span class="source-card-file">${s.filename}</span>
                <span class="source-card-score">${(s.score * 100).toFixed(1)}%</span>
            </div>
            <div class="source-card-header">
                <span class="source-card-page">Page ${s.page}</span>
                <span style="font-size:11px;color:var(--text-muted)">Source ${i + 1}</span>
            </div>
            <div class="source-card-text">${s.text}</div>
        </div>
    `).join('');

    panel.classList.add('open');
}

function closeSources() {
    document.getElementById('sourcesPanel').classList.remove('open');
}
