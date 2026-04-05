"""
Smart Text Chunker — Context-aware splitting with overlap.

Splits document pages into smaller chunks suitable for embedding.
Uses overlapping windows so context is never lost at chunk boundaries.
"""

from dataclasses import dataclass


@dataclass
class TextChunk:
    """A single chunk ready for embedding."""
    text: str
    filename: str
    page_number: int
    chunk_index: int  # Position within the page


def chunk_text(
    text: str,
    filename: str,
    page_number: int,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    starting_index: int = 0,
) -> list[TextChunk]:
    """Split text into overlapping chunks.

    Args:
        text: The source text to chunk
        filename: Source document name
        page_number: Page number in the source document
        chunk_size: Target words per chunk (approximate)
        chunk_overlap: Words of overlap between consecutive chunks
        starting_index: Starting chunk index (for multi-page documents)

    Returns:
        List of TextChunk objects
    """
    if not text or not text.strip():
        return []

    words = text.split()

    if len(words) <= chunk_size:
        # Text is small enough to be a single chunk
        return [TextChunk(
            text=text.strip(),
            filename=filename,
            page_number=page_number,
            chunk_index=starting_index,
        )]

    chunks = []
    start = 0
    chunk_idx = starting_index

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words)

        if chunk_text_str.strip():
            chunks.append(TextChunk(
                text=chunk_text_str.strip(),
                filename=filename,
                page_number=page_number,
                chunk_index=chunk_idx,
            ))
            chunk_idx += 1

        # Move forward, preserving overlap
        start += chunk_size - chunk_overlap

        # Don't create tiny trailing chunks
        if len(words) - start < chunk_overlap:
            break

    return chunks


def chunk_pages(
    pages: list,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[TextChunk]:
    """Chunk all pages of a document.

    Args:
        pages: List of DocumentPage objects (from document_loader)
        chunk_size: Target words per chunk
        chunk_overlap: Overlap words between chunks

    Returns:
        List of all TextChunk objects across all pages
    """
    all_chunks = []
    global_idx = 0

    for page in pages:
        page_chunks = chunk_text(
            text=page.text,
            filename=page.filename,
            page_number=page.page_number,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            starting_index=global_idx,
        )
        all_chunks.extend(page_chunks)
        global_idx += len(page_chunks)

    return all_chunks
