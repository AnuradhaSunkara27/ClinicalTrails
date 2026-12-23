"""Document chunking utility with overlap and metadata retention."""

import re
from typing import List, Dict, Any
from app.config import settings


class DocumentChunker:
    """Splits documents into overlapping chunks with complete citation metadata."""

    def __init__(self, chunk_size: int = settings.CHUNK_SIZE, overlap: int = settings.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Split a list of page/document records into citation-ready chunks."""
        chunks: List[Dict[str, Any]] = []

        for p_idx, page in enumerate(pages):
            content = page.get("content", "")
            nct_id = page.get("nct_id", "UNKNOWN")
            doc_name = page.get("document_name", "document")
            page_num = page.get("page_number", 1)

            if len(content) <= self.chunk_size:
                chunk_id = f"{doc_name}_p{page_num}_c0"
                chunks.append({
                    "chunk_id": chunk_id,
                    "nct_id": nct_id,
                    "document_name": doc_name,
                    "page_number": page_num,
                    "chunk_index": 0,
                    "content": content,
                    "char_count": len(content)
                })
                continue

            # Sliding window chunking on sentence/paragraph breaks
            start = 0
            c_idx = 0
            while start < len(content):
                end = start + self.chunk_size
                if end < len(content):
                    # Try to break at a period, newline, or space
                    match = re.search(r"(\. |\n| )", content[end - 50:end + 50])
                    if match:
                        end = end - 50 + match.end()

                chunk_text = content[start:end].strip()
                if chunk_text:
                    chunk_id = f"{doc_name}_p{page_num}_c{c_idx}"
                    chunks.append({
                        "chunk_id": chunk_id,
                        "nct_id": nct_id,
                        "document_name": doc_name,
                        "page_number": page_num,
                        "chunk_index": c_idx,
                        "content": chunk_text,
                        "char_count": len(chunk_text)
                    })
                    c_idx += 1

                start = end - self.overlap
                if start >= len(content) - self.overlap:
                    break

        return chunks


chunker = DocumentChunker()
