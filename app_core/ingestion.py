from __future__ import annotations
import hashlib
import re
from pathlib import Path
from typing import Any
import pymupdf

from .config import Settings
from .models import EmbeddingManager
from .db import MongoDBManager, ChromaManager, utc_now


def safe_filename(filename: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)


class DocumentProcessor:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingManager,
        mongo: MongoDBManager,
        chroma: ChromaManager,
    ):
        self.settings = settings
        self.embeddings = embeddings
        self.mongo = mongo
        self.chroma = chroma

    def _clean_text(self, text: str) -> str:
        text = text.replace("\x00", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _chunk_text(self, text: str, page_number: int) -> list[dict]:
        size = self.settings.chunk_size
        overlap = self.settings.chunk_overlap
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            segment = text[start:end].strip()
            if segment:
                chunks.append({"text": segment, "page": page_number})
            if end == len(text):
                break
            start = max(end - overlap, start + 1)
        return chunks

    def process(self, upload_bytes: bytes, original_name: str, force: bool = False) -> dict:
        name = safe_filename(original_name)
        digest = hashlib.sha256(upload_bytes).hexdigest()
        existing = next(
            (doc for doc in self.mongo.list_documents() if doc.get("sha256") == digest),
            None,
        )
        if existing and not force:
            return existing

        upload_dir = Path(self.settings.upload_directory)
        upload_dir.mkdir(parents=True, exist_ok=True)
        source_path = upload_dir / name
        source_path.write_bytes(upload_bytes)

        document_id = digest[:16]
        document = {
            "document_id": document_id,
            "file_name": name,
            "file_type": "application/pdf",
            "upload_timestamp": utc_now(),
            "file_size": len(upload_bytes),
            "page_count": 0,
            "chunk_count": 0,
            "processing_status": "processing",
            "source_location": str(source_path),
            "sha256": digest,
        }
        self.mongo.upsert_document(document)

        try:
            pdf = pymupdf.open(stream=upload_bytes, filetype="pdf")
            document["page_count"] = pdf.page_count
            chunks = []
            empty_pages = []
            for page_index in range(pdf.page_count):
                page_text = self._clean_text(pdf[page_index].get_text("text"))
                if not page_text:
                    empty_pages.append(page_index + 1)
                for chunk_index, chunk in enumerate(self._chunk_text(page_text, page_index + 1)):
                    chunks.append({
                        "chunk_id": f"{document_id}_p{page_index + 1}_{chunk_index}",
                        "text": chunk["text"],
                        "metadata": {
                            "document_id": document_id,
                            "file_name": name,
                            "page_number": chunk["page"],
                            "chunk_index": chunk_index,
                        },
                    })
            pdf.close()

            if not chunks:
                document["processing_status"] = "error"
                document["error"] = "No extractable text found. OCR is required for scanned PDFs."
                self.mongo.upsert_document(document)
                return document

            for chunk in chunks:
                chunk["embedding"] = self.embeddings.embed(chunk["text"])
            self.chroma.add_chunks(chunks)
            document["chunk_count"] = len(chunks)
            document["processing_status"] = "completed"
            if empty_pages:
                document["warning"] = f"No text extracted from pages: {empty_pages}"
            self.mongo.upsert_document(document)
            return document
        except Exception as exc:
            document["processing_status"] = "error"
            document["error"] = str(exc)
            self.mongo.upsert_document(document)
            return document

    def delete(self, document_id: str) -> None:
        document = self.mongo.get_document(document_id)
        if document:
            source = Path(document.get("source_location", ""))
            if source.exists():
                source.unlink()
        self.chroma.delete_document(document_id)
        self.mongo.delete_document(document_id)

    def reprocess(self, document_id: str) -> dict:
        document = self.mongo.get_document(document_id)
        if not document:
            return {"processing_status": "error", "error": "Document not found"}
        source = Path(document["source_location"])
        if not source.exists():
            document["processing_status"] = "error"
            document["error"] = "Original PDF is missing"
            self.mongo.upsert_document(document)
            return document
        self.chroma.delete_document(document_id)
        result = self.process(source.read_bytes(), document["file_name"], force=True)
        if result.get("document_id") == document_id:
            return result
        return document
