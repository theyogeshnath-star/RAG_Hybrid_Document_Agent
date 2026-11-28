from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import chromadb
from pymongo import MongoClient

from .config import Settings


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MongoDBManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = None
        self.database = None
        self.connected = False
        self.status_message = "Not connected"
        self.fallback = Path(settings.data_directory) / "mongo_fallback.json"
        self.fallback.parent.mkdir(parents=True, exist_ok=True)
        self._connect()

    def _connect(self) -> None:
        try:
            self.client = MongoClient(self.settings.mongodb_uri, serverSelectionTimeoutMS=1500)
            self.client.admin.command("ping")
            self.database = self.client[self.settings.mongodb_database]
            self.database.documents.create_index("document_id", unique=True)
            self.database.conversations.create_index("conversation_id", unique=True)
            self.database.messages.create_index("message_id", unique=True)
            self.database.messages.create_index("conversation_id")
            self.database.evaluations.create_index("evaluation_id", unique=True)
            self.connected = True
            self.status_message = "Connected"
        except Exception as exc:
            if self.client is not None:
                self.client.close()
            self.connected = False
            self.status_message = f"Unavailable ({type(exc).__name__}); using local fallback"

    def health(self) -> tuple[bool, str]:
        return self.connected, self.status_message

    def _read_fallback(self) -> dict:
        if not self.fallback.exists():
            return {"documents": {}, "conversations": {}, "messages": {}, "evaluations": {}}
        return json.loads(self.fallback.read_text(encoding="utf-8"))

    def _write_fallback(self, state: dict) -> None:
        self.fallback.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert_document(self, document: dict) -> None:
        if self.connected:
            self.database.documents.replace_one(
                {"document_id": document["document_id"]}, document, upsert=True
            )
            return
        state = self._read_fallback()
        state["documents"][document["document_id"]] = document
        self._write_fallback(state)

    def list_documents(self) -> list[dict]:
        if self.connected:
            return list(self.database.documents.find({}, {"_id": 0}))
        return list(self._read_fallback()["documents"].values())

    def get_document(self, document_id: str) -> dict | None:
        if self.connected:
            return self.database.documents.find_one({"document_id": document_id}, {"_id": 0})
        return self._read_fallback()["documents"].get(document_id)

    def delete_document(self, document_id: str) -> None:
        if self.connected:
            self.database.documents.delete_one({"document_id": document_id})
            self.database.messages.delete_many({"document_id": document_id})
            return
        state = self._read_fallback()
        state["documents"].pop(document_id, None)
        self._write_fallback(state)

    def save_conversation(self, conversation: dict) -> None:
        if self.connected:
            self.database.conversations.replace_one(
                {"conversation_id": conversation["conversation_id"]}, conversation, upsert=True
            )
            return
        state = self._read_fallback()
        state["conversations"][conversation["conversation_id"]] = conversation
        self._write_fallback(state)

    def list_conversations(self) -> list[dict]:
        if self.connected:
            return list(self.database.conversations.find({}, {"_id": 0}))
        return list(self._read_fallback()["conversations"].values())

    def get_conversation(self, conversation_id: str) -> dict | None:
        if self.connected:
            return self.database.conversations.find_one({"conversation_id": conversation_id}, {"_id": 0})
        return self._read_fallback()["conversations"].get(conversation_id)

    def delete_conversation(self, conversation_id: str) -> None:
        if self.connected:
            self.database.conversations.delete_one({"conversation_id": conversation_id})
            self.database.messages.delete_many({"conversation_id": conversation_id})
            return
        state = self._read_fallback()
        state["conversations"].pop(conversation_id, None)
        state["messages"] = {
            key: value for key, value in state["messages"].items()
            if value.get("conversation_id") != conversation_id
        }
        self._write_fallback(state)

    def save_message(self, message: dict) -> None:
        if self.connected:
            self.database.messages.replace_one(
                {"message_id": message["message_id"]},
                message.copy(),
                upsert=True,
            )
            return
        state = self._read_fallback()
        state["messages"][message["message_id"]] = message
        self._write_fallback(state)

    def list_messages(self, conversation_id: str) -> list[dict]:
        if self.connected:
            return list(self.database.messages.find(
                {"conversation_id": conversation_id}, {"_id": 0}
            ).sort("timestamp", 1))
        values = [
            item for item in self._read_fallback()["messages"].values()
            if item.get("conversation_id") == conversation_id
        ]
        return sorted(values, key=lambda item: item["timestamp"])

    def save_evaluation(self, evaluation: dict) -> None:
        if self.connected:
            self.database.evaluations.replace_one(
                {"evaluation_id": evaluation["evaluation_id"]}, evaluation, upsert=True
            )
            return
        state = self._read_fallback()
        state["evaluations"][evaluation["evaluation_id"]] = evaluation
        self._write_fallback(state)

    def list_evaluations(self) -> list[dict]:
        if self.connected:
            return list(self.database.evaluations.find({}, {"_id": 0}))
        return list(self._read_fallback()["evaluations"].values())


class ChromaManager:
    def __init__(self, settings: Settings):
        settings.ensure_directories()
        self.settings = settings
        self.client = chromadb.PersistentClient(path=settings.chroma_directory)
        self.collection = self.client.get_or_create_collection(
            "pdf_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        self.revision = 0

    def health(self) -> tuple[bool, str]:
        try:
            self.collection.count()
            return True, "Connected"
        except Exception as exc:
            return False, str(exc)

    def add_chunks(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[chunk["chunk_id"] for chunk in chunks],
            embeddings=[chunk["embedding"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[chunk["metadata"] for chunk in chunks],
        )
        self.revision += 1

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})
        self.revision += 1

    def get_all_chunks(self, document_ids: list[str] | None = None) -> list[dict]:
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        result = self.collection.get(
            where=where,
            include=["documents", "metadatas"],
        )
        return [
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
            }
            for chunk_id, text, metadata in zip(
                result["ids"], result["documents"], result["metadatas"]
            )
        ]

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        result = self.collection.get(ids=chunk_ids, include=["embeddings"])
        return {
            chunk_id: embedding
            for chunk_id, embedding in zip(result["ids"], result["embeddings"])
        }

    def semantic_search(self, embedding: list[float], top_k: int, document_ids: list[str] | None):
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=max(1, top_k),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"chunk_id": cid, "text": text, "metadata": metadata, "distance": distance}
            for cid, text, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]
