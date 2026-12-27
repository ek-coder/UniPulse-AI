"""SQLite persistence layer for UniPulse AI documents, chunks, pages, and chat history."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional

from core.config import DEFAULT_DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class DocumentRecord:
    id: int
    filename: str
    file_hash: str
    status: str
    page_count: int
    chunk_count: int
    error_message: Optional[str]
    is_sample: bool
    created_at: str


@dataclass
class ChunkRecord:
    id: int
    doc_id: int
    doc_name: str
    page_number: int
    chunk_index: int
    text: str


@dataclass
class ConversationRecord:
    id: int
    title: str
    created_at: str
    updated_at: str


@dataclass
class MessageRecord:
    id: int
    conversation_id: int
    role: str
    content: str
    citations: List[Dict[str, Any]]
    grounded: bool
    created_at: str


class Database:
    """SQLite database manager for documents, chunks, and local chat history."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('processing', 'indexed', 'failed')),
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    doc_name TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_pages_doc_page ON pages(doc_id, page_number);

                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    grounded INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                """
            )

    # --- Document operations ---

    def create_document(
        self,
        filename: str,
        file_hash: str,
        status: str = "processing",
        is_sample: bool = False,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (filename, file_hash, status, page_count, chunk_count, is_sample, created_at)
                VALUES (?, ?, ?, 0, 0, ?, ?)
                """,
                (filename, file_hash, status, int(is_sample), _utc_now()),
            )
            return int(cur.lastrowid)

    def get_document_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? ORDER BY id DESC LIMIT 1",
                (file_hash,),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document_by_name(self, filename: str) -> Optional[DocumentRecord]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ? ORDER BY id DESC LIMIT 1",
                (filename,),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def mark_document_indexed(
        self,
        doc_id: int,
        pages: List[Dict[str, Any]],
        chunks: List[Dict[str, Any]],
        warning_message: Optional[str] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO pages (doc_id, page_number, text) VALUES (?, ?, ?)",
                [(doc_id, p["page_number"], p["text"]) for p in pages],
            )
            conn.executemany(
                """
                INSERT INTO chunks (doc_id, doc_name, page_number, chunk_index, text)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (doc_id, c["doc_name"], c["page_number"], c["chunk_index"], c["text"])
                    for c in chunks
                ],
            )
            conn.execute(
                """
                UPDATE documents
                SET status = 'indexed', page_count = ?, chunk_count = ?, error_message = ?
                WHERE id = ?
                """,
                (len(pages), len(chunks), warning_message, doc_id),
            )

    def mark_document_failed(self, doc_id: int, error_message: str, page_count: int = 0) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'failed', page_count = ?, chunk_count = 0, error_message = ?
                WHERE id = ?
                """,
                (page_count, error_message, doc_id),
            )

    def list_documents(self, status: Optional[str] = None) -> List[DocumentRecord]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY id DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
            return [self._row_to_doc(r) for r in rows]

    def delete_document(self, doc_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def get_page_text(self, doc_id: int, page_number: int) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT text FROM pages WHERE doc_id = ? AND page_number = ?",
                (doc_id, page_number),
            ).fetchone()
            return str(row["text"]) if row else None

    def get_chunks(self, doc_ids: Optional[List[int]] = None) -> List[ChunkRecord]:
        with self.connect() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"""
                    SELECT c.* FROM chunks c
                    JOIN documents d ON d.id = c.doc_id
                    WHERE d.status = 'indexed' AND c.doc_id IN ({placeholders})
                    ORDER BY c.doc_id, c.page_number, c.chunk_index
                    """,
                    tuple(doc_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.* FROM chunks c
                    JOIN documents d ON d.id = c.doc_id
                    WHERE d.status = 'indexed'
                    ORDER BY c.doc_id, c.page_number, c.chunk_index
                    """
                ).fetchall()
            return [
                ChunkRecord(
                    id=int(r["id"]),
                    doc_id=int(r["doc_id"]),
                    doc_name=str(r["doc_name"]),
                    page_number=int(r["page_number"]),
                    chunk_index=int(r["chunk_index"]),
                    text=str(r["text"]),
                )
                for r in rows
            ]

    # --- Conversation & Message operations ---

    def create_conversation(self, title: str = "New conversation") -> int:
        now = _utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
                (title, now, now),
            )
            return int(cur.lastrowid)

    def list_conversations(self, limit: int = 30) -> List[ConversationRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                ConversationRecord(
                    id=int(r["id"]),
                    title=str(r["title"]),
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                )
                for r in rows
            ]

    def update_conversation_title(self, conversation_id: int, title: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, _utc_now(), conversation_id),
            )

    def delete_conversation(self, conversation_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        grounded: bool = True,
    ) -> int:
        now = _utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, citations_json, grounded, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    int(grounded),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            return int(cur.lastrowid)

    def get_messages(self, conversation_id: int) -> List[MessageRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
            return [
                MessageRecord(
                    id=int(r["id"]),
                    conversation_id=int(r["conversation_id"]),
                    role=str(r["role"]),
                    content=str(r["content"]),
                    citations=json.loads(r["citations_json"] or "[]"),
                    grounded=bool(r["grounded"]),
                    created_at=str(r["created_at"]),
                )
                for r in rows
            ]

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=int(row["id"]),
            filename=str(row["filename"]),
            file_hash=str(row["file_hash"]),
            status=str(row["status"]),
            page_count=int(row["page_count"]),
            chunk_count=int(row["chunk_count"]),
            error_message=row["error_message"],
            is_sample=bool(row["is_sample"]),
            created_at=str(row["created_at"]),
        )
