"""Local RAG store backed by SQLite (FTS5 keyword index + sqlite-vec vectors).

This module is intentionally free of any LLM/API dependency: callers pass in
pre-computed embeddings. Search combines BM25 (FTS5) and vector similarity
with Reciprocal Rank Fusion.
"""

import re
import sqlite3

import sqlite_vec

DB_PATH = "rag_store.db"
EMBED_DIM = 768


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def init_db():
    conn = _connect()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            title TEXT,
            content TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(content)"
    )
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec "
        f"USING vec0(embedding float[{EMBED_DIM}])"
    )
    conn.commit()
    conn.close()


def chunk_text(text, chunk_size=1200, overlap=150):
    """Splits text into chunks, preferring paragraph boundaries."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = re.split(r"\n\s*\n", text)
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) > chunk_size:
                step = chunk_size - overlap
                for i in range(0, len(para), step):
                    chunks.append(para[i : i + chunk_size])
                current = ""
            else:
                current = para

    if current:
        chunks.append(current)

    return chunks


def add_chunks(rows, embeddings):
    """Inserts chunks and their embeddings.

    `rows` is a list of dicts with keys: source_name, source_type, title,
    content. `embeddings` is a parallel list of float lists.
    """
    conn = _connect()
    try:
        for row, embedding in zip(rows, embeddings):
            cur = conn.execute(
                "INSERT INTO chunks(source_name, source_type, title, content) "
                "VALUES (?, ?, ?, ?)",
                (
                    row["source_name"],
                    row["source_type"],
                    row.get("title"),
                    row["content"],
                ),
            )
            rowid = cur.lastrowid
            conn.execute(
                "INSERT INTO chunks_fts(rowid, content) VALUES (?, ?)",
                (rowid, row["content"]),
            )
            conn.execute(
                "INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)",
                (rowid, sqlite_vec.serialize_float32(embedding)),
            )
        conn.commit()
    finally:
        conn.close()


def _fts_match_query(text):
    tokens = re.findall(r"\w+", text or "", flags=re.UNICODE)
    if not tokens:
        return None
    return " OR ".join(f'"{token}"' for token in tokens)


def _rrf(ranked_lists, k=60):
    """Reciprocal Rank Fusion over several ranked lists of rowids."""
    scores = {}
    for ranked in ranked_lists:
        for rank, rowid in enumerate(ranked):
            scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def search(query_text, query_embedding=None, limit=8, candidates=30):
    """Hybrid search. Falls back to keyword-only if no embedding is given."""
    conn = _connect()
    try:
        fts_ids = []
        match_query = _fts_match_query(query_text)
        if match_query:
            try:
                fts_ids = [
                    r[0]
                    for r in conn.execute(
                        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                        "ORDER BY rank LIMIT ?",
                        (match_query, candidates),
                    ).fetchall()
                ]
            except sqlite3.OperationalError:
                fts_ids = []

        vec_ids = []
        if query_embedding is not None:
            vec_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT rowid FROM chunks_vec WHERE embedding MATCH ? "
                    "ORDER BY distance LIMIT ?",
                    (sqlite_vec.serialize_float32(query_embedding), candidates),
                ).fetchall()
            ]

        merged = _rrf([fts_ids, vec_ids])[:limit]
        if not merged:
            return []

        placeholders = ",".join("?" * len(merged))
        rows = conn.execute(
            f"SELECT id, source_name, title, content FROM chunks "
            f"WHERE id IN ({placeholders})",
            merged,
        ).fetchall()
        by_id = {r[0]: r for r in rows}

        return [
            {
                "source_name": by_id[i][1],
                "title": by_id[i][2],
                "content": by_id[i][3],
            }
            for i in merged
            if i in by_id
        ]
    finally:
        conn.close()


def stats():
    """Returns (total_chunks, [(source_name, source_type, count), ...])."""
    conn = _connect()
    try:
        total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        sources = conn.execute(
            "SELECT source_name, source_type, COUNT(*) FROM chunks "
            "GROUP BY source_name, source_type ORDER BY source_name"
        ).fetchall()
        return total, sources
    finally:
        conn.close()


def delete_source(source_name):
    conn = _connect()
    try:
        ids = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM chunks WHERE source_name = ?", (source_name,)
            ).fetchall()
        ]
        for rowid in ids:
            conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (rowid,))
            conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", (rowid,))
        conn.execute("DELETE FROM chunks WHERE source_name = ?", (source_name,))
        conn.commit()
    finally:
        conn.close()


def clear_all():
    conn = _connect()
    try:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM chunks_fts")
        conn.execute("DELETE FROM chunks_vec")
        conn.commit()
    finally:
        conn.close()
