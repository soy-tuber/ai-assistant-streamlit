"""GUI for ingesting documents into the local RAG store.

Supports SQLite (.db/.sqlite), CSV, Markdown, plain text, and PDF files.
Each file is parsed into documents, chunked, embedded, and indexed.
"""

import io
import os
import sqlite3
import tempfile

import pandas as pd
import streamlit as st
from pypdf import PdfReader

import llm
import rag

st.set_page_config(page_title="Manage documents", page_icon=":material/folder:")

rag.init_db()

TEXT_TYPES = ("txt", "md")
SQLITE_TYPES = ("db", "sqlite", "sqlite3")


@st.cache_data(show_spinner=False)
def _load_csv(_name, data):
    return pd.read_csv(io.BytesIO(data))


@st.cache_data(show_spinner=False)
def _sqlite_schema(_name, data):
    """Returns {table_name: [column, ...]} for an uploaded SQLite file."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as handle:
        handle.write(data)
        path = handle.name
    try:
        conn = sqlite3.connect(path)
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        ]
        schema = {}
        for table in tables:
            cols = [
                r[1]
                for r in conn.execute(
                    f'PRAGMA table_info("{table}")'
                ).fetchall()
            ]
            schema[table] = cols
        conn.close()
        return schema
    finally:
        os.unlink(path)


def _read_sqlite_rows(data, table, columns):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as handle:
        handle.write(data)
        path = handle.name
    try:
        conn = sqlite3.connect(path)
        col_list = ", ".join(f'"{c}"' for c in columns)
        rows = conn.execute(f'SELECT {col_list} FROM "{table}"').fetchall()
        conn.close()
        return rows
    finally:
        os.unlink(path)


def build_documents(config):
    """Turns one uploaded file + its config into a list of {title, content}."""
    uploaded = config["file"]
    ftype = config["ftype"]
    data = uploaded.getvalue()

    if ftype in TEXT_TYPES:
        text = data.decode("utf-8", errors="ignore")
        return [{"title": uploaded.name, "content": text}]

    if ftype == "pdf":
        reader = PdfReader(io.BytesIO(data))
        docs = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append({"title": f"{uploaded.name} — p.{i}", "content": text})
        return docs

    if ftype == "csv":
        df = _load_csv(uploaded.name, data)
        columns = config["columns"]
        docs = []
        for i, row in df.iterrows():
            content = "\n".join(
                f"{c}: {row[c]}" for c in columns if pd.notna(row[c])
            )
            if content.strip():
                docs.append({"title": f"{uploaded.name} — row {i}", "content": content})
        return docs

    if ftype == "sqlite":
        table = config["table"]
        columns = config["columns"]
        raw_rows = _read_sqlite_rows(data, table, columns)
        docs = []
        for i, raw in enumerate(raw_rows):
            content = "\n".join(
                f"{c}: {v}" for c, v in zip(columns, raw) if v is not None
            )
            if content.strip():
                docs.append({"title": f"{table} — row {i}", "content": content})
        return docs

    return []


# -----------------------------------------------------------------------------
# UI

st.title("Manage documents")
st.caption(
    "Add documents to the knowledge base, then ask questions about them on "
    "the main page."
)

# --- Current contents ---
total_chunks, sources = rag.stats()

st.subheader("Knowledge base")

if total_chunks == 0:
    st.info("Empty. Upload files below to get started.")
else:
    st.metric("Indexed chunks", f"{total_chunks:,}")
    for name, source_type, count in sources:
        row = st.columns([5, 2, 1], vertical_alignment="center")
        row[0].write(f"**{name}**")
        row[1].write(f":small[:gray[{source_type} · {count:,} chunks]]")
        if row[2].button("Delete", key=f"delete-{name}"):
            rag.delete_source(name)
            st.rerun()
    if st.button("Clear everything", type="secondary"):
        rag.clear_all()
        st.rerun()

st.divider()

# --- Upload ---
st.subheader("Add documents")

if not llm.has_embeddings():
    st.error(
        "`GEMINI_API_KEY` is required to embed documents. Add it to "
        "`.streamlit/secrets.toml` and reload."
    )
    st.stop()

uploaded_files = st.file_uploader(
    "Upload SQLite, CSV, Markdown, text, or PDF files",
    type=["txt", "md", "csv", "pdf", "db", "sqlite", "sqlite3"],
    accept_multiple_files=True,
)

configs = {}

for uploaded in uploaded_files or []:
    extension = uploaded.name.rsplit(".", 1)[-1].lower()

    with st.expander(uploaded.name, expanded=True):
        if extension in TEXT_TYPES or extension == "pdf":
            st.caption(f"{extension.upper()} file — chunked and indexed as-is.")
            configs[uploaded.name] = {"file": uploaded, "ftype": extension}

        elif extension == "csv":
            df = _load_csv(uploaded.name, uploaded.getvalue())
            st.caption(f"{len(df):,} rows × {len(df.columns)} columns")
            columns = st.multiselect(
                "Columns to index",
                list(df.columns),
                default=list(df.columns),
                key=f"csv-cols-{uploaded.name}",
            )
            configs[uploaded.name] = {
                "file": uploaded,
                "ftype": "csv",
                "columns": columns,
            }

        elif extension in SQLITE_TYPES:
            schema = _sqlite_schema(uploaded.name, uploaded.getvalue())
            if not schema:
                st.warning("No tables found in this database.")
                continue
            table = st.selectbox(
                "Table", list(schema), key=f"sqlite-table-{uploaded.name}"
            )
            columns = st.multiselect(
                "Columns to index",
                schema[table],
                default=schema[table],
                key=f"sqlite-cols-{uploaded.name}-{table}",
            )
            configs[uploaded.name] = {
                "file": uploaded,
                "ftype": "sqlite",
                "table": table,
                "columns": columns,
            }

if configs and st.button("Ingest documents", type="primary"):
    rows = []
    for config in configs.values():
        for doc in build_documents(config):
            for chunk in rag.chunk_text(doc["content"]):
                rows.append(
                    {
                        "source_name": config["file"].name,
                        "source_type": config["ftype"],
                        "title": doc["title"],
                        "content": chunk,
                    }
                )

    if not rows:
        st.warning("Nothing to ingest — check your column selections.")
        st.stop()

    progress = st.progress(0.0, text=f"Embedding {len(rows):,} chunks...")

    def on_progress(done, total):
        progress.progress(done / total, text=f"Embedding {done:,}/{total:,} chunks...")

    try:
        embeddings = llm.embed_documents([r["content"] for r in rows], on_progress)
        rag.add_chunks(rows, embeddings)
    except Exception as error:
        progress.empty()
        st.error(f"Ingestion failed:\n\n```\n{error}\n```")
        st.stop()

    progress.empty()
    st.success(
        f"Indexed {len(rows):,} chunks from {len(configs)} file(s)."
    )
    st.rerun()
