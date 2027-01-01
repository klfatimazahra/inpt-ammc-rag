"""Docling table reindexer for the dev corpus only.

Docling is intentionally imported lazily: this script is isolated from the
Streamlit requirements and remains importable by the normal test environment.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from config import E5_MODEL, Settings, connect_database, connect_storage, connect_store
from rag.identity import chunk_id, chunks_to_delete, file_hash

PREVIEW_DIR = Path(os.getenv("PREVIEW_DIR", "dev_tables_preview"))


def guard_dev_target(target_env: str, schema: str, index: str, namespace: str) -> None:
    """Reject every target other than the explicit dev schema/index/namespace."""
    values = (target_env, schema, index, namespace)
    if target_env != "dev":
        raise RuntimeError(f"dev_tables refuses TARGET_ENV={target_env!r}; only 'dev' is allowed")
    if schema != "dev" or "main" in index.lower() or "main" in namespace.lower():
        raise RuntimeError(
            f"dev_tables refuses non-dev target: schema={schema!r}, index={index!r}, namespace={namespace!r}"
        )
    if any(value is None for value in values):
        raise RuntimeError("dev_tables could not resolve the complete dev target configuration")


def _page_no(chunk: Any) -> int | None:
    try:
        return chunk.meta.doc_items[0].prov[0].page_no
    except (AttributeError, IndexError, TypeError, KeyError):
        return None


def _is_table(chunk: Any) -> bool:
    try:
        items = chunk.meta.doc_items
    except AttributeError:
        items = []
    for item in items or []:
        label = getattr(item, "label", "")
        if str(getattr(label, "value", label)).lower() in {"table", "tableitem"}:
            return True
        if item.__class__.__name__.lower() == "tableitem":
            return True
    return False


def _embed_prefix(issuer: str | None, title: str | None, category: str | None, page_no: int | None) -> str:
    fields = [str(value).strip() for value in (issuer, title, category) if value and str(value).strip()]
    fields.append(f"p. {page_no}" if page_no is not None else "p. ?")
    return " | ".join(fields)


def make_chunk_record(document_id: str, chunk: Any, chunker: Any, tokenizer: Any,
                      issuer: str | None, title: str | None, category: str | None) -> dict[str, Any]:
    """Convert one Docling chunk while retaining clean display text and provenance."""
    page_no = _page_no(chunk)
    text = str(getattr(chunk, "text", "")).replace("\x00", "").strip()
    context = str(chunker.contextualize(chunk=chunk)).replace("\x00", "").strip()
    embed_text = f"{_embed_prefix(issuer, title, category, page_no)}\n{context}"
    return {
        "chunk_id": chunk_id(document_id, text),
        "page": page_no,
        "part": 1,
        "text": text,
        "embed_text": embed_text,
        "tokens": len(tokenizer.encode("passage: " + embed_text)),
        "is_table": _is_table(chunk),
    }


def write_preview(row: dict[str, Any], chunks: list[dict[str, Any]], folder: Path = PREVIEW_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    safe_id = str(row["id"]).replace("/", "_")
    summary = {
        "document_id": row["id"], "title": row["title"], "pages": len({c["page"] for c in chunks if c["page"]}),
        "chunks": len(chunks), "table_chunks": sum(c["is_table"] for c in chunks),
        "embedding_tokens": sum(c["tokens"] for c in chunks),
        "chunk_details": [{key: chunk[key] for key in ("page", "tokens", "is_table", "text", "embed_text")}
                          for chunk in chunks],
    }
    (folder / f"{safe_id}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (folder / f"{safe_id}.md").open("w", encoding="utf-8") as output:
        output.write(f"# {row['title']}\n\n")
        for number, chunk in enumerate(chunks, 1):
            output.write(f"## Chunk {number} — p. {chunk['page']} — {chunk['tokens']} tokens — table={chunk['is_table']}\n\n")
            output.write("### text\n\n" + chunk["text"] + "\n\n### embed_text\n\n" + chunk["embed_text"] + "\n\n")


class MarkdownTableSerializerProvider:
    """Kept local so importing this module does not require Docling."""

    def __new__(cls):
        from docling_core.transforms.chunker.hierarchical_chunker import (
            ChunkingDocSerializer, ChunkingSerializerProvider,
        )
        from docling_core.transforms.serializer.markdown import MarkdownTableSerializer

        class Provider(ChunkingSerializerProvider):
            def get_serializer(self, doc):
                return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())

        return Provider()


def make_docling_converter_and_chunker():
    """Build native-table-only Docling objects with the repository tokenizer."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    tokenizer = HuggingFaceTokenizer(tokenizer=AutoTokenizer.from_pretrained(E5_MODEL), max_tokens=512)
    chunker = HybridChunker(tokenizer=tokenizer, repeat_table_header=True,
                            serializer_provider=MarkdownTableSerializerProvider())
    return converter, chunker, tokenizer


def select_documents(db, document_id: str | None, limit: int) -> list[dict[str, Any]]:
    params: list[Any] = []
    where = "d.withdrawn_at is null and not d.reserved and d.current_version_id is not null"
    if document_id:
        where += " and d.id=%s"
        params.append(document_id)
    return db.rows(f"""select d.id, d.title, d.category, d.issuer_id, i.name as issuer, v.id as version_id,
                              v.number, v.sha256, v.storage_path, v.status, v.size_bytes,
                              p.published_at, p.reporting_year
                       from documents d join versions v on v.id=d.current_version_id
                       left join issuers i on i.id=d.issuer_id
                       left join publications p on p.id=d.publication_id
                       where {where} order by d.id limit %s""", (*params, limit))


def _new_version(db, row: dict[str, Any]) -> dict[str, Any]:
    with db.transaction() as conn:
        return conn.execute("""insert into versions (document_id, number, sha256, storage_path, size_bytes, status)
                              values (%s, (select coalesce(max(number), 0)+1 from versions where document_id=%s),
                                      %s, %s, %s, 'processing') returning *""",
                            (row["id"], row["id"], row["sha256"], row["storage_path"], row["size_bytes"])).fetchone()


def _save_chunks(db, version: dict[str, Any], chunks: list[dict[str, Any]], page_count: int) -> None:
    with db.transaction() as conn, conn.cursor() as cursor:
        cursor.executemany("""insert into chunks (id, document_id, text, tokens) values (%s,%s,%s,%s)
                            on conflict (id) do update set text=excluded.text, tokens=excluded.tokens""",
                           [(c["chunk_id"], version["document_id"], c["text"], c["tokens"]) for c in chunks])
        cursor.executemany("insert into chunk_locations (version_id,page,part,chunk_id) values (%s,%s,%s,%s)",
                           [(version["id"], c["page"], n, c["chunk_id"])
                            for n, c in enumerate(chunks, 1) if c["page"] is not None])
        cursor.execute("update versions set page_count=%s where id=%s", (page_count, version["id"]))


def _activate_and_cleanup(db, store, version: dict[str, Any], document_id: str) -> None:
    with db.transaction() as conn:
        conn.execute("update documents set current_version_id=%s where id=%s and withdrawn_at is null",
                     (version["id"], document_id))
        conn.execute("update versions set status='superseded' where document_id=%s and id<>%s and status='indexed'",
                     (document_id, version["id"]))
        conn.execute("update versions set status='indexed' where id=%s", (version["id"],))
    active = [r["chunk_id"] for r in db.rows("""select distinct l.chunk_id from chunk_locations l
              join documents d on d.current_version_id=l.version_id where d.id=%s""", (document_id,))]
    indexed = [r["id"] for r in db.rows("select id from chunks where document_id=%s and indexed_at is not null", (document_id,))]
    obsolete = chunks_to_delete(indexed, active)
    if obsolete:
        store.delete(obsolete)
        db.run("update chunks set indexed_at=null where id=any(%s)", (obsolete,))


def process_document(row, db, storage, converter, chunker, tokenizer, dry_run: bool, store=None) -> dict[str, Any]:
    data = storage.read(row["storage_path"])
    if not data.startswith(b"%PDF"):
        return {"status": "skipped", "reason": "stored object is not a PDF"}
    if file_hash(data) != row["sha256"]:
        return {"status": "failed", "reason": "stored PDF hash does not match versions.sha256"}
    pdf_path = None
    try:
        with tempfile.TemporaryDirectory(prefix="dev-tables-") as folder:
            pdf_path = Path(folder) / "document.pdf"
            pdf_path.write_bytes(data)
            result = converter.convert(str(pdf_path))
            doc = result.document
            chunks = [make_chunk_record(row["id"], chunk, chunker, tokenizer,
                                        row.get("issuer"), row.get("title"), row.get("category"))
                      for chunk in chunker.chunk(doc)]
        write_preview(row, chunks) if dry_run else None
        if dry_run:
            return {"status": "succeeded", "pages": len({c["page"] for c in chunks if c["page"]}),
                    "chunks": len(chunks), "table_chunks": sum(c["is_table"] for c in chunks),
                    "tokens": sum(c["tokens"] for c in chunks)}
        version = _new_version(db, row)
        _save_chunks(db, version, chunks, len({c["page"] for c in chunks if c["page"]}))
        published = row.get("published_at")
        records = [{"chunk_id": c["chunk_id"], "text": c["embed_text"], "document_id": row["id"],
                    "issuer_id": row.get("issuer_id"), "category": row.get("category"),
                    "reporting_year": row.get("reporting_year"),
                    "published_on": int(published.strftime("%Y%m%d")) if published else None,
                    "page": c["page"], "version": version["number"]} for c in chunks]
        if records:
            store.add(records)
            db.run("update chunks set indexed_at=now() where id=any(%s)", ([c["chunk_id"] for c in chunks],))
        _activate_and_cleanup(db, store, version, row["id"])
        return {"status": "succeeded", "pages": len({c["page"] for c in chunks if c["page"]}),
                "chunks": len(chunks), "table_chunks": sum(c["is_table"] for c in chunks),
                "tokens": sum(c["tokens"] for c in chunks)}
    finally:
        if pdf_path is not None and pdf_path.exists():
            pdf_path.unlink()


def main() -> None:
    target_env = os.getenv("TARGET_ENV", "")
    settings = Settings.load()
    namespace = f"ammc-{settings.environment}"
    guard_dev_target(target_env, settings.environment, settings.pinecone_index, namespace)
    dry_run = os.getenv("DRY_RUN", "true").lower() == "true"
    limit = max(1, int(os.getenv("LIMIT", "1")))
    db = connect_database(settings)
    storage = connect_storage(settings)
    converter, chunker, tokenizer = make_docling_converter_and_chunker()
    store = None if dry_run else connect_store(settings)
    if store is not None:
        store.create()
    summary = {"processed": 0, "succeeded": 0, "failed": 0, "skipped": 0, "pages": 0,
               "chunks": 0, "table_chunks": 0, "tokens": 0}
    try:
        rows = select_documents(db, os.getenv("DOCUMENT_ID") or None, limit)
        for row in rows:
            summary["processed"] += 1
            if row["status"] in {"needs_ocr", "withdrawn", "superseded"}:
                result = {"status": "skipped", "reason": f"version status={row['status']}"}
            else:
                try:
                    result = process_document(row, db, storage, converter, chunker, tokenizer, dry_run, store)
                except Exception as error:
                    result = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            key = result["status"]
            summary[key] += 1
            for name in ("pages", "chunks", "table_chunks", "tokens"):
                summary[name] += result.get(name, 0)
            if key == "skipped":
                print(f"SKIP {row['id']}: {result.get('reason', 'not selectable')}")
            elif key == "failed":
                print(f"FAIL {row['id']}: {result.get('reason', 'unknown error')}")
    finally:
        db.close()
    mode = "dry_run" if dry_run else "write"
    lines = ["### Dev structured tables", "", "| Metric | Value |", "|---|---:|",
             f"| environment | dev |", f"| mode | {mode} |"]
    labels = [("processed", "processed"), ("succeeded", "succeeded"), ("failed", "failed"),
              ("skipped", "skipped"), ("pages", "pages parsed"), ("chunks", "total chunks"),
              ("table_chunks", "table chunks"), ("tokens", "embedding tokens used")]
    lines += [f"| {label} | {summary[key]} |" for key, label in labels]
    text = "\n".join(lines) + "\n"
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
            output.write(text)


if __name__ == "__main__":
    main()
