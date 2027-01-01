"""Docling table reindexer for the dev corpus only.

Docling is intentionally imported lazily: this script is isolated from the
Streamlit requirements and remains importable by the normal test environment.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
import re
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import E5_MODEL, Settings, connect_database, connect_storage, connect_store
from rag.identity import chunk_id, chunks_to_delete, file_hash
from rag.postprocess import collapse_spaces

PREVIEW_DIR = Path(os.getenv("PREVIEW_DIR", "dev_tables_preview"))
PARSER_VERSION = "docling_md_v1"
MAX_RETRIES = 3
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() == "true"


def env_limit(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, "").strip() or default))
    except ValueError:
        return default


def guard_target(target_env: str, schema: str, index: str, namespace: str, allow_main: bool = False) -> None:
    """Permit dev by default; permit main only through an explicit workflow opt-in."""
    target_env = (target_env or "dev").strip().lower()
    if target_env not in {"dev", "main"}:
        raise RuntimeError(f"table reindex refuses unknown TARGET_ENV={target_env!r}")
    if target_env == "main" and not allow_main:
        raise RuntimeError("main table reindex requires ALLOW_MAIN_TABLES=true")
    if target_env == "dev" and ("main" in index.lower() or "main" in namespace.lower()):
        raise RuntimeError("dev table reindex refuses a non-dev index or namespace")
    if target_env == "main" and ("dev" in index.lower() or "dev" in namespace.lower()):
        raise RuntimeError("main table reindex refuses a non-main index or namespace")
    if schema != target_env or namespace != f"ammc-{target_env}" or not index:
        raise RuntimeError(
            f"table reindex target mismatch: TARGET_ENV={target_env!r}, schema={schema!r}, "
            f"index={index!r}, namespace={namespace!r}"
        )


def guard_dev_target(target_env: str, schema: str, index: str, namespace: str) -> None:
    """Backward-compatible strict dev guard used by existing tests/callers."""
    guard_target(target_env, schema, index, namespace, allow_main=False)


def skip_reason(row: dict[str, Any], force_reindex: bool = False) -> str | None:
    if row.get("parser_indexed") and not force_reindex:
        return "already_indexed"
    if row.get("status") in {"needs_ocr", "withdrawn", "superseded"}:
        return "ocr"
    return None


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


def _table_caption(text: str) -> str:
    lines = text.splitlines()
    before = []
    for line in lines:
        if line.strip().startswith("|"):
            break
        if line.strip():
            before.append(line.strip())
    return " ".join(before)


def _is_markdown_table(text: str) -> bool:
    return sum(line.strip().startswith("|") and line.strip().endswith("|") for line in text.splitlines()) >= 2


def _record_for_text(document_id: str, text: str, context: str, source: dict[str, Any],
                     hf_tokenizer: Any, issuer: str | None, title: str | None,
                     category: str | None) -> dict[str, Any]:
    text = collapse_spaces(text.replace("\x00", "").strip())
    caption = _table_caption(text) if source["is_table"] else ""
    prefix = _embed_prefix(issuer, title, category, source["page"])
    if caption and caption not in prefix:
        prefix = f"{prefix} | {caption}"
    embed_text = f"{prefix}\n{collapse_spaces(context.replace(chr(0), '').strip())}"
    return {"chunk_id": chunk_id(document_id, text), "page": source["page"], "part": source["part"],
            "text": text, "embed_text": embed_text,
            "tokens": hf_tokenizer.count_tokens("passage: " + embed_text),
            "is_table": source["is_table"]}


def make_chunk_record(document_id: str, chunk: Any, chunker: Any, hf_tokenizer: Any,
                      issuer: str | None, title: str | None, category: str | None) -> dict[str, Any]:
    """Convert one Docling chunk while retaining clean display text and provenance."""
    page_no = _page_no(chunk)
    text = str(getattr(chunk, "text", "")).replace("\x00", "").strip()
    context = str(chunker.contextualize(chunk=chunk)).replace("\x00", "").strip()
    return _record_for_text(document_id, text, context,
                            {"page": page_no, "part": 1, "is_table": _is_table(chunk)},
                            hf_tokenizer, issuer, title, category)


def _split_table_record(record: dict[str, Any], hf_tokenizer: Any, max_tokens: int,
                        issuer: str | None, title: str | None, category: str | None) -> list[dict[str, Any]]:
    lines = record["text"].splitlines()
    first_pipe = next((i for i, line in enumerate(lines) if line.strip().startswith("|")), None)
    if first_pipe is None:
        return [record]
    heading = lines[:first_pipe]
    table = lines[first_pipe:]
    if len(table) < 2:
        return [record]
    prefix_lines = heading + table[:2]
    rows = table[2:]
    pieces, current = [], list(prefix_lines)
    source = {"page": record["page"], "part": record["part"], "is_table": True}
    for row in rows:
        candidate = "\n".join(current + [row])
        probe = _record_for_text("probe", candidate, candidate, source, hf_tokenizer, issuer, title, category)
        if current != prefix_lines and probe["tokens"] > max_tokens:
            pieces.append("\n".join(current))
            current = list(prefix_lines) + [row]
        else:
            current.append(row)
    if current:
        pieces.append("\n".join(current))
    result = []
    for part, piece in enumerate(pieces, record["part"]):
        result.append(_record_for_text(record["chunk_id"].split(":", 1)[0], piece, piece,
                                       {**source, "part": part}, hf_tokenizer, issuer, title, category))
    return result


def _split_plain_record(record: dict[str, Any], hf_tokenizer: Any, max_tokens: int,
                        issuer: str | None, title: str | None, category: str | None) -> list[dict[str, Any]]:
    words = record["text"].split()
    pieces, current = [], []
    source = {"page": record["page"], "part": record["part"], "is_table": False}
    for word in words:
        probe = " ".join(current + [word])
        candidate = _record_for_text(record["chunk_id"].split(":", 1)[0], probe, probe,
                                     source, hf_tokenizer, issuer, title, category)
        if current and candidate["tokens"] > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return [_record_for_text(record["chunk_id"].split(":", 1)[0], piece, piece,
                             {**source, "part": i}, hf_tokenizer, issuer, title, category)
            for i, piece in enumerate(pieces, record["part"])]


def build_chunk_records(document_id: str, doc: Any, chunker: Any, hf_tokenizer: Any,
                        issuer: str | None, title: str | None, category: str | None,
                        model_max_tokens: int = 512) -> list[dict[str, Any]]:
    """Run Docling chunking and count through the Docling tokenizer wrapper."""
    result = []
    for chunk in chunker.chunk(doc):
        record = make_chunk_record(document_id, chunk, chunker, hf_tokenizer, issuer, title, category)
        if record["tokens"] <= model_max_tokens:
            result.append(record)
        elif record["is_table"]:
            result.extend(_split_table_record(record, hf_tokenizer, model_max_tokens, issuer, title, category))
        else:
            result.extend(_split_plain_record(record, hf_tokenizer, model_max_tokens, issuer, title, category))
    return result


def write_preview(row: dict[str, Any], chunks: list[dict[str, Any]], folder: Path = PREVIEW_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    safe_id = str(row["id"]).replace("/", "_")
    summary = {
        "document_id": row["id"], "title": row["title"], "pages": len({c["page"] for c in chunks if c["page"] is not None}),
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


def write_summary(summary: dict[str, int], mode: str, folder: Path = PREVIEW_DIR) -> None:
    """Persist the aggregate run summary, including runs with failed documents."""
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"mode": mode, **summary}
    (folder / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
    raw_tok = AutoTokenizer.from_pretrained(E5_MODEL)
    model_max_tokens = getattr(raw_tok, "model_max_length", 512)
    if not isinstance(model_max_tokens, int) or model_max_tokens > 10000:
        model_max_tokens = 512
    chunk_max_tokens = max(256, model_max_tokens - 64)
    hf_tokenizer = HuggingFaceTokenizer(tokenizer=raw_tok, max_tokens=chunk_max_tokens)
    chunker = HybridChunker(tokenizer=hf_tokenizer, repeat_table_header=True,
                            serializer_provider=MarkdownTableSerializerProvider())
    return converter, chunker, raw_tok, hf_tokenizer, model_max_tokens


def select_documents(db, document_id: str | None, limit: int) -> list[dict[str, Any]]:
    params: list[Any] = [PARSER_VERSION]
    where = "d.withdrawn_at is null and not d.reserved and d.current_version_id is not null"
    if document_id:
        where += " and d.id=%s"
        params.append(document_id)
    return db.rows(f"""select d.id, d.title, d.category, d.issuer_id, i.name as issuer, v.id as version_id,
                              v.number, v.sha256, v.storage_path, v.status, v.size_bytes,
                              p.published_at, p.reporting_year, d.current_version_id,
                              (v.id=d.current_version_id and exists
                               (select 1 from jobs jm where jm.version_id=v.id and jm.status='done'
                                and jm.result->>'parser_version'=%s)) as parser_indexed
                       from documents d join lateral
                            (select * from versions vx where vx.document_id=d.id order by vx.number desc limit 1) v on true
                       left join issuers i on i.id=d.issuer_id
                       left join publications p on p.id=d.publication_id
                       where {where} order by d.id limit %s""", (*params, limit))


def _new_version(db, row: dict[str, Any]) -> dict[str, Any]:
    with db.transaction() as conn:
        if row["version_id"] != row["current_version_id"] and row["status"] in {"stored", "queued", "failed", "processing"}:
            conn.execute("update versions set status='processing' where id=%s", (row["version_id"],))
            return conn.execute("select * from versions where id=%s", (row["version_id"],)).fetchone()
        return conn.execute("""insert into versions (document_id, number, sha256, storage_path, size_bytes, status)
                              values (%s, (select coalesce(max(number), 0)+1 from versions where document_id=%s),
                                      %s, %s, %s, 'processing') returning *""",
                            (row["id"], row["id"], row["sha256"], row["storage_path"], row["size_bytes"])).fetchone()


def _save_chunks(db, version: dict[str, Any], chunks: list[dict[str, Any]], page_count: int) -> None:
    with db.transaction() as conn, conn.cursor() as cursor:
        cursor.execute("delete from chunk_locations where version_id=%s", (version["id"],))
        cursor.executemany("""insert into chunks (id, document_id, text, tokens) values (%s,%s,%s,%s)
                            on conflict (id) do update set text=excluded.text, tokens=excluded.tokens""",
                           [(c["chunk_id"], version["document_id"], c["text"], c["tokens"]) for c in chunks])
        cursor.executemany("insert into chunk_locations (version_id,page,part,chunk_id) values (%s,%s,%s,%s)",
                           [(version["id"], c["page"], n, c["chunk_id"])
                            for n, c in enumerate(chunks, 1) if c["page"] is not None])
        cursor.execute("update versions set page_count=%s where id=%s", (page_count, version["id"]))


def _activate_and_cleanup(db, store, version: dict[str, Any], document_id: str) -> None:
    with db.transaction() as conn:
        if not conn.execute("update documents set current_version_id=%s where id=%s and withdrawn_at is null",
                            (version["id"], document_id)).rowcount:
            raise RuntimeError("document was withdrawn while reindexing")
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


def _record_parser_marker(db, version_id: int, tokens: int) -> None:
    from psycopg.types.json import Jsonb
    with db.transaction() as conn:
        result = Jsonb({"parser_version": PARSER_VERSION, "tokens": tokens})
        if conn.execute("select 1 from jobs where version_id=%s limit 1", (version_id,)).fetchone():
            conn.execute("update jobs set status='done', result=%s, finished_at=now(), error=null where version_id=%s",
                         (result, version_id))
        else:
            conn.execute("""insert into jobs (version_id, status, result, finished_at)
                           values (%s, 'done', %s, now())""", (version_id, result))


def _is_transient(error: Exception) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "response", None)
    status = getattr(status, "status_code", status)
    return status in TRANSIENT_STATUS_CODES or type(error).__name__ in {"RateLimitError", "ServiceUnavailableError"}


def _retry(call, attempts: int = MAX_RETRIES):
    for attempt in range(attempts):
        try:
            return call()
        except Exception as error:
            if not _is_transient(error) or attempt == attempts - 1:
                raise
            time.sleep(min(2 ** attempt, 8))


def process_document(row, db, storage, converter, chunker, hf_tokenizer, dry_run: bool,
                     model_max_tokens: int = 512, store=None, token_budget: int = 3_000_000) -> dict[str, Any]:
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
            chunks = build_chunk_records(row["id"], doc, chunker, hf_tokenizer,
                                         row.get("issuer"), row.get("title"), row.get("category"), model_max_tokens)
        if not chunks:
            return {"status": "skipped", "reason": "ocr", "skip_key": "skipped_ocr"}
        write_preview(row, chunks) if dry_run else None
        if dry_run:
            return {"status": "succeeded", "pages": len({c["page"] for c in chunks if c["page"] is not None}),
                    "chunks": len(chunks), "table_chunks": sum(c["is_table"] for c in chunks),
                    "tokens": sum(c["tokens"] for c in chunks)}
        version = _new_version(db, row)
        _save_chunks(db, version, chunks, len({c["page"] for c in chunks if c["page"] is not None}))
        published = row.get("published_at")
        records = [{"chunk_id": c["chunk_id"], "text": c["embed_text"], "document_id": row["id"],
                    "issuer_id": row.get("issuer_id"), "category": row.get("category"),
                    "reporting_year": row.get("reporting_year"),
                    "published_on": int(published.strftime("%Y%m%d")) if published else None,
                    "page": c["page"], "version": version["number"]} for c in chunks]
        if records:
            tokens = sum(c["tokens"] for c in chunks)
            used = db.row("select coalesce(sum(tokens), 0)::bigint as total from public.embedding_usage")['total']
            if used + tokens > token_budget:
                raise RuntimeError(f"Embedding token budget exceeded: {used} + {tokens} > {token_budget}")
            for start in range(0, len(records), 64):
                batch = records[start:start + 64]
                _retry(lambda batch=batch: store.add(batch))
                db.run("insert into public.embedding_usage (environment, job_id, tokens) values (%s, null, %s)",
                       (db.environment, sum(c["tokens"] for c in chunks[start:start + 64])))
            db.run("update chunks set indexed_at=now() where id=any(%s)", ([c["chunk_id"] for c in chunks],))
        _activate_and_cleanup(db, store, version, row["id"])
        _record_parser_marker(db, version["id"], sum(c["tokens"] for c in chunks))
        return {"status": "succeeded", "pages": len({c["page"] for c in chunks if c["page"] is not None}),
                "chunks": len(chunks), "table_chunks": sum(c["is_table"] for c in chunks),
                "tokens": sum(c["tokens"] for c in chunks), "tokens_used": sum(c["tokens"] for c in chunks)}
    finally:
        if pdf_path is not None and pdf_path.exists():
            pdf_path.unlink()


def main() -> None:
    target_env = os.getenv("TARGET_ENV", "dev").strip().lower() or "dev"
    settings = Settings.load()
    namespace = f"ammc-{settings.environment}"
    guard_target(target_env, settings.environment, settings.pinecone_index, namespace, env_bool("ALLOW_MAIN_TABLES"))
    dry_run = env_bool("DRY_RUN", True)
    force_reindex = env_bool("FORCE_REINDEX", False)
    limit = env_limit("LIMIT", 1)
    db = connect_database(settings)
    storage = connect_storage(settings)
    converter, chunker, raw_tok, hf_tokenizer, model_max_tokens = make_docling_converter_and_chunker()
    # raw_tok is deliberately retained for helpers that require Hugging Face's .encode(...).
    # Token counting in this script always uses hf_tokenizer.count_tokens(...).
    _ = raw_tok
    store = None if dry_run else connect_store(settings)
    if store is not None:
        store.create()
    summary = {"eligible": 0, "processed": 0, "succeeded": 0, "failed": 0, "skipped": 0,
               "skipped_already_indexed": 0, "skipped_ocr": 0, "pages": 0,
               "chunks": 0, "table_chunks": 0, "tokens_estimated": 0, "tokens_used": 0, "failures": []}
    try:
        rows = select_documents(db, os.getenv("DOCUMENT_ID", "").strip() or None, limit)
        summary["eligible"] = len(rows)
        for row in rows:
            reason = skip_reason(row, force_reindex)
            if reason:
                skip_key = "skipped_already_indexed" if reason == "already_indexed" else "skipped_ocr"
                result = {"status": "skipped", "reason": reason, "skip_key": skip_key}
            else:
                summary["processed"] += 1
                try:
                    result = process_document(row, db, storage, converter, chunker, hf_tokenizer, dry_run,
                                              model_max_tokens, store, settings.token_budget)
                except Exception as error:
                    traceback.print_exc()
                    result = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            key = result["status"]
            if key == "skipped":
                summary["skipped"] += 1
                if result.get("skip_key"):
                    summary[result["skip_key"]] += 1
            else:
                summary[key] += 1
            for name in ("pages", "chunks", "table_chunks"):
                summary[name] += result.get(name, 0)
            summary["tokens_estimated"] += result.get("tokens", 0)
            summary["tokens_used"] += result.get("tokens_used", 0)
            if key == "failed":
                summary["failures"].append({"document_id": row["id"], "error": result["reason"]})
            if key == "skipped":
                print(f"SKIP {row['id']}: {result.get('reason', 'not selectable')}")
            elif key == "failed":
                print(f"FAIL {row['id']}: {result.get('reason', 'unknown error')}")
    finally:
        db.close()
    mode = "dry_run" if dry_run else "write"
    lines = ["### Dev structured tables", "", "| Metric | Value |", "|---|---:|",
             f"| environment | dev |", f"| mode | {mode} |"]
    labels = [("eligible", "eligible docs"), ("processed", "processed"), ("succeeded", "succeeded"),
              ("failed", "failed"), ("skipped_already_indexed", "skipped already indexed"),
              ("skipped_ocr", "skipped OCR/unsupported"), ("pages", "pages parsed"),
              ("chunks", "total chunks"), ("table_chunks", "table chunks"),
              ("tokens_estimated", "embedding tokens estimated"), ("tokens_used", "embedding tokens used")]
    lines += [f"| {label} | {summary[key]} |" for key, label in labels]
    if summary.get("failures"):
        lines += ["", "### Failures", "", "| document_id | error |", "|---|---|"]
        lines += [f"| {failure['document_id']} | {str(failure['error']).replace('|', '/')} |"
                  for failure in summary["failures"]]
    text = "\n".join(lines) + "\n"
    print(text)
    write_summary(summary, mode)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
            output.write(text)
    exit_on_failures(summary)


def exit_on_failures(summary: dict[str, int]) -> None:
    """Make any failed document fail the Actions job after the summary is written."""
    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
