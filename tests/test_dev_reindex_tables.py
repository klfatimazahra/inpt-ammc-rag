import json

import pytest

from scripts.dev_reindex_tables import (
    build_chunk_records,
    env_limit,
    exit_on_failures,
    guard_target,
    guard_dev_target,
    make_chunk_record,
    skip_reason,
    write_preview,
    write_summary,
)


class Prov:
    page_no = 16


class Item:
    label = "table"
    prov = [Prov()]


class Meta:
    doc_items = [Item()]


class Chunk:
    text = "| Rubrique | 30/06/2026 | 31/12/2025 |\n|---|---:|---:|\n| Titres mis en équivalence |  |  |"
    meta = Meta()


class Chunker:
    def contextualize(self, chunk):
        return chunk.text


class Tokenizer:
    max_tokens = 512

    def count_tokens(self, text):
        return len(text.split())

    def get_tokenizer(self):
        return self


class StrictHuggingFaceTokenizerMock:
    """The Docling wrapper surface: intentionally no .encode method."""
    max_tokens = 512

    def count_tokens(self, text):
        return len(text.split())

    def get_tokenizer(self):
        return object()


class RealChunkingPathMock:
    def chunk(self, doc):
        return iter(doc)

    def contextualize(self, chunk):
        return chunk.text


def test_guard_rejects_non_dev_and_main_targets():
    with pytest.raises(RuntimeError, match="ALLOW_MAIN_TABLES"):
        guard_dev_target("main", "main", "ammc-v1", "ammc-main")
    with pytest.raises(RuntimeError, match="non-dev"):
        guard_dev_target("dev", "dev", "ammc-main", "ammc-dev")
    with pytest.raises(RuntimeError, match="non-dev"):
        guard_dev_target("dev", "dev", "ammc-v1", "ammc-main")


def test_chunk_record_keeps_page_prefix_and_empty_cells():
    record = make_chunk_record("doc-1", Chunk(), Chunker(), Tokenizer(), "Akdital", "RFS", "etats_financiers")
    assert record["page"] == 16
    assert "Akdital | RFS | etats_financiers | p. 16" in record["embed_text"]
    assert "| Titres mis en équivalence |  |  |" in record["text"]
    assert record["is_table"] is True


def test_real_chunking_and_counting_path_accepts_docling_wrapper_without_encode():
    hf_tokenizer = StrictHuggingFaceTokenizerMock()
    records = build_chunk_records("doc-1", [Chunk()], RealChunkingPathMock(), hf_tokenizer,
                                  "Akdital", "RFS", "etats_financiers")
    assert len(records) == 1
    assert records[0]["tokens"] > 0


def test_table_split_repeats_header_and_never_splits_a_row():
    class SmallTokenizer(StrictHuggingFaceTokenizerMock):
        def count_tokens(self, text):
            return len(text.split())

    class TableChunker(RealChunkingPathMock):
        def contextualize(self, chunk):
            return chunk.text

    table = Chunk()
    table.text = ("BILAN ACTIF\n| Rubrique | 30/06/2026 | 31/12/2025 |\n"
                  "|---|---:|---:|\n| Ligne A | 10 300 470 501 | 9 486 454 588 |\n"
                  "| Ligne B | 20 | 30 |\n| TOTAL ACTIF | 10 300 470 501 | 9 486 454 588 |")
    records = build_chunk_records("doc-1", [table], TableChunker(), SmallTokenizer(),
                                  "Akdital", "RFS", "etats_financiers", model_max_tokens=20)
    assert len(records) > 1
    assert all(record["text"].splitlines()[1:3] == ["| Rubrique | 30/06/2026 | 31/12/2025 |", "|---|---:|---:|"]
               for record in records)
    assert any("TOTAL ACTIF" in record["text"] for record in records)
    assert all("| Ligne A | 10 300 470 501 | 9 486 454 588 |" in record["text"]
               for record in records if "Ligne A" in record["text"])


def test_empty_env_limit_and_target_guard():
    import os
    from config import Settings
    old = os.environ.get("LIMIT")
    os.environ["LIMIT"] = ""
    try:
        assert env_limit("LIMIT", 500) == 500
    finally:
        if old is None:
            os.environ.pop("LIMIT", None)
        else:
            os.environ["LIMIT"] = old
    old_budget = os.environ.get("TOKEN_BUDGET")
    os.environ["TOKEN_BUDGET"] = ""
    try:
        assert Settings.load().token_budget == 3_000_000
    finally:
        if old_budget is None:
            os.environ.pop("TOKEN_BUDGET", None)
        else:
            os.environ["TOKEN_BUDGET"] = old_budget
    guard_target("dev", "dev", "ammc-v1", "ammc-dev")
    with pytest.raises(RuntimeError, match="ALLOW_MAIN_TABLES"):
        guard_target("main", "main", "ammc-v1", "ammc-main")
    guard_target("main", "main", "ammc-v1", "ammc-main", allow_main=True)


def test_resumability_marker_and_force_reindex():
    row = {"parser_indexed": True, "status": "indexed"}
    assert skip_reason(row, force_reindex=False) == "already_indexed"
    assert skip_reason(row, force_reindex=True) is None
    assert skip_reason({"parser_indexed": False, "status": "needs_ocr"}) == "ocr"


def test_failed_document_makes_script_exit_nonzero():
    with pytest.raises(SystemExit) as error:
        exit_on_failures({"failed": 1})
    assert error.value.code == 1


def test_dry_run_preview_has_no_embedding_or_db_hooks(tmp_path):
    row = {"id": "doc-1", "title": "Akdital - RFS juin 2026"}
    chunk = make_chunk_record("doc-1", Chunk(), Chunker(), Tokenizer(), "Akdital", row["title"], "etats_financiers")
    write_preview(row, [chunk], tmp_path)
    summary = json.loads((tmp_path / "doc-1.json").read_text(encoding="utf-8"))
    preview = (tmp_path / "doc-1.md").read_text(encoding="utf-8")
    assert summary["table_chunks"] == 1
    assert "embed_text" in preview and "Akdital" in preview


def test_summary_is_written_with_failure_information(tmp_path):
    write_summary({"failed": 1, "failures": [{"document_id": "d1", "error": "bad PDF"}]}, "dry_run", tmp_path)
    payload = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert payload["failures"][0]["document_id"] == "d1"
