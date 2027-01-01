import json

import pytest

from scripts.dev_reindex_tables import guard_dev_target, make_chunk_record, write_preview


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
    def encode(self, text):
        return text.split()


def test_guard_rejects_non_dev_and_main_targets():
    with pytest.raises(RuntimeError, match="only 'dev'"):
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


def test_dry_run_preview_has_no_embedding_or_db_hooks(tmp_path):
    row = {"id": "doc-1", "title": "Akdital - RFS juin 2026"}
    chunk = make_chunk_record("doc-1", Chunk(), Chunker(), Tokenizer(), "Akdital", row["title"], "etats_financiers")
    write_preview(row, [chunk], tmp_path)
    summary = json.loads((tmp_path / "doc-1.json").read_text(encoding="utf-8"))
    preview = (tmp_path / "doc-1.md").read_text(encoding="utf-8")
    assert summary["table_chunks"] == 1
    assert "embed_text" in preview and "Akdital" in preview
