from rag.postprocess import collapse_spaces, rerank_for_tables


def test_collapse_spaces_preserves_pipe_tables():
    text = "  BILAN    ACTIF  \n| A |  10  300  |\n|---|---:|"
    assert collapse_spaces(text) == "BILAN ACTIF\n| A |  10  300  |\n|---|---:|"


def test_table_rerank_heading_and_page_cap_are_applied():
    candidates = [
        {"chunk_id": "c1", "doc_id": "d", "pages": [1], "text": "communiqué général"},
        {"chunk_id": "c2", "doc_id": "d", "pages": [1], "text": "autre communiqué"},
        {"chunk_id": "c3", "doc_id": "d", "pages": [2], "text": "BILAN ACTIF | Rubrique | TOTAL ACTIF"},
        {"chunk_id": "c4", "doc_id": "d", "pages": [3], "text": "Bilan actif | 10 300 470 501"},
    ]
    found = rerank_for_tables("quel est le bilan actif ?", candidates, 2)
    assert found[0]["chunk_id"] in {"c3", "c4"}
    assert len({(hit["doc_id"], hit["pages"][0]) for hit in found}) == len(found)
