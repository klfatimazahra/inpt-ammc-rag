"""Assistant intelligent : outils sur une vraie base, boucle avec un faux modèle (aucun appel Groq)."""
import json
from datetime import date
from types import SimpleNamespace
import httpx
import pytest
from conftest import add, make_pdf, page
from groq import BadRequestError
from rag.agent import MAX_TURNS, agent_turn
from rag.catalogue import link_publication, save_publication
from rag.retrieval import Retriever
from rag.tools import FUNCTIONS, count_publications, list_publications, search_passages
from test_app import app                                                     # fixture de la page


class FakeLLM:
    """Rejoue des réponses écrites d'avance : un texte, ou une liste d'appels (outil, arguments)."""
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def ask_with_tools(self, messages, tools, tool_choice="auto"):
        self.seen.append((list(messages), tool_choice))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        calls = None if isinstance(reply, str) else [
            SimpleNamespace(id=f"call-{len(self.seen)}-{i}", function=SimpleNamespace(name=name, arguments=arguments))
            for i, (name, arguments) in enumerate(reply)]
        message = SimpleNamespace(content=reply if calls is None else None, tool_calls=calls)
        return message, {"input_tokens": 1, "output_tokens": 1, "finish_reason": "stop"}


@pytest.fixture
def ctx(setup):
    """Managem (1) : trois publications consultables. Akdital (2) : une. Le reste ne doit pas être compté."""
    db, storage, store, worker = setup
    for name, issuer, topic in [("a", 1, "mine"), ("b", 1, "dividende"), ("c", 2, "clinique"), ("retiré", 1, "acquisition")]:
        add(db, storage, name, make_pdf(page(topic)), issuer_id=issuer)
    worker.run()
    db.run("update documents set withdrawn_at=now(), current_version_id=null where id='retiré'")
    publications = [("p1", 1, "2026-03-01", ["a", "b"]), ("p2", 1, "2026-05-01", ["a"]), ("p3", 1, None, ["b"]),
                    ("p4", 2, "2026-04-01", ["c"]), ("p5", 1, "2026-06-01", ["retiré"]), ("digest", 1, "2026-06-02", ["a"])]
    with db.transaction() as conn:
        for id, issuer, day, documents in publications:
            save_publication(conn, {"id": id, "title": id, "published_at": day, "is_digest": id == "digest",
                                    "issuers": [{"id": issuer, "evidence": "test"}]})
            for document in documents:
                link_publication(conn, id, document, f"https://x/{id}/{document}", "attachment")
    db.run("update documents set publication_id='p1' where id='a'")           # lien direct ET lien par la table
    return SimpleNamespace(db=db, retriever=Retriever(db, store), filters={}, mode="dense", rerank=False, sources=[])


def test_count_publications(ctx):
    found = count_publications(ctx, ["managem"])
    assert found["total"] == 3 and sum(found["by_category"].values()) == 3
    assert count_publications(ctx, ["Managem"], date_from="2026-01-01", date_to="2026-12-31")["total"] == 2


@pytest.mark.skipif("list_publications" not in FUNCTIONS, reason="TP 2 : list_publications n'est pas encore enregistré")
def test_list_publications(ctx):
    listed = list_publications(ctx, limit=2)
    assert [p["title"] for p in listed["publications"]] == ["p2", "p4"] and listed["total"] == 4 and listed["truncated"]
    assert list_publications(ctx, ["Managem"])["publications"][-1]["published_at"] is None      # date inconnue : en dernier


def test_model_cannot_leave_page_filters(ctx):
    with pytest.raises(ValueError, match="inconnue"):
        count_publications(ctx, ["Tesla"])
    ctx.filters = {"issuers": [2], "date_from": date(2026, 4, 15)}
    assert count_publications(ctx)["total"] == 0                              # p4 est plus ancienne
    with pytest.raises(ValueError, match="hors des filtres"):
        search_passages(ctx, "mine", "Managem")


def test_search_inside_one_document(ctx):
    found = search_passages(ctx, "mine dividende", document_ids=["b"])["passages"]
    assert [p["document_id"] for p in found] == ["b"] and ctx.sources[0]["pages"] == [1]
    assert [p["doc_id"] for p in ctx.retriever.bm25_load({"document_id": {"$in": ["b"]}})] == ["b"]


def ask(ctx, llm):
    return agent_turn("Question", [], ctx.db, ctx.retriever, llm)


def test_loop_returns_results_to_the_model(ctx):
    llm = FakeLLM([("count_publications", '{"companies": ["Managem"]}'), ("search_passages", '{"query": "mine", "top_k": 1}')],
                  [("count_publications", "{}")], "Trois publications [1], une mine [2], voir [9].")
    result = ask(ctx, llm)
    assert [s["kind"] for s in result["sources"]] == ["catalogue", "passage", "catalogue"]
    assert result["cited"] == [1, 2] and result["invalid_citations"] == [9] and result["llm_calls"] == 3
    tool_messages = [m for m in llm.seen[-1][0] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call-1-0", "call-1-1", "call-2-0"]
    assert json.loads(tool_messages[0]["content"])["total"] == 3


def test_errors_are_never_a_zero_and_loop_stops(ctx, monkeypatch):
    def broken(*args):
        raise RuntimeError("mot de passe secret")
    monkeypatch.setattr(ctx.db, "rows", broken)
    count = ("count_publications", "{}")
    result = ask(ctx, FakeLLM([("inconnu", "{}"), ("count_publications", "{pas du json")], [count], [count], [count]))
    errors = [s["result"]["error"] for s in result["steps"]]
    assert "Outil inconnu" in errors[0] and "indisponible" in errors[2] and "déjà fait" in errors[3]
    assert "secret" not in str(result) and result["llm_calls"] == MAX_TURNS and "pas pu terminer" in result["answer"]


def test_groq_refusal_keeps_results_already_found(ctx):
    refusal = BadRequestError("tool_use_failed", response=httpx.Response(400, request=httpx.Request("POST", "https://x")), body=None)
    result = ask(ctx, FakeLLM([("count_publications", "{}")], refusal))
    assert "pas pu terminer" in result["answer"] and result["sources"][0]["total"] == 4
    assert "BadRequestError" in result["problem"]


def test_page_shows_agent_answer(app, monkeypatch):
    page_test, db = app
    llm = FakeLLM([("count_publications", "{}")], "Aucune publication [1].")
    monkeypatch.setattr("ui.assistant", lambda settings: (SimpleNamespace(reranker=None), llm, None))
    page_test.run()
    next(r for r in page_test.radio if r.label == "Mode").set_value("Assistant intelligent").run()
    page_test.chat_input[0].set_value("Combien ?").run()
    shown = " ".join(m.value for m in page_test.markdown)
    assert not page_test.exception and "Catalogue : 0 publication" in shown and "Filtres : aucun" in shown and "None" not in shown
