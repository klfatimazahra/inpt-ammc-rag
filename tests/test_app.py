"""Pages Streamlit exécutées sans navigateur (Streamlit AppTest)."""
from types import SimpleNamespace
import pytest
import streamlit as st
import ui
from conftest import URL, add, make_pdf, page
from rag.catalogue import register_company
from rag.database import Database
from rag.retrieval import Retriever, build_filters
from rag.storage import LocalStorage
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app(setup, monkeypatch):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine")))
    worker.run()
    add(db, storage, "doc-2", make_pdf(page("acquisition")), queue=False, reserved=True)
    for name, value in {"RAG_MODE": "cloud", "AMMC_ENV": "dev", "DATABASE_URL": URL, "GH_WORKFLOW_TOKEN": "", "GH_REPO": "", "PINECONE_API_KEY": "",
                        "SUPABASE_URL": "", "SUPABASE_SECRET_KEY": "", "GROQ_API_KEY": ""}.items():
        monkeypatch.setenv(name, value)
    # AppTest ne sait pas rejouer un segmented_control à choix unique : même choix, avec un radio.
    monkeypatch.setattr("streamlit.segmented_control", lambda label, options, default, **kwargs: st.radio(label, options, **kwargs))
    return AppTest.from_file("../app.py", default_timeout=30), db


def open_section(page_test, name):
    page_test.run().switch_page("views/administration.py").run()
    page_test.radio(key="section").set_value(name).run()


def test_administration_releases_reserved_document(app):
    page_test, db = app
    page_test.run().switch_page("views/administration.py").run()
    assert not page_test.exception and page_test.metric[0].value == "1" and page_test.metric[2].value == "1"

    page_test.radio[1].set_value("reserved").run()
    page_test.button(key="release_2").click().run()
    assert db.row("select status from versions where id=2")["status"] == "queued"


def test_administration_shows_measures(app):
    page_test, db = app
    db.run("""insert into sync_state (last_run) values ('{"at": "2026-12-24T09:00:00", "seconds": 12, "since": "2026-12-17",
              "until": "2026-12-24", "discovered": 4, "downloaded": 1, "queued": 1, "skipped": 2, "deferred": 1, "failed": 0}')""")
    page_test.run().switch_page("views/administration.py").run()
    page_test.radio[1].set_value("all").run()
    assert not page_test.exception and page_test.dataframe[0].value.iloc[0]["Pages"] == 1
    assert any("Extraction" in c.value for c in page_test.caption)
    open_section(page_test, "Synchroniser l'AMMC")
    assert {m.label: m.value for m in page_test.metric}["Trouvés"] == "4"


def test_company_page(app):
    page_test, db = app
    db.run("""update issuers set profile='{"Dirigeants": [{"Dénomination": "A. B.", "Fonction": "PDG"}]}' where id=1""")
    page_test.run().switch_page("views/entreprises.py").run()
    page_test.selectbox[0].set_value(1).run()
    assert not page_test.exception and page_test.dataframe[0].value.iloc[0]["Fonction"] == "PDG"


@pytest.mark.parametrize("start, fails, launched", [(True, False, 1), (False, False, 0), (True, True, 1)])
def test_upload_starts_worker_or_waits(app, monkeypatch, tmp_path, start, fails, launched):
    page_test, db = app
    calls = []
    def trigger(settings, workflow, inputs):
        calls.append((workflow, inputs))
        if fails:
            raise ValueError("GitHub indisponible.")
    monkeypatch.setattr("ui.storage", lambda settings: LocalStorage(tmp_path))
    monkeypatch.setattr("rag.github.trigger_workflow", trigger)
    upload = type("Upload", (), {"name": "nouveau.pdf", "getvalue": lambda self: make_pdf(page("clinique"))})()
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload)
    open_section(page_test, "Ajouter un document")
    next(t for t in page_test.text_input if t.label == "Titre").set_value("Nouveau")
    next(c for c in page_test.checkbox if "tout de suite" in c.label).set_value(start)
    next(b for b in page_test.button if b.label == "Enregistrer").click().run()
    assert not page_test.exception and calls == [("worker.yml", {"environment": "dev"})] * launched
    assert db.row("select status from jobs order by id desc limit 1")["status"] == "queued"      # jamais perdu
    assert bool(page_test.error) == fails


def test_register_company_avoids_duplicates(db):
    label, created = register_company(db, "Label'Vie", ["LBV", "lbv", " "])
    assert created and label >= 1_000_000
    for name in ("LABEL VIE S.A.", "labelvie", "LBV"):
        assert register_company(db, name) == (label, False)
    register_company(db, "Label Vie", ["Carrefour Maroc"])                    # ajoute un autre nom
    assert db.row("select aliases, monitored from issuers where id=%s", (label,)) == {
        "aliases": ["LBV", "Carrefour Maroc"], "monitored": False}
    with pytest.raises(ValueError, match="désigne déjà Managem"):
        register_company(db, "Autre", ["MANAGEM SA"])
    with pytest.raises(ValueError, match="nom de la société"):
        register_company(db, " . ")
    assert db.row("select count(*) as n from issuers")["n"] == 3


def test_upload_with_new_company_and_category(app, setup, monkeypatch, tmp_path):
    page_test, db = app
    _, storage, store, worker = setup
    monkeypatch.setattr("ui.storage", lambda settings: storage)
    upload = type("Upload", (), {"name": "nouveau.pdf", "getvalue": lambda self: make_pdf(page("clinique"))})()
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: upload)
    widget = lambda kind, label: next(w for w in getattr(page_test, kind) if w.label == label)

    open_section(page_test, "Ajouter un document")
    widget("selectbox", "Type de document").set_value("new")
    next(s for s in page_test.selectbox if s.label == "Société").set_value("new").run()
    widget("text_input", "Nom de la société").set_value("Clinique Atlas")
    widget("text_input", "Autres noms (facultatif)").set_value("CAT")
    widget("text_input", "Titre").set_value("Brochure")
    widget("button", "Enregistrer").click().run()
    assert not page_test.exception and "Indiquer le nom du type" in page_test.warning[0].value
    assert db.row("select count(*) as n from issuers")["n"] == 2              # rien créé à moitié

    widget("text_input", "Nom du type").set_value("Brochure santé")
    next(c for c in page_test.checkbox if "tout de suite" in c.label).set_value(False)
    widget("text_input", "Titre").set_value("Brochure")
    widget("button", "Enregistrer").click().run()
    assert not page_test.exception and not page_test.error
    company = db.row("select * from issuers where name='Clinique Atlas'")
    assert ui.category_names(db)["Brochure santé"] == "Brochure santé"
    assert ui.find_category(db, "brochure SANTE") == "Brochure santé" and ui.find_category(db, "Communique") == "communique_emetteur"

    worker.run()                                                              # les filtres la trouvent aussitôt
    retriever = Retriever(db, store)
    filters = build_filters([company["id"]], ["Brochure santé"])
    assert [h["issuer"] for h in retriever.search_dense("clinique", 5, filters)] == ["Clinique Atlas"]
    assert len(retriever.bm25_load(filters)) == 1
    page_test.switch_page("views/entreprises.py").run()
    assert "Clinique Atlas (CAT)" in widget("selectbox", "Société").options
    widget("selectbox", "Société").set_value(company["id"]).run()
    assert not page_test.exception and page_test.dataframe[-1].value.iloc[0]["Type"] == "Brochure santé"


def test_catalogue_query_count_does_not_depend_on_documents(app, setup, monkeypatch):
    page_test, db = app
    counted = []
    rows = Database.rows
    monkeypatch.setattr(Database, "rows", lambda self, *args: counted.append(args[0]) or rows(self, *args))
    page_test.run().switch_page("views/administration.py").run()

    def queries():
        counted.clear()
        page_test.radio[1].set_value("all").run()
        assert not page_test.exception
        return len(counted)
    before = queries()
    for n in range(5):
        add(db, setup[1], f"extra-{n}", make_pdf(page(f"mine {n}")))
    assert queries() == before and len(page_test.expander) >= 7
    assert any("stored" in c.value and " → queued" in c.value for c in page_test.caption)      # statut lu en direct


@pytest.mark.parametrize("from_example", [True, False])
def test_answer_is_shown_without_second_run(app, monkeypatch, from_example):
    page_test, db = app
    monkeypatch.setattr("ui.assistant", lambda settings: (SimpleNamespace(reranker=None), None, None))
    result = {"answer": "Bonjour !", "hits": [], "cited": [], "invalid_citations": [], "unsupported": False, "history": [],
              "standalone": "", "route": "direct", "diagnostics": {}, "trace_url": None}
    monkeypatch.setattr("rag.conversation.rag_turn", lambda *args, **kwargs: result)
    page_test.run()
    runs = []
    monkeypatch.setattr("ui.hero", lambda *args: runs.append(1))
    if from_example:
        next(b for b in page_test.button if b.label.startswith("Quel est")).click().run()
    else:
        page_test.chat_input[0].set_value("bonjour").run()
    assert not page_test.exception and len(runs) == 1
    assert [m.name for m in page_test.chat_message] == ["user", "assistant"]
    assert not any(b.label.startswith("Quel est") for b in page_test.button)
    page_test.run()
    assert len(page_test.chat_message) == 2                          # toujours là au clic suivant, une seule fois
