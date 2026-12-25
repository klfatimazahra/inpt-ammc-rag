"""Briques sans base de données : identité, qualité, découpage, prompt, synchronisation."""
import json
import zipfile
from datetime import date
import httpx
import pytest
from conftest import FakeTokenizer, add, make_pdf, page
from rag.ammc import PoliteClient, canonical, file_id, parse_listing, sync, sync_new
from rag.bootstrap import check_archive, import_dataset
from rag.catalogue import register_company, event_stage, queue_waiting, withdraw_document
from rag.generation import format_context
from rag.identity import chunk_id, chunks_to_delete, compare_chunks, missing_chunks
from rag.ingestion import build_chunks, check_pages, split_tokens
from rag.quality import page_quality
from rag.retrieval import build_filters, fuse_rankings, tokenize


def test_chunk_identity_ignores_layout_not_content():
    assert chunk_id("d", "Un  texte\n ici") == chunk_id("d", "Un texte ici")
    assert chunk_id("d", "Un texte ici") != chunk_id("d", "Un texte là")
    assert chunk_id("d", "Un texte ici") != chunk_id("e", "Un texte ici")


def test_chunk_differences():
    assert compare_chunks(["a", "b"], ["b", "c"]) == {"new": {"c"}, "kept": {"b"}, "removed": {"a"}}
    assert missing_chunks(["c", "a", "c", "b"], ["a"]) == ["c", "b"]
    assert chunks_to_delete(["a", "b"], ["b", "c"]) == ["a"]


def test_page_quality():
    assert page_quality(page("mine")) == "ok"
    assert page_quality(" \n 3 ") == "empty"
    assert page_quality("\x03\x05\x11\x02" * 40) == "garbled"


def test_split_and_build_chunks():
    pieces = split_tokens(" ".join(map(str, range(500))), FakeTokenizer())
    assert len(pieces) == 3 and pieces[1].split()[0] == "220"        # 260 - 40 de recouvrement
    readable, ocr = check_pages([(1, page("mine")), (2, "")])
    chunks = build_chunks("d", readable, FakeTokenizer())
    assert [(c["page"], c["part"]) for c in chunks] == [(1, 1)] and ocr == [2]


def test_fusion_and_tokenize():
    a, b, c = ({"chunk_id": i} for i in "abc")
    assert [x["chunk_id"] for x in fuse_rankings([[a, b], [c, b]], 3)][0] == "b"
    assert tokenize("Résultat 2024 : +12,5 %") == ["résultat", "2024", "+12", "5"]


def test_prompt_separates_dates_and_stage():
    hit = {"title": "Rapport", "issuer": "Managem", "location": "p. 2", "published_at": date(2025, 4, 30),
           "reporting_year": 2024, "event_stage": "announced", "text": "preuve"}
    assert format_context([hit]) == ("[1] Rapport | Managem | p. 2 | publié le 30/04/2025 | exercice 2024 | "
                                     "opération annoncée\npreuve")


def test_event_stage_only_when_explicit():
    assert event_stage("Finalisation de l'acquisition") == "completed"
    assert event_stage("Projet d'acquisition") == "announced"
    assert event_stage("Résultats semestriels") is None


def test_date_filters():
    assert build_filters([1], None, date(2025, 1, 1), date(2025, 1, 31)) == {
        "issuer_id": {"$in": [1]}, "published_on": {"$gte": 20250101, "$lte": 20250131}}
    assert build_filters() == {}


# --- Import initial -----------------------------------------------------------
def make_archive(tmp_path):
    import hashlib
    files = {"files/a.pdf": make_pdf(page("mine")), "files/b.pdf": make_pdf(page("acquisition"))}
    documents = [{"id": f"doc-{n}", "title": f"Titre {n}", "category": "communique_emetteur", "issuer_id": 3,
                  "publication_id": "pub-1", "source_url": f"https://www.ammc.ma/sites/default/files/{n}.pdf",
                  "reserved": n == "b", "dev": True, "file": f"files/{n}.pdf",
                  "sha256": hashlib.sha256(files[f"files/{n}.pdf"]).hexdigest(), "acquired_at": None,
                  "last_modified": None, "links": [{"publication_id": "pub-1", "role": "attachment",
                                                    "source_url": f"https://www.ammc.ma/sites/default/files/{n}.pdf"}]}
                 for n in "ab"]
    manifest = {"issuers": [{"id": 3, "name": "TGCC", "sector": "BTP", "profile": {"Dirigeants": []}, "fetched_at": None}],
                "publications": [{"id": "pub-1", "title": "P", "published_at": "2025-01-06",
                                  "issuers": [{"id": 3, "evidence": "titre"}]}], "documents": documents}
    archive = tmp_path / "corpus.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("manifest.json", json.dumps(manifest))
        for name, data in files.items():
            out.writestr(name, data)
    return archive, manifest


def test_import_can_resume_and_respects_reserved(setup, tmp_path):
    db, storage, store, worker = setup
    archive, manifest = make_archive(tmp_path)
    with zipfile.ZipFile(archive) as content:
        for _ in range(2):                                           # la 2e fois ne crée rien
            import_dataset(db, storage, manifest, lambda d: content.read(d["file"]))
    assert db.row("select count(*) as n from versions")["n"] == 2
    assert queue_waiting(db) == 1 and worker.run() == 1 and store.count() == 1
    with pytest.raises(SystemExit):
        check_archive(archive, "0" * 64)


# --- Synchronisation AMMC (site simulé) -----------------------------------------
PDF_URL = "https://www.ammc.ma/sites/default/files/CP_acquisition.pdf"
LISTING = """<div id="content"><div class="actualites-row">
<div class="views-field-title"><a href="/fr/node/9">Projet d'acquisition</a></div>
<div class="views-field-field-date"><time datetime="2025-01-06T12:00:00Z">06/01/2025</time></div>
<a href="/sites/default/files/CP_acquisition.pdf">PDF</a></div></div>"""


def fake_site(data, requests):
    def answer(request):
        requests.append(request)
        if request.url.path.endswith(".pdf"):
            if request.headers.get("if-modified-since"):
                return httpx.Response(304)
            return httpx.Response(200, content=data, headers={"last-modified": "Mon, 06 Jan 2025 12:00:00 GMT"})
        return httpx.Response(200, text=LISTING if "communiques" in request.url.path else "<div id='content'></div>")
    return PoliteClient(httpx.MockTransport(answer), delay=0)


JANUARY = (date(2025, 1, 1), date(2025, 1, 31), [1])


def test_parse_listing():
    row = parse_listing(LISTING)[0]
    assert row["title"] == "Projet d'acquisition" and row["files"] == [PDF_URL] and row["date"].startswith("2025-01-06")
    assert canonical("https://ailleurs.com/x.pdf") is None


def test_sync_finds_then_skips(setup):
    db, storage, store, worker = setup
    client = fake_site(make_pdf(page("acquisition")), [])
    assert len(sync(db, storage, client, *JANUARY)["queued"]) == 1
    worker.run()
    doc = db.row("select d.*, p.published_at from documents d join publications p on p.id = d.publication_id")
    assert doc["id"] == file_id(PDF_URL) and doc["event_stage"] == "announced" and doc["published_at"] == date(2025, 1, 6)
    second = sync(db, storage, client, *JANUARY)
    assert second["queued"] == [] and second["unchanged"] == 1 and worker.run() == 0
    assert sync(db, storage, client, date(2024, 1, 1), date(2024, 1, 31))["seen"] == 0


def test_sync_never_indexes_reserved_without_release(setup):
    db, storage, store, worker = setup
    data, requests = make_pdf(page("acquisition")), []
    add(db, storage, file_id(PDF_URL), data, queue=False, reserved=True, source_url=PDF_URL)
    client = fake_site(data, requests)
    assert len(sync(db, storage, client, *JANUARY)["reserved"]) == 1 and worker.run() == 0
    assert not any(r.url.path.endswith(".pdf") for r in requests)    # même pas téléchargé
    assert len(sync(db, storage, client, *JANUARY, release=True)["queued"]) == 1
    assert worker.run() == 1 and store.count() == 1


def test_sync_ignores_companies_added_by_hand(setup):
    db, storage, store, worker = setup
    db.run("update issuers set monitored=false")
    local, _ = register_company(db, "Nouvelle")
    requests = []
    for ids in (None, [local]):
        assert sync(db, storage, fake_site(make_pdf(page("mine")), requests), *JANUARY[:2], issuer_ids=ids)["seen"] == 0
    assert requests == []


def test_sync_limits_new_documents(setup):
    db, storage, store, worker = setup
    report = sync(db, storage, fake_site(make_pdf(page("mine")), []), *JANUARY, max_new=0)
    assert report["queued"] == [] and len(report["deferred"]) == 1


FILES = "https://www.ammc.ma/sites/default/files/"


def busy_site(entries, requests=None, broken=None):
    """entries : [(jour, nom)], du plus récent au plus ancien comme sur le vrai site."""
    listing = "<div id='content'>" + "".join(
        f"""<div class="actualites-row"><div class="views-field-title"><a href="/fr/node/{name}">{name}</a></div>
        <div class="views-field-field-date"><time datetime="{day}T12:00:00Z"></time></div>
        <a href="/sites/default/files/{name}.pdf">PDF</a></div>"""
        for day, name in entries) + "</div>"

    files = {name: make_pdf(page(name)) for _, name in entries}      # mêmes octets à chaque téléchargement

    def answer(request):
        if requests is not None:
            requests.append(request)
        if request.url.path.endswith(".pdf"):
            name = request.url.path.rsplit("/", 1)[-1][:-4]
            if broken and name in broken:
                return httpx.Response(broken[name])
            return httpx.Response(200, content=files[name])
        first = "communiques" in request.url.path and request.url.params.get("page", "0") == "0"
        return httpx.Response(200, text=listing if first else "<div id='content'></div>")
    return PoliteClient(httpx.MockTransport(answer), delay=0)


@pytest.fixture
def one_issuer(setup):
    setup[0].run("delete from issuers where id=2")
    return setup


def test_each_section_uses_its_own_issuer_filter(one_issuer):
    db, storage, *_ = one_issuer
    requests = []
    sync(db, storage, busy_site([], requests), *JANUARY)
    sent = {r.url.path.rsplit("/", 1)[-1]: r.url.params for r in requests}
    assert sent["communiques-presse-emetteurs"]["field_emetteur_target_id_verf"] == "1"
    assert sent["liste-operations-financieres"]["field_choix_emetteur_target_id_verf"] == "1"


def test_deferred_publications_are_found_weeks_later(one_issuer):
    db, storage, *_ = one_issuer
    client = busy_site([("2025-01-09", "c"), ("2025-01-08", "b"), ("2025-01-07", "a")])
    _, first = sync_new(db, storage, client, date(2025, 1, 10), max_new=1)
    assert first["queued"] == ["a"] and first["deferred"] == ["b", "c"]          # la plus ancienne d'abord
    since, second = sync_new(db, storage, client, date(2025, 3, 1), max_new=5)   # bien après les 7 jours
    assert db.row("select last_run from sync_state")["last_run"]["skipped"] == 1
    assert since == date(2025, 1, 3) and second["queued"] == ["b", "c"] and second["unchanged"] == 1
    since, _ = sync_new(db, storage, client, date(2025, 3, 20))
    assert since == date(2025, 3, 1)                                             # tout traité : on avance


def test_one_bad_file_does_not_block_the_others(one_issuer):
    db, storage, *_ = one_issuer
    entries = [("2025-01-09", "c"), ("2025-01-08", "b"), ("2025-01-07", "a")]
    _, report = sync_new(db, storage, busy_site(entries, broken={"a": 404, "b": 403}), date(2025, 1, 10))
    assert (report["rejected"], report["errors"], report["queued"]) == (["a"], ["b"], ["c"])
    run = db.row("select last_run from sync_state")["last_run"]
    assert (run["discovered"], run["downloaded"], run["queued"], run["failed"], run["deferred"]) == (3, 1, 1, 2, 0)
    since, report = sync_new(db, storage, busy_site(entries), date(2025, 2, 10))
    assert since == date(2025, 1, 3) and "b" in report["queued"]                 # l'erreur est réessayée


def test_sync_respects_withdrawal(one_issuer):
    db, storage, store, worker = one_issuer
    requests = []
    client = busy_site([("2025-01-07", "mine")], requests)
    sync(db, storage, client, *JANUARY)
    worker.run()
    withdraw_document(db, file_id(FILES + "mine.pdf"))
    requests.clear()
    report = sync(db, storage, client, *JANUARY, release=True)
    assert report["withdrawn"] == ["mine"] and worker.run() == 0 and store.count() == 0
    assert not any(r.url.path.endswith(".pdf") for r in requests)
