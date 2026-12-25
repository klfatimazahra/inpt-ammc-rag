"""Cycle de vie d'un document : la partie la plus importante de S5."""
import psycopg
import pytest
from conftest import URL, add, make_pdf, page
from rag import catalogue
from rag.retrieval import Retriever, build_filters
from rag.worker import claim_job, month_usage, unresolved_failures


def status(db, version_id):
    return db.row("select status from versions where id=%s", (version_id,))["status"]


def test_index_then_search(setup):
    db, storage, store, worker = setup
    saved = add(db, storage, "doc-1", make_pdf(page("dividende"), page("mine")))
    assert worker.run() == 1 and store.count() == 2
    hit = Retriever(db, store).search_dense("dividende", 1)[0]
    assert hit["doc_id"] == "doc-1" and hit["pages"] == [1] and hit["issuer"] == "Managem"
    states = [r["new_status"] for r in db.rows("select new_status from status_history order by id")]
    assert states == ["stored", "queued", "processing", "indexed"] and status(db, saved["version_id"]) == "indexed"


def test_same_bytes_create_no_job(setup):
    db, storage, store, worker = setup
    data = make_pdf(page("mine"))
    add(db, storage, "doc-1", data)
    worker.run()
    tokens = month_usage(db)
    assert add(db, storage, "doc-1", data)["result"] == "unchanged"
    assert add(db, storage, "doc-2", data)["result"] == "duplicate"
    assert worker.run() == 0 and month_usage(db) == tokens


def test_repeated_text_keeps_every_page(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine"), page("dividende"), page("mine")))
    worker.run()
    assert store.count() == 2                                        # un texte = un vecteur
    assert Retriever(db, store).search_dense("mine", 1)[0]["pages"] == [1, 3]   # deux pages


def test_new_version_embeds_only_changes(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine"), page("dividende")))
    worker.run()
    assert add(db, storage, "doc-1", make_pdf(page("mine"), page("clinique")))["result"] == "new_version"
    worker.run()
    result = db.row("select result from jobs order by id desc limit 1")["result"]
    assert {k: result[k] for k in ("new", "kept", "removed", "embedded", "pages", "chunks")} == \
        {"new": 1, "kept": 1, "removed": 1, "embedded": 1, "pages": 2, "chunks": 2}
    assert list(sorted(result["seconds"])) == ["activation", "chunking", "cleanup", "comparison", "download",
                                               "embedding_indexing", "extraction", "quality", "saving"]
    assert store.count() == 2                                        # l'ancien vecteur est effacé
    assert "dividende" not in " ".join(h["text"] for h in Retriever(db, store).search_dense("dividende", 5))
    assert [r["status"] for r in db.rows("select status from versions order by number")] == ["superseded", "indexed"]


def test_interrupted_indexing_stays_invisible_then_resumes(setup, monkeypatch):
    db, storage, store, worker = setup
    monkeypatch.setattr("rag.worker.BATCH", 1)
    add(db, storage, "doc-1", make_pdf(page("mine")))
    worker.run()
    add(db, storage, "doc-1", make_pdf(page("clinique"), page("dividende")))

    real_add, calls = store.add, []
    def crash_after_first_batch(records):
        calls.append(records)
        if len(calls) == 2:
            raise ConnectionError("coupure")
        real_add(records)
    store.add = crash_after_first_batch
    job = claim_job(db)
    with pytest.raises(ConnectionError):
        worker.process(job)
    # Un vecteur de la version 2 est dans l'index, mais la recherche ne voit que la version 1.
    assert store.count() == 2
    hits = Retriever(db, store).search_dense("clinique", 5)
    assert [h["version"] for h in hits] == [1] and "mine" in hits[0]["text"]

    # Le worker est mort sans prévenir : dix minutes plus tard, le job est repris.
    db.run("update jobs set heartbeat_at = now() - interval '11 minutes' where status='running'")
    assert worker.run() == 1
    assert db.row("select result->>'embedded' as n from jobs where id=%s", (job["id"],))["n"] == "1"
    assert {h["version"] for h in Retriever(db, store).search_dense("clinique", 5)} == {2}


def test_resending_a_batch_costs_tokens_but_no_duplicate(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine")))
    worker.run()
    tokens = month_usage(db)
    db.run("update chunks set indexed_at=null")                      # confirmation perdue
    catalogue.queue_version(db, 1)
    worker.run()
    assert store.count() == 1 and month_usage(db) == 2 * tokens


def test_failed_cleanup_does_not_show_old_version(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine")))
    worker.run()
    add(db, storage, "doc-1", make_pdf(page("clinique")))
    def broken(ids):
        raise ConnectionError("coupure")
    real_delete, store.delete = store.delete, broken
    with pytest.raises(ConnectionError):
        worker.process(claim_job(db))
    assert store.count() == 2
    assert [h["version"] for h in Retriever(db, store).search_dense("mine", 5)] == [2]
    store.delete = real_delete
    db.run("update jobs set heartbeat_at = now() - interval '11 minutes' where status='running'")
    worker.run()
    assert store.count() == 1


def test_returning_text_is_embedded_again(setup):
    """V1 → V2 → V1 : le vecteur supprimé doit être recréé."""
    db, storage, store, worker = setup
    first = make_pdf(page("mine"))
    for data in (first, make_pdf(page("clinique")), first):
        add(db, storage, "doc-1", data)
        worker.run()
    hits = Retriever(db, store).search_dense("mine", 5)
    assert [h["version"] for h in hits] == [3] and store.count() == 1


def test_reserved_document_is_protected(setup):
    db, storage, store, worker = setup
    saved = add(db, storage, "doc-1", make_pdf(page("acquisition")), queue=False, reserved=True)
    assert catalogue.queue_waiting(db) == 0
    with pytest.raises(psycopg.errors.RaiseException):
        catalogue.queue_version(db, saved["version_id"])
    with pytest.raises(psycopg.errors.RaiseException):               # même en SQL direct
        db.run("insert into jobs (version_id) values (%s)", (saved["version_id"],))
    assert worker.run() == 0 and store.count() == 0
    catalogue.release_document(db, "doc-1")
    assert worker.run() == 1 and store.count() == 1


def test_scanned_version_keeps_the_old_one_active(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine")))
    worker.run()
    scan = add(db, storage, "doc-1", make_pdf("", ""))
    worker.run()
    assert status(db, scan["version_id"]) == "needs_ocr"
    assert [h["version"] for h in Retriever(db, store).search_dense("mine", 5)] == [1]


def test_partly_readable_document(setup):
    db, storage, store, worker = setup
    saved = add(db, storage, "doc-1", make_pdf(page("mine"), ""))
    worker.run()
    version = db.row("select status, ocr_pages from versions where id=%s", (saved["version_id"],))
    assert version == {"status": "indexed", "ocr_pages": [2]}


def test_three_failures_then_failed(setup):
    db, storage, store, worker = setup
    saved = add(db, storage, "doc-1", make_pdf(page("mine")))
    def broken(records):
        raise ConnectionError("Pinecone indisponible")
    store.add = broken
    worker.run()
    job = db.row("select status, attempts, error, result from jobs")
    assert "embedding_indexing" in job["result"]["seconds"] and "activation" not in job["result"]["seconds"]
    assert job["status"] == "failed" and job["attempts"] == 3 and "indisponible" in job["error"]
    assert status(db, saved["version_id"]) == "failed" and Retriever(db, store).search_dense("mine", 5) == []


def test_budget_stops_without_failing(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine")))
    worker.token_budget = 5
    assert worker.run() == 0 and store.count() == 0
    assert db.row("select status, attempts from jobs") == {"status": "queued", "attempts": 0}


def test_withdrawn_document_disappears(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine")))
    worker.run()
    catalogue.withdraw_document(db, "doc-1")
    assert Retriever(db, store).search_dense("mine", 5) == [] and store.count() == 1
    worker.run()
    assert store.count() == 0


def test_restore_same_file(setup):
    db, storage, store, worker = setup
    data = make_pdf(page("mine"))
    saved = add(db, storage, "doc-1", data)
    worker.run()
    catalogue.withdraw_document(db, "doc-1")
    with pytest.raises(psycopg.errors.RaiseException):               # retiré : la base refuse tout job
        catalogue.queue_version(db, saved["version_id"])
    worker.run()
    assert catalogue.restore_document(db, "doc-1") and worker.run() == 1
    assert store.count() == 1 and Retriever(db, store).search_dense("mine", 5)[0]["version"] == 1


def test_withdrawal_wins_over_running_job(setup):
    db, storage, store, worker = setup
    saved = add(db, storage, "doc-1", make_pdf(page("mine")))
    real_add = store.add
    def withdraw_meanwhile(records):
        real_add(records)
        catalogue.withdraw_document(db, "doc-1")
    store.add = withdraw_meanwhile
    worker.run()
    assert status(db, saved["version_id"]) == "withdrawn" and store.count() == 0
    assert Retriever(db, store).search_dense("mine", 5) == []


def test_late_job_does_not_bring_back_an_old_version(setup):
    db, storage, store, worker = setup
    old = add(db, storage, "doc-1", make_pdf(page("mine")))
    db.run("update jobs set status='running', heartbeat_at=now()")   # worker mort pendant la version 1
    add(db, storage, "doc-1", make_pdf(page("clinique")))
    worker.run()
    db.run("update jobs set heartbeat_at = now() - interval '11 minutes' where status='running'")
    worker.run()
    assert [h["version"] for h in Retriever(db, store).search_dense("mine", 5)] == [2]
    assert status(db, old["version_id"]) == "superseded"


def test_only_unresolved_failures_count(setup):
    db, storage, store, worker = setup
    add(db, storage, "doc-1", make_pdf(page("mine")))
    real_add = store.add
    def broken(records):
        raise ConnectionError("coupure")
    store.add = broken
    worker.run()
    assert unresolved_failures(db) == 1
    store.add = real_add
    catalogue.queue_version(db, 1)
    worker.run()
    assert unresolved_failures(db) == 0                              # l'historique garde le job en échec
    assert db.row("select count(*) as n from jobs where status='failed'")["n"] == 1


def test_filters_and_search_widening(setup):
    db, storage, store, worker = setup
    add(db, storage, "a", make_pdf(*[page(f"mine {i}") for i in range(12)]))
    add(db, storage, "b", make_pdf(page("mine Akdital")), issuer_id=2)
    worker.run()
    retriever = Retriever(db, store)
    only = build_filters(issuers=[2])
    assert [h["doc_id"] for h in retriever.search_dense("mine", 5, only)] == ["b"]
    assert {h["doc_id"] for h in retriever.search_bm25("mine Akdital", 5, only)} <= {"b"}
    db.run("update documents set current_version_id=null where id='a'")   # 12 vecteurs inactifs
    assert [h["doc_id"] for h in retriever.search_dense("mine", 1)] == ["b"]


def test_reads_recover_and_writes_roll_back(db):
    def cut():                                                       # le serveur ferme la connexion, comme après une pause
        with db.pool.connection() as conn:
            pid = conn.info.backend_pid
        with psycopg.connect(URL, autocommit=True) as admin:
            admin.execute("select pg_terminate_backend(%s)", (pid,))
    cut()
    assert db.row("select count(*) as n from issuers")["n"] == 2
    cut()
    assert db.run("update issuers set sector='Mines' where id=1") == 1
    with pytest.raises(psycopg.errors.UniqueViolation), db.transaction() as conn:
        conn.execute("insert into issuers (id, name) values (3, 'Provisoire')")
        conn.execute("insert into issuers (id, name) values (1, 'Doublon')")
    assert db.row("select count(*) as n from issuers")["n"] == 2
