"""Worker d'indexation. Indépendant de Streamlit : lancé par GitHub Actions ou à la main.

    python -m rag.worker            traite toute la file
    python -m rag.worker --limit 1  un seul job

Relancer un job est sans danger : chaque lot confirmé est noté dans chunks.indexed_at, et la
recherche ne voit la nouvelle version qu'à l'activation, en une seule transaction."""
import argparse
import os
import signal
import time
from contextlib import contextmanager
from psycopg.types.json import Jsonb
from rag.identity import chunks_to_delete, compare_chunks, file_hash, missing_chunks
from rag.ingestion import build_chunks, check_pages, extract_pages

BATCH = 64                   # Pinecone accepte 96 textes par appel
MAX_ATTEMPTS = 3
TOKENS_PER_MINUTE = 200_000  # limite Pinecone Starter : 250 000
STALE = "10 minutes"         # sans signe de vie depuis ce délai, un job est considéré comme abandonné


class BudgetExceeded(Exception):
    """Budget mensuel d'embeddings atteint : on s'arrête sans marquer le job en échec."""


def next_status(attempts):
    """Après une erreur : nouvel essai, ou abandon."""
    return "queued" if attempts < MAX_ATTEMPTS else "failed"


def claim_job(db):
    """Prend un job en attente, ou un job abandonné par un worker interrompu."""
    with db.transaction() as conn:
        return conn.execute(f"""
            update jobs set status='running', attempts=attempts+1, heartbeat_at=now(), error=null
            where id = (select j.id from jobs j
                        join versions v on v.id = j.version_id join documents d on d.id = v.document_id
                        where not d.reserved and (j.status = 'queued' or
                              (j.status = 'running' and j.heartbeat_at < now() - interval '{STALE}'))
                          and not exists (select 1 from jobs dm
                                          where dm.version_id = d.current_version_id
                                            and dm.status = 'done'
                                            and dm.result->>'parser_version' = 'docling_md_v1'
                                            and v.id <> d.current_version_id)
                        order by j.id limit 1 for update of j skip locked)
            returning *""").fetchone()


def month_usage(db):
    """Tokens envoyés ce mois-ci, y compris les renvois après interruption."""
    return db.row("""select coalesce(sum(tokens), 0)::bigint as total from public.embedding_usage
                     where at >= date_trunc('month', now())""")["total"]


class Worker:
    def __init__(self, db, storage, store, tokenizer, token_budget, sleep=time.sleep):
        self.db, self.storage, self.store, self.tokenizer = db, storage, store, tokenizer
        self.token_budget, self.sleep = token_budget, sleep
        self.recent = []                                  # (instant, tokens) de la dernière minute
        self.seconds = {}                                 # durée de chaque étape du job en cours

    @contextmanager
    def stage(self, name):
        """Mesure une étape. En cas d'erreur, la dernière étape notée est celle qui a échoué."""
        start = time.monotonic()
        try:
            yield
        finally:
            self.seconds[name] = round(time.monotonic() - start, 3)

    def run(self, limit=None):
        done = 0
        while limit is None or done < limit:
            job = claim_job(self.db)
            if job is None:
                break
            try:
                self.process(job)
                done += 1
            except BudgetExceeded as error:
                self._finish(job, "queued", str(error), attempts=job["attempts"] - 1)
                print(error)
                break
            except KeyboardInterrupt:                     # annulation du workflow
                self._finish(job, "queued", "Interrompu", attempts=job["attempts"] - 1)
                raise
            except Exception as error:
                status = next_status(job["attempts"])
                print(f"job {job['id']} : {type(error).__name__} → {status}")
                self._finish(job, status, f"{type(error).__name__}: {error}"[:500])
                self.sleep(5 * job["attempts"])
        self.clean_withdrawn()
        return done

    def _finish(self, job, status, error, attempts=None):
        with self.db.transaction() as conn:
            conn.execute("update jobs set status=%s, error=%s, attempts=%s, result=%s, finished_at=now() where id=%s",
                         (status, error, job["attempts"] if attempts is None else attempts,
                          Jsonb({"seconds": self.seconds}), job["id"]))
            conn.execute("update versions set status=%s where id=%s", (status, job["version_id"]))

    def process(self, job):
        self.seconds = {}
        version = self.db.row("""select v.*, d.issuer_id, d.category, d.current_version_id, d.title, d.withdrawn_at,
                                        p.published_at, p.reporting_year,
                                        (select number from versions where id = d.current_version_id) as active_number
                                 from versions v join documents d on d.id = v.document_id
                                 left join publications p on p.id = d.publication_id
                                 where v.id=%s""", (job["version_id"],))
        # Job repris trop tard : document retiré, ou version plus récente déjà active.
        if version["withdrawn_at"] or (version["active_number"] or 0) > version["number"]:
            self.skip(job, version)
            return
        self.db.run("update versions set status='processing' where id=%s", (version["id"],))
        with self.stage("download"):
            data = self.storage.read(version["storage_path"])
            if file_hash(data) != version["sha256"]:
                raise ValueError("Le fichier stocké ne correspond pas à son empreinte")
        with self.stage("extraction"):
            pages = extract_pages(data)
        with self.stage("quality"):
            readable, ocr_pages = check_pages(pages)
        with self.stage("chunking"):
            chunks = build_chunks(version["document_id"], readable, self.tokenizer)
        with self.stage("saving"):
            self.save_chunks(version, chunks, len(pages), ocr_pages)
        counters = {"pages": len(pages), "ocr_pages": len(ocr_pages), "chunks": len(chunks)}
        if not chunks:                                    # aucun texte : l'ancienne version reste active
            self.db.run("update versions set status='needs_ocr' where id=%s", (version["id"],))
            self.close_job(job, counters)
            return

        with self.stage("comparison"):
            old_ids = [r["chunk_id"] for r in self.db.rows(
                "select distinct chunk_id from chunk_locations where version_id=%s", (version["current_version_id"],))]
            changes = compare_chunks(old_ids, [c["chunk_id"] for c in chunks])
            missing = missing_chunks([c["chunk_id"] for c in chunks], self.indexed_ids(version["document_id"]))
        counters |= {**{name: len(ids) for name, ids in changes.items()}, "embedded": len(missing)}
        with self.stage("embedding_indexing"):            # Pinecone calcule et range les vecteurs en un seul appel
            counters["tokens"] = self.embed_missing(job, version, chunks, missing)
        with self.stage("activation"):
            activated = self.activate(version)
        if not activated:                                 # retiré pendant l'indexation
            self.skip(job, version, counters)
            return
        with self.stage("cleanup"):
            self.delete_obsolete(version["document_id"])
        self.close_job(job, counters)
        print(f"{version['title'][:60]} : {len(changes['new'])} nouveaux, {len(changes['kept'])} conservés, "
              f"{len(changes['removed'])} retirés, {len(ocr_pages)} page(s) sans texte")

    def skip(self, job, version, counters=None):
        self.db.run("""update versions v set status = case when d.withdrawn_at is null then 'superseded' else 'withdrawn' end
                       from documents d where d.id = v.document_id and v.id=%s""", (version["id"],))
        self.close_job(job, counters or {})

    def save_chunks(self, version, chunks, page_count, ocr_pages):
        with self.db.transaction() as conn, conn.cursor() as cursor:
            cursor.executemany("""insert into chunks (id, document_id, text, tokens)
                                  values (%s, %s, %s, %s) on conflict (id) do nothing""",
                               [(c["chunk_id"], version["document_id"], c["text"], c["tokens"]) for c in chunks])
            cursor.execute("delete from chunk_locations where version_id=%s", (version["id"],))
            cursor.executemany("insert into chunk_locations (version_id, page, part, chunk_id) values (%s, %s, %s, %s)",
                               [(version["id"], c["page"], c["part"], c["chunk_id"]) for c in chunks])
            cursor.execute("update versions set page_count=%s, ocr_pages=%s where id=%s",
                           (page_count, ocr_pages, version["id"]))

    def indexed_ids(self, document_id):
        return [r["id"] for r in self.db.rows(
            "select id from chunks where document_id=%s and indexed_at is not null", (document_id,))]

    def embed_missing(self, job, version, chunks, missing):
        """Envoie les chunks manquants par lots. Renvoie le nombre de tokens consommés."""
        by_id = {c["chunk_id"]: c for c in chunks}
        total = 0
        # Champs utilisés par les filtres. Une valeur absente n'est pas envoyée.
        published = version["published_at"]
        metadata = {"document_id": version["document_id"], "issuer_id": version["issuer_id"],
                    "category": version["category"], "reporting_year": version["reporting_year"],
                    "published_on": int(published.strftime("%Y%m%d")) if published else None}
        metadata = {k: v for k, v in metadata.items() if v is not None}
        for start in range(0, len(missing), BATCH):
            batch = [by_id[i] for i in missing[start:start + BATCH]]
            tokens = sum(c["tokens"] for c in batch)
            self.spend(job, tokens)
            total += tokens
            self.store.add([{"chunk_id": c["chunk_id"], "text": c["text"], **metadata} for c in batch])
            with self.db.transaction() as conn:
                conn.execute("update chunks set indexed_at=now() where id = any(%s)", ([c["chunk_id"] for c in batch],))
                conn.execute("update jobs set heartbeat_at=now() where id=%s", (job["id"],))
        return total

    def spend(self, job, tokens):
        """Note la consommation AVANT l'envoi : un lot renvoyé après une panne compte deux fois."""
        used = month_usage(self.db)
        if used + tokens > self.token_budget:
            raise BudgetExceeded(f"Budget d'embeddings atteint : {used} tokens sur {self.token_budget}")
        now = time.monotonic()
        self.recent = [(at, n) for at, n in self.recent if now - at < 60]
        if self.recent and sum(n for _, n in self.recent) + tokens > TOKENS_PER_MINUTE:
            self.sleep(60 - (now - self.recent[0][0]))
        self.recent.append((time.monotonic(), tokens))
        self.db.run("insert into public.embedding_usage (environment, job_id, tokens) values (%s, %s, %s)",
                    (self.db.environment, job["id"], tokens))

    def activate(self, version):
        """Bascule atomique : la recherche passe de l'ancienne version à la nouvelle d'un seul coup."""
        with self.db.transaction() as conn:
            if not conn.execute("update documents set current_version_id=%s where id=%s and withdrawn_at is null",
                                (version["id"], version["document_id"])).rowcount:
                return False
            conn.execute("""update versions set status='superseded' where document_id=%s and number<%s
                            and status in ('indexed', 'needs_ocr', 'failed', 'withdrawn')""",
                         (version["document_id"], version["number"]))
            conn.execute("update versions set status='indexed' where id=%s", (version["id"],))
        return True

    def delete_obsolete(self, document_id):
        """Ménage APRÈS l'activation. S'il échoue, la recherche ignore déjà ces vecteurs."""
        active = [r["chunk_id"] for r in self.db.rows("""
            select distinct l.chunk_id from chunk_locations l join documents d on d.current_version_id = l.version_id
            where d.id=%s""", (document_id,))]
        obsolete = chunks_to_delete(self.indexed_ids(document_id), active)
        if obsolete:
            self.store.delete(obsolete)
            self.db.run("update chunks set indexed_at=null where id = any(%s)", (obsolete,))

    def clean_withdrawn(self):
        for row in self.db.rows("""select distinct d.id from documents d join chunks c on c.document_id = d.id
                                   where d.withdrawn_at is not null and c.indexed_at is not null"""):
            self.delete_obsolete(row["id"])

    def close_job(self, job, counters):
        empty = {"new": 0, "kept": 0, "removed": 0, "embedded": 0, "tokens": 0}
        self.db.run("update jobs set status='done', error=null, result=%s, finished_at=now() where id=%s",
                    (Jsonb({**empty, **counters, "seconds": self.seconds}), job["id"]))


def write_summary(db):
    """Tableau affiché en bas de la page du workflow GitHub."""
    lines = [f"### Environnement {db.environment}", "", "| État des versions | Nombre |", "|---|---:|"]
    lines += [f"| {r['status']} | {r['n']} |" for r in db.rows(
        "select status, count(*) as n from versions group by status order by status")]
    lines += ["", f"Documents réservés : {db.row('select count(*) as n from documents where reserved')['n']}  ",
              f"Tokens d'embeddings ce mois-ci : {month_usage(db):,}"]
    text = "\n".join(lines)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(text + "\n")


def unresolved_failures(db):
    """Échecs à traiter aujourd'hui. L'ancien job en échec d'une version réindexée depuis ne compte plus."""
    return db.row("""select count(*) as n from versions v join documents d on d.id = v.document_id
                     where v.status = 'failed' and d.withdrawn_at is null""")["n"]


def main():
    from config import E5_MODEL, Settings, connect_database, connect_storage, connect_store
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description="Traiter la file d'indexation")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # GitHub annule avec SIGINT puis SIGTERM
    settings = Settings.load()
    db, store = connect_database(settings), connect_store(settings)
    store.create()
    worker = Worker(db, connect_storage(settings), store, AutoTokenizer.from_pretrained(E5_MODEL), settings.token_budget)
    try:
        worker.run(args.limit)
        write_summary(db)
        failed = unresolved_failures(db)
    finally:
        db.close()
    if failed:
        raise SystemExit(f"{failed} document(s) en échec : voir la page Administration")


if __name__ == "__main__":
    main()
