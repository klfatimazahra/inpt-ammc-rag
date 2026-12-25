"""Enregistrer un fichier, créer un job. Utilisé par les trois sources : dataset, upload, AMMC."""
import re
import unicodedata
from rag.identity import file_hash

MAX_FILE_BYTES = 50 * 1024 * 1024        # limite de Supabase Free


def event_stage(title):
    """Annonce ou opération réalisée ? Déduit du titre seulement quand il est explicite."""
    if re.search(r"finalisation|réalisation définitive", title, re.I):
        return "completed"
    if re.search(r"projet|signature d.un accord|conclusion d.un accord|annonce", title, re.I):
        return "announced"
    return None


def name_key(name):
    """Forme de comparaison : « LABEL VIE S.A. » et « Label'Vie » donnent toutes deux « labelvie »."""
    text = "".join(c for c in unicodedata.normalize("NFKD", name.lower()) if not unicodedata.combining(c))
    words = re.findall(r"[^\W_]+", re.sub(r"[.'’]", "", text))
    return "".join([w for w in words if w not in ("sa", "sas", "sarl", "sca")] or words)


def register_company(db, name, aliases=(), sector=None):
    """Crée une société, ou retrouve celle qui porte déjà ce nom. Renvoie (id, créée ?).
    Une société créée ici n'est pas suivie par la synchronisation AMMC (monitored = false)."""
    name = " ".join(name.split())
    if not name_key(name):
        raise ValueError("Indiquer le nom de la société")
    with db.transaction() as conn:
        conn.execute("lock table issuers in share row exclusive mode")   # deux ajouts simultanés : pas de doublon
        owners = {name_key(known): row for row in conn.execute("select id, name, aliases from issuers").fetchall()
                  for known in (row["name"], *row["aliases"])}
        company = owners.get(name_key(name))
        new_aliases = {}
        for alias in (" ".join(a.split()) for a in aliases):
            owner = owners.get(name_key(alias))
            if owner and owner is not company:
                raise ValueError(f"« {alias} » désigne déjà {owner['name']}")
            if name_key(alias) and not owner and name_key(alias) != name_key(name):
                new_aliases.setdefault(name_key(alias), alias)
        new_aliases = list(new_aliases.values())
        if company:
            conn.execute("update issuers set aliases = aliases || %s::text[] where id=%s", (new_aliases, company["id"]))
            return company["id"], False
        row = conn.execute("""insert into issuers (id, name, sector, aliases, monitored)
                              values (nextval('local_issuer_ids'), %s, %s, %s, false) returning id""",
                           (name, sector or None, new_aliases)).fetchone()
        return row["id"], True


def save_publication(conn, pub):
    fields = ("id", "title", "category", "url", "published_at", "published_raw", "reporting_year",
              "reporting_type", "event_date", "is_digest", "first_seen_at")
    present = [f for f in fields if pub.get(f) is not None]
    conn.execute(f"""insert into publications ({', '.join(present)})
                     values ({', '.join(f'%({f})s' for f in present)}) on conflict (id) do nothing""", pub)
    for issuer in pub.get("issuers", []):
        conn.execute("insert into publication_issuers values (%s, %s, %s) on conflict do nothing",
                     (pub["id"], issuer["id"], issuer["evidence"]))


def link_publication(conn, publication_id, document_id, source_url, role="attachment"):
    conn.execute("insert into publication_documents values (%s, %s, %s, %s) on conflict do nothing",
                 (publication_id, document_id, source_url, role))


def register_file(db, storage, doc, data, filename, acquired_at=None, last_modified=None, publication=None, queue=False):
    """Range un fichier et crée le document ou sa nouvelle version.
    Avec queue=True, le job naît dans la même transaction : jamais de document enregistré puis oublié.

    Renvoie {"result", "document_id", "version_id"} avec result =
    new, new_version, unchanged (mêmes octets, même document) ou duplicate (mêmes octets, autre document)."""
    if not data.startswith(b"%PDF"):
        raise ValueError("Ce fichier n'est pas un PDF")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Fichier trop volumineux : 50 Mo maximum")
    sha = file_hash(data)
    latest = db.row("select * from versions where document_id=%s order by number desc limit 1", (doc["id"],))
    if latest and latest["sha256"] == sha:
        return {"result": "unchanged", "document_id": doc["id"], "version_id": latest["id"]}
    twin = db.row("select * from versions where sha256=%s and document_id<>%s order by id limit 1", (sha, doc["id"]))
    if twin:
        return {"result": "duplicate", "document_id": twin["document_id"], "version_id": twin["id"]}

    folder = str(doc.get("issuer_id") or "ammc")
    path = f"{folder}/{sha[:12]}_{re.sub(r'[^A-Za-z0-9._-]+', '_', filename)[-80:]}"
    storage.save(path, data)             # le fichier d'abord : jamais de version sans fichier
    with db.transaction() as conn:
        if publication:
            save_publication(conn, publication)
        conn.execute("""insert into documents (id, title, category, issuer_id, publication_id, source_url,
                                               origin, event_stage, reserved)
                        values (%(id)s, %(title)s, %(category)s, %(issuer_id)s, %(publication_id)s,
                                %(source_url)s, %(origin)s, %(event_stage)s, %(reserved)s)
                        on conflict (id) do nothing""",
                     {"category": None, "issuer_id": None, "publication_id": None, "source_url": None,
                      "reserved": False, "event_stage": event_stage(doc["title"]), **doc})
        version = conn.execute("""insert into versions (document_id, number, sha256, storage_path, size_bytes,
                                                        acquired_at, last_modified)
                                  values (%s, %s, %s, %s, %s, coalesce(%s, now()), %s) returning id""",
                               (doc["id"], (latest["number"] if latest else 0) + 1, sha, path, len(data),
                                acquired_at, last_modified)).fetchone()
        if queue:
            create_job(conn, version["id"])
    return {"result": "new_version" if latest else "new", "document_id": doc["id"], "version_id": version["id"]}


def create_job(conn, version_id):
    created = conn.execute("""insert into jobs (version_id) values (%s)
                              on conflict (version_id) where status in ('queued', 'running') do nothing""",
                           (version_id,)).rowcount
    if created:
        conn.execute("update versions set status='queued' where id=%s", (version_id,))
    return bool(created)


def queue_version(db, version_id):
    """Crée un job. Sans effet si un job est déjà en attente ; refusé par la base si réservé ou retiré."""
    with db.transaction() as conn:
        return create_job(conn, version_id)


def queue_waiting(db):
    """Met en file tous les documents stockés et non réservés, les plus légers d'abord."""
    waiting = db.rows("""select v.id from versions v join documents d on d.id = v.document_id
                         where v.status = 'stored' and not d.reserved and d.withdrawn_at is null order by v.size_bytes""")
    return sum(queue_version(db, row["id"]) for row in waiting)


def release_document(db, document_id):
    """Libère un document réservé : seule action qui autorise son indexation."""
    db.run("update documents set reserved=false where id=%s", (document_id,))
    latest = db.row("select id from versions where document_id=%s order by number desc limit 1", (document_id,))
    return queue_version(db, latest["id"])


def withdraw_document(db, document_id):
    """Retire un document de la recherche, immédiatement. Le worker efface ensuite ses vecteurs.
    Le retrait est durable : ni la synchronisation ni un job en attente ne peuvent l'annuler."""
    with db.transaction() as conn:
        conn.execute("update documents set withdrawn_at=now(), current_version_id=null where id=%s", (document_id,))
        conn.execute("""update versions set status='withdrawn' where document_id=%s
                        and status not in ('superseded', 'needs_ocr')""", (document_id,))
        conn.execute("""delete from jobs where status='queued' and version_id in
                        (select id from versions where document_id=%s)""", (document_id,))


def restore_document(db, document_id):
    """Annule un retrait : la version la plus récente repasse par le worker."""
    with db.transaction() as conn:
        conn.execute("update documents set withdrawn_at=null where id=%s", (document_id,))
        latest = conn.execute("""select id from versions where document_id=%s and status not in ('superseded', 'needs_ocr')
                                 order by number desc limit 1""", (document_id,)).fetchone()
        return bool(latest) and create_job(conn, latest["id"])
