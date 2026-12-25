"""Synchronisation avec ammc.ma : découvrir, télécharger, comparer, mettre en file.

    python -m rag.ammc                                       reprend où la dernière synchronisation s'est arrêtée
    python -m rag.ammc --issuer 2796 --since 2025-01-01 --until 2025-01-31 --release
                                                             rejouer une publication passée

Sans dates, la période couvre au moins 7 jours et remonte jusqu'au dernier point où tout a été traité
(table sync_state) : une publication reportée par la limite est donc retrouvée au passage suivant.
Un document réservé est reconnu mais jamais indexé, sauf avec --release. Un document retiré est toujours ignoré.
Les états financiers n'ont pas de date de publication sur le site : ils ne sont pas suivis ici."""
import argparse
import hashlib
import re
import time
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote, unquote, urljoin, urlsplit
from psycopg.types.json import Jsonb
from rag.catalogue import link_publication, register_file, release_document, save_publication

BASE = "https://www.ammc.ma"
# Catégorie : (page de liste, nom du filtre « société » dans le formulaire de cette page)
SECTIONS = {"communique_emetteur": ("/fr/communiques-presse-emetteurs", "field_emetteur_target_id_verf"),
            "operation_financiere": ("/fr/espace-emetteurs/liste-operations-financieres",
                                     "field_choix_emetteur_target_id_verf")}
MAX_PAGES = 20
WINDOW = timedelta(days=7)
MAX_NEW = 5             # par exécution : une synchronisation ne doit jamais vider le quota


class PoliteClient:
    """Une requête à la fois, une par seconde au maximum."""
    def __init__(self, transport=None, delay=1.0):
        import httpx
        self.delay = delay
        self.http = httpx.Client(base_url=BASE, timeout=90, follow_redirects=True, transport=transport, headers={
            "User-Agent": "INPT-course-research/0.1 (educational; low rate)", "Accept-Language": "fr"})

    def get(self, url, **kwargs):
        for attempt in range(3):
            time.sleep(self.delay * (1 + 5 * attempt))
            response = self.http.get(url, **kwargs)
            if response.status_code not in (429, 500, 502, 503, 504):
                break
        if response.status_code != 304:
            response.raise_for_status()
        return response

    def file(self, url, last_modified=None):
        """Renvoie (octets, last_modified). Octets = None si le site répond « non modifié »."""
        response = self.get(url, headers={"If-Modified-Since": last_modified} if last_modified else {})
        return (None if response.status_code == 304 else response.content), response.headers.get("last-modified")


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def canonical(href):
    """Une seule écriture par URL, pour que le même fichier ait toujours le même identifiant."""
    parts = urlsplit(urljoin(BASE + "/", (href or "").strip()))
    if parts.netloc not in ("www.ammc.ma", "ammc.ma"):
        return None
    return BASE + quote(unquote(parts.path), safe="/()!*',;:@&=+$~-_.")


def pdf_links(node):
    urls = [canonical(a.attributes.get("href")) for a in node.css("a")]
    return list(dict.fromkeys(u for u in urls if u and "/sites/default/files/" in u and u.lower().endswith(".pdf")))


def parse_listing(html):
    """Lignes d'une page de liste : [{title, date, url, files}]."""
    from selectolax.lexbor import LexborHTMLParser
    tree = LexborHTMLParser(html)
    rows = []
    for node in tree.css("#content .actualites-row, #content table tbody tr"):
        title = node.css_first(".views-field-title, .views-field-field-display-title")
        stamp = node.css_first(".views-field-field-date time, .views-field-field-of-datevisa time")
        pages = [u for u in (canonical(a.attributes.get("href")) for a in node.css("a"))
                 if u and "/sites/default/files/" not in u and u != BASE + "/"]
        if title and clean(title.text()):
            rows.append({"title": clean(title.text()), "date": stamp.attributes.get("datetime") if stamp else None,
                         "url": pages[0] if pages else None, "files": pdf_links(node)})
    return rows


def file_id(url):
    """Même règle que le corpus fourni : un document = une URL de fichier."""
    return "doc-" + hashlib.sha1(url.encode()).hexdigest()[:16]


def discover(client, category, issuer_id, since, until):
    """Publications d'une société dans la période, de la plus récente à la plus ancienne."""
    from selectolax.lexbor import LexborHTMLParser
    path, issuer_filter = SECTIONS[category]
    previous = None
    for page in range(MAX_PAGES):
        rows = parse_listing(client.get(path, params={issuer_filter: issuer_id, "page": page}).text)
        if rows == previous:                              # le site répète sa dernière page
            break
        previous = [{**row, "files": list(row["files"])} for row in rows]
        dated = [r for r in rows if r["date"]]
        for row in dated:
            if since <= date.fromisoformat(row["date"][:10]) <= until:
                if not row["files"] and row["url"]:       # le PDF est parfois sur la page de détail
                    detail = LexborHTMLParser(client.get(row["url"]).text).css_first("#content")
                    row["files"] = pdf_links(detail) if detail else []
                yield row
        if not dated or min(r["date"] for r in dated)[:10] < since.isoformat():
            break
    else:                                                 # ne jamais tronquer en silence
        raise RuntimeError(f"Plus de {MAX_PAGES} pages : découper la période avec --since et --until")


def next_since(db, today):
    """Début de la période automatique : 7 jours, ou plus s'il reste des publications non traitées."""
    state = db.row("select complete_until from sync_state")
    since = min(today - WINDOW, (state and state["complete_until"]) or today)
    db.run("""insert into sync_state (complete_until) values (%s) on conflict (id) do update
              set complete_until = coalesce(sync_state.complete_until, excluded.complete_until)""", (since,))
    return since


def sync_new(db, storage, client, today, max_new=MAX_NEW):
    """Synchronisation automatique. Le point de reprise n'avance que si tout a été traité."""
    since = next_since(db, today)
    report = sync(db, storage, client, since, today, max_new=max_new)
    if not report["deferred"] and not report["errors"]:
        db.run("update sync_state set complete_until=%s", (today,))
    return since, report


def sync(db, storage, client, since, until, issuer_ids=None, release=False, max_new=MAX_NEW):
    start = time.monotonic()
    report = {"seen": 0, "downloaded": 0, "queued": [], "unchanged": 0, "reserved": [], "withdrawn": [], "deferred": [],
              "rejected": [], "errors": []}
    issuers = db.rows("""select id, name from issuers
                         where monitored and (%s::int[] is null or id = any(%s)) order by id""",
                      (issuer_ids, issuer_ids))
    found = [(row["date"], issuer, category, row, url) for issuer in issuers for category in SECTIONS
             for row in discover(client, category, issuer["id"], since, until) for url in row["files"]]
    # Les plus anciennes d'abord : une publication reportée passe avant celles du lendemain.
    for _, issuer, category, row, url in sorted(found, key=lambda item: item[0]):
        report["seen"] += 1
        try:
            result = _handle_file(db, storage, client, issuer, category, row, url, release, report,
                                  full=len(report["queued"]) >= max_new)
        except Exception as error:                        # un fichier illisible ne bloque pas les autres
            missing = getattr(getattr(error, "response", None), "status_code", None) in (404, 410)
            result = "rejected" if missing or isinstance(error, ValueError) else "errors"
            print(f"  {url} : {type(error).__name__} {error}")
        if result == "unchanged":
            report["unchanged"] += 1
        else:
            report[result].append(row["title"])
    save_run(db, since, until, report, time.monotonic() - start)
    return report


def save_run(db, since, until, report, seconds):
    """Garde les mesures de la dernière exécution. discovered = queued + skipped + deferred + failed."""
    run = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "since": str(since), "until": str(until),
           "seconds": round(seconds, 1), "discovered": report["seen"], "downloaded": report["downloaded"],
           "queued": len(report["queued"]),
           "skipped": report["unchanged"] + len(report["reserved"]) + len(report["withdrawn"]),
           "deferred": len(report["deferred"]), "failed": len(report["rejected"]) + len(report["errors"])}
    db.run("insert into sync_state (last_run) values (%s) on conflict (id) do update set last_run=excluded.last_run",
           (Jsonb(run),))
    print("Mesures :", ", ".join(f"{name}={value}" for name, value in run.items()))


def _handle_file(db, storage, client, issuer, category, row, url, release, report, full):
    """Traite un fichier et renvoie son sort : le nom d'une rubrique du rapport."""
    known = db.row("""select d.id, d.reserved, d.withdrawn_at, d.publication_id, v.last_modified from documents d
                      join versions v on v.document_id = d.id
                      where d.id = %s or d.source_url = %s
                         or d.id in (select document_id from publication_documents where source_url = %s)
                      order by v.number desc limit 1""", (file_id(url), url, url))
    if known and known["withdrawn_at"]:
        return "withdrawn"
    if known and known["reserved"] and not release:
        return "reserved"
    if full:                                              # sans téléchargement : revu au passage suivant
        return "deferred"
    if known and known["reserved"]:                       # libération explicite (--release)
        release_document(db, known["id"])
        return "queued"

    data, modified = client.file(url, known["last_modified"] if known else None)
    if data is None:
        return "unchanged"
    report["downloaded"] += 1
    publication_id = known["publication_id"] if known else "pub-" + hashlib.sha1(url.encode()).hexdigest()[:16]
    publication = None if known else {
        "id": publication_id, "title": row["title"], "category": category, "url": row["url"],
        "published_at": row["date"][:10], "published_raw": row["date"],
        "issuers": [{"id": issuer["id"], "evidence": "site_filter"}]}
    if publication:
        with db.transaction() as conn:
            save_publication(conn, publication)
    saved = register_file(db, storage, {
        "id": known["id"] if known else file_id(url), "title": row["title"], "category": category,
        "issuer_id": issuer["id"], "publication_id": publication_id, "source_url": url, "origin": "ammc"},
        data, unquote(url.rsplit("/", 1)[-1]), last_modified=modified, queue=True)
    if publication_id:
        with db.transaction() as conn:
            link_publication(conn, publication_id, saved["document_id"], url)
    return "queued" if saved["result"] in ("new", "new_version") else "unchanged"


def main():
    from config import Settings, connect_database, connect_storage
    parser = argparse.ArgumentParser(description="Synchroniser avec ammc.ma")
    parser.add_argument("--since", type=date.fromisoformat, help="vide = reprendre où l'on s'est arrêté")
    parser.add_argument("--until", type=date.fromisoformat)
    parser.add_argument("--issuer", type=int, action="append")
    parser.add_argument("--release", action="store_true", help="indexer aussi les documents réservés trouvés")
    parser.add_argument("--max-new", type=int, default=MAX_NEW)
    args = parser.parse_args()
    settings = Settings.load()
    db, storage, client = connect_database(settings), connect_storage(settings), PoliteClient()
    since, until = args.since, args.until or date.today()
    try:
        if args.since or args.until or args.issuer or args.release:      # période choisie : point de reprise inchangé
            since = since or until - WINDOW
            report = sync(db, storage, client, since, until, args.issuer, args.release, args.max_new)
        else:
            since, report = sync_new(db, storage, client, until, args.max_new)
    finally:
        db.close()
    print(f"{report['seen']} fichier(s) vus du {since} au {until}, {report['unchanged']} inchangé(s)")
    labels = {"queued": "mis en file", "reserved": "réservés, non indexés", "withdrawn": "retirés, ignorés",
              "deferred": f"reportés (limite de {args.max_new})", "rejected": "introuvables ou refusés",
              "errors": "en erreur, à réessayer"}
    for key, label in labels.items():
        print(f"  {label} : {len(report[key])}", *report[key], sep="\n    - ")
    if report["errors"]:
        raise SystemExit("Synchronisation incomplète : elle reprendra au prochain passage")


if __name__ == "__main__":
    main()
