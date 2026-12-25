"""Import initial du corpus : archive ZIP → Supabase → file d'attente. Relançable sans risque.

    python -m rag.bootstrap --zip data/corpus.zip
    python -m rag.bootstrap --url "$DATASET_URL" --sha256 "$DATASET_SHA256"   (Google Drive)
    python -m rag.bootstrap --manifest data/manifest.json                    (depuis ammc.ma)

L'archive contient manifest.json (émetteurs, publications, documents) et files/."""
import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path
from psycopg.types.json import Jsonb
from rag.catalogue import link_publication, queue_waiting, register_file, save_publication


def download_archive(url, target):
    if "drive.google.com" in url:
        import gdown                      # gère la page de confirmation des gros fichiers
        if not gdown.download(url, str(target), quiet=True):
            raise SystemExit("Google Drive refuse le téléchargement (partage ou quota)")
    else:
        import httpx
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response, open(target, "wb") as out:
            response.raise_for_status()
            for block in response.iter_bytes():
                out.write(block)


def check_archive(path, expected):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    if expected and digest.hexdigest() != expected.strip().lower():
        raise SystemExit("Archive corrompue ou incorrecte : SHA-256 différent")


def import_dataset(db, storage, manifest, read_file):
    """read_file(document) renvoie les octets. En dev, seuls les documents marqués « dev » sont importés."""
    documents = [d for d in manifest["documents"] if db.environment == "main" or d["dev"]]
    linked = {link["publication_id"] for d in documents for link in d["links"]}
    with db.transaction() as conn:
        for issuer in manifest["issuers"]:
            conn.execute("""insert into issuers values (%s, %s, %s, %s, %s)
                            on conflict (id) do update set profile=excluded.profile, fetched_at=excluded.fetched_at""",
                         (issuer["id"], issuer["name"], issuer["sector"], Jsonb(issuer["profile"]), issuer["fetched_at"]))
        for publication in manifest["publications"]:
            if publication["id"] in linked:
                save_publication(conn, publication)

    known = {r["sha256"] for r in db.rows("select sha256 from versions")}
    for number, doc in enumerate(documents, 1):
        if doc["sha256"] not in known:    # reprise : on n'envoie que ce qui manque
            data = read_file(doc)
            if hashlib.sha256(data).hexdigest() != doc["sha256"]:
                raise SystemExit(f"Fichier différent du manifeste : {doc['file']}")
            register_file(db, storage, {k: doc[k] for k in ("id", "title", "category", "issuer_id", "publication_id",
                                                             "source_url", "reserved")} | {"origin": "dataset"},
                          data, Path(doc["file"]).name, doc["acquired_at"], doc["last_modified"])
        if number % 25 == 0 or number == len(documents):
            print(f"{number}/{len(documents)} documents")
    with db.transaction() as conn:
        for doc in documents:
            for link in doc["links"]:
                link_publication(conn, link["publication_id"], doc["id"], link["source_url"], link["role"])
    return len(documents)


def main():
    from config import Settings, connect_database, connect_storage
    parser = argparse.ArgumentParser(description="Importer le corpus AMMC")
    parser.add_argument("--zip")
    parser.add_argument("--url")
    parser.add_argument("--sha256", default="")
    parser.add_argument("--manifest")
    args = parser.parse_args()
    settings = Settings.load()
    db, storage = connect_database(settings), connect_storage(settings)
    db.install()
    if settings.mode == "cloud":
        storage.create_bucket()
    try:
        with tempfile.TemporaryDirectory() as folder:
            if args.manifest:
                from rag.ammc import PoliteClient
                client = PoliteClient()
                manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
                import_dataset(db, storage, manifest, lambda doc: client.file(doc["source_url"])[0])
            else:
                archive = Path(args.zip) if args.zip else Path(folder) / "corpus.zip"
                if not args.zip:
                    if not args.url:
                        raise SystemExit("Préciser --zip, --url ou --manifest")
                    download_archive(args.url, archive)
                check_archive(archive, args.sha256)
                with zipfile.ZipFile(archive) as content:
                    manifest = json.loads(content.read("manifest.json"))
                    import_dataset(db, storage, manifest, lambda doc: content.read(doc["file"]))
        print(queue_waiting(db), "document(s) mis en file")
    finally:
        db.close()


if __name__ == "__main__":
    main()
