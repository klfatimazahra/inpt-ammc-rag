"""Formateur uniquement : construit data/corpus.zip à partir de l'archive AMMC (lecture seule).

    python tools/build_dataset.py ../ammc-study ../ammc-acquisition

Le ZIP contient des documents AMMC : ne pas le publier sans autorisation de redistribution."""
import csv
import hashlib
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

COMPANIES = {2734: "Attijariwafa bank", 2796: "Managem", 2783: "Label'Vie", 34717: "Aradei Capital",
             46446: "Akdital", 44356: "TGCC", 2779: "HPS"}
# Documents gardés pour les exercices : importés, jamais indexés automatiquement.
RESERVED = ("d0a7264", "c55a514", "af09e16", "a5ccb12", "ed55fb4", "061c524", "bb4ee46", "f2cf1d4",
            "027442d", "3bd7aad", "79f9310", "2fb1c2e")


def main(study, acquisition):
    db = sqlite3.connect(f"file:{study / 'snapshot.sqlite'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    issuers = [{"id": i, "name": name, "profile": json.loads(row["profile"] or "{}"), "fetched_at": row["fetched_at"]}
               for i, name in COMPANIES.items()
               for row in db.execute("select profile, fetched_at from issuers where id=?", (i,))]
    for issuer in issuers:
        issuer["sector"] = issuer["profile"].get("Secteur d'activité")

    with open(study / "student_corpus.csv", encoding="utf-8") as file:
        selection = list(csv.DictReader(file))
    documents, publications, sources = [], {}, {}
    for row in selection:
        sha = row["sha256"]
        stored = db.execute("select * from versions where sha256=? and valid=1 and duplicate_of is null", (sha,)).fetchone()
        path = next(p for p in (acquisition / stored["path"], acquisition / "dataset" / stored["path"]) if p.exists())
        links = db.execute("""select pd.publication_id, pd.role, d.url from publication_documents pd
                              join documents d on d.id = pd.document_id
                              where pd.document_id in (select document_id from versions where sha256=? and valid=1)
                                and pd.removed_at is null order by pd.publication_id, d.url""", (sha,)).fetchall()
        found = [dict(p) for p in db.execute(
            f"select * from publications where id in ({','.join('?' * len(links))})", [x["publication_id"] for x in links])]
        for publication in found:
            publications[publication["id"]] = publication
        # Publication principale : celle du titre retenu, puis hors récapitulatif, puis la plus ancienne.
        main_pub = min(found, key=lambda p: (p["title"] != row["title"], p["is_digest"], p["published_at"] or "9"))
        linked = {r["issuer_id"] for r in db.execute(
            "select issuer_id from publication_issuers where publication_id=?", (main_pub["id"],))} & set(COMPANIES)
        issuer = next((i for i, name in COMPANIES.items() if row["company"].upper() == name.upper()
                       or row["company"].upper().split()[0].replace("'", "")[:5] == name.upper().replace("'", "")[:5]), None)
        if row["company"] and issuer is None:
            print("société non reconnue :", row["company"])
        if issuer and linked and issuer not in linked:
            print("à vérifier :", row["title"], linked)
        name = f"files/{issuer or 'ammc'}/{sha[:12]}.pdf"
        sources[name] = path
        documents.append({
            "id": stored["document_id"], "title": row["title"], "category": row["category"], "issuer_id": issuer,
            "publication_id": main_pub["id"], "source_url": row["url"], "sha256": sha, "file": name,
            "acquired_at": stored["fetched_at"], "last_modified": stored["last_modified"],
            "reserved": sha.startswith(RESERVED), "dev": row["dev"] in ("1", "True", "true"),
            "links": [{"publication_id": x["publication_id"], "source_url": x["url"], "role": x["role"]} for x in links]})

    exported = []
    for publication in publications.values():
        fields = {k: publication[k] for k in ("id", "title", "category", "url", "published_at", "published_raw",
                                              "reporting_year", "reporting_type", "event_date")}
        exported.append({**fields, "is_digest": bool(publication["is_digest"]), "first_seen_at": publication["first_seen"],
                         "issuers": [{"id": r["issuer_id"], "evidence": r["evidence"]} for r in db.execute(
                             "select * from publication_issuers where publication_id=?", (publication["id"],))
                             if r["issuer_id"] in COMPANIES]})
    manifest = {"issuers": issuers, "publications": exported, "documents": documents}

    data = Path(__file__).resolve().parent.parent / "data"
    data.mkdir(exist_ok=True)
    text = json.dumps(manifest, ensure_ascii=False, indent=1)
    (data / "manifest.json").write_text(text, encoding="utf-8")
    with zipfile.ZipFile(data / "corpus.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", text)
        for name, path in sources.items():
            archive.write(path, name)
    digest = hashlib.sha256((data / "corpus.zip").read_bytes()).hexdigest()
    (data / "corpus.sha256").write_text(digest + "\n")
    print(len(documents), "documents,", sum(d["reserved"] for d in documents), "réservés,",
          sum(d["dev"] for d in documents), "en dev,", len(exported), "publications,",
          sum(len(d["links"]) for d in documents), "liens")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
