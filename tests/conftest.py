"""Outils communs. Les tests de base de données utilisent un vrai PostgreSQL :
docker run -d -e POSTGRES_PASSWORD=test -p 127.0.0.1:55432:5432 postgres:17"""
import os
import re
import pymupdf
import pytest
from qdrant_client import QdrantClient
from rag import catalogue
from rag.database import Database
from rag.storage import LocalStorage
from rag.store import QdrantStore
from rag.worker import Worker

# Les tests ne doivent rien envoyer à Langfuse, même si .env contient des clés.
os.environ["LANGFUSE_PUBLIC_KEY"] = os.environ["LANGFUSE_SECRET_KEY"] = ""

URL = os.getenv("TEST_DATABASE_URL", "postgresql://postgres:test@127.0.0.1:55432/postgres")


class FakeTokenizer:
    """Un mot = un token : pas de modèle à télécharger."""
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

    def encode(self, text):
        return text.split()


class FakeEncoder:
    """Vecteur = présence de quelques mots."""
    WORDS = ["dividende", "acquisition", "clinique", "mine"]

    def query(self, text):
        return [1.0 if w in text.lower() else 0.01 for w in self.WORDS] + [0.0] * 380

    def passages(self, texts):
        return [self.query(t) for t in texts]


def make_pdf(*pages):
    document = pymupdf.open()
    for text in pages:
        document.new_page().insert_textbox((50, 50, 550, 800), text)
    return document.tobytes()


def page(topic):
    return f"Cette page parle de {topic} et contient assez de texte pour être jugée exploitable par le contrôle."


@pytest.fixture
def db():
    try:
        database = Database(URL, "dev")
        database.pool.wait(timeout=5)
    except Exception:
        if os.getenv("CI"):
            raise                       # dans la CI, PostgreSQL est obligatoire
        pytest.skip("PostgreSQL de test absent")
    database.run("drop schema if exists dev cascade")
    database.run("drop table if exists public.embedding_usage")
    database.install()
    database.run("insert into issuers (id, name) values (1, 'Managem'), (2, 'Akdital')")
    yield database
    database.close()


@pytest.fixture
def setup(db, tmp_path):
    """Base, fichiers, index vectoriel et worker : toute la chaîne, sans réseau."""
    store = QdrantStore(QdrantClient(":memory:"), "test", FakeEncoder())
    store.create()
    storage = LocalStorage(tmp_path)
    worker = Worker(db, storage, store, FakeTokenizer(), token_budget=100_000, sleep=lambda s: None)
    return db, storage, store, worker


def add(db, storage, document_id, data, queue=True, **fields):
    saved = catalogue.register_file(db, storage, {"id": document_id, "title": document_id, "issuer_id": 1,
                                                  "origin": "upload", **fields}, data, "test.pdf")
    if queue and saved["result"] in ("new", "new_version"):
        catalogue.queue_version(db, saved["version_id"])
    return saved
