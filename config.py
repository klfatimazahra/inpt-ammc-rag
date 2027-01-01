"""Configuration commune au worker et à Streamlit. Les secrets ne sont pas dans Git."""
import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E5_MODEL = "intfloat/multilingual-e5-small"   # même tokenizer que E5-large (Pinecone)
DIM = 384


@dataclass(frozen=True)
class Settings:
    mode: str = "local"                  # local (Qdrant, dossier) ou cloud (Pinecone, Supabase)
    environment: str = "dev"             # dev (petit corpus, exercices) ou main (corpus complet)
    database_url: str = ""
    supabase_url: str = ""
    supabase_key: str = ""
    pinecone_key: str = ""
    pinecone_index: str = "ammc-v1"
    token_budget: int = 3_000_000        # embeddings par mois, dev + main
    groq_key: str = ""
    model: str = "openai/gpt-oss-20b"
    router_model: str = "qwen/qwen3.8-27b"
    github_token: str = ""
    github_repo: str = ""

    @classmethod
    def load(cls):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")       # n'écrase pas une variable déjà définie
        get = os.getenv
        settings = cls(
            mode=get("RAG_MODE", "local"), environment=get("AMMC_ENV", "dev"),
            database_url=get("DATABASE_URL", ""), supabase_url=get("SUPABASE_URL", ""),
            supabase_key=get("SUPABASE_SECRET_KEY", ""), pinecone_key=get("PINECONE_API_KEY", ""),
            pinecone_index=get("PINECONE_INDEX") or "ammc-v1",
            token_budget=int((get("TOKEN_BUDGET") or "").strip() or 3_000_000), groq_key=get("GROQ_API_KEY", ""),
            model=get("GROQ_MODEL") or "openai/gpt-oss-20b",
            router_model=get("ROUTER_MODEL") or "qwen/qwen3.8-27b",
            github_token=get("GH_WORKFLOW_TOKEN", ""),
            github_repo=get("GH_REPO", ""))
        if settings.mode not in ("local", "cloud"):
            raise ValueError("RAG_MODE doit être local ou cloud")
        return settings

    def for_environment(self, environment):
        return replace(self, environment=environment)


def connect_database(settings):
    from rag.database import Database
    return Database(settings.database_url, settings.environment)


def connect_storage(settings):
    from rag.storage import LocalStorage, SupabaseStorage
    if settings.mode == "local":
        return LocalStorage(ROOT / ".local" / "storage")
    return SupabaseStorage(settings.supabase_url, settings.supabase_key)


def connect_store(settings):
    from rag.store import PineconeStore, QdrantStore
    if settings.mode == "local":
        from qdrant_client import QdrantClient
        from rag.embeddings import LocalEncoder
        # Un dossier Qdrant n'accepte qu'un programme à la fois ; QDRANT_URL permet d'en lancer deux.
        url = os.getenv("QDRANT_URL")
        client = QdrantClient(url=url) if url else QdrantClient(path=str(ROOT / ".local" / "qdrant"))
        return QdrantStore(client, f"ammc_{settings.environment}", LocalEncoder())
    if not settings.pinecone_key:
        raise ValueError("Configurer PINECONE_API_KEY")
    from pinecone import Pinecone
    return PineconeStore(Pinecone(api_key=settings.pinecone_key), settings.pinecone_index,
                         f"ammc-{settings.environment}")
