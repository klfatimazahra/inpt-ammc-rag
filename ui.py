"""Éléments partagés par les pages : connexions (créées une seule fois), bandeau, libellés."""
import html
import streamlit as st
from config import Settings, connect_database, connect_storage, connect_store
from rag.catalogue import name_key
from rag.generation import LLM
from rag.rerank import PineconeReranker
from rag.retrieval import Retriever

CATEGORIES = {"communique_emetteur": "Communiqué", "etats_financiers": "États financiers",
              "franchissement_seuil": "Franchissement de seuil", "communique_ammc": "Décision AMMC",
              "operation_financiere": "Opération financière", "guide": "Guide",
              "document_enregistre": "Document enregistré", "reglementation": "Réglementation", "autre": "Autre"}
STATUSES = {"stored": ":gray-badge[stocké]", "queued": ":blue-badge[en attente]",
            "processing": ":orange-badge[en cours]", "indexed": ":green-badge[indexé]",
            "needs_ocr": ":violet-badge[OCR requis]", "failed": ":red-badge[échec]",
            "superseded": ":gray-badge[remplacé]", "withdrawn": ":gray-badge[retiré]"}
ENVIRONMENTS = {"main": "Complet", "dev": "Démonstration"}


def load_settings():
    """Réglages, avec le corpus choisi dans la barre latérale."""
    try:
        st.secrets.to_dict()             # copie les Secrets Streamlit dans l'environnement
    except FileNotFoundError:
        pass
    settings = Settings.load()
    return settings.for_environment(st.session_state.get("environment", settings.environment))


@st.cache_resource(show_spinner="Connexion à la base…", max_entries=2)
def database(settings):
    db = connect_database(settings)
    db.row("select 1 from documents limit 1")
    return db


@st.cache_resource(show_spinner=False, max_entries=2)
def storage(settings):
    return connect_storage(settings)


@st.cache_resource(show_spinner="Connexion à l'index…", max_entries=2)
def assistant(settings):
    reranker = PineconeReranker(settings.pinecone_key) if settings.pinecone_key else None
    return (Retriever(database(settings), connect_store(settings), reranker),
            LLM(settings.groq_key, settings.model), LLM(settings.groq_key, settings.router_model))


def explain(error):
    """Nos ValueError sont lisibles et sans secret ; les autres erreurs restent génériques."""
    return str(error) if isinstance(error, ValueError) else type(error).__name__


def hero(title, subtitle, tags=()):
    spans = "".join(f"<span>{html.escape(str(t))}</span>" for t in tags)
    st.markdown(f'<div class="hero"><div class="hero-title">{html.escape(title)}</div>'
                f'<div class="hero-sub">{html.escape(subtitle)}</div>'
                f'<div class="hero-tags">{spans}</div></div>', unsafe_allow_html=True)


def company_names(db, aliases=False, monitored_only=False):
    """{id: nom}. Avec aliases=True, « Attijariwafa bank (AWB) » : la liste se cherche aussi par autre nom."""
    rows = db.rows("select id, name, aliases from issuers where monitored or not %s order by lower(name)", (monitored_only,))
    return {r["id"]: r["name"] + (f" ({', '.join(r['aliases'])})" if aliases and r["aliases"] else "") for r in rows}


def category_names(db):
    """{valeur en base: libellé} : les types standard, puis ceux ajoutés à la main (valeur = libellé)."""
    used = db.rows("select distinct category from documents where category is not null order by category")
    return CATEGORIES | {r["category"]: r["category"] for r in used if r["category"] not in CATEGORIES}


def find_category(db, label):
    """Type existant qui porte ce nom, sinon le nouveau libellé tel quel."""
    label = " ".join(label.split())
    return next((value for value, known in category_names(db).items() if name_key(known) == name_key(label)), label)
