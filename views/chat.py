"""Page Assistant : filtres, conversation, sources."""
import uuid
from datetime import date
import streamlit as st
import ui
from rag import tracing
from rag.conversation import rag_turn
from rag.generation import STAGES
from rag.retrieval import build_filters

VERSION = "AMMC v1"
EXAMPLES = ["Quel est le montant des investissements annoncés par Akdital ?",
            "Où en est la cession de la mine d'Oumejrane par Managem ?",
            "Quels franchissements de seuil concernent Label'Vie ?"]

settings = ui.load_settings()
db = ui.database(settings)
try:
    retriever, llm, router_llm = ui.assistant(settings)
except Exception as error:
    st.error(f"Assistant indisponible : {ui.explain(error)}")
    st.stop()

if "turns" not in st.session_state:
    st.session_state.history = []        # ce que voit le LLM
    st.session_state.turns = []          # ce qu'affiche la page
    st.session_state.session_id = uuid.uuid4().hex

companies = ui.company_names(db)
category_names = ui.category_names(db)
with st.sidebar:
    st.subheader("Filtres")
    chosen = st.multiselect("Sociétés", list(companies), format_func=companies.get, placeholder="Toutes")
    categories = st.multiselect("Types de document", list(category_names), format_func=category_names.get,
                                placeholder="Tous")
    period = st.date_input("Publié entre", value=(), min_value=date(2005, 1, 1), max_value=date.today(),
                           format="DD/MM/YYYY", help="Les états financiers n'ont pas de date de publication "
                                                     "sur le site : utiliser l'exercice.")
    years = st.multiselect("Exercice", [r["y"] for r in db.rows(
        "select distinct reporting_year as y from publications where reporting_year is not null order by y desc")],
        placeholder="Tous")
    with st.expander("Réglages de recherche"):
        mode = "dense"
        if settings.environment == "dev":    # BM25 relit tout le corpus à chaque question
            mode = st.radio("Méthode", ["dense", "bm25", "hybrid"], horizontal=True,
                            format_func={"dense": "Dense", "bm25": "BM25", "hybrid": "Hybride"}.get)
        top_k = st.slider("Nombre de passages", 1, 10, 6)
        rerank = st.toggle("Reranking", value=False, disabled=retriever.reranker is None)
        use_router = st.toggle("Routeur de questions", value=True)
    if st.button("Nouvelle conversation", icon=":material/add_comment:", use_container_width=True):
        for key in ("turns", "history"):
            st.session_state.pop(key)
        st.rerun()

published_from = period[0] if period else None
published_to = period[1] if len(period) == 2 else None
filters = build_filters(chosen, categories, published_from, published_to, years)
active = db.row("select count(*) as n from documents where current_version_id is not null")["n"]
ui.hero("Assistant sociétés cotées", "Publications AMMC · Bourse de Casablanca",
        [ui.ENVIRONMENTS[settings.environment], f"{active} documents actifs"] + (["Filtres actifs"] if filters else []))


def source_line(hit):
    parts = [category_names.get(hit["category"], "Document"), hit["location"]]
    if hit["published_at"]:
        parts.append(f"publié le {hit['published_at']:%d/%m/%Y}")
    if hit["reporting_year"]:
        parts.append(f"exercice {hit['reporting_year']}")
    if hit["event_stage"]:
        parts.append(STAGES[hit["event_stage"]])
    return " · ".join(parts)


def show_answer(turn, result):
    st.markdown((result["answer"] or "_Réponse vide du modèle._").replace("$", r"\$"))
    hits, cited = result["hits"], result["cited"]
    if result["invalid_citations"]:
        st.warning(f"Citations sans passage correspondant : {result['invalid_citations']}", icon=":material/warning:")
    if result["unsupported"]:
        st.warning("Réponse sans citation : à vérifier dans les passages.", icon=":material/warning:")
    if cited:
        sources = {}                     # un document = une ligne, même cité plusieurs fois
        for n in cited:
            sources.setdefault((hits[n - 1]["doc_id"], hits[n - 1]["location"]), []).append(n)
        with st.container(border=True):
            for numbers in sources.values():
                hit = hits[numbers[0] - 1]
                url = hit["source_url"] or ""
                title = f"[{hit['title']}]({url}#page={hit['pages'][0]})" if url.startswith("https://") else hit["title"]
                label = "".join(f"[{n}]" for n in numbers)
                st.markdown(f"**{label}** {title}  \n:gray[{hit['issuer'] or 'AMMC'} · {source_line(hit)}]")
    if hits:
        with st.expander(f"Passages retrouvés ({len(hits)})", icon=":material/search:"):
            st.caption(f"Question recherchée : {result['standalone']}")
            for i, hit in enumerate(hits, 1):
                st.markdown(f"**[{i}] {hit['title']}**" + (" :green-badge[cité]" if i in cited else ""))
                st.caption(f"{source_line(hit)} · version {hit['version']} · score {hit['score']:.3f}")
                st.text_area("Passage", hit["text"], height=120, disabled=True, key=f"p_{turn}_{i}",
                             label_visibility="collapsed")
            timing = result["diagnostics"]
            st.caption(f"Route : {result['route']} · recherche {timing['retrieval_ms']} ms · "
                       f"génération {timing['generation_ms']} ms")
            if result["trace_url"]:
                st.caption(f"[Trace Langfuse]({result['trace_url']})")


for turn, (question, result) in enumerate(st.session_state.turns):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        show_answer(turn, result)

question = st.chat_input("Posez une question sur une société cotée…", max_chars=1500)
examples = st.empty()
if not st.session_state.turns and not question:
    with examples.container():
        st.markdown("##### Exemples de questions")
        for example in EXAMPLES:
            if st.button(example, icon=":material/arrow_forward:", use_container_width=True):
                question = example

if question:
    examples.empty()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche et rédaction…"), \
                    tracing.conversation(st.session_state.session_id, version=VERSION, tags=[settings.environment]):
                result = rag_turn(question, st.session_state.history, retriever, llm, top_k, mode, filters,
                                  router_llm=router_llm, use_router=use_router, rerank=rerank)
        except Exception as error:
            st.error(f"La requête a échoué ({type(error).__name__}). Vérifier la connexion et les quotas.")
            st.stop()
        show_answer(len(st.session_state.turns), result)
    st.session_state.history = result["history"]
    st.session_state.turns.append((question, result))
