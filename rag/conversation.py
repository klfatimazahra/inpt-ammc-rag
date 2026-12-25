"""Orchestration d'un tour ; l'historique appartient à l'appelant, pas au modèle.

V1 : reformuler (si historique) → chercher → générer.
V2 : router → (chitchat : le LLM répond sans chercher) ou (clarify : demander une précision) ou (chercher → filtrer → générer → vérifier les citations).
"""
from time import perf_counter
from rag.generation import chat_answer, rag_answer, ABSTAIN
from rag.router import route_message
from rag.citations import check_citations, is_abstention
from rag.tracing import observe, log_step, current_trace_url

SYSTEM_REWRITE = """Reformule la dernière question en une question autonome pour une recherche documentaire.
Résous les références implicites à partir de l'historique, sans inventer de faits.
Si c'est un nouveau sujet ou une question déjà autonome, conserve-la.
Retourne seulement la question, sans y répondre."""


def rewrite_question(question, history, llm):
    """Comportement V1, conservé pour comparer (routeur désactivé)."""
    if not history:
        return question, {}
    messages = [{"role": "system", "content": SYSTEM_REWRITE}] + history[-6:] + [
        {"role": "user", "content": question}]
    text, usage = llm.ask_llm(messages, max_tokens=512, temperature=0)
    return text.strip('"').strip() or question, usage


@observe("rag_turn")
def rag_turn(question, history, retriever, llm, top_k=5, mode="dense", filters=None,
             rewrite=True, router_llm=None, use_router=False, rerank=False):
    start = perf_counter()
    log_step(input={"question": question, "history": history, "mode": mode, "top_k": top_k,
                    "router": use_router, "rerank": rerank})
    if use_router:
        decision = route_message(question, history, router_llm or llm)
    else:
        query, usage = rewrite_question(question, history, llm) if rewrite else (question, {})
        decision = {"route": "question", "query": query, "source": "v1", "usage": usage}
    after_route = perf_counter()

    hits, answer_usage, cited, invalid = [], {}, [], []
    after_search = after_route
    if decision["route"] == "chitchat":
        try:
            answer, answer_usage = chat_answer(question, history, llm)
        except Exception as error:                       # quota, réseau… : réponse de secours
            log_step(level="WARNING", status_message=f"conversation indisponible : {type(error).__name__}")
            answer = ""
        answer = answer or decision["reply"]
    elif decision["route"] == "clarify":
        answer = decision["reply"]                       # déjà rédigée par le routeur
    else:
        hits = retriever.retrieve(decision["query"], top_k, mode, filters, rerank=rerank)
        after_search = perf_counter()
        answer, answer_usage = rag_answer(decision["query"], hits, llm)
        cited, invalid = check_citations(answer, len(hits))
    end = perf_counter()

    searched = decision["route"] in ("question", "followup")
    abstained = searched and not cited and is_abstention(answer)
    unsupported = searched and not abstained and not cited     # réponse sans aucune source valide
    log_step(output={"answer": answer, "route": decision["route"], "query": decision["query"],
                     "cited": cited, "invalid_citations": invalid, "abstained": abstained,
                     "unsupported": unsupported})
    if invalid:
        log_step(level="WARNING", status_message=f"citations invalides : {invalid}")
    new_history = history + [{"role": "user", "content": question},
                             {"role": "assistant", "content": answer}]
    return {"answer": answer, "hits": hits, "standalone": decision["query"] or question,
            "route": decision["route"], "cited": cited, "invalid_citations": invalid,
            "abstained": abstained, "unsupported": unsupported, "history": new_history[-6:],
            "trace_url": current_trace_url(),
            "diagnostics": {"route": decision["route"], "route_source": decision["source"],
                            "top_score": hits[0].get("score") if hits else None,
                            "rewrite_ms": round(1000 * (after_route - start)),
                            "retrieval_ms": round(1000 * (after_search - after_route)),
                            "generation_ms": round(1000 * (end - after_search)),
                            "rewrite_usage": decision["usage"], "answer_usage": answer_usage}}
