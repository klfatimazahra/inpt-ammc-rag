"""Recherche dense (défaut), BM25 et hybride. Règle S5 : on ne renvoie QUE des versions actives.

Pinecone propose des candidats ; PostgreSQL décide lesquels sont visibles et fournit le texte,
la date et la page. Un vecteur d'une ancienne version, ou d'une version en cours d'indexation,
est donc ignoré même s'il est encore dans l'index."""
import re
from rag.tracing import observe, log_step
from rag.postprocess import is_financial_table_query, rerank_for_tables

MAX_CANDIDATES = 200


def tokenize(text):
    return re.findall(r"[\w./+-]+", text.lower())


def fuse_rankings(rankings, top_k, k=60):
    scores, payloads = {}, {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            i = hit["chunk_id"]
            payloads[i] = hit
            scores[i] = scores.get(i, 0) + 1 / (k + rank)
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [{**payloads[i], "score": scores[i]} for i in best]


def build_filters(issuers=None, categories=None, published_from=None, published_to=None, reporting_years=None):
    """Filtres au format commun à Pinecone et QdrantStore. Dates en entier : 20250106."""
    filters = {}
    if issuers:
        filters["issuer_id"] = {"$in": list(issuers)}
    if categories:
        filters["category"] = {"$in": list(categories)}
    if reporting_years:
        filters["reporting_year"] = {"$in": list(reporting_years)}
    period = {}
    if published_from:
        period["$gte"] = int(published_from.strftime("%Y%m%d"))
    if published_to:
        period["$lte"] = int(published_to.strftime("%Y%m%d"))
    if period:
        filters["published_on"] = period
    return filters


def matches(passage, filters):
    """Même filtre, appliqué en Python (pour BM25)."""
    published = passage["published_at"]
    values = {**passage, "document_id": passage["doc_id"],
              "published_on": int(published.strftime("%Y%m%d")) if published else None}
    for field, rule in (filters or {}).items():
        value = values.get(field)
        if value is None or ("$in" in rule and value not in rule["$in"]) \
                or value < rule.get("$gte", value) or value > rule.get("$lte", value):
            return False
    return True


def to_hit(passage, score):
    pages = passage["pages"]
    return {**passage, "score": score, "location": ("p. " if len(pages) == 1 else "pp. ") + ", ".join(map(str, pages))}


class Retriever:
    def __init__(self, db, store, reranker=None):
        self.db, self.store, self.reranker = db, store, reranker

    @observe("active_passages")
    def active_passages(self, chunk_ids):
        rows = self.db.rows("select * from active_passages where chunk_id = any(%s)", (list(chunk_ids),))
        log_step(metadata={"candidates": len(chunk_ids), "active": len(rows)})
        return {row["chunk_id"]: row for row in rows}

    @observe("dense_search", as_type="retriever")
    def search_dense(self, question, top_k=5, filters=None):
        candidates = max(top_k * 4, 24)
        while True:
            found = self.store.search(question, candidates, filters)
            active = self.active_passages([f["chunk_id"] for f in found])
            hits = [to_hit(active[f["chunk_id"]], f["score"]) for f in found if f["chunk_id"] in active]
            # Trop de vecteurs inactifs dans les candidats : on élargit, sinon c'est fini.
            if len(hits) >= top_k or len(found) < candidates or candidates >= MAX_CANDIDATES:
                log_step(metadata={"requested": candidates, "found": len(found), "active": len(hits)})
                return hits[:top_k]
            candidates = min(5 * candidates, MAX_CANDIDATES)

    def keyword_fallback(self, question, filters=None, limit=24):
        """Fail-soft lexical lookup for statement headings missed by vector search."""
        terms = [term for term in tokenize(question) if len(term) >= 3]
        if not terms:
            return []
        clauses, params = [], []
        for term in terms[:8]:
            pattern = f"%{term}%"
            clauses.append("(text ilike %s or title ilike %s or coalesce(issuer, '') ilike %s)")
            params.extend([pattern, pattern, pattern])
        scope = []
        for field, column in (("issuer_id", "issuer_id"), ("category", "category"),
                              ("reporting_year", "reporting_year"), ("document_id", "doc_id")):
            rule = (filters or {}).get(field)
            if rule and "$in" in rule:
                scope.append(f"{column} = any(%s)")
                params.append(list(rule["$in"]))
        sql = "select * from active_passages where (" + " or ".join(clauses) + ")"
        if scope:
            sql += " and " + " and ".join(scope)
        sql += " limit %s"
        params.append(limit)
        try:
            rows = self.db.rows(sql, params)
            return [to_hit(row, 0.15) for row in rows if matches(row, filters)]
        except Exception as error:
            log_step(level="WARNING", status_message=f"lexical table fallback unavailable: {type(error).__name__}")
            return []

    # Trois étapes séparées pour mesurer dans Langfuse où part le temps.
    @observe("bm25_load")
    def bm25_load(self, filters):
        rows = self.db.rows("select * from active_passages")
        passages = [p for p in rows if matches(p, filters)]
        log_step(metadata={"loaded": len(rows), "kept": len(passages)})
        return passages

    @observe("bm25_build")
    def bm25_build(self, passages):
        from rank_bm25 import BM25Okapi
        return BM25Okapi([tokenize(f"{p['title']} {p['issuer'] or ''} {p['text']}") for p in passages])

    @observe("bm25_score")
    def bm25_score(self, bm25, question):
        return bm25.get_scores(tokenize(question))

    @observe("bm25_search", as_type="retriever")
    def search_bm25(self, question, top_k=5, filters=None):
        """Limite connue : relit tout le corpus et reconstruit l'index à CHAQUE question.
        Réservé au petit corpus. Lu dans PostgreSQL, donc sans consommer de lecture Pinecone."""
        passages = self.bm25_load(filters)
        if not passages:
            return []
        scores = self.bm25_score(self.bm25_build(passages), question)
        best = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [to_hit(passages[i], float(scores[i])) for i in best if scores[i] > 0]

    def search_hybrid(self, question, top_k=5, filters=None):
        pool = max(3 * top_k, 12)
        return fuse_rankings([self.search_dense(question, pool, filters),
                              self.search_bm25(question, pool, filters)], top_k)

    @observe("retrieve", as_type="retriever")
    def retrieve(self, question, top_k=5, mode="dense", filters=None, rerank=False, candidates=20):
        methods = {"dense": self.search_dense, "bm25": self.search_bm25, "hybrid": self.search_hybrid}
        pool = max(top_k * 4, 24) if is_financial_table_query(question) else candidates
        if rerank and self.reranker:
            hits = self.reranker.rerank(question, methods[mode](question, pool, filters), top_k)
        else:
            hits = methods[mode](question, pool, filters)
        if is_financial_table_query(question):
            hits = hits + self.keyword_fallback(question, filters, pool)
        hits = rerank_for_tables(question, hits, top_k)
        log_step(input={"question": question, "mode": mode, "top_k": top_k, "filters": filters, "rerank": rerank},
                 output=[{"doc": h["doc_id"], "location": h["location"], "score": round(h["score"], 4),
                          "extrait": h["text"][:200]} for h in hits])
        return hits
