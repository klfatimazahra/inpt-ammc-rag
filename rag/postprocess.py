"""Small, dependency-free post-processing helpers shared by retrieval and the agent."""
import re
import unicodedata


FINANCIAL_HEADINGS = (
    "bilan actif", "bilan passif", "total actif", "total passif", "cpc",
    "compte de produits et charges", "compte de resultat", "tableau de flux de tresorerie",
    "tableau de variation des capitaux propres", "etats financiers",
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", text).strip()


def collapse_spaces(text: str) -> str:
    """Collapse flat extraction padding without changing Markdown table lines."""
    lines = []
    for line in str(text).splitlines():
        if line.strip().startswith("|") and line.strip().endswith("|"):
            lines.append(line)
        else:
            lines.append(re.sub(r"\s+", " ", line).strip())
    return "\n".join(lines).strip()


def is_financial_table_query(query: str) -> bool:
    normalized = normalize(query)
    return "table" in normalized or "bilan" in normalized or any(heading in normalized for heading in FINANCIAL_HEADINGS)


def rerank_for_tables(query, candidates, top_k, max_per_page=1):
    """Deduplicate and prioritize statement headings/tables while preserving fallback candidates."""
    target = is_financial_table_query(query)
    query_norm = normalize(query)
    seen = set()
    scored = []
    for position, candidate in enumerate(candidates):
        text = candidate.get("text", "")
        key = candidate.get("chunk_id") or (candidate.get("doc_id"), tuple(candidate.get("pages", [])), normalize(text))
        if key in seen:
            continue
        seen.add(key)
        normalized = normalize(text)
        score = float(candidate.get("score", 0))
        if target:
            if "|" in text:
                score += 2.0
            if any(heading in normalized for heading in FINANCIAL_HEADINGS):
                score += 5.0
            if any(word in normalized for word in query_norm.split() if len(word) > 3):
                score += 0.25
        scored.append((score, -position, candidate))
    scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
    selected, overflow, counts = [], [], {}
    for _, _, candidate in scored:
        pages = candidate.get("pages") or [candidate.get("page")]
        page_key = (candidate.get("doc_id") or candidate.get("document_id"), pages[0])
        if target and counts.get(page_key, 0) >= max_per_page:
            overflow.append(candidate)
            continue
        selected.append(candidate)
        counts[page_key] = counts.get(page_key, 0) + 1
        if len(selected) >= top_k:
            break
    if len(selected) < top_k:
        selected.extend(overflow[:top_k - len(selected)])
    return selected[:top_k]
