"""Métriques de retrieval. Une preuve = (doc_id, phrase exacte) : elle survit au re-chunking,
contrairement à un chunk_id positionnel."""
import re


def normalize(text):
    return re.sub(r"\s+", " ", text).lower()


def matches(hit, evidence):
    """Vrai si le passage retrouvé contient la preuve attendue."""
    return hit["doc_id"] == evidence["doc_id"] and normalize(evidence["contains"]) in normalize(hit["text"])


def recall_at_k(hits, evidences, k):
    """Part des preuves attendues présentes dans les k premiers passages (0 à 1)."""
    if not evidences:
        return None
    found = [e for e in evidences if any(matches(h, e) for h in hits[:k])]
    return len(found) / len(evidences)


def reciprocal_rank(hits, evidences):
    """1/rang du premier passage pertinent, 0 si aucun. Moyenné sur le jeu = MRR."""
    for rank, hit in enumerate(hits, 1):
        if any(matches(hit, e) for e in evidences):
            return 1 / rank
    return 0.0


def first_relevant_rank(hits, evidences):
    rr = reciprocal_rank(hits, evidences)
    return round(1 / rr) if rr else None
