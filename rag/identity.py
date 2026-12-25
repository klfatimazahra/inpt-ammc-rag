"""Identité : comment savoir que deux fichiers, ou deux textes, sont les mêmes ?"""
import hashlib
import unicodedata


def file_hash(data):
    """Mêmes octets = même empreinte."""
    return hashlib.sha256(data).hexdigest()


def text_hash(text):
    """Même texte = même empreinte, quels que soient les espaces et les retours à la ligne."""
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def chunk_id(document_id, text):
    """Ni numéro ni page dans l'identifiant : un texte qui change de page garde son vecteur.
    Les pages sont dans la table chunk_locations."""
    return f"{document_id}:{text_hash(text)}"


def compare_chunks(old_ids, new_ids):
    """Différence entre deux versions d'un document."""
    old, new = set(old_ids), set(new_ids)
    return {"new": new - old, "kept": new & old, "removed": old - new}


def missing_chunks(version_ids, indexed_ids):
    """Chunks à envoyer à Pinecone : ceux qui n'y sont pas encore (ordre conservé, sans doublon)."""
    indexed = set(indexed_ids)
    return [i for i in dict.fromkeys(version_ids) if i not in indexed]


def chunks_to_delete(indexed_ids, active_ids):
    """Vecteurs présents dans Pinecone mais absents de la version courante."""
    return sorted(set(indexed_ids) - set(active_ids))
