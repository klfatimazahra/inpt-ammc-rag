"""Le texte extrait est-il exploitable ? Sinon la page est marquée, jamais ignorée en silence."""
import unicodedata

MIN_CHARACTERS = 50


def page_quality(text):
    """« ok », « empty » (scan, image) ou « garbled » (police mal encodée : la page s'affiche
    correctement mais l'extraction renvoie des caractères de contrôle)."""
    visible = [c for c in text if not c.isspace()]
    unreadable = sum(unicodedata.category(c) in ("Cc", "Co", "Cn") or c == "\ufffd" for c in visible)
    if visible and unreadable / len(visible) > 0.10:
        return "garbled"
    return "ok" if len(visible) >= MIN_CHARACTERS else "empty"
