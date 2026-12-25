"""Citations : ce que le modèle a réellement cité, et ce qui ne peut pas l'être.

Retrouvé ≠ cité. On récupère 5 passages, le modèle en utilise souvent 1 ou 2 :
l'interface ne doit afficher comme « sources » que les passages cités, et signaler
les numéros qui ne correspondent à aucun passage (ex. [7] alors qu'il n'y en a que 5).
"""
import re

# V2 impose une phrase exacte (generation.ABSTAIN) ; les autres formules couvrent les refus « libres »
# de V1. Moralité : un refus en texte libre est difficile à détecter, d'où la phrase imposée.
ABSTENTION = re.compile(r"absente? du corpus|ne dispose pas de cette information|aucune (information|mention)|"
                        r"ne figure pas|je ne (peux|trouve) pas|pas (d'information|trouvé|mentionné)|"
                        r"pas présente? dans les extraits|ne contiennent aucun",
                        re.IGNORECASE)


def cited_numbers(answer):
    """Tous les numéros entre crochets : "[1]", "[1, 3]", "[2][4]" → [1, 2, 3, 4] (triés, sans doublon).
    Certains modèles (gpt-oss-120b) écrivent 【4】 au lieu de [4] : on accepte les deux."""
    numbers = set()
    for group in re.findall(r"[\[【]([\d,\s]+)[\]】]", answer or ""):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(numbers)


def check_citations(answer, n_passages):
    """Sépare les citations valides (1..n_passages) des invalides."""
    numbers = cited_numbers(answer)
    valid = [n for n in numbers if 1 <= n <= n_passages]
    invalid = [n for n in numbers if not 1 <= n <= n_passages]
    return valid, invalid


def is_abstention(answer):
    """Le modèle dit-il que l'information est absente ? (heuristique simple, à vérifier en éval)"""
    return bool(ABSTENTION.search(answer or ""))
