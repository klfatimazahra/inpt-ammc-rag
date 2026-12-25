"""Du PDF aux chunks. Extraction et découpage repris de V2 ; nouveau : le contrôle de qualité."""
from rag.identity import chunk_id
from rag.quality import page_quality


def split_tokens(text, tokenizer, size=260, overlap=40):
    if not 0 <= overlap < size <= 500:
        raise ValueError("0 <= overlap < size <= 500")
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    pieces = []
    for start in range(0, len(offsets), size - overlap):
        end = min(start + size, len(offsets))
        pieces.append(text[offsets[start][0]:offsets[end - 1][1]])
        if end == len(offsets):
            break
    return pieces


def extract_pages(data):
    import pymupdf
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        return [(number, page.get_text(sort=True)) for number, page in enumerate(pdf, 1)]


def check_pages(pages):
    """Sépare les pages lisibles de celles à passer à l'OCR."""
    readable, ocr_pages = [], []
    for page, text in pages:
        if page_quality(text) == "ok":
            readable.append((page, text))
        else:
            ocr_pages.append(page)
    return readable, ocr_pages


def build_chunks(document_id, pages, tokenizer):
    """Le découpage reste page par page : modifier une page ne change pas les chunks des autres."""
    chunks = []
    for page, text in pages:
        text = text.replace("\x00", "").strip()              # PostgreSQL refuse le caractère nul
        for part, piece in enumerate(split_tokens(text, tokenizer), 1):
            chunks.append({"chunk_id": chunk_id(document_id, piece), "page": page, "part": part, "text": piece,
                           "tokens": len(tokenizer.encode("passage: " + piece))})
    return chunks
