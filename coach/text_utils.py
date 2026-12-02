from __future__ import annotations
import re
from pathlib import Path

_WS = re.compile(r"[ \t]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")

STOPWORDS = set("""a an the and or but if then of to in on at by for with from as is are was were be been being this that these those it its i me my we our you your
he she they them their his her not no so than too very can could should would will shall may might do does did have has had having into about over under again further
once here there when where why how all any both each few more most other some such only own same just also which who whom whose what whether while whereas because through during using used use""".split())


def normalize(text: str) -> str:
    text = text.replace("•", "-").replace("–", "-").replace("—", "-").replace(" ", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = "\n".join(_WS.sub(" ", ln).strip() for ln in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip(" -*\t") for p in _SENT_SPLIT.split(text) if p and p.strip(" -*\t")]
    return [p for p in parts if len(p) > 2]


def tokens(text: str, remove_stop: bool = True) -> list[str]:
    toks = re.findall(r"[a-z0-9+#./]+", text.lower())
    toks = [t.strip("./") for t in toks]
    toks = [t for t in toks if t]
    if remove_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def clean_for_model(text: str) -> str:
    return " ".join(tokens(text, remove_stop=False))


def read_pages(path_or_file, filename: str | None = None) -> list[str]:
    """Per-page text for a PDF (so evidence can record its page); a single 'page' for every other format."""
    name = (filename or getattr(path_or_file, "name", None) or str(path_or_file)).lower()
    from .validation import validate_upload_name, validate_upload_size
    validate_upload_name(name)
    validate_upload_size(path_or_file)
    if name.endswith(".pdf"):
        import pdfplumber
        data = open(path_or_file, "rb") if isinstance(path_or_file, (str, Path)) else path_or_file
        try:
            with pdfplumber.open(data) as pdf:
                return [normalize(p.extract_text() or "") for p in pdf.pages]
        finally:
            if isinstance(path_or_file, (str, Path)):
                data.close()
    return [read_any(path_or_file, filename)]


def read_any(path_or_file, filename: str | None = None) -> str:
    """Read text from a .txt/.md/.pdf/.docx path or a file-like object (Streamlit upload)."""
    name = (filename or getattr(path_or_file, "name", None) or str(path_or_file)).lower()
    from .validation import validate_upload_name, validate_upload_size
    validate_upload_name(name)
    validate_upload_size(path_or_file)
    data = path_or_file
    if isinstance(path_or_file, (str, Path)):
        data = open(path_or_file, "rb")
    try:
        if name.endswith(".pdf"):
            import pdfplumber
            with pdfplumber.open(data) as pdf:
                return normalize("\n".join((p.extract_text() or "") for p in pdf.pages))
        if name.endswith(".docx"):
            import docx
            d = docx.Document(data)
            parts = []
            for p in d.paragraphs:
                txt = p.text.strip()
                if not txt:
                    parts.append("")
                    continue
                pPr = p._p.pPr
                is_list = p.style.name.lower().startswith("list") or (pPr is not None and pPr.numPr is not None)
                parts.append(("- " + txt) if is_list and not txt.startswith(("-", "•", "*")) else txt)
            for t in d.tables:
                for row in t.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            return normalize("\n".join(parts))
        raw = data.read()
        return normalize(raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw)
    finally:
        if isinstance(path_or_file, (str, Path)):
            data.close()


_SUFFIXES = ("ization", "ations", "ation", "ments", "ment", "ities", "ity", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "ly", "s")


def stem(tok: str) -> str:
    """Very light suffix stripper (good enough for matching key points to answers)."""
    if len(tok) <= 4 or not tok.isalpha():
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            base = tok[: -len(suf)]
            return base
    return tok


def content_stems(text: str) -> set:
    return {stem(t) for t in tokens(text, remove_stop=True) if len(t) > 1}
