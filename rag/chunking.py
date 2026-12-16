"""Extracción y troceado de textos normativos.

En lugar de cortar el documento cada N caracteres, se respeta su estructura:
cada fragmento pertenece a un único considerando, artículo o anexo, y lleva como metadatos el
nombre de la sección y la página en la que empieza. Así cada respuesta puede
citar "Artículo 5, pág. 51" en vez de "fragmento 312".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Cabeceras de sección tal como aparecen en el Diario Oficial de la UE.
ARTICLE_RE = re.compile(r"^Art[íi]culo\s+(\d+)\s*$")
ANNEX_RE = re.compile(r"^ANEXO\s+([IVXLC]+)\s*$")

# Ruido de maquetación del DOUE: cabeceras, pies y numeración de páginas.
NOISE_RES = [
    re.compile(r"^ES$"),
    re.compile(r"^DO L de \d{1,2}\.\d{1,2}\.\d{4}$"),
    re.compile(r"^ELI: http\S+$"),
    re.compile(r"^\d+/\d+$"),
]

# A veces pypdf pega la cabecera de página al final de una línea de texto.
INLINE_NOISE_RE = re.compile(r"\s*(?:DO L de \d{1,2}\.\d{1,2}\.\d{4}(?:\s+ES)?|ELI: http\S+)")

RECITAL_RE = re.compile(r"^\((\d+)\)\s")
RECITAL_PREFIX = "Considerando "

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;:])\s+")
PREAMBLE = "Preámbulo"


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    section: str
    page: int
    content: str


def read_pages(path: Path) -> list[str]:
    """Devuelve el texto de cada página (PDF) o el fichero entero como una página (txt/md)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return [page.extract_text() or "" for page in PdfReader(str(path)).pages]
    return [path.read_text(encoding="utf-8")]


def _is_noise(line: str) -> bool:
    return any(r.match(line) for r in NOISE_RES)


def _clean(line: str, total_pages: int) -> str:
    line = INLINE_NOISE_RE.sub("", line)
    # Numeración "48/144" pegada al texto. Se usa el total real de páginas para no
    # borrar referencias legítimas como "Directiva 85/374/CEE".
    line = re.sub(rf"\s*\b\d{{1,3}}/{total_pages}\b\s*$", "", line)
    return line.strip()


def is_recital(section: str) -> bool:
    return section.startswith(RECITAL_PREFIX)


def split_sections(pages: list[str]) -> list[tuple[str, int, str]]:
    """Agrupa las líneas por artículo o anexo. Devuelve (sección, página inicial, texto)."""
    sections: list[tuple[str, int, list[str]]] = [(PREAMBLE, 1, [])]
    pending_title = False
    in_articles = False
    last_recital = 0

    for page_no, page in enumerate(pages, start=1):
        for raw in page.splitlines():
            line = raw.strip()
            if not line or _is_noise(line):
                continue
            line = _clean(line, len(pages))
            if not line:
                continue
            # Antes del artículo 1, cada considerando "(n)" es su propia sección. Se exige
            # que la numeración sea consecutiva para no confundirlo con una enumeración interna.
            recital = None if in_articles else RECITAL_RE.match(line)
            if recital and int(recital.group(1)) == last_recital + 1:
                last_recital += 1
                sections.append((f"{RECITAL_PREFIX}{last_recital}", page_no, [line]))
                continue
            art, annex = ARTICLE_RE.match(line), ANNEX_RE.match(line)
            in_articles = in_articles or bool(art or annex)
            if art or annex:
                label = f"Artículo {art.group(1)}" if art else f"Anexo {annex.group(1)}"
                sections.append((label, page_no, []))
                pending_title = True
                continue
            if pending_title:
                # La línea que sigue a "Artículo N" es su título: se añade a la etiqueta.
                label, start, body = sections[-1]
                sections[-1] = (f"{label} · {line}", start, body)
                pending_title = False
                continue
            sections[-1][2].append(line)

    return [(label, start, " ".join(body)) for label, start, body in sections if body]


def pack(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Agrupa frases hasta max_chars, repitiendo al menos overlap_chars del final del trozo anterior."""
    sentences = [s for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []

    for sentence in sentences:
        # Una frase más larga que el máximo se corta a la fuerza.
        while len(sentence) > max_chars:
            sentences_head, sentence = sentence[:max_chars], sentence[max_chars:]
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.append(sentences_head)
        if current and len(" ".join(current + [sentence])) > max_chars:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for s in reversed(current):
                if len(" ".join(tail)) >= overlap_chars:
                    break
                tail.insert(0, s)
            current = tail if len(" ".join(tail + [sentence])) <= max_chars else []
        current.append(sentence)

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(pages: list[str], max_chars: int = 1200, overlap_chars: int = 200) -> list[Chunk]:
    out: list[Chunk] = []
    for section, page, text in split_sections(pages):
        for piece in pack(text, max_chars, overlap_chars):
            out.append(Chunk(ordinal=len(out), section=section, page=page, content=piece))
    return out
