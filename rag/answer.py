"""Generación de la respuesta con citas obligatorias y abstención.

Tres controles, de más barato a más caro:
1. Si ningún fragmento se parece lo suficiente a la pregunta, no se llama al modelo.
2. El modelo solo ve los fragmentos recuperados y debe citar cada afirmación con [n].
3. Se comprueba la salida: las citas deben existir y una respuesta sin citas se marca.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field

from .llm import ChatModel
from .retrieval import Retrieval
from .store import Hit

ABSTENTION = "No consta en los documentos."

SYSTEM_PROMPT = f"""Eres un asistente que responde preguntas sobre textos normativos.
Reglas:
- Usa EXCLUSIVAMENTE la información de los fragmentos que se te dan. No uses conocimiento propio.
- Los artículos y anexos son la norma; los considerandos solo explican su finalidad. Basa la
  respuesta en los artículos y anexos. Si un considerando parece decir otra cosa, prevalece el artículo.
- Si los fragmentos no permiten responder, contesta exactamente: "{ABSTENTION}"

Formato obligatorio cuando sí puedas responder:
Texto aplicable: «frase copiada LITERALMENTE de un fragmento, sin cambiar ninguna palabra» [n]
Respuesta: conclusión breve (máximo cuatro frases) que se deduzca del texto aplicable, con citas [n].

Antes de afirmar que algo está permitido, comprueba si algún fragmento lo prohíbe o lo limita.
Responde en español."""

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# Cita entre «» o comillas rectas/tipográficas, seguida de [n]. Se cierra en la última comilla
# antes de [n], para admitir comillas anidadas dentro de la cita.
QUOTE_RE = re.compile(r"[«\"“]((?:(?![»\"”]\s*\[\d).){10,}?)[»\"”]\s*\[(\d+)\]", re.DOTALL)
HEADER_RE = re.compile(r"^\((?:Art[íi]culo|Anexo|Considerando)[^)]*\)\s*")
DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014"), "-")


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Hit]
    cited: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    quotes_verified: int = 0
    quotes_unverified: int = 0
    abstained: bool = False
    skipped_llm: bool = False
    warnings: list[str] = field(default_factory=list)
    latency_ms: int = 0
    model: str = ""

    @property
    def cited_sources(self) -> list[Hit]:
        return [self.sources[i - 1] for i in self.cited if 1 <= i <= len(self.sources)]


def build_context(hits: list[Hit]) -> str:
    blocks = [f"[{i}] ({h.section} · pág. {h.page})\n{h.content}" for i, h in enumerate(hits, start=1)]
    return "\n\n".join(blocks)


def parse_citations(text: str) -> list[int]:
    found: list[int] = []
    for group in CITATION_RE.findall(text):
        for n in group.split(","):
            value = int(n.strip())
            if value not in found:
                found.append(value)
    return found


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", text).strip()


def _squash(text: str) -> str:
    """Normaliza lo que cambia entre el PDF y lo que escribe el modelo sin cambiar el contenido:
    espacios, guiones y comillas tipográficas, superíndices (10²⁵ -> 1025), guiones de partición
    y numeración de apartados."""
    text = unicodedata.normalize("NFKC", text).translate(DASHES)
    text = text.replace("\u00ad", "").replace("^", "").replace("- ", "")
    text = re.sub(r"[«»\"“”]", "", text)
    # Numeración de apartados y letras ("2.", "a)"): el modelo a veces la omite al unir párrafos.
    text = re.sub(r"(?:(?<=\s)|^)(?:\d{1,2}\.|[a-z]\))(?=\s)", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quotes(text: str, hits: list[Hit]) -> tuple[int, int]:
    """Comprueba que cada «cita» [n] aparece literalmente en el fragmento n.

    Si el modelo omite partes con "..." o "[…]", cada tramo debe aparecer en el fragmento.
    """
    ok = bad = 0
    for quote, n in QUOTE_RE.findall(text):
        i = int(n)
        quote = HEADER_RE.sub("", quote.strip())
        parts = [p for p in re.split(r"\s*(?:\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…)\s*", quote) if len(p) >= 10]
        source = _squash(hits[i - 1].content) if 1 <= i <= len(hits) else ""
        if parts and source and all(_squash(p).rstrip(".;:,") in source for p in parts):
            ok += 1
        else:
            bad += 1
    return ok, bad


def is_abstention(text: str) -> bool:
    return _normalize(text).startswith(_normalize(ABSTENTION).rstrip("."))


def answer_question(question: str, retrieval: Retrieval, model: ChatModel, min_similarity: float) -> Answer:
    start = time.perf_counter()

    if not retrieval.hits or retrieval.best_similarity < min_similarity:
        return Answer(
            question=question,
            text=ABSTENTION,
            sources=[],
            abstained=True,
            skipped_llm=True,
            warnings=[f"similitud máxima {retrieval.best_similarity:.2f} < umbral {min_similarity:.2f}"],
            latency_ms=int((time.perf_counter() - start) * 1000),
            model=model.name,
        )

    user_prompt = f"Fragmentos:\n\n{build_context(retrieval.hits)}\n\nPregunta: {question}"
    text = model.chat(SYSTEM_PROMPT, user_prompt)

    result = Answer(question=question, text=text, sources=retrieval.hits, model=model.name)
    result.abstained = is_abstention(text)
    citations = parse_citations(text)
    result.cited = [c for c in citations if 1 <= c <= len(retrieval.hits)]
    result.invalid_citations = [c for c in citations if c not in result.cited]
    if result.invalid_citations:
        result.warnings.append(f"citas a fragmentos inexistentes: {result.invalid_citations}")
    if not result.abstained and not result.cited:
        result.warnings.append("respuesta sin citas: no se puede verificar")
    result.quotes_verified, result.quotes_unverified = verify_quotes(text, retrieval.hits)
    if not result.abstained and result.quotes_verified == 0:
        result.warnings.append("ninguna cita literal coincide con el texto del fragmento citado")
    result.latency_ms = int((time.perf_counter() - start) * 1000)
    return result
