from rag.answer import (
    ABSTENTION,
    answer_question,
    build_context,
    is_abstention,
    parse_citations,
    verify_quotes,
)
from rag.retrieval import Retrieval, reciprocal_rank_fusion
from rag.store import Hit


def hit(i: int, section: str = "Artículo 5 · Prácticas", sim: float | None = 0.8) -> Hit:
    return Hit(chunk_id=i, source="doc.pdf", section=section, page=10 + i, content=f"texto {i}", similarity=sim)


class FakeModel:
    name = "fake"

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0

    def chat(self, system: str, user: str) -> str:
        self.calls += 1
        return self.reply


def test_parse_citations_handles_groups_and_duplicates():
    assert parse_citations("Sí [1]. También [2, 3] y otra vez [1].") == [1, 2, 3]
    assert parse_citations("Sin citas.") == []


def test_is_abstention_tolerates_accents_and_case():
    assert is_abstention(ABSTENTION)
    assert is_abstention("no consta en los documentos")
    assert not is_abstention("Consta en el artículo 5 [1].")


def test_context_numbers_sources_with_section_and_page():
    ctx = build_context([hit(1), hit(2, "Anexo III · Alto riesgo")])
    assert ctx.startswith("[1] (Artículo 5 · Prácticas · pág. 11)")
    assert "[2] (Anexo III · Alto riesgo · pág. 12)" in ctx


def test_low_similarity_abstains_without_calling_model():
    model = FakeModel("no debería usarse")
    result = answer_question("¿?", Retrieval(hits=[hit(1, sim=0.1)], best_similarity=0.1), model, 0.35)
    assert result.abstained and result.skipped_llm and model.calls == 0


def test_invalid_and_missing_citations_are_flagged():
    retrieval = Retrieval(hits=[hit(1), hit(2)], best_similarity=0.8)
    result = answer_question("¿?", retrieval, FakeModel("Está prohibido [1] [7]."), 0.35)
    assert result.cited == [1] and result.invalid_citations == [7]
    assert [h.chunk_id for h in result.cited_sources] == [1]

    result = answer_question("¿?", retrieval, FakeModel("Está prohibido."), 0.35)
    assert any("sin citas" in w for w in result.warnings)


def test_rrf_rewards_agreement_between_rankings():
    a, b, c = hit(1), hit(2), hit(3)
    semantic = [a, b, c]
    lexical = [Hit(3, "doc.pdf", "x", 1, "t", rank=0.5)]
    fused, scores = reciprocal_rank_fusion([semantic, lexical])
    # El 3 es último en la semántica pero aparece en las dos listas: supera al primero de una sola.
    assert [h.chunk_id for h in fused] == [3, 1, 2]
    assert fused[0].similarity == 0.8 and fused[0].rank == 0.5  # conserva ambas puntuaciones
    assert scores[3] > scores[1] > scores[2]


def test_literal_quotes_are_checked_against_the_cited_fragment():
    hits = [
        Hit(1, "d", "Artículo 5", 51, "f) el uso de sistemas de IA para inferir las emociones de una persona "
            "física en los lugares de trabajo y en los centros educativos;"),
        Hit(2, "d", "Artículo 50", 82, "Los responsables del despliegue informarán a las personas expuestas."),
    ]
    good = "Texto aplicable: «inferir las emociones de una persona física en los lugares de trabajo» [1]"
    wrong_source = "Texto aplicable: «inferir las emociones de una persona física en los lugares de trabajo» [2]"
    invented = "Texto aplicable: «se permite el reconocimiento de emociones en el trabajo» [1]"
    assert verify_quotes(good, hits) == (1, 0)
    assert verify_quotes(wrong_source, hits) == (0, 1)
    assert verify_quotes(invented, hits) == (0, 1)


def test_answer_without_verifiable_quote_is_flagged():
    retrieval = Retrieval(hits=[hit(1)], best_similarity=0.8)
    result = answer_question("¿?", retrieval, FakeModel("Respuesta: está prohibido [1]."), 0.35)
    assert any("cita literal" in w for w in result.warnings)


def test_quote_verifier_tolerates_formatting_but_not_content_changes():
    hits = [
        Hit(1, "d", "Artículo 14", 60, "dotarlos de herramientas de interfaz humano-máquina adecuadas. "
            "Las capacidades de registro (en lo sucesivo, «archivos de registro») permitirán"),
        Hit(2, "d", "Artículo 51", 77, "sea superior a 1025. La Comisión adoptará actos delegados"),
    ]
    cases_ok = [
        'Texto aplicable: "dotarlos de herramientas de interfaz humano-máquina adecuadas." [1]',
        "Texto aplicable: «dotarlos de herramientas de interfaz humano\u2011máquina adecuadas» [1]",
        "Texto aplicable: «(Artículo 14 · Supervisión · pág. 60) dotarlos de herramientas de interfaz» [1]",
        "Texto aplicable: «(en lo sucesivo, «archivos de registro») permitirán» [1]",
        "Texto aplicable: «sea superior a 10^25» [2]",
        "Texto aplicable: «dotarlos de herramientas […] interfaz humano-máquina adecuadas» [1]",
    ]
    for text in cases_ok:
        assert verify_quotes(text, hits) == (1, 0), text
    assert verify_quotes("Texto aplicable: «sea superior a 10^24» [2]", hits) == (0, 1)


def test_quote_verifier_ignores_dropped_paragraph_numbers():
    hits = [Hit(1, "d", "Artículo 26", 70, "de acuerdo con los apartados 3 y 6. 2. Los responsables del despliegue encomendarán")]
    assert verify_quotes("«de acuerdo con los apartados 3 y 6. Los responsables del despliegue» [1]", hits) == (1, 0)
    assert verify_quotes("«de acuerdo con los apartados 4 y 6. Los responsables» [1]", hits) == (0, 1)
