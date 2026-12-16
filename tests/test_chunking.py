from rag.chunking import PREAMBLE, chunk_document, pack, split_sections

PAGES = [
    "ES\nDO L de 12.7.2024\nConsiderando lo siguiente:\n(1) El objetivo del presente Reglamento es mejorar el "
    "mercado interior.\n(2) Debe aplicarse de conformidad con los valores de la Unión.\n(5) Numeración no "
    "consecutiva: sigue en el considerando 2.\n1/144",
    "Artículo 1\nObjeto\nEl presente Reglamento establece normas armonizadas.\nELI: http://data.europa.eu/eli/reg/2024/1689/oj\n2/144",
    "Artículo 5\nPrácticas de IA prohibidas\nQuedan prohibidas las siguientes prácticas.\nArtículo 50\nObligaciones de transparencia\nLos proveedores garantizarán que las personas sean informadas.",
    "ANEXO III\nSistemas de IA de alto riesgo\nEmpleo, gestión de los trabajadores y acceso al autoempleo.",
]


def test_sections_are_detected_with_titles_and_pages():
    sections = split_sections(PAGES)
    labels = [s[0] for s in sections]
    assert labels == [
        PREAMBLE,
        "Considerando 1",
        "Considerando 2",
        "Artículo 1 · Objeto",
        "Artículo 5 · Prácticas de IA prohibidas",
        "Artículo 50 · Obligaciones de transparencia",
        "Anexo III · Sistemas de IA de alto riesgo",
    ]
    assert [s[1] for s in sections] == [1, 1, 1, 2, 3, 3, 4]
    assert "Numeración no consecutiva" in sections[2][2]  # "(5)" no abre un considerando nuevo


def test_inline_header_noise_is_removed_but_legal_references_kept():
    pages = ["x"] * 143 + [
        "Artículo 9\nRiesgos\nSe aplicará la Directiva 85/374/CEE. DO L de 12.7.2024 ES ELI: http://data.europa.eu/eli/x 48/144"
    ]
    body = split_sections(pages)[-1][2]
    assert body == "Se aplicará la Directiva 85/374/CEE."


def test_page_noise_is_removed():
    text = " ".join(s[2] for s in split_sections(PAGES))
    for noise in ("DO L de", "ELI:", "1/144", "2/144"):
        assert noise not in text


def test_pack_respects_max_size_and_overlaps():
    sentences = [f"Frase número {i} con algo de texto de relleno." for i in range(40)]
    chunks = pack(" ".join(sentences), max_chars=300, overlap_chars=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence = prev.split(". ")[-1]
        assert last_sentence.rstrip(".") in nxt  # el final del anterior se repite


def test_pack_cuts_sentences_longer_than_max():
    chunks = pack("a" * 750, max_chars=300, overlap_chars=50)
    assert [len(c) for c in chunks] == [300, 300, 150]


def test_chunks_never_mix_sections():
    chunks = chunk_document(PAGES, max_chars=200, overlap_chars=40)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert {c.section for c in chunks} == {s[0] for s in split_sections(PAGES)}
