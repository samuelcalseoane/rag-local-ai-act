"""Descarga el Reglamento (UE) 2024/1689 (Reglamento de Inteligencia Artificial) en español desde EUR-Lex."""

from pathlib import Path

import requests

URL = "https://eur-lex.europa.eu/legal-content/ES/TXT/PDF/?uri=OJ:L_202401689"
DEST = Path("data/docs/reglamento_ia_2024_1689_es.pdf")


def main() -> None:
    if DEST.exists():
        print(f"Ya existe {DEST}")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, headers={"User-Agent": "rag-local-ai-act/0.1"}, timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise SystemExit(
            "EUR-Lex no ha devuelto un PDF. Descárgalo a mano desde\n"
            f"{URL}\ny guárdalo como {DEST}"
        )
    DEST.write_bytes(r.content)
    print(f"Guardado {DEST} ({len(r.content) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
