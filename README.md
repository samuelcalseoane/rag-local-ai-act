# rag-local-ai-act

**English** · [Español](README.es.md)

A question-answering assistant for the **EU Artificial Intelligence Act** ([Regulation (EU) 2024/1689](https://eur-lex.europa.eu/legal-content/ES/TXT/?uri=OJ:L_202401689)) that runs entirely on your own machine. It uses open models served locally by Ollama and PostgreSQL + pgvector as its only datastore. Every answer quotes the provision it relies on, the code checks that the quote really exists in the source, and an evaluation suite measures whether the system gets things right.

The corpus is the official Spanish text of the Regulation, so the questions, prompts, answers and code comments are in Spanish. The documentation is in English and Spanish.

Real output (gpt-oss:20b on an Apple Silicon MacBook Pro):

```text
$ python -m rag ask "¿Se puede usar el reconocimiento de emociones en el trabajo?"
  # "Can emotion recognition be used in the workplace?"

Texto aplicable: «f) la introducción en el mercado, la puesta en servicio para este fin específico o
el uso de sistemas de IA para inferir las emociones de una persona física en los lugares de trabajo
y en los centros educativos, excepto cuando el sistema de IA esté destinado a ser instalado o
introducido en el mercado por motivos médicos o de seguridad;» [3]

Respuesta: El Reglamento prohíbe el uso de sistemas de reconocimiento de emociones en el trabajo,
salvo que el sistema se utilice con fines médicos o de seguridad. No se permite su aplicación en los
lugares de trabajo bajo ninguna otra circunstancia.

Fuentes:
  [3] Artículo 5 · Prácticas de IA prohibidas · pág. 51 · reglamento_ia_2024_1689_es.pdf
Citas literales comprobadas en el texto fuente: 1

(ollama/gpt-oss:20b · 18097 ms · traza e2c0dde2e5b7)
```

The model first copies the applicable provision word for word (Article 5(1)(f), which prohibits inferring emotions in the workplace and in education except for medical or safety reasons), then concludes that it is prohibited. The last lines confirm that the quote was found verbatim in the cited fragment.

## Results

22 questions: 18 are answered by the Regulation and 4 are outside it (Spanish tax deadlines, the 2022 World Cup...). Same index, same retrieved fragments; only the model that writes the answer changes. Apple Silicon MacBook Pro, 24 GB.

| | gpt-oss:20b | qwen2.5:7b |
|---|---|---|
| Retrieval: the expected section is among the retrieved fragments | 16/18 | 16/18 |
| Correct citation: the answer cites the expected section | 13/18 | 14/18 |
| Verified verbatim quote: the quoted text exists as-is in the cited fragment | 11/15 answers | 13/17 answers |
| Answers when the answer is in the text | 15/18 | 17/18 |
| Says "not found" when the question is outside the text | 4/4 | 4/4 |
| **Correct conclusion** (manual review) | **14/18 + 1 partial** | **13/18** |
| **Wrong conclusion** (manual review) | **0/18** | **4/18** |
| Median latency | 12.9 s | 9.5 s |

**Takeaway.** The 7B model answers more often, but 4 of its answers are wrong. Two of them state the opposite of the law: that emotion recognition at work *is* allowed, and that AI used to screen job candidates is *not* high-risk. gpt-oss:20b gives no wrong answers and abstains in 3 cases where it cannot find the exact provision. For a legal assistant, abstaining beats being confidently wrong, so gpt-oss:20b is the default.

The automatic metrics do not check whether a conclusion is right: a model can cite the correct article and still conclude the opposite. That is why every conclusion was reviewed by hand in [`eval/manual_review.md`](eval/manual_review.md). Full per-question reports are in [`eval/results/`](eval/results/).

**Limits of this evaluation**, to read the numbers in context:

- 22 questions is a small sample. It is enough to find failures and compare models, not to estimate a general accuracy rate.
- The same question set was used to iterate on the system (see the iteration log). There is no held-out set, so the numbers may be optimistic.
- The questions and expected sections were written by the system's author.
- Every abstention in these runs was decided by the model. The similarity threshold (`MIN_SIMILARITY`) never fired: at 0.35 it filters nothing in this corpus and is not calibrated.

## How it works

```mermaid
flowchart LR
    PDF[Official Journal PDF] --> C[Split by recital,<br/>article and annex]
    C --> E[Embeddings<br/>nomic-embed-text]
    E --> DB[(PostgreSQL<br/>pgvector HNSW +<br/>full-text search)]
    Q[Question] --> N[Hybrid search<br/>in articles and annexes]
    Q --> R[Hybrid search<br/>in recitals]
    DB --> N & R
    N -->|4 fragments| CTX[Context]
    R -->|2 fragments| CTX
    CTX -->|low similarity| A[Not found]
    CTX --> L[Local LLM<br/>verbatim quote + answer]
    L --> V[Quote verification]
    V --> OUT[Answer + sources]
    V --> T[JSONL trace]
```

| Decision | Why |
|---|---|
| **Everything local** (Ollama + Postgres in Docker) | Neither the documents nor the questions leave the machine. That is the precondition for using this with internal or regulated documents. |
| **Chunking that follows the legal structure** | Detects the 180 recitals, 113 articles and 13 annexes. No fragment mixes two sections, and each carries its section label and page, so every citation can be checked. |
| **Articles and recitals are searched separately** | Recitals explain the law; articles *are* the law. In a single search, the 180 long, natural-language recitals pushed the articles out of the results (see the iteration log). The model now receives 4 fragments from articles or annexes and 2 from recitals, and is told that articles prevail. |
| **Hybrid search** (vector + Spanish full-text) fused with Reciprocal Rank Fusion | Semantic search handles paraphrase; lexical search catches exact figures and terms. RRF combines them by rank, so no score calibration across different scales is needed. |
| **Verbatim quote first, checked in code** | The model must copy the applicable sentence before concluding. The code checks that the sentence exists in the cited fragment, tolerating only formatting differences (quote marks, dashes, superscripts, paragraph numbering). If it does not, the answer is flagged. |
| **Abstention** | The model must answer "No consta en los documentos" (not found in the documents) when the fragments are not enough. A similarity threshold can also skip the model when nothing resembles the question, although it never fired in the published runs. |
| **Per-query trace** (JSONL) | Question, fragments with their scores, answer, citations, quote checks and latency, so any answer can be audited later. |
| **Swappable model** | Any Ollama model via `LLM_MODEL`, or any OpenAI-compatible server via `LLM_PROVIDER=openai_compat` and `LLM_BASE_URL`. The comparison above was produced by changing a single variable. |

## Iteration log

Every change came from an observed failure, not from an assumption:

1. **The recitals were a single 284,000-character block** that could not be cited usefully. They are now split by number, requiring consecutive numbering so internal enumerations are not mistaken for recitals.
2. **The first real answer was wrong.** Asked whether emotion recognition can be used at work, it said yes, relying only on recitals. In lexical search, Article 5 ranked 35th while only the top 20 were considered. Searching articles and recitals separately moved it to 7th, and Article 5 started reaching the model.
3. **Official Journal page headers leaked into the text** ("DO L de 12.7.2024 ES ELI: …"). They are now stripped without touching legitimate references such as "Directiva 85/374/CEE".
4. **With Article 5 in context, the 7B model blended points (e) and (f).** This led to the "applicable text + answer" format and to verbatim quote verification.
5. **The 7B model quoted point (f) correctly and still concluded "it is allowed".** That is a reasoning failure, not a retrieval or citation one. Instead of tuning the prompt to that one question, a second model was compared on the same question set.
6. **The first quote verifier produced false negatives** on straight quotes, nested quotes, or `10^25` versus the PDF's superscript. It was fixed with tests that also check that a real change (`10^24`) is still caught.

## Known failures

- **q12 ("chatbot")**: the Regulation never uses that word; it says "AI systems intended to interact directly with natural persons". Article 50 is not retrieved and the (correct) answer comes from recital 132.
- **q18 (date of application)**: Article 113 is not retrieved; the answer comes from recital 179.
- **q01 and q17 (definition and maximum fine)**: the right article is retrieved, but not the specific paragraph. Article 3 has 68 definitions and Article 99 several penalty tiers. The model abstains.

Sensible next steps: a held-out question set, calibrating the abstention threshold on it, query expansion with domain synonyms (chatbot → system interacting with natural persons), a reranker over the fused candidates, and a larger question set before optimising anything else.

## Getting started

Requirements: Python 3.10+, Docker and [Ollama](https://ollama.com). gpt-oss:20b needs about 16 GB of memory; with less, use `qwen2.5:7b`, bearing in mind the results above.

```bash
# 1. Local models
ollama pull nomic-embed-text
ollama pull gpt-oss:20b

# 2. Database
docker compose up -d

# 3. Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 4. Corpus and ingestion
python scripts/descargar_corpus.py   # if EUR-Lex blocks the download, it prints the link to fetch it by hand
python -m rag ingest data/docs

# 5. Ask and evaluate
python -m rag ask "¿Hay que avisar a la gente de que habla con un sistema de IA?" --show-context
python -m rag eval
LLM_MODEL=qwen2.5:7b python -m rag eval   # compare with another model
```

Ingestion is idempotent: if the file has not changed (same SHA-256), it is skipped; `--force` reprocesses it.

## Layout

```text
rag/
  chunking.py   PDF extraction, cleanup, and chunking by recital, article and annex
  llm.py        embeddings and generation (Ollama or OpenAI-compatible)
  store.py      schema, transactional ingestion and searches in PostgreSQL
  retrieval.py  grouped hybrid search and Reciprocal Rank Fusion
  answer.py     prompt, abstention and verbatim quote verification
  trace.py      per-query trace
  evaluate.py   metrics over the question set
eval/
  preguntas.jsonl       question set
  results/              full report of each run
  manual_review.md      per-question review of the conclusions
tests/                  unit tests and pgvector integration tests
```

## Tests

```bash
pytest                                                           # unit
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5433/rag pytest # + pgvector integration
```

GitHub Actions runs both on every push against a Postgres instance with pgvector.

## License

Code under the MIT license. The text of the Regulation comes from EUR-Lex; its reuse is authorised provided the source is acknowledged ([Decision 2011/833/EU](https://eur-lex.europa.eu/eli/dec/2011/833/oj)).
