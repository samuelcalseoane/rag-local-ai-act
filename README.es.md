# rag-local-ai-act

[English](README.md) · **Español**

Asistente que responde preguntas sobre el **Reglamento europeo de Inteligencia Artificial** ([Reglamento (UE) 2024/1689](https://eur-lex.europa.eu/legal-content/ES/TXT/?uri=OJ:L_202401689)) sin que ningún dato salga del ordenador. Usa modelos abiertos en local con Ollama y PostgreSQL + pgvector como única base de datos. Cada respuesta cita el artículo del que sale, y el código comprueba que la cita existe en el texto. Una batería de evaluación mide si el sistema acierta.

Salida real (gpt-oss:20b en un MacBook Pro con Apple Silicon):

```text
$ python -m rag ask "¿Se puede usar el reconocimiento de emociones en el trabajo?"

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

## Resultados

22 preguntas: 18 se responden con el Reglamento y 4 están fuera de él (la declaración de la renta, el Mundial...). Mismo índice, mismos fragmentos; solo cambia el modelo que redacta la respuesta. MacBook Pro, Apple Silicon, 24 GB.

| | gpt-oss:20b | qwen2.5:7b |
|---|---|---|
| Recuperación: la sección correcta está entre los fragmentos recuperados | 16/18 | 16/18 |
| Cita correcta: la respuesta cita la sección esperada | 13/18 | 14/18 |
| Cita literal verificada: el texto entrecomillado existe tal cual en el fragmento citado | 11/15 respuestas | 13/17 respuestas |
| Responde cuando la respuesta está en el texto | 15/18 | 17/18 |
| Dice "no consta" cuando la pregunta está fuera del texto | 4/4 | 4/4 |
| **Conclusión correcta** (revisión manual) | **14/18 + 1 parcial** | **13/18** |
| **Conclusión incorrecta** (revisión manual) | **0/18** | **4/18** |
| Latencia mediana | 12,9 s | 9,5 s |

**Lectura.** El 7B responde más, pero 4 de sus respuestas son incorrectas. Dos de ellas afirman lo contrario de la norma: que el reconocimiento de emociones en el trabajo *se puede* usar y que la IA para seleccionar candidatos *no* es de alto riesgo. gpt-oss:20b no da ninguna respuesta incorrecta y se abstiene en 3 casos en los que no encuentra el apartado exacto. En un asistente sobre normativa, abstenerse es preferible a equivocarse con seguridad, así que gpt-oss:20b es el modelo por defecto.

Las métricas automáticas no comprueban si la conclusión es correcta: un modelo puede citar el artículo adecuado y sacar la conclusión contraria. Por eso las conclusiones se han revisado a mano, pregunta por pregunta, en [`eval/revision_manual.md`](eval/revision_manual.md). Los informes completos están en [`eval/results/`](eval/results/).

**Límites de esta evaluación**, para leer las cifras en su contexto:

- 22 preguntas es una muestra pequeña: sirve para detectar fallos y comparar modelos, no para dar una tasa de acierto general.
- La misma batería se usó para iterar el sistema (ver el registro de iteraciones). No hay un conjunto de preguntas reservado para validar, así que las cifras pueden ser optimistas.
- Las preguntas y las secciones esperadas las redactó el autor del sistema.
- Todas las abstenciones de estas ejecuciones las decidió el modelo. El umbral de similitud (`MIN_SIMILARITY`) no se activó en ningún caso: con 0,35 no filtra nada en este corpus y está sin calibrar.

## Cómo funciona

```mermaid
flowchart LR
    PDF[PDF del DOUE] --> C[Troceado por considerando,<br/>artículo y anexo]
    C --> E[Embeddings<br/>nomic-embed-text]
    E --> DB[(PostgreSQL<br/>pgvector HNSW +<br/>texto completo)]
    Q[Pregunta] --> N[Búsqueda híbrida<br/>en artículos y anexos]
    Q --> R[Búsqueda híbrida<br/>en considerandos]
    DB --> N & R
    N -->|4 fragmentos| CTX[Contexto]
    R -->|2 fragmentos| CTX
    CTX -->|similitud baja| A[No consta]
    CTX --> L[LLM local<br/>cita literal + respuesta]
    L --> V[Verificación de citas]
    V --> OUT[Respuesta + fuentes]
    V --> T[Traza JSONL]
```

| Decisión | Motivo |
|---|---|
| **Todo en local** (Ollama + Postgres en Docker) | Ni los documentos ni las preguntas salen de la máquina. Es la condición para usar esto con documentación interna o regulada. |
| **Troceado por la estructura del texto** | Detecta los 180 considerandos, 113 artículos y 13 anexos. Ningún fragmento mezcla dos secciones, y cada uno lleva su sección y su página, así que la cita es comprobable. |
| **Artículos y considerandos se buscan por separado** | Los considerandos explican la norma; los artículos son la norma. En una sola búsqueda, los 180 considerandos, largos y en lenguaje natural, desplazaban a los artículos (ver el registro de iteraciones). Ahora el modelo recibe 4 fragmentos de artículos o anexos y 2 de considerandos, y se le indica que prevalece el artículo. |
| **Búsqueda híbrida** (vectorial + texto completo en español) con Reciprocal Rank Fusion | La semántica entiende paráfrasis; la léxica acierta con cifras y términos exactos. RRF combina ambas por posición, sin calibrar escalas distintas. |
| **Cita literal antes de la respuesta, verificada por código** | El modelo debe copiar primero la frase aplicable y concluir después. El código comprueba que esa frase existe en el fragmento citado, tolerando solo diferencias de formato (comillas, guiones, superíndices, numeración). Si no existe, la respuesta se marca. |
| **Abstención** | El modelo debe responder "No consta en los documentos" si los fragmentos no bastan. Hay además un umbral de similitud que evita llamar al modelo cuando nada se parece a la pregunta, aunque en las ejecuciones publicadas no llegó a activarse. |
| **Traza de cada consulta** (JSONL) | Se registran la pregunta, los fragmentos con sus puntuaciones, la respuesta, las citas, la verificación y la latencia, para poder auditar cualquier respuesta después. |
| **Modelo intercambiable** | Cualquier modelo de Ollama con `LLM_MODEL`, o cualquier servidor compatible con la API de OpenAI con `LLM_PROVIDER=openai_compat` y `LLM_BASE_URL`. La comparación de arriba se hizo cambiando una sola variable. |

## Registro de iteraciones

Cada cambio salió de un fallo observado, no de una suposición:

1. **Los considerandos eran un único bloque de 284.000 caracteres**, sin forma útil de citarlos. Ahora se separan por número, comprobando que la numeración sea consecutiva para no confundirlos con enumeraciones internas.
2. **La primera respuesta real fue incorrecta.** A "¿se puede usar el reconocimiento de emociones en el trabajo?" contestó que sí, apoyándose solo en considerandos. En la búsqueda léxica, el artículo 5 quedaba en el puesto 35 y solo se miraban los 20 primeros. Buscando artículos y considerandos por separado, pasó al puesto 7, y el artículo 5 empezó a llegar al modelo.
3. **Las cabeceras de página del DOUE se colaban dentro del texto** ("DO L de 12.7.2024 ES ELI: …"). Se limpian, sin tocar referencias legítimas como "Directiva 85/374/CEE".
4. **Con el artículo 5 en el contexto, el 7B mezclaba la letra e) con la f).** Se introdujo el formato "texto aplicable + respuesta" y la verificación de la cita literal.
5. **El 7B copiaba bien la letra f) y aun así concluía "se puede".** No era un problema de búsqueda ni de citas, sino de razonamiento. En lugar de ajustar el prompt a esa pregunta, se comparó otro modelo con la misma batería.
6. **La primera versión del verificador daba falsos negativos** con comillas rectas, comillas anidadas o `10^25` frente al superíndice del PDF. Se corrigió con tests que también comprueban que un cambio real (`10^24`) sigue detectándose.

## Fallos conocidos

- **q12 ("chatbot")**: el Reglamento no usa esa palabra; habla de "sistemas de IA destinados a interactuar directamente con personas físicas". El artículo 50 no se recupera y la respuesta, correcta, sale del considerando 132.
- **q18 (fecha de aplicación)**: el artículo 113 no se recupera; la respuesta sale del considerando 179.
- **q01 y q17 (definición y multa máxima)**: se recupera el artículo correcto, pero no el apartado concreto, porque el artículo 3 tiene 68 definiciones y el 99 varios tramos de sanción. El modelo se abstiene.

Siguientes pasos razonables: un conjunto de preguntas reservado para validar, calibrar el umbral de abstención con él, expansión de la consulta con sinónimos del dominio (chatbot → sistema que interactúa con personas físicas), un *reranker* sobre los candidatos de la fusión y una batería de preguntas más amplia antes de optimizar nada más.

## Puesta en marcha

Requisitos: Python 3.10+, Docker y [Ollama](https://ollama.com). gpt-oss:20b necesita unos 16 GB de memoria; con menos, usa `qwen2.5:7b` sabiendo los resultados de arriba.

```bash
# 1. Modelos locales
ollama pull nomic-embed-text
ollama pull gpt-oss:20b

# 2. Base de datos
docker compose up -d

# 3. Entorno Python
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 4. Corpus e ingesta
python scripts/descargar_corpus.py   # si EUR-Lex bloquea la descarga, indica el enlace para bajarlo a mano
python -m rag ingest data/docs

# 5. Preguntar y evaluar
python -m rag ask "¿Hay que avisar a la gente de que habla con un sistema de IA?" --show-context
python -m rag eval
LLM_MODEL=qwen2.5:7b python -m rag eval   # comparar con otro modelo
```

La ingesta es idempotente: si el fichero no ha cambiado (mismo SHA-256), no se reprocesa; `--force` lo fuerza.

## Estructura

```text
rag/
  chunking.py   extracción del PDF, limpieza y troceado por considerando, artículo y anexo
  llm.py        embeddings y generación (Ollama o compatible con OpenAI)
  store.py      esquema, ingesta transaccional y búsquedas en PostgreSQL
  retrieval.py  búsqueda híbrida por grupos y Reciprocal Rank Fusion
  answer.py     prompt, abstención y verificación de citas literales
  trace.py      registro de cada consulta
  evaluate.py   métricas sobre la batería de preguntas
eval/
  preguntas.jsonl       batería de evaluación
  results/              informes completos de cada ejecución
  revision_manual.md    revisión de las conclusiones, pregunta a pregunta
tests/                  tests unitarios y de integración con pgvector
```

## Tests

```bash
pytest                                                           # unitarios
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5433/rag pytest # + integración con pgvector
```

GitHub Actions ejecuta los dos en cada push contra un Postgres con pgvector.

## Licencia

Código bajo licencia MIT. El texto del Reglamento procede de EUR-Lex y su reutilización está autorizada con mención de la fuente ([Decisión 2011/833/UE](https://eur-lex.europa.eu/eli/dec/2011/833/oj)).
