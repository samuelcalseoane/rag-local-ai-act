# Revisión manual de las respuestas

[English](manual_review.md) · **Español**

Las métricas automáticas de `rag eval` comprueban la recuperación, las citas y la abstención, pero no si la **conclusión** es correcta. Un modelo puede citar el artículo adecuado y aun así sacar la conclusión contraria. Por eso cada respuesta de las 18 preguntas que sí están en el documento se ha revisado a mano contra el texto del Reglamento.

Ejecuciones revisadas: `results/20261216-131940.json` (gpt-oss:20b) y `results/20261216-132315.json` (qwen2.5:7b).

Criterio: **correcta** si la conclusión coincide con lo que dice la norma; **parcial** si es correcta en lo esencial pero contiene un error secundario; **incorrecta** si afirma algo contrario a la norma o la deja incompleta hasta cambiar su sentido; **abstención** si responde "No consta en los documentos".

| Id | Pregunta (resumida) | gpt-oss:20b | qwen2.5:7b |
|---|---|---|---|
| q01 | Definición de sistema de IA | Abstención | **Incorrecta**: define solo por la "capacidad de inferencia", tomada de un considerando |
| q02 | Alfabetización en IA | Correcta | Correcta |
| q03 | Puntuación social | Correcta | Correcta |
| q04 | Reconocimiento de emociones en el trabajo | Correcta | **Incorrecta**: cita el art. 5.1.f y concluye que "se puede utilizar" |
| q05 | Cuándo un sistema es de alto riesgo | Correcta | Correcta |
| q06 | IA para seleccionar candidatos | Abstención | **Incorrecta**: afirma que no es de alto riesgo (el anexo III, punto 4, dice que sí) |
| q07 | Datos de entrenamiento | Correcta | Correcta |
| q08 | Registros automáticos | Correcta | Correcta |
| q09 | Supervisión humana | Correcta | Correcta |
| q10 | Obligaciones del responsable del despliegue | Correcta | Correcta |
| q11 | Evaluación de impacto en derechos fundamentales | Correcta | Correcta |
| q12 | Informar de que se habla con un chatbot | Correcta (apoyada en el considerando 132) | Correcta (apoyada en el considerando 132) |
| q13 | Ultrasuplantaciones | Correcta | **Incorrecta**: presenta la excepción para obras creativas como si fuera la regla general |
| q14 | Umbral de cálculo para riesgo sistémico | Correcta | Correcta |
| q15 | Obligaciones de proveedores de modelos de uso general | Correcta | Correcta |
| q16 | Espacios controlados de pruebas | Correcta | Correcta |
| q17 | Multa máxima por prácticas prohibidas | Abstención | Abstención |
| q18 | Fecha de aplicación | **Parcial**: dice que "entra en vigor" el 2 de agosto de 2026 (es la fecha de aplicación general) | Correcta |

| | gpt-oss:20b | qwen2.5:7b |
|---|---|---|
| Correctas | 14 | 13 |
| Parciales | 1 | 0 |
| Incorrectas | 0 | 4 |
| Abstenciones | 3 | 1 |
