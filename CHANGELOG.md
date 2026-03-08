# Changelog — Auditor Judicial IA

Historial de versiones del prototipo, siguiendo el estándar
[Keep a Changelog](https://keepachangelog.com/es/1.0.0/).

---

## [v7.0.0] — 2026-02-28 — Versión de tesis final

### Agregado
- Fine-tuning QLoRA v7 sobre Mistral-7B-Instruct-v0.3 (r=16, α=32, 3 épocas)
- Dataset unificado: 152 sentencias penales ecuatorianas anotadas bajo los 7 componentes de Atienza
- Serialización de sub-componentes en el dataset (ratio decidendi, obiter dicta, cuestión normativa/fáctica)
- Motor de análisis v9: pipeline de 6 pasos con reintentos automáticos
- Extractor de datos críticos v4: NRO de juicio, procesados, artículos COIP referenciados
- Validación dual: Score Estructura (7 componentes) + Score Coherencia (fidelidad factual)
- Métrica F1-Score Atienza como medida objetiva de calidad motivacional
- Soporte GGUF Q4_K_M / Q5_K_M / Q6_K (llama-cpp-python, inferencia CPU)
- Sistema RAG: FAISS IndexFlatIP + multilingual-e5-base, 19,584 fragmentos legales
- Despliegue automatizado en HuggingFace Spaces (Docker SDK, Python 3.13)
- Pipeline CI/CD: descarga del modelo GGUF en runtime desde HuggingFace Hub

### Métricas de evaluación
- Eval loss: 0.6613 | Perplejidad: 1.94
- F1-Score Atienza: 1.0000 (7/7 componentes detectados)
- Score Estructura: 97.1 / 100 | Score Coherencia: 80.0 / 100

---

## [v6.x] — 2025-12–2026-01 — Iteraciones intermedias

### Cambios relevantes
- Transición del modelo embeddings de all-mpnet-base-v2 a multilingual-e5-base
- Refactorización del motor de análisis hacia arquitectura modular por capas
- Incorporación de early stopping en el entrenamiento QLoRA
- Mejora del pipeline de extracción PDF: fallback pdfplumber → pdfminer.six → PyPDF2
- Ajuste de umbrales: UMBRAL_ESTRUCTURA=70, UMBRAL_COHERENCIA=60, UMBRAL_TOTAL=70

---

## [v5.x] — 2025-10–11 — Fine-tuning inicial

### Cambios relevantes
- Primera versión funcional del fine-tuning con QLoRA
- Dataset inicial: 80 sentencias con estructura básica de 7 componentes
- Prototipo de interfaz Streamlit (versión local)
- Índice FAISS inicial con corpus COIP + Constitución (corpus reducido)

---

## [v1.0–v4.x] — 2025-05–09 — Exploración y prototipado

### Cambios relevantes
- Exploración de modelos base: LLaMA-2, Mistral-7B, Phi-2
- Diseño de la metodología de anotación basada en Atienza
- Implementación del primer pipeline RAG experimental
- Definición de la arquitectura modular del sistema
