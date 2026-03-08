# Auditor Judicial IA — Análisis de Motivación Judicial

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-green.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42.0-red.svg)](https://streamlit.io)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-Spaces-yellow.svg)](https://huggingface.co/spaces/demianros/auditor-judicial-ia-v7)
[![Tesis UTPL](https://img.shields.io/badge/Tesis-UTPL%20IA%20Aplicada-purple.svg)](#)

> **Prototipo funcional para el análisis automatizado de motivación judicial en sentencias penales ecuatorianas, basado en los 7 componentes de control lógico de Manuel Atienza.**

---

## Descripción

**Auditor Judicial IA** es un sistema inteligente que analiza sentencias judiciales penales del Ecuador y verifica si la motivación del fallo cumple con los 7 componentes de control lógico definidos por Manuel Atienza. El sistema implementa una **validación dual (estructura + coherencia)** que produce un **F1-Score Atienza** como medida objetiva de calidad motivacional.

**Fundamento constitucional:** Art. 76 núm. 7 lit. l) de la Constitución de la República del Ecuador — derecho a la motivación de las resoluciones judiciales.

Este prototipo es resultado de la tesis de Maestría en Inteligencia Artificial Aplicada de la Universidad Técnica Particular de Loja (UTPL), Ecuador.

### Resultados de evaluación (producción, CPU)

| Métrica | Valor |
|---|---|
| F1-Score Atienza | **1.0000** (7/7 componentes detectados) |
| Score Estructura | 97.1 / 100 |
| Score Coherencia | 80.0 / 100 |
| Eval loss | 0.6613 |
| Perplejidad | 1.94 |

---

## Arquitectura del Sistema

```
┌──────────────────────────────────────────────────────────────┐
│                    CAPA PRESENTACIÓN                         │
│   app.py (Streamlit 1.42.0)  ↔  motor_analisis_v9.py        │
├──────────────────────────────────────────────────────────────┤
│                    CAPA MODELOS                              │
│   src/llm_interface.py          src/rag_engine.py            │
│   Mistral-7B GGUF Q4_K_M        FAISS IndexFlatIP            │
│   (4.37 GB, inferencia CPU)     19,584 fragmentos legales    │
├──────────────────────────────────────────────────────────────┤
│                    CAPA PROCESAMIENTO                        │
│   src/pdf_processor.py          src/data_extractor.py        │
│   pdfplumber → PyMuPDF           Extractor Motor v4          │
├──────────────────────────────────────────────────────────────┤
│                    CAPA VALIDACIÓN DUAL                      │
│   src/validador_estructura.py   src/validador_coherencia.py  │
│   Score Estructura (7 comp.)    Score Coherencia (fidelidad) │
├──────────────────────────────────────────────────────────────┤
│                    CAPA MÉTRICAS                             │
│   src/metrics_calculator.py     src/dashboard_analyzer.py   │
├──────────────────────────────────────────────────────────────┤
│                    CAPA UTILIDADES                           │
│   src/config.py                 src/utils.py                 │
└──────────────────────────────────────────────────────────────┘
```

---

## Stack Tecnológico

| Componente | Tecnología | Detalle |
|---|---|---|
| **LLM base** | Mistral-7B-Instruct-v0.3 | Fine-tuning QLoRA r=16, α=32 |
| **Cuantización** | GGUF Q4_K_M | 4.37 GB, inferencia en CPU |
| **Motor de inferencia** | llama-cpp-python | Contexto 8,192 tokens |
| **Embeddings** | intfloat/multilingual-e5-base | 768 dimensiones |
| **Índice vectorial** | FAISS IndexFlatIP | 19,584 fragmentos |
| **Corpus legal** | COIP, Constitución, COFJ, COGEP | Legislación ecuatoriana |
| **Interfaz** | Streamlit | 1.42.0 |
| **Despliegue** | HuggingFace Spaces (Docker) | Python 3.13 |
| **Dataset** | 152 sentencias penales anotadas | 7 componentes Atienza |

---

## Metodología: 7 Componentes de Atienza

El sistema verifica que cada análisis generado contenga los 7 componentes de control lógico de la motivación judicial:

| # | Componente | Sub-componentes verificados |
|---|---|---|
| 1 | Narración de los hechos | — |
| 2 | Problema jurídico | — |
| 3 | Cuestiones | Cuestión normativa / Cuestión fáctica |
| 4 | Respuestas a las cuestiones | Respuesta normativa / Respuesta fáctica |
| 5 | Razones | Ratio decidendi / Obiter dicta |
| 6 | Solución al problema | — |
| 7 | Decisión | — |

---

## Instalación Local

### Requisitos previos

- Python 3.11+
- 8 GB RAM mínimo (16 GB recomendado)
- El modelo GGUF se descarga por separado (4.37 GB)

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/demianrosv/auditor-judicial-v7.git
cd auditor-judicial-v7

# 2. Crear y activar entorno virtual
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Instalar dependencias
pip install -r requirements_docker.txt

# 4. Descargar el modelo GGUF (~4.37 GB)
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='demianros/mistral-7b-legal-ecuatoriano-v5-gguf',
    filename='mistral-legal-v7-q4_k_m.gguf',
    local_dir='models/'
)
print('Modelo descargado en models/')
"

# 5. Ejecutar la aplicación
streamlit run app.py
```

La interfaz estará disponible en `http://localhost:8501`

---

## Despliegue en HuggingFace Spaces

```bash
# Configurar token HuggingFace (permiso Write requerido)
set HF_TOKEN=hf_tu_token_aqui         # Windows
# export HF_TOKEN=hf_tu_token_aqui   # Linux / macOS

# Ejecutar script de despliegue automatizado
python deploy_to_huggingface.py
```

El script sube el código fuente y los artefactos RAG al Space. El modelo GGUF **no se sube al repositorio**: se descarga en runtime desde HuggingFace Hub en la primera ejecución (~10–15 min).

**Demo pública:** https://huggingface.co/spaces/demianros/auditor-judicial-ia-v7

---

## Notebook de Entrenamiento

El archivo `Tesis_analisis_sentenciav7f.ipynb` documenta el pipeline completo de desarrollo:

| Bloque | Contenido |
|---|---|
| 1 | Infraestructura (Google Colab Pro, GPU A100) |
| 2 | Ingeniería de datos: dataset unificado de 152 sentencias |
| 3 | Fine-Tuning QLoRA v7 (r=16, α=32, 3 épocas) |
| 4 | Fusión de adaptadores LoRA y pruebas de generación |
| 5 | Auditoría de calidad del dataset |
| 6 | Conversión GGUF: Q4_K_M, Q5_K_M, Q6_K |
| 7 | Construcción del sistema RAG (FAISS + multilingual-e5-base) |
| 8 | Motor de auditoría v4 y despliegue en HuggingFace Spaces |

**Requisito de cómputo:** Google Colab Pro con GPU A100 (≥25 GB VRAM) o equivalente.

---

## Estructura del Repositorio

```
auditor-judicial-v7/
├── app.py                              # Punto de entrada Streamlit
├── motor_analisis_v9.py                # Motor de análisis principal
├── deploy_to_huggingface.py            # Script CI/CD HuggingFace
├── Dockerfile                          # Imagen Docker (HF Spaces)
├── requirements_docker.txt             # Dependencias de producción
├── Tesis_analisis_sentenciav7f.ipynb   # Notebook de entrenamiento
├── sentencias_atienza_v7.json          # Dataset: 152 sentencias anotadas
├── src/
│   ├── __init__.py
│   ├── config.py                       # Configuración y constantes
│   ├── utils.py                        # Utilidades comunes
│   ├── llm_interface.py                # Interfaz Mistral-7B GGUF
│   ├── rag_engine.py                   # Motor RAG + FAISS
│   ├── pdf_processor.py                # Extracción PDF multi-backend
│   ├── data_extractor.py               # Extractor de datos críticos
│   ├── validador_estructura.py         # Validación 7 componentes Atienza
│   ├── validador_coherencia.py         # Validación fidelidad factual
│   ├── metrics_calculator.py           # F1-Score Atienza y métricas
│   └── dashboard_analyzer.py          # Orquestador del pipeline
├── data/                               # Artefactos RAG (Git LFS)
│   ├── corpus_legal.index              # Índice FAISS (~56 MB)
│   ├── fragmentos_legales.jsonl        # Corpus fragmentado (~36 MB)
│   └── id_mapping.pkl                  # Mapeo IDs FAISS
└── models/
    └── .gitkeep                        # Reservado para GGUF (no incluido)
```

---

## Corpus Legal (RAG)

| Fuente | Fragmentos |
|---|---|
| Código Orgánico Integral Penal (COIP) | 766 |
| Constitución de la República del Ecuador | 322 |
| Tratados internacionales de DD.HH. | 265 |
| Sentencias penales de referencia | 9,669 |
| COGEP, COFJ y normativa conexa | 8,562 |
| **Total** | **19,584** |

---

## Archivos Excluidos del Repositorio

| Archivo / Directorio | Motivo |
|---|---|
| `models/*.gguf` | Tamaño 4.37 GB; descarga en runtime desde HF Hub |
| `Lib/`, `Scripts/`, `Include/` | Entorno virtual local (no versionable) |
| `__pycache__/`, `*.pyc` | Bytecode compilado |
| `.cache/` | Caché local de HuggingFace |
| `*.old`, `* - copia.*` | Versiones obsoletas de desarrollo |
| `app_auditoria_v7.py`, `app_hf.py`, `app_local.py` | Versiones previas reemplazadas |
| `fix_rutas.py`, `test_*.py` | Scripts temporales de depuración |
| `setup_local.py`, `upload_*.py` | Utilitarios de configuración local |
| `pyvenv.cfg` | Configuración del entorno virtual |
| `*.pdf` (sentencias) | Datos procesales potencialmente sensibles |
| `logs/`, `resultados/`, `res_*/` | Resultados de pruebas locales |
| `tt_analisis_positivista_DR.docx` | Documento privado de tesis |

---

## Licencia

Distribuido bajo la licencia **Apache 2.0**. Consulta el archivo [LICENSE](LICENSE) para los términos completos.

---

## Autoría

| | |
|---|---|
| **Autor** | Damián de Paul Rosero Vinueza |
| **Directora de tesis** | Dra. Alexandra Cristina González Eras, Ph.D. |
| **Institución** | Universidad Técnica Particular de Loja (UTPL) |
| **Programa** | Maestría en Inteligencia Artificial Aplicada |
| **Período** | Mayo 2025 — Febrero 2026 |

---

## Referencias

- Atienza, M. (2013). *Curso de argumentación jurídica*. Trotta.
- Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.
- Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019.
- Constitución de la República del Ecuador (2008). Art. 76 núm. 7 lit. l).

---
---

# Auditor Judicial IA — Judicial Motivation Analysis *(English)*

> Functional prototype for automated analysis of judicial motivation in Ecuadorian criminal sentences, based on Manuel Atienza's 7-component logical control methodology.

**Live demo:** https://huggingface.co/spaces/demianros/auditor-judicial-ia-v7

### Quick start

```bash
git clone https://github.com/demianrosv/auditor-judicial-v7.git
cd auditor-judicial-v7
pip install -r requirements_docker.txt
# Download GGUF model (4.37 GB) — see full Spanish instructions above
streamlit run app.py
```

### Tech stack

- **LLM:** Mistral-7B-Instruct-v0.3, QLoRA fine-tuned (r=16, α=32), GGUF Q4_K_M
- **RAG:** FAISS + multilingual-e5-base, 19,584 legal fragments (Ecuadorian law)
- **Validation:** Dual system — Structure Score (7 Atienza components) + Coherence Score
- **Interface:** Streamlit 1.42.0 · **Deployment:** HuggingFace Spaces (Docker, Python 3.13)

### License

Apache 2.0 — see [LICENSE](LICENSE)
