"""
config.py - Configuración centralizada del sistema Auditor Judicial IA

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
"""  # 

import os
from pathlib import Path
from typing import Dict, Any

class Config:
    """Configuración centralizada del sistema Auditor Judicial IA v2.1."""  # 

    # =========================================================================
    # INFORMACIÓN DE LA APLICACIÓN
    # =========================================================================
    APP_NAME        = "Sistema de Análisis de Motivación Judicial"
    APP_VERSION     = "2.1.0"
    APP_DESCRIPTION = "Metodología de Evaluación - 7 Componentes (Modelo Fine-tuned)"

    # =========================================================================
    # DIRECTORIOS
    # =========================================================================
    BASE_DIR         = Path(__file__).parent
    DATA_DIR         = BASE_DIR / "data"
    MODELS_DIR       = BASE_DIR / "models"
    EXPORTS_DIR      = BASE_DIR / "exports"
    LOGS_DIR         = BASE_DIR / "logs"
    EVALUACIONES_DIR = BASE_DIR / "evaluaciones_hitl"

    # Rutas del corpus RAG y artefactos FAISS.
    # RAGEngine resuelve en tiempo de ejecución la ruta disponible (ver rag_engine.py).  # 
    CORPUS_DIR       = DATA_DIR / "corpus_rag"
    EMBEDDINGS_DIR   = DATA_DIR / "embeddings"
    CORPUS_RAG_JSONL  = DATA_DIR / "fragmentos_legales.jsonl"
    CORPUS_RAG_INDEX  = DATA_DIR / "corpus_legal.index"
    CORPUS_RAG_MAP    = DATA_DIR / "id_mapping.pkl"
    FAISS_INDEX_FILE  = CORPUS_RAG_INDEX

    # =========================================================================
    # CONFIGURACIÓN DEL MODELO
    # =========================================================================

    # Modo de operación del LLM: determina qué backend de inferencia se activa.  # 
    LLM_MODE = os.getenv("LLM_MODE", "gguf")   # gguf | huggingface | mock

    # --- MODELO FINE-TUNED EN HUGGINGFACE ---
    HF_MODEL_ID       = os.getenv("HF_MODEL_ID", "demianros/mistral-7b-legal-ecuatoriano-v5-gguf")
    HF_USE_AUTH_TOKEN = os.getenv("HF_TOKEN", None)

    # --- MODELO GGUF LOCAL ---
    # Nombre del archivo GGUF descargado en runtime desde HuggingFace Hub.  # 
    GGUF_REPO_ID  = "demianros/mistral-7b-legal-ecuatoriano-v5-gguf"
    GGUF_FILENAME = os.getenv("GGUF_FILENAME", "mistral-legal-v7-q4_k_m.gguf")

    # =========================================================================
    # PARÁMETROS DE GENERACIÓN
    # =========================================================================

    # HuggingFace
    HF_MAX_TOKENS  = int(os.getenv("MAX_TOKENS",    "3200"))
    HF_TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
    HF_TOP_P       = 0.9
    HF_TOP_K       = 40
    HF_DO_SAMPLE   = True

    # GGUF
    # 3200 tokens de salida garantizan cobertura completa de los 7 componentes
    # Atienza, incluyendo los puntos resolutivos del componente 7, sin truncamiento.  # 
    GGUF_MAX_TOKENS  = int(os.getenv("MAX_TOKENS",    "3200"))
    GGUF_TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))

    # n_ctx ampliado a 8192 para acomodar el prompt estructural del motor v9,
    # cuyo tamaño oscila entre 5500 y 6500 tokens, más el margen de respuesta.  # 
    GGUF_N_CTX        = int(os.getenv("GGUF_N_CTX", "8192"))
    GGUF_N_THREADS    = int(os.getenv("GGUF_N_THREADS", "8"))
    GGUF_N_GPU_LAYERS = int(os.getenv("GGUF_N_GPU_LAYERS", "0"))  # 0 = inferencia exclusiva en CPU  # 

    # Alias generales
    MAX_TOKENS  = HF_MAX_TOKENS
    TEMPERATURE = HF_TEMPERATURE

    # =========================================================================
    # CONFIGURACIÓN DE HARDWARE
    # =========================================================================
    DEVICE  = os.getenv("DEVICE",  "auto")
    USE_4BIT = os.getenv("USE_4BIT", "false").lower() == "true"
    USE_8BIT = os.getenv("USE_8BIT", "false").lower() == "true"

    # =========================================================================
    # CONFIGURACIÓN DE INTERFAZ
    # =========================================================================
    GRADIO_SERVER_NAME    = "0.0.0.0"
    GRADIO_SERVER_PORT    = 7860
    STREAMLIT_SERVER_PORT = 8501

    # =========================================================================
    # CONFIGURACIÓN RAG
    # =========================================================================
    RAG_ENABLED              = os.getenv("RAG_ENABLED", "true").lower() == "true"
    RAG_TOP_K                = int(os.getenv("RAG_TOP_K", "5"))
    RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.7"))

    # =========================================================================
    # MÉTODOS DE UTILIDAD
    # =========================================================================

    @classmethod
    def get_model_path(cls) -> str:
        """
        Retorna la ruta absoluta del modelo según el modo de operación configurado.

        Para el modo GGUF, evalúa primero la variable de entorno GGUF_MODEL_PATH
        y luego busca el archivo en MODELS_DIR. No realiza descargas desde
        HuggingFace Hub; esa responsabilidad recae en llm_interface.py.

        Returns:
            str: Ruta al modelo activo o identificador HuggingFace Hub.

        Raises:
            ValueError: Si LLM_MODE contiene un valor no reconocido.
        """  # 
        if cls.LLM_MODE == "gguf":
            gguf_env = os.getenv("GGUF_MODEL_PATH")
            if gguf_env and Path(gguf_env).exists():
                return gguf_env
            local = cls.MODELS_DIR / cls.GGUF_FILENAME
            return str(local)
        elif cls.LLM_MODE == "huggingface":
            return cls.HF_MODEL_ID
        elif cls.LLM_MODE == "mock":
            return "mock"
        else:
            raise ValueError(
                f"LLM_MODE inválido: '{cls.LLM_MODE}'. "  # 
                "Opciones válidas: 'huggingface', 'gguf', 'mock'"  # 
            )

    @classmethod
    def create_directories(cls):
        """Inicializa la estructura de directorios requerida por el sistema."""  # 
        for d in [cls.DATA_DIR, cls.MODELS_DIR, cls.EXPORTS_DIR,
                  cls.LOGS_DIR, cls.EVALUACIONES_DIR,
                  cls.CORPUS_DIR, cls.EMBEDDINGS_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_config_dict(cls) -> Dict[str, Any]:
        """
        Retorna un diccionario estructurado con los parámetros de configuración activos.

        Returns:
            Dict[str, Any]: Configuración agrupada por sección funcional.
        """  # 
        return {
            'app_info':   {'name': cls.APP_NAME, 'version': cls.APP_VERSION},
            'model':      {'mode': cls.LLM_MODE, 'hf_model_id': cls.HF_MODEL_ID,
                           'gguf_file': cls.GGUF_FILENAME, 'gguf_n_ctx': cls.GGUF_N_CTX},
            'generation': {'max_tokens': cls.MAX_TOKENS, 'temperature': cls.TEMPERATURE,
                           'top_p': cls.HF_TOP_P, 'top_k': cls.HF_TOP_K},
            'hardware':   {'device': cls.DEVICE, 'use_4bit': cls.USE_4BIT,
                           'use_8bit': cls.USE_8BIT},
            'rag':        {'enabled': cls.RAG_ENABLED, 'top_k': cls.RAG_TOP_K,
                           'similarity_threshold': cls.RAG_SIMILARITY_THRESHOLD},
        }

    @classmethod
    def print_config(cls):
        """Imprime en consola el estado de configuración del sistema en formato legible."""  #
        print("\n" + "="*70)
        print(f"  CONFIGURACIÓN - {cls.APP_NAME} v{cls.APP_VERSION}")
        print("="*70)
        for section, values in cls.get_config_dict().items():
            print(f"\n  {section.upper()}:")
            for k, v in values.items():
                print(f"    • {k}: {v}")
        print("\n" + "="*70 + "\n")


# Inicializa directorios al importar el módulo para garantizar disponibilidad en runtime.  # 
Config.create_directories()