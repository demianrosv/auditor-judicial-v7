"""
llm_interface.py - Interfaz unificada con el modelo de lenguaje para análisis de motivación judicial

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Gestiona la inferencia sobre el modelo Mistral-7B-Instruct-v0.3 con ajuste fino
QLoRA (r=16, α=32), cuantizado en formato GGUF Q4_K_M (4.37 GB) y servido
mediante llama-cpp-python en CPU con ventana de contexto de 8 192 tokens.

Soporta tres backends con selección automática por disponibilidad de dependencias:
    GGUF        — Mistral cuantizado Q4_K_M para inferencia en CPU (recomendado)
    HuggingFace — Modelo fine-tuned desde HF Hub (requiere GPU o RAM extendida)
    Mock        — Respuestas estructuradas simuladas para desarrollo y pruebas

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
""" # v7

import os
import torch
from typing import Dict, Optional
from pathlib import Path

from .utils import setup_logger
from .config import Config

logger = setup_logger(__name__)


class LLMInterface:
    """Interfaz unificada para generación de análisis de motivación judicial con LLM.

    Abstrae los tres backends de inferencia (GGUF, HuggingFace, Mock) tras una
    API común, permitiendo que el motor de análisis ``motor_analisis_v9.py`` opere
    independientemente del backend disponible en el entorno de despliegue.

    La selección automática de backend en modo ``"auto"`` prioriza la disponibilidad
    de dependencias: transformers > llama-cpp-python > Mock, garantizando operación
    continua del pipeline incluso en entornos con restricciones de hardware.
    """ # v7

    def __init__(
        self,
        model_path: Optional[str] = None,
        modo: str = "auto",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        model_repo: Optional[str] = None,
        model_file: Optional[str] = None,
    ):
        # ── Resolución de model_path con cadena de prioridad: argumento > env > Config # v7
        _env_gguf = os.getenv("GGUF_MODEL_PATH")
        if model_path:
            self.model_path = model_path
        elif _env_gguf and Path(_env_gguf).exists():
            self.model_path = _env_gguf
            logger.info(f"   [OK] Usando GGUF desde env: {_env_gguf}")
        elif modo in ("mock", "huggingface"):
            self.model_path = Config.HF_MODEL_ID if modo == "huggingface" else None
        else:
            try:
                self.model_path = Config.get_model_path()
            except Exception as e:
                logger.warning(f"   [WARN] No se pudo resolver model_path: {e}")
                self.model_path = None

        self.model_repo  = model_repo or Config.HF_MODEL_ID
        self.model_file  = model_file
        self.max_tokens  = max_tokens  or Config.MAX_TOKENS
        self.temperature = temperature or Config.TEMPERATURE

        # ── Selección de backend según disponibilidad de dependencias en el entorno # v7
        self.modo_real = self._decidir_backend(modo)
        logger.info(f"[LLM] Inicializando LLMInterface (modo: {self.modo_real})...")

        # ── Carga del modelo según el backend seleccionado # v7
        if self.modo_real == "huggingface":
            self.model, self.tokenizer = self._inicializar_huggingface()
        elif self.modo_real == "gguf":
            self.model     = self._inicializar_gguf()
            self.tokenizer = None
        else:  # mock
            self.model     = self._inicializar_mock()
            self.tokenizer = None

        logger.info("[OK] LLMInterface listo")

    # ──────────────────────────────────────────────────────────────────────────
    # SELECCIÓN DE BACKEND
    # ──────────────────────────────────────────────────────────────────────────

    def _decidir_backend(self, modo: str) -> str:
        """Determina el backend de inferencia según el modo solicitado y las dependencias disponibles.

        En modo ``"auto"``, aplica el orden de prioridad: transformers > llama-cpp-python > Mock.
        Para modos explícitos, retorna el valor sin verificación de disponibilidad,
        delegando el manejo de errores a los métodos de inicialización individuales.

        Args:
            modo: Identificador de backend solicitado: ``"auto"``, ``"gguf"``,
                ``"huggingface"`` o ``"mock"``.

        Returns:
            Identificador del backend efectivo que se utilizará para la inferencia.
        """ # v7
        if modo != "auto":
            return modo
        try:
            import transformers  # noqa
            logger.info("   transformers disponible → HuggingFace")
            return "huggingface"
        except ImportError:
            pass
        if self._gguf_disponible():
            logger.info("   llama-cpp disponible → GGUF")
            return "gguf"
        logger.warning("   Sin backends disponibles → Mock")
        return "mock"

    def _gguf_disponible(self) -> bool:
        """Verifica la disponibilidad de llama-cpp-python en el entorno de ejecución.

        Returns:
            ``True`` si ``llama_cpp`` puede importarse; ``False`` en caso contrario.
        """ # v7
        try:
            import llama_cpp  # noqa
            return True
        except ImportError:
            return False

    # ──────────────────────────────────────────────────────────────────────────
    # INICIALIZACIÓN DE BACKENDS
    # ──────────────────────────────────────────────────────────────────────────

    def _inicializar_gguf(self) -> "GGUFModel":
        """Carga el modelo Mistral GGUF Q4_K_M mediante llama-cpp-python para inferencia en CPU.

        Configura la ventana de contexto desde ``Config.GGUF_N_CTX`` (8 192 tokens)
        para evitar el error "Requested tokens exceed context window" en prompts
        con fragmentos RAG extensos. Ante cualquier fallo de carga, degrada
        automáticamente al backend Mock para preservar la continuidad del pipeline.

        Returns:
            Instancia de ``GGUFModel`` operativa, o ``MockModel`` si la carga falla.
        """ # v7
        logger.info("   [CONFIG] Inicializando modelo GGUF (CPU optimizado)")

        if not self.model_path:
            logger.error("   model_path no definido para GGUF")
            self.modo_real = "mock"
            return self._inicializar_mock()

        try:
            from llama_cpp import Llama

            logger.info(f"   [FILE] Cargando: {self.model_path}")

            # Config.GGUF_N_CTX (8192) reemplaza el valor fijo anterior de 4096 # v7
            # para admitir prompts con contexto RAG completo sin truncado del análisis # v7
            model = Llama(
                model_path=str(self.model_path),
                n_ctx=Config.GGUF_N_CTX,          # ← 8192 (antes era 4096)
                n_threads=Config.GGUF_N_THREADS,
                n_gpu_layers=Config.GGUF_N_GPU_LAYERS,
                verbose=False,
            )

            logger.info("   [OK] Modelo GGUF cargado")
            return GGUFModel(model)

        except Exception as e:
            logger.error(f"   Error cargando GGUF: {e}")
            logger.warning("   Fallback a modo Mock")
            self.modo_real = "mock"
            return self._inicializar_mock()

    def _inicializar_huggingface(self) -> tuple:
        """Carga el modelo fine-tuned desde HuggingFace Hub con cuantización adaptativa.

        Aplica cuantización BitsAndBytes en 4-bit (NF4) o 8-bit según la configuración
        de ``Config``, y distribuye capas entre CPU y disco mediante ``device_map``
        explícito para permitir la carga en entornos sin GPU dedicada.

        Las últimas 3 capas del transformer (índices 29-31) se descargan a disco
        para reducir el pico de uso de RAM durante la inicialización.

        Returns:
            Tupla ``(model, tokenizer)`` lista para inferencia, o ``(MockModel, None)``
            si la carga falla.
        """ # v7
        logger.info("   Inicializando modelo HuggingFace (fine-tuned)")
        logger.info(f"   Modelo: {self.model_repo}")

        try:
            from transformers import (
                AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            )

            quantization_config = None
            if Config.USE_4BIT:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            elif Config.USE_8BIT:
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)

            offload_dir = os.getenv("HF_HOME", "/tmp/huggingface")
            os.makedirs(offload_dir, exist_ok=True)

            device_map = {"model.embed_tokens": "cpu", "model.norm": "disk", "lm_head": "disk"}
            for i in range(32):
                device_map[f"model.layers.{i}"] = "cpu" if i < 29 else "disk"

            logger.info("   Descargando/cargando modelo (puede tomar 1-2 min)...")
            model = AutoModelForCausalLM.from_pretrained(
                self.model_repo,
                quantization_config=quantization_config,
                device_map=device_map,
                torch_dtype=torch.float16 if not quantization_config else None,
                low_cpu_mem_usage=True,
                token=Config.HF_USE_AUTH_TOKEN,
                offload_folder=offload_dir,
            )

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_repo, token=Config.HF_USE_AUTH_TOKEN
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.padding_side = "left"

            logger.info(f"   [OK] Modelo cargado ({model.num_parameters():,} params)")
            return model, tokenizer

        except Exception as e:
            logger.error(f"   Error cargando HuggingFace: {e}")
            logger.warning("   Fallback a modo Mock")
            self.modo_real = "mock"
            return self._inicializar_mock(), None

    def _inicializar_mock(self) -> "MockModel":
        """Inicializa el backend Mock para operación sin dependencias de inferencia.

        Returns:
            Instancia de ``MockModel`` con respuestas estructuradas predeterminadas.
        """ # v7
        logger.info("   Inicializando modelo Mock")
        return MockModel()

    # ──────────────────────────────────────────────────────────────────────────
    # GENERACIÓN — API PÚBLICA
    # ──────────────────────────────────────────────────────────────────────────

    def generar(self, prompt: str) -> str:
        """Genera el análisis de motivación judicial a partir de un prompt preformateado.

        Método principal invocado por ``motor_analisis_v9.py``. El prompt de entrada
        ya incluye las etiquetas ``[INST]...[/INST]`` del formato Mistral-Instruct,
        pero omite el token ``<s>`` inicial, que ``GGUFModel`` añade internamente
        cuando es necesario para la correcta decodificación del modelo.

        Args:
            prompt: Prompt completo en formato Mistral-Instruct con contexto RAG
                y texto de la sentencia incrustados.

        Returns:
            Análisis estructurado en los 7 componentes Atienza como cadena de texto.
        """ # v7
        logger.info("[LLM] Generando analisis de motivacion judicial...")
        logger.info(f"   [RELOAD] Iniciando generacion (max={self.max_tokens} tokens)...")

        if self.modo_real == "huggingface":
            analisis = self._generar_huggingface(prompt)
        elif self.modo_real == "gguf":
            analisis = self.model.generar(prompt, self.max_tokens, self.temperature)
        else:  # mock
            analisis = self.model.generar(prompt, self.max_tokens)

        num_tokens = len(analisis.split())
        num_chars  = len(analisis)
        logger.info(f"   [OK] Generados {num_tokens} tokens ({num_chars} caracteres)")
        return analisis

    def generar_analisis(
        self,
        texto_sentencia: str,
        contexto_rag: Optional[str] = None,
        datos_extraidos: Optional[Dict] = None,
    ) -> str:
        """Genera el análisis construyendo el prompt internamente desde el texto de la sentencia.

        Método de compatibilidad con flujos que no pre-construyen el prompt externamente.
        Delega la construcción en ``_construir_prompt`` y la inferencia en ``generar``.

        Args:
            texto_sentencia: Texto completo de la sentencia judicial a analizar.
            contexto_rag: Fragmentos jurídicos recuperados por el motor RAG (opcional).
            datos_extraidos: Metadatos estructurales producidos por ``DataExtractor`` (opcional).

        Returns:
            Análisis estructurado en los 7 componentes Atienza como cadena de texto.
        """ # v7
        logger.info("[LLM] Generando análisis (modo legacy)...")
        prompt = self._construir_prompt(texto_sentencia, contexto_rag, datos_extraidos)
        return self.generar(prompt)

    # ──────────────────────────────────────────────────────────────────────────
    # GENERACIÓN POR BACKEND
    # ──────────────────────────────────────────────────────────────────────────

    def _generar_huggingface(self, prompt: str) -> str:
        """Ejecuta la inferencia sobre el modelo HuggingFace con decodificación por muestreo.

        Trunca el prompt a 6 144 tokens para respetar la ventana de contexto del modelo
        fine-tuned y decodifica únicamente los tokens generados, excluyendo los tokens
        del prompt de entrada mediante indexado de la secuencia de salida.

        Args:
            prompt: Prompt completo en formato Mistral-Instruct.

        Returns:
            Texto generado sin tokens especiales, listo para evaluación Atienza.
        """ # v7
        import time

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=6144,
            padding=False,
        ).to(self.model.device)

        t0 = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=Config.HF_TOP_P,
                top_k=Config.HF_TOP_K,
                do_sample=Config.HF_DO_SAMPLE,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        elapsed = time.time() - t0
        respuesta = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        tokens_gen = len(outputs[0]) - inputs["input_ids"].shape[1]
        logger.info(f"   [OK] {tokens_gen} tokens en {elapsed:.1f}s ({tokens_gen/elapsed:.1f} tok/s)")
        return respuesta.strip()

    # ──────────────────────────────────────────────────────────────────────────
    # CONSTRUCTOR DE PROMPT LEGACY
    # ──────────────────────────────────────────────────────────────────────────

    def _construir_prompt(
        self,
        texto_sentencia: str,
        contexto_rag: Optional[str] = None,
        datos_extraidos: Optional[Dict] = None,
    ) -> str:
        """Construye el prompt en formato Mistral-Instruct para el análisis de motivación judicial.

        Estructura el prompt con la instrucción de rol (Juez Auditor), los metadatos
        estructurales de la sentencia, el contexto legal recuperado por RAG y el texto
        de la sentencia truncado a 6 000 caracteres. El token ``<s>`` se omite
        intencionalmente; ``GGUFModel.generar`` lo antepone si es necesario, evitando
        su duplicación cuando el prompt se construye externamente.

        Args:
            texto_sentencia: Texto completo de la sentencia judicial a analizar.
            contexto_rag: Fragmentos jurídicos recuperados por el motor RAG (opcional).
            datos_extraidos: Metadatos estructurales producidos por ``DataExtractor`` (opcional).

        Returns:
            Prompt completo en formato ``[INST]...[/INST]`` listo para inferencia.
        """ # v7
        partes = []

        # Apertura con [INST]; el token <s> lo gestiona GGUFModel para evitar duplicación # v7
        partes.append("[INST] Eres un Juez y Auditor Jurídico Experto. Tu misión es analizar "
                      "la sentencia proporcionada y extraer una motivación estructurada "
                      "siguiendo ESTRICTAMENTE la metodología de Manuel Atienza (7 puntos).")
        partes.append("")
        partes.append("TAREA:")
        partes.append("Actúa como un Juez Experto de Segunda Instancia y Auditor Jurídico. "
                      "Descompone la argumentación en 7 puntos: Narración de Hechos, "
                      "Problema Jurídico, Cuestiones, Respuestas, Ratio Decidendi/Obiter Dicta, "
                      "Solución y Decisión.")
        partes.append("")

        if datos_extraidos:
            partes.append("DATOS DE LA SENTENCIA:")
            for campo in ("numero_juicio", "delito", "fecha", "resultado"):
                if campo in datos_extraidos and datos_extraidos[campo]:
                    partes.append(f"- {campo.replace('_', ' ').title()}: {datos_extraidos[campo]}")
            partes.append("")

        if contexto_rag:
            partes.append("CONTEXTO LEGAL RELEVANTE:")
            partes.append(contexto_rag[:1000])
            partes.append("")

        partes.append("SENTENCIA:")
        partes.append(texto_sentencia[:6000])
        if len(texto_sentencia) > 6000:
            partes.append("\n[...texto truncado...]")
        partes.append("")

        partes.append("GENERA el análisis siguiendo EXACTAMENTE este formato:")
        partes.append("")
        for n, titulo in [
            (1, "NARRACIÓN DE HECHOS"),
            (2, "PROBLEMA JURÍDICO"),
            (3, "CUESTIONES Y SUBCUESTIONES"),
            (4, "RESPUESTAS A LAS CUESTIONES"),
            (5, "RATIO DECIDENDI Y OBITER DICTUM"),
            (6, "SOLUCIÓN AL PROBLEMA"),
            (7, "DECISIÓN"),
        ]:
            partes.append(f"**{n}. {titulo}**")
            partes.append("[contenido]")
            partes.append("")

        partes.append("[/INST]")
        return "\n".join(partes)

    def get_info(self) -> Dict:
        """Retorna los parámetros operativos actuales del LLMInterface para monitoreo.

        Returns:
            Diccionario con modo de inferencia, repositorio del modelo, límite de tokens,
            temperatura de muestreo y tamaño de ventana de contexto GGUF.
        """ # v7
        return {
            "modo":        self.modo_real,
            "model_repo":  self.model_repo,
            "max_tokens":  self.max_tokens,
            "temperature": self.temperature,
            "gguf_n_ctx":  Config.GGUF_N_CTX,
        }


# =============================================================================
# CLASES WRAPPER POR BACKEND
# =============================================================================

class GGUFModel:
    """Wrapper de inferencia para modelos GGUF cuantizados mediante llama-cpp-python.

    Implementa dos mecanismos complementarios para prevenir la generación de
    secuencias repetitivas degenerativas observadas en el Componente 7 (Decisión),
    donde el modelo agotaba los tokens disponibles replicando la misma frase
    dispositiva con variantes léxicas menores:

    1. Parámetros de muestreo anti-repetición en llama-cpp:
           repeat_penalty=1.15   — penaliza cada token según su aparición previa
           presence_penalty=0.3  — desincentiva cualquier token ya presente en la salida
           frequency_penalty=0.3 — desincentiva tokens proporcional a su frecuencia acumulada

    2. Secuencias de parada explícitas (``STOP_SEQUENCES``): el modelo detiene la
       generación al emitir cualquiera de los tokens de cierre de sentencia,
       garantizando que el análisis no supere el bloque dispositivo final.

    3. Postprocesado en ``_limpiar_output``: truncado por expresión regular como
       salvaguarda ante bucles residuales que no sean interceptados por los mecanismos anteriores.
    """ # v7

    # Tokens de parada: el modelo detiene la generación al emitir cualquiera de estos # v7
    STOP_SEQUENCES = [
        "[INST]",           # inicio de nuevo turno de instrucción — el análisis ya concluyó # v7
        "</s>",             # token EOS explícito del vocabulario Mistral # v7
        "CÚMPLASE",         # fórmula dispositiva de cierre en sentencias ecuatorianas # v7
        "CUMPLASE",         # variante ortográfica sin tilde diacrítica # v7
        "Notifíquese",      # fórmula procesal de cierre habitual en dispositivos judiciales # v7
        "Notifiquese",      # variante ortográfica sin tilde diacrítica # v7
    ]

    def __init__(self, model):
        self.model = model

    def generar(self, prompt: str, max_tokens: int, temperature: float) -> str:
        """Ejecuta la inferencia GGUF con parámetros anti-repetición y paradas explícitas.

        Antepone el token BOS ``<s>`` al prompt si no está presente, conforme al
        formato de tokenización de Mistral-Instruct. Ante error de contexto excedido,
        aplica reducción del prompt preservando el inicio (primeros 2 000 caracteres)
        y el cierre (últimos 3 000 caracteres) para mantener la instrucción y la sentencia.

        Args:
            prompt: Prompt en formato Mistral-Instruct, con o sin token ``<s>`` inicial.
            max_tokens: Número máximo de tokens a generar.
            temperature: Temperatura de muestreo para controlar la aleatoriedad.

        Returns:
            Texto generado, postprocesado por ``_limpiar_output`` para eliminar
            bucles residuales.

        Raises:
            Exception: Propaga excepciones no relacionadas con el límite de contexto.
        """ # v7
        # Garantiza exactamente un token BOS conforme al formato Mistral-Instruct # v7
        if not prompt.lstrip().startswith("<s>"):
            prompt_final = "<s>" + prompt
        else:
            prompt_final = prompt

        try:
            resultado = self.model(
                prompt_final,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.92,
                top_k=40,
                echo=False,
                # ── Parámetros de muestreo anti-repetición para el Componente 7 ─── # v7
                repeat_penalty=1.15,    # penaliza tokens según frecuencia de aparición previa # v7
                presence_penalty=0.3,   # desincentiva cualquier token ya presente en la salida # v7
                frequency_penalty=0.3,  # desincentiva tokens proporcional a frecuencia acumulada # v7
                # ── Paradas explícitas para delimitar el bloque dispositivo final ── # v7
                stop=self.STOP_SEQUENCES,
            )
            texto = resultado["choices"][0]["text"]
            return self._limpiar_output(texto)

        except Exception as e:
            err = str(e)
            if "context window" in err.lower() or "exceed" in err.lower():
                # Reducción del prompt preservando instrucción inicial y sentencia final # v7
                logger.warning("   [WARN] Contexto excedido, reduciendo prompt...")
                reducido = prompt_final[:2000] + "\n...\n" + prompt_final[-3000:]
                resultado = self.model(
                    reducido,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=0.92,
                    repeat_penalty=1.15,
                    presence_penalty=0.3,
                    frequency_penalty=0.3,
                    stop=self.STOP_SEQUENCES,
                    echo=False,
                )
                texto = resultado["choices"][0]["text"]
                return self._limpiar_output(texto)
            raise

    @staticmethod
    def _limpiar_output(texto: str) -> str:
        """Elimina bucles de repetición degenerativa residual en el texto generado.

        Actúa como salvaguarda de tercer nivel tras los parámetros anti-repetición
        y las secuencias de parada. Detecta la frase dispositiva repetitiva observada
        en el Componente 7 y trunca el texto a partir de su segunda aparición,
        conservando la primera instancia como parte legítima del análisis.

        También normaliza secuencias de cuatro o más líneas en blanco consecutivas
        a doble salto de línea para homogeneizar el formato de salida.

        Args:
            texto: Texto generado por el modelo GGUF antes del postprocesado.

        Returns:
            Texto saneado sin bucles repetitivos ni exceso de líneas en blanco.
        """ # v7
        if not texto:
            return texto

        import re

        # Patrón de la frase dispositiva que inicia el bucle degenerativo observado en logs # v7
        patron_bucle = re.compile(
            r'(Se dispone la realizaci[oó]n de la correspondiente '
            r'notificaci[oó]n a la autoridad competente para la '
            r'suspensi[oó]n de la licencia)',
            re.IGNORECASE,
        )
        matches = list(patron_bucle.finditer(texto))
        if len(matches) >= 2:
            # La primera aparición es legítima; se trunca a partir de la segunda # v7
            texto = texto[:matches[1].start()].rstrip()
            logger.info("   [FIX] Bucle de repetición detectado y truncado")

        # Normalización de espaciado vertical para homogeneizar el formato de salida # v7
        texto = re.sub(r'\n{4,}', '\n\n', texto)

        return texto.strip()


class MockModel:
    """Backend de inferencia simulado para desarrollo y pruebas sin dependencias de GPU.

    Genera respuestas estructuradas con los 7 componentes Atienza a partir de los
    metadatos extraídos del prompt (fecha, procesado, delito), permitiendo verificar
    el pipeline completo de análisis de motivación judicial sin cargar el modelo GGUF.
    """ # v7

    def generar(self, prompt: str, max_tokens: int = 2000) -> str:
        """Genera un análisis de motivación judicial simulado con los 7 componentes Atienza.

        Extrae fecha, procesado y delito desde el prompt mediante búsqueda de
        marcadores de campo, para personalizar mínimamente la respuesta simulada
        y facilitar la verificación de la trazabilidad del pipeline.

        Args:
            prompt: Prompt en formato Mistral-Instruct del que se extraen metadatos.
            max_tokens: Parámetro de compatibilidad con la firma de ``GGUFModel.generar``
                (no utilizado en el backend Mock).

        Returns:
            Análisis estructurado con los 7 componentes Atienza en formato Markdown.
        """ # v7
        fecha    = "fecha no especificada"
        procesado = "el procesado"
        delito   = "el delito investigado"

        if "Fecha del fallo:" in prompt:
            try:
                fecha = prompt.split("Fecha del fallo:")[1].split("\n")[0].strip()
            except Exception:
                pass
        if "Delito imputado:" in prompt:
            try:
                delito = prompt.split("Delito imputado:")[1].split("\n")[0].strip()
            except Exception:
                pass
        if "Procesado:" in prompt:
            try:
                procesado = prompt.split("Procesado:")[1].split("\n")[0].strip().split("(")[0].strip()
            except Exception:
                pass

        return (
            f"**1. NARRACIÓN DE HECHOS:**\n"
            f"El {fecha}, se produjeron los hechos que motivaron el presente proceso penal. "
            f"El ciudadano {procesado} fue llamado a juicio por el delito de {delito}.\n\n"
            f"**2. PROBLEMA JURÍDICO:**\n"
            f"¿La conducta de {procesado} se subsume en el tipo penal de {delito} del COIP, "
            f"existiendo prueba suficiente para resolver el caso?\n\n"
            f"**3. CUESTIONES Y SUBCUESTIONES:**\n"
            f"   Fáctica: ¿Existe prueba de cargo suficiente? a) ¿Pericia médico-legal? "
            f"b) ¿Testimonios directos? c) ¿Evidencia técnica?\n"
            f"   Derecho: ¿Qué normas del COIP y CRE aplican?\n\n"
            f"**4. RESPUESTAS A LAS CUESTIONES:**\n"
            f"   Fáctica: El Tribunal valoró la prueba conforme a las reglas de la sana crítica.\n"
            f"   Derecho: Se aplicaron los Arts. del COIP correspondientes.\n\n"
            f"**5. RATIO DECIDENDI Y OBITER DICTA:**\n"
            f"   Ratio decidendi: El fundamento central del fallo es la valoración probatoria.\n"
            f"   Obiter dicta: Consideraciones complementarias sobre el debido proceso.\n\n"
            f"**6. SOLUCIÓN AL PROBLEMA:**\n"
            f"El Tribunal resolvió conforme a derecho, aplicando los estándares probatorios "
            f"del sistema acusatorio ecuatoriano.\n\n"
            f"**7. DECISIÓN:**\n"
            f"[Dispositivo del fallo según el texto de la sentencia analizada.]\n"
        )


# Interfaz funcional de acceso rápido al pipeline de inferencia # v7
def generar_analisis_rapido(texto_sentencia: str, modo: str = "auto") -> str:
    """Genera el análisis de motivación judicial instanciando LLMInterface con configuración automática.

    Interfaz simplificada para módulos que realizan análisis puntuales sin necesidad
    de mantener una instancia persistente del LLMInterface entre llamadas.

    Args:
        texto_sentencia: Texto completo de la sentencia judicial a analizar.
        modo: Backend de inferencia: ``"auto"``, ``"gguf"``, ``"huggingface"`` o ``"mock"``.

    Returns:
        Análisis estructurado en los 7 componentes Atienza como cadena de texto.
    """ # v7
    llm = LLMInterface(modo=modo)
    return llm.generar_analisis(texto_sentencia)