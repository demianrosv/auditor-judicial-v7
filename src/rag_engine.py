"""
rag_engine.py - Motor de recuperación semántica (RAG) para el sistema Auditor Judicial IA

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Implementa recuperación semántica mediante FAISS (IndexFlatIP) y el modelo
de embeddings ``intfloat/multilingual-e5-base`` (768 dimensiones), sobre un
corpus de 19 584 fragmentos del ordenamiento jurídico ecuatoriano (COIP, COGEP,
COFJ, Constitución).

Estrategia de resolución de rutas: detecta automáticamente los artefactos RAG
en múltiples ubicaciones para mantener compatibilidad entre entornos de desarrollo
y despliegue (HuggingFace Spaces / Docker):

    data/corpus_rag/fragmentos_legales.jsonl  — ruta estándar de producción
    data/fragmentos_legales.jsonl             — ruta del entorno de entrenamiento

    data/corpus_rag/faiss_index.bin           — índice estándar de producción
    data/corpus_legal.index                   — índice del entorno de entrenamiento
    data/embeddings/corpus_legal.index        — ruta alternativa de embeddings

    data/corpus_rag/id_mapping.pkl            — mapeo estándar de producción
    data/id_mapping.pkl                       — mapeo del entorno de entrenamiento

Si ningún artefacto está disponible, ``RAGEngine`` se inicializa en modo vacío
sin lanzar excepción, preservando la continuidad del pipeline de análisis.

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
""" # v7

import json
import pickle
import re
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from .utils import setup_logger

logger = setup_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# RESOLUCIÓN AUTOMÁTICA DE RUTAS
# ─────────────────────────────────────────────────────────────────────────────

def _resolver_ruta(base: Path, candidatos: List[str]) -> Optional[Path]:
    """Retorna la primera ruta existente entre los candidatos proporcionados.

    Permite al motor RAG localizar sus artefactos independientemente de si
    el sistema se ejecuta en desarrollo local, Colab o HuggingFace Spaces,
    sin requerir configuración manual de rutas por entorno.

    Args:
        base: Directorio raíz del proyecto (directorio padre de ``src/``).
        candidatos: Lista de rutas relativas a ``base``, ordenadas por prioridad.

    Returns:
        Objeto ``Path`` de la primera ruta existente, o ``None`` si ninguna existe.
    """ # v7
    for c in candidatos:
        p = base / c
        if p.exists():
            return p
    return None


def _detectar_rutas_rag(base: Path) -> Dict[str, Optional[Path]]:
    """Detecta automáticamente las rutas de los artefactos RAG en el sistema de archivos.

    Resuelve las tres rutas necesarias para inicializar el motor RAG —corpus JSONL,
    índice FAISS y mapeo de identificadores— admitiendo tanto la estructura de
    producción (``data/corpus_rag/``) como la del entorno de entrenamiento original.

    Args:
        base: Directorio raíz del proyecto desde el que se resuelven las rutas relativas.

    Returns:
        Diccionario con claves ``"corpus"``, ``"index"`` y ``"mapping"``, cada una
        apuntando al ``Path`` detectado o ``None`` si el artefacto no está disponible.
    """ # v7
    corpus = _resolver_ruta(base, [
        "data/corpus_rag/fragmentos_legales.jsonl",   # ruta estándar de producción # v7
        "data/fragmentos_legales.jsonl",               # ruta del entorno de entrenamiento # v7
    ])
    index = _resolver_ruta(base, [
        "data/corpus_rag/faiss_index.bin",             # índice estándar de producción # v7
        "data/corpus_legal.index",                     # índice del entorno de entrenamiento # v7
        "data/embeddings/corpus_legal.index",          # ruta alternativa de embeddings # v7
    ])
    mapping = _resolver_ruta(base, [
        "data/corpus_rag/id_mapping.pkl",              # mapeo estándar de producción # v7
        "data/id_mapping.pkl",                         # mapeo del entorno de entrenamiento # v7
    ])

    return {"corpus": corpus, "index": index, "mapping": mapping}


# ─────────────────────────────────────────────────────────────────────────────
# RAGEngine
# ─────────────────────────────────────────────────────────────────────────────

class RAGEngine:
    """Motor de recuperación semántica (RAG) con resolución automática de artefactos.

    Combina un índice FAISS de producto interior normalizado con el modelo
    ``intfloat/multilingual-e5-base`` para recuperar fragmentos del corpus
    jurídico ecuatoriano relevantes a cada componente Atienza evaluado.

    Implementa modo degradado: si los artefactos RAG no están disponibles,
    el motor se inicializa sin lanzar excepción, permitiendo que el pipeline
    de análisis continúe sin recuperación semántica y registrando advertencias
    trazables en el logger del módulo.
    """ # v7

    def __init__(
        self,
        corpus_path: str = None,
        index_path: str = None,
        id_mapping_path: str = None,
        model_name: str = "intfloat/multilingual-e5-base",
        base_dir: str = None,
    ):
        logger.info("[SETUP] Inicializando RAGEngine...")

        # Directorio raíz para resolución de rutas relativas de artefactos RAG # v7
        self._base = Path(base_dir) if base_dir else Path(__file__).parent.parent

        # ── Resolver rutas: rutas explícitas tienen precedencia sobre detección automática # v7
        if corpus_path and index_path and id_mapping_path:
            # Compatibilidad con llamadas que proveen rutas absolutas explícitas # v7
            rutas = {
                "corpus":  Path(corpus_path),
                "index":   Path(index_path),
                "mapping": Path(id_mapping_path),
            }
        else:
            rutas = _detectar_rutas_rag(self._base)

        # Registro de disponibilidad de artefactos para diagnóstico en despliegue # v7
        for nombre, ruta in rutas.items():
            if ruta:
                logger.info(f"   [OK] {nombre}: {ruta}")
            else:
                logger.warning(f"   [MISS] {nombre}: no encontrado")

        # ── Cargar corpus JSONL con los fragmentos del ordenamiento jurídico ecuatoriano # v7
        self.corpus: List[Dict] = []
        if rutas["corpus"] and rutas["corpus"].exists():
            logger.info(f"[CORPUS] Cargando desde {rutas['corpus']}")
            self.corpus = self._cargar_corpus(rutas["corpus"])
            logger.info(f"   [OK] {len(self.corpus):,} fragmentos")
        else:
            logger.warning("[WARN] Corpus JSONL no disponible — RAG en modo vacío")

        # ── Cargar índice FAISS para búsqueda por similitud coseno en espacio de 768 dim # v7
        self.index = None
        if rutas["index"] and rutas["index"].exists():
            logger.info(f"[INDEX] Cargando FAISS desde {rutas['index']}")
            self.index = faiss.read_index(str(rutas["index"]))
            logger.info(f"   [OK] {self.index.ntotal:,} vectores (dim={self.index.d})")
        else:
            logger.warning("[WARN] Índice FAISS no disponible — búsqueda desactivada")

        # ── Cargar mapeo FAISS-idx → corpus-idx para recuperar el fragmento original # v7
        self.id_mapping: Dict = {}
        if rutas["mapping"] and rutas["mapping"].exists():
            logger.info(f"[MAP] Cargando mapping desde {rutas['mapping']}")
            self.id_mapping = self._procesar_mapping(rutas["mapping"])
            logger.info(f"   [OK] {len(self.id_mapping)} entradas")
        else:
            logger.warning("[WARN] id_mapping no disponible — usando mapeo posicional")

        # ── Cargar modelo de embeddings solo si el índice FAISS está disponible # v7
        self.embedder = None
        if self.index is not None:
            logger.info(f"[EMBED] Cargando modelo: {model_name}")
            self.embedder = SentenceTransformer(model_name)
            logger.info("[OK] RAGEngine listo para búsquedas")
        else:
            logger.warning("[WARN] RAGEngine en modo vacío (sin índice)")

    # ─────────────────────────────────────────────────────────────────────────
    # CARGA DE DATOS
    # ─────────────────────────────────────────────────────────────────────────

    def _cargar_corpus(self, path: Path) -> List[Dict]:
        """Deserializa el corpus jurídico desde un archivo JSONL línea a línea.

        La lectura línea a línea con manejo individual de errores permite cargar
        corpus parcialmente corruptos sin abortar la inicialización del motor,
        registrando únicamente las primeras tres anomalías para no saturar el log.

        Args:
            path: Ruta al archivo ``fragmentos_legales.jsonl``.

        Returns:
            Lista de diccionarios, uno por fragmento del corpus jurídico.
        """ # v7
        fragmentos = []
        errores = 0
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for i, linea in enumerate(f, 1):
                linea = linea.strip()
                if not linea:
                    continue
                try:
                    fragmentos.append(json.loads(linea))
                except json.JSONDecodeError as e:
                    errores += 1
                    if errores <= 3:
                        logger.warning(f"   [WARN] Error línea {i}: {str(e)[:50]}")
        if errores > 0:
            logger.warning(f"   {errores} líneas con errores (ignoradas)")
        return fragmentos

    def _procesar_mapping(self, path: Path) -> Dict:
        """Deserializa el mapeo de índices FAISS a posiciones del corpus.

        Gestiona tres estructuras de serialización posibles según el origen
        del artefacto: tupla LangChain (Docstore, Index_to_ID), diccionario
        directo, o estructura no estándar con degradación a mapeo posicional.

        Args:
            path: Ruta al archivo ``id_mapping.pkl``.

        Returns:
            Diccionario ``{faiss_idx: corpus_idx}`` para resolución de fragmentos,
            o diccionario vacío si la estructura no es reconocida (mapeo posicional).
        """ # v7
        with open(path, 'rb') as f:
            data = pickle.load(f)

        # Estructura LangChain: tupla (Docstore, {faiss_idx: doc_id}) # v7
        if isinstance(data, tuple) and len(data) == 2:
            logger.info("   [INFO] Estructura LangChain detectada")
            return data[1]

        # Diccionario nativo: {faiss_idx: corpus_idx} sin envoltura adicional # v7
        if isinstance(data, dict):
            logger.info("   [INFO] Diccionario de mapeo directo")
            return data

        # Estructura no reconocida: degradación a mapeo posicional implícito # v7
        logger.warning(f"   [WARN] Estructura {type(data)} no estándar — mapeo posicional")
        return {}

    # ─────────────────────────────────────────────────────────────────────────
    # BÚSQUEDA SEMÁNTICA
    # ─────────────────────────────────────────────────────────────────────────

    def _disponible(self) -> bool:
        """Verifica que el motor RAG disponga de índice, embedder y corpus cargados.

        Returns:
            ``True`` únicamente si los tres componentes están operativos; ``False``
            en cualquier escenario de modo degradado.
        """ # v7
        return self.index is not None and self.embedder is not None and len(self.corpus) > 0

    def buscar(
        self,
        query: str,
        top_k: int = 5,
        prefijo_query: str = "query: ",
        extraer_articulos: bool = True,
    ) -> List[Dict]:
        """Recupera los fragmentos jurídicos más relevantes para una consulta semántica.

        Codifica la consulta con el mismo modelo de embeddings utilizado durante
        la indexación del corpus, aplica búsqueda por producto interior normalizado
        (similitud coseno) en el índice FAISS y resuelve las posiciones de los
        fragmentos mediante el mapeo de identificadores.

        El prefijo ``"query: "`` sigue el protocolo de instrucción de
        ``intfloat/multilingual-e5-base``, requerido para una correcta alineación
        semántica entre consultas y pasajes del corpus.

        Args:
            query: Texto de consulta en lenguaje natural o términos jurídicos.
            top_k: Número máximo de fragmentos a recuperar.
            prefijo_query: Prefijo de instrucción exigido por el modelo E5.
            extraer_articulos: Si es ``True``, infiere número de artículo y fuente
                normativa cuando no están presentes en los metadatos del fragmento.

        Returns:
            Lista de diccionarios con los fragmentos recuperados, enriquecidos con
            ``similarity_score``, ``_faiss_index`` y ``_corpus_index``.
            Retorna lista vacía si el motor opera en modo degradado.
        """ # v7
        if not self._disponible():
            logger.warning("[RAG] No disponible — devolviendo lista vacía")
            return []

        query_emb = self.embedder.encode(
            [f"{prefijo_query}{query}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        scores, indices = self.index.search(query_emb.astype('float32'), top_k)

        resultados = []
        for score, faiss_idx in zip(scores[0], indices[0]):
            if faiss_idx == -1:
                continue

            corpus_idx = self.id_mapping.get(faiss_idx, faiss_idx)
            if not isinstance(corpus_idx, int):
                corpus_idx = int(faiss_idx)

            if 0 <= corpus_idx < len(self.corpus):
                frag = self.corpus[corpus_idx].copy()
                frag['similarity_score'] = float(score)
                frag['_faiss_index']     = int(faiss_idx)
                frag['_corpus_index']    = int(corpus_idx)

                if extraer_articulos:
                    metadata = frag.get('metadata') or {}
                    texto = (frag.get('texto') or frag.get('text') or
                             frag.get('contenido') or frag.get('page_content') or
                             metadata.get('text') or '')
                    if not frag.get('articulo'):
                        frag['articulo_extraido'] = self._extraer_articulo(texto)
                    if not frag.get('fuente'):
                        frag['fuente_extraida'] = self._extraer_fuente(texto)

                resultados.append(frag)
            else:
                logger.warning(f"   [WARN] Índice fuera de rango: {corpus_idx}/{len(self.corpus)}")

        return resultados

    def buscar_por_delito(self, delito: str, top_k: int = 5) -> List[Dict]:
        """Recupera fragmentos jurídicos relevantes para un tipo penal específico del COIP.

        Utiliza consultas preformuladas con terminología jurídica especializada
        para cada tipo penal catalogado, maximizando la precisión de recuperación
        frente a consultas genéricas. Para delitos no catalogados, construye una
        consulta compuesta con el nombre del delito y la referencia al COIP.

        Args:
            delito: Nombre del tipo penal (p. ej., ``"femicidio"``, ``"robo"``).
            top_k: Número máximo de fragmentos a recuperar.

        Returns:
            Lista de fragmentos jurídicos recuperados por similitud semántica.
        """ # v7
        if not self._disponible():
            return []

        queries = {
            'femicidio':  "femicidio violencia género muerte mujer artículos COIP Ecuador",
            'asesinato':  "asesinato homicidio doloso premeditación muerte artículos COIP",
            'homicidio':  "homicidio culposo doloso muerte persona artículos COIP",
            'lesiones':   "lesiones graves leves heridas persona artículos COIP",
            'robo':       "robo agravado violencia intimidación artículos COIP",
            'hurto':      "hurto apropiación sin violencia artículos COIP",
            'violación':  "violación abuso sexual acceso carnal artículos COIP",
            'tráfico':    "tráfico drogas sustancias estupefacientes artículos COIP",
            'extorsión':  "extorsión amenaza intimidación dinero artículos COIP",
            'secuestro':  "secuestro privación libertad persona artículos COIP",
        }
        query = queries.get(
            delito.lower().strip(),
            f"{delito} tipo penal delito artículos COIP Ecuador",
        )
        logger.info(f"[RAG] Búsqueda por delito: {delito}")
        return self.buscar(query, top_k)

    # ─────────────────────────────────────────────────────────────────────────
    # FORMATEO DE CONTEXTO
    # ─────────────────────────────────────────────────────────────────────────

    def formatear_contexto_legal(
        self,
        fragmentos: List[Dict],
        max_chars: int = 2000,
        extraer_articulos: bool = True,
    ) -> str:
        """Formatea los fragmentos recuperados como contexto legal para el prompt del LLM.

        Distribuye el presupuesto de caracteres equitativamente entre fragmentos
        para evitar que un solo artículo extenso del COIP agote el contexto
        disponible, con límites individuales de entre 300 y 600 caracteres.

        Normaliza las claves de texto y metadatos para mantener compatibilidad
        con los dos esquemas de corpus soportados: formato de producción
        (``texto``, ``fuente``, ``articulos_citados``) y formato de entrenamiento
        (``text``, ``metadata.text``, ``metadata.articulo``).

        Args:
            fragmentos: Lista de fragmentos producida por ``buscar()`` o ``buscar_por_delito()``.
            max_chars: Presupuesto total de caracteres para el bloque de contexto.
            extraer_articulos: Si es ``True``, infiere número de artículo y fuente
                cuando no están presentes en los metadatos.

        Returns:
            Cadena formateada con bloques etiquetados por relevancia, lista para
            su inserción directa en el prompt del modelo Mistral fine-tuned.
            Retorna cadena vacía si la lista de fragmentos está vacía.
        """ # v7
        if not fragmentos:
            return ""

        # Distribución equitativa del presupuesto para evitar dominancia de un fragmento largo # v7
        max_por_fragmento = max_chars // max(len(fragmentos), 1)
        max_por_fragmento = max(300, min(max_por_fragmento, 600))

        partes = []
        chars = 0
        for i, frag in enumerate(fragmentos, 1):
            # Normalización de claves: formato producción (texto/fuente) y entrenamiento (text/metadata) # v7
            metadata = frag.get('metadata') or {}

            texto = (frag.get('texto') or frag.get('text') or
                     frag.get('contenido') or frag.get('page_content') or
                     metadata.get('text') or '')

            # Truncado por fragmento para respetar el presupuesto individual asignado # v7
            texto_truncado = texto[:max_por_fragmento]
            if len(texto) > max_por_fragmento:
                texto_truncado += '...'

            # Resolución del número de artículo con fallback a extracción heurística # v7
            articulo = (frag.get('articulo') or frag.get('article') or
                        frag.get('numero_articulo') or frag.get('articulo_extraido') or
                        metadata.get('articulo') or metadata.get('article') or
                        metadata.get('numero_articulo'))
            if not articulo and extraer_articulos:
                articulo = self._extraer_articulo(texto)
            articulo = articulo or "N/A"

            # Resolución de la fuente normativa con fallback a extracción heurística # v7
            fuente = (frag.get('fuente') or frag.get('source') or
                      frag.get('ley') or frag.get('fuente_extraida') or
                      metadata.get('fuente') or metadata.get('source') or
                      metadata.get('ley'))
            if not fuente:
                fuente = self._extraer_fuente(texto)

            score = frag.get('similarity_score', 0.0)
            parte = (
                f"[Fuente {i} — Relevancia {score:.3f}]\n"
                f"Art. {articulo} del {fuente}:\n"
                f"{texto_truncado}\n"
            )
            if chars + len(parte) > max_chars:
                break
            partes.append(parte)
            chars += len(parte)

        return "\n".join(partes)

    # ─────────────────────────────────────────────────────────────────────────
    # UTILIDADES
    # ─────────────────────────────────────────────────────────────────────────

    def _extraer_articulo(self, texto: str) -> str:
        """Infiere el número de artículo desde los primeros 300 caracteres de un fragmento.

        Heurística de respaldo cuando el campo ``articulo`` no está presente en los
        metadatos del fragmento del corpus, aplicada antes de formatear el contexto legal.

        Args:
            texto: Texto del fragmento jurídico del que se extrae la referencia normativa.

        Returns:
            Número de artículo como cadena, o ``"N/A"`` si no se detecta ninguna referencia.
        """ # v7
        if not texto:
            return "N/A"
        m = re.search(r'Art(?:ículo?)?\.?\s*(\d+)', texto[:300], re.IGNORECASE)
        return m.group(1) if m else "N/A"

    def _extraer_fuente(self, texto: str) -> str:
        """Infiere la fuente normativa desde los primeros 300 caracteres de un fragmento.

        Heurística de respaldo que detecta menciones explícitas de cuerpos normativos
        ecuatorianos (Constitución, COGEP, COFJ) con COIP como valor por defecto,
        dado que constituye la fuente dominante del corpus de fragmentos jurídicos.

        Args:
            texto: Texto del fragmento jurídico del que se infiere la fuente normativa.

        Returns:
            Denominación del cuerpo normativo: ``"Constitución"``, ``"COGEP"``,
            ``"COFJ"`` o ``"COIP"`` por defecto.
        """ # v7
        if not texto:
            return "COIP"
        t = texto[:300].upper()
        if "CONSTITUCIÓN" in t or "CONSTITUCION" in t:
            return "Constitución"
        if "COGEP" in t:
            return "COGEP"
        if "COFJ" in t:
            return "COFJ"
        return "COIP"

    def get_stats(self) -> Dict:
        """Retorna métricas de estado del motor RAG para monitoreo del pipeline.

        Returns:
            Diccionario con indicadores operativos: disponibilidad, tamaño del corpus,
            número de vectores FAISS, dimensión de embeddings y entradas del mapeo.
        """ # v7
        return {
            'disponible':     self._disponible(),
            'corpus_size':    len(self.corpus),
            'faiss_vectors':  self.index.ntotal if self.index else 0,
            'embedding_dim':  self.index.d      if self.index else 0,
            'mapping_entries': len(self.id_mapping),
        }


# ─────────────────────────────────────────────────────────────────────────────
# INTERFAZ DE ACCESO RÁPIDO
# ─────────────────────────────────────────────────────────────────────────────

def buscar_rapido(query: str, top_k: int = 5) -> List[Dict]:
    """Ejecuta una búsqueda semántica instantiando RAGEngine con configuración automática.

    Interfaz simplificada para módulos que realizan consultas puntuales al corpus
    jurídico sin necesidad de mantener una instancia persistente del motor RAG.

    Args:
        query: Texto de consulta en lenguaje natural o términos jurídicos del COIP.
        top_k: Número máximo de fragmentos a recuperar.

    Returns:
        Lista de fragmentos jurídicos recuperados por similitud semántica.
    """ # v7
    rag = RAGEngine()
    return rag.buscar(query, top_k)