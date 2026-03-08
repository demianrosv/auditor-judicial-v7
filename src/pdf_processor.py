"""
pdf_processor.py - Extracción de texto de sentencias judiciales en formato PDF

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Implementa una estrategia multi-backend con degradación ordenada para garantizar
la extracción de texto en sentencias con distintos niveles de complejidad tipográfica:
    1. pdfplumber  — preservación de layout; preferido para documentos estructurados
    2. pdfminer.six — extracción robusta ante codificaciones no estándar
    3. PyPDF2      — fallback ligero para documentos de estructura simple

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
""" # v7

from pathlib import Path
from typing import Optional, Dict, List, Tuple
import re

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False

try:
    from pdfminer.high_level import extract_text as pdfminer_extract
    PDFMINER_AVAILABLE = True
except ImportError:
    PDFMINER_AVAILABLE = False

from .utils import setup_logger, limpiar_texto

logger = setup_logger(__name__)


class PDFProcessor:
    """Procesador de PDFs para extracción de texto de sentencias penales ecuatorianas.

    Implementa degradación ordenada entre backends de extracción (pdfplumber →
    pdfminer.six → PyPDF2), seleccionando automáticamente el método que produce
    texto suficiente para el pipeline de análisis de motivación judicial.

    El texto extraído alimenta el motor RAG (FAISS + all-mpnet-base-v2) y el
    extractor de secciones (DataExtractor), por lo que la calidad de esta etapa
    incide directamente en la precisión del Score Global Atienza.
    """ # v7

    def __init__(self, metodo_preferido: str = "auto"):
        """Inicializa el procesador y verifica la disponibilidad de backends.

        Args:
            metodo_preferido: Estrategia de selección de backend. ``"auto"`` aplica
                el orden de calidad predefinido; valores alternativos: ``"pdfplumber"``,
                ``"pypdf2"``, ``"pdfminer"``.
        """ # v7
        self.metodo_preferido = metodo_preferido
        self._verificar_backends()

        logger.info(f"[PDF] PDFProcessor inicializado (método: {metodo_preferido})")

    def _verificar_backends(self):
        """Detecta los backends de extracción PDF disponibles en el entorno de ejecución.

        Lanza ``ImportError`` si ningún backend está instalado, ya que sin extracción
        de texto no es posible iniciar el pipeline de análisis de motivación judicial.
        """ # v7
        backends = []

        if PDFPLUMBER_AVAILABLE:
            backends.append("pdfplumber")
        if PYPDF2_AVAILABLE:
            backends.append("PyPDF2")
        if PDFMINER_AVAILABLE:
            backends.append("pdfminer")

        if not backends:
            raise ImportError(
                "No hay backends de PDF disponibles. Instala al menos uno:\n"
                "  pip install pdfplumber PyPDF2 pdfminer.six"
            )

        logger.info(f"   [OK] Backends disponibles: {', '.join(backends)}")
        self.backends_disponibles = backends

    def extraer_texto(
        self,
        pdf_path: str,
        limpiar: bool = True
    ) -> Tuple[str, Dict]:
        """Extrae el texto completo de un PDF aplicando degradación ordenada entre backends.

        Itera sobre los backends disponibles según el orden de calidad establecido en
        ``_decidir_orden_metodos``. Acepta el primer resultado que supere el umbral mínimo
        de 100 caracteres, garantizando que fragmentos vacíos o corruptos no avancen
        al pipeline RAG.

        Args:
            pdf_path: Ruta al archivo PDF de la sentencia judicial a procesar.
            limpiar: Si es ``True``, aplica ``limpiar_texto`` para normalizar el texto
                antes de indexarlo en FAISS.

        Returns:
            Tupla ``(texto_extraido, metadata)`` donde ``metadata`` incluye nombre de
            archivo, método de extracción utilizado, longitud en caracteres/palabras
            y número de páginas.

        Raises:
            FileNotFoundError: Si la ruta especificada no existe en el sistema de archivos.
            Exception: Si todos los backends disponibles fallan en la extracción.
        """ # v7
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF no encontrado: {pdf_path}")

        logger.info(f"[PDF] Extrayendo texto de: {pdf_path.name}")

        # Determina la secuencia de backends según el modo de selección configurado # v7
        metodos = self._decidir_orden_metodos()

        texto = None
        metodo_exitoso = None
        errores = []

        # Itera en orden de calidad; avanza al siguiente backend ante fallo o texto insuficiente # v7
        for metodo in metodos:
            try:
                logger.debug(f"   Intentando con {metodo}...")

                if metodo == "pdfplumber":
                    texto = self._extraer_pdfplumber(pdf_path)
                elif metodo == "pypdf2":
                    texto = self._extraer_pypdf2(pdf_path)
                elif metodo == "pdfminer":
                    texto = self._extraer_pdfminer(pdf_path)

                if texto and len(texto.strip()) > 100:  # Mínimo 100 caracteres
                    metodo_exitoso = metodo
                    logger.info(f"   [OK] Extracción exitosa con {metodo}")
                    break
                else:
                    errores.append(f"{metodo}: Texto muy corto ({len(texto)} chars)")

            except Exception as e:
                errores.append(f"{metodo}: {str(e)[:100]}")
                logger.debug(f"   [WARN]? {metodo} falló: {str(e)[:50]}")
                continue

        # Falla explícita si ningún backend produjo texto válido # v7
        if not texto or not metodo_exitoso:
            error_msg = "Todos los métodos de extracción fallaron:\n" + "\n".join(errores)
            logger.error(f"? {error_msg}")
            raise Exception(error_msg)

        # Normalización del texto antes de su indexación en el motor RAG # v7
        if limpiar:
            texto_original = texto
            texto = limpiar_texto(texto)
            logger.debug(f"   Texto limpiado: {len(texto_original)} -> {len(texto)} chars")

        # Genera el diccionario de metadatos para trazabilidad del documento procesado # v7
        metadata = {
            'archivo': pdf_path.name,
            'ruta_completa': str(pdf_path),
            'metodo_extraccion': metodo_exitoso,
            'longitud_caracteres': len(texto),
            'longitud_palabras': len(texto.split()),
            'num_paginas': self._contar_paginas(pdf_path)
        }

        logger.info(f"   [OK] Extraído: {metadata['longitud_palabras']:,} palabras, "
                   f"{metadata['num_paginas']} páginas")

        return texto, metadata

    def _decidir_orden_metodos(self) -> List[str]:
        """Determina la secuencia de backends a intentar según la estrategia configurada.

        En modo ``"auto"``, aplica el orden de calidad documentado:
        pdfplumber > pdfminer > PyPDF2. Con backend explícito, lo posiciona primero
        y añade los restantes como contingencia.

        Returns:
            Lista ordenada de identificadores de backend a intentar.
        """ # v7
        if self.metodo_preferido == "auto":
            # Orden de calidad descendente: preservación de layout > robustez > velocidad # v7
            orden = []
            if "pdfplumber" in self.backends_disponibles:
                orden.append("pdfplumber")
            if "pdfminer" in self.backends_disponibles:
                orden.append("pdfminer")
            if "PyPDF2" in self.backends_disponibles:
                orden.append("pypdf2")
            return orden
        else:
            # Prioriza el backend explícito; los restantes actúan como contingencia # v7
            orden = [self.metodo_preferido]
            for backend in self.backends_disponibles:
                backend_normalizado = backend.lower().replace("2", "")
                if backend_normalizado not in orden:
                    orden.append(backend_normalizado)
            return orden

    def _extraer_pdfplumber(self, pdf_path: Path) -> str:
        """Extrae texto página a página mediante pdfplumber, preservando el layout tipográfico.

        Preferido para sentencias con tablas o estructura de columnas, ya que pdfplumber
        respeta el orden de lectura visual mejor que los backends alternativos.

        Args:
            pdf_path: Ruta al archivo PDF a procesar.

        Returns:
            Texto extraído con páginas separadas por doble salto de línea.

        Raises:
            ImportError: Si pdfplumber no está instalado en el entorno.
        """ # v7
        if not PDFPLUMBER_AVAILABLE:
            raise ImportError("pdfplumber no disponible")

        texto_paginas = []

        with pdfplumber.open(pdf_path) as pdf:
            for i, pagina in enumerate(pdf.pages, 1):
                try:
                    texto = pagina.extract_text()
                    if texto:
                        texto_paginas.append(texto)
                except Exception as e:
                    logger.warning(f"   [WARN]? Error en página {i}: {str(e)[:50]}")
                    continue

        return "\n\n".join(texto_paginas)

    def _extraer_pypdf2(self, pdf_path: Path) -> str:
        """Extrae texto mediante PyPDF2, utilizado como fallback ligero.

        Menos preciso que pdfplumber en documentos con layout complejo, pero
        opera sin dependencias nativas y con menor consumo de memoria, lo que
        lo hace adecuado como último recurso en entornos con recursos limitados.

        Args:
            pdf_path: Ruta al archivo PDF a procesar.

        Returns:
            Texto extraído con páginas separadas por doble salto de línea.

        Raises:
            ImportError: Si PyPDF2 no está instalado en el entorno.
        """ # v7
        if not PYPDF2_AVAILABLE:
            raise ImportError("PyPDF2 no disponible")

        texto_paginas = []

        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)

            for i, pagina in enumerate(reader.pages, 1):
                try:
                    texto = pagina.extract_text()
                    if texto:
                        texto_paginas.append(texto)
                except Exception as e:
                    logger.warning(f"   [WARN]? Error en página {i}: {str(e)[:50]}")
                    continue

        return "\n\n".join(texto_paginas)

    def _extraer_pdfminer(self, pdf_path: Path) -> str:
        """Extrae texto mediante pdfminer.six con gestión nativa de codificaciones.

        Ofrece mayor tolerancia ante PDFs con codificaciones no estándar o fuentes
        embebidas irregulares, frecuentes en documentos judiciales digitalizados.

        Args:
            pdf_path: Ruta al archivo PDF a procesar.

        Returns:
            Texto extraído por pdfminer como cadena única.

        Raises:
            ImportError: Si pdfminer.six no está instalado en el entorno.
        """ # v7
        if not PDFMINER_AVAILABLE:
            raise ImportError("pdfminer.six no disponible")

        return pdfminer_extract(str(pdf_path))

    def _contar_paginas(self, pdf_path: Path) -> int:
        """Retorna el número de páginas del PDF para completar los metadatos del documento.

        Utiliza el backend disponible de mayor prioridad; retorna 0 ante cualquier
        error para no interrumpir el flujo principal del pipeline.

        Args:
            pdf_path: Ruta al archivo PDF del que se desea contar las páginas.

        Returns:
            Número entero de páginas, o ``0`` si no es posible determinarlo.
        """ # v7
        try:
            if PDFPLUMBER_AVAILABLE:
                with pdfplumber.open(pdf_path) as pdf:
                    return len(pdf.pages)
            elif PYPDF2_AVAILABLE:
                with open(pdf_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    return len(reader.pages)
            else:
                return 0
        except:
            return 0

    def extraer_por_paginas(
        self,
        pdf_path: str,
        paginas: Optional[List[int]] = None
    ) -> Dict[int, str]:
        """Extrae y normaliza el texto de un subconjunto de páginas de la sentencia.

        Permite focalizar la extracción en secciones específicas del documento
        (p. ej., la parte resolutiva o los considerandos) sin procesar el PDF completo,
        reduciendo el tiempo de indexación en el motor RAG.

        Args:
            pdf_path: Ruta al archivo PDF de la sentencia judicial.
            paginas: Lista de números de página con indexación base 1. Si es ``None``,
                extrae todas las páginas del documento.

        Returns:
            Diccionario ``{numero_pagina: texto_normalizado}`` con el contenido de
            cada página procesada.
        """ # v7
        pdf_path = Path(pdf_path)
        resultado = {}

        logger.info(f"[PDF] Extrayendo páginas específicas de: {pdf_path.name}")

        try:
            if PDFPLUMBER_AVAILABLE:
                with pdfplumber.open(pdf_path) as pdf:
                    total_paginas = len(pdf.pages)

                    if paginas is None:
                        paginas = list(range(1, total_paginas + 1))

                    for num_pag in paginas:
                        if 1 <= num_pag <= total_paginas:
                            texto = pdf.pages[num_pag - 1].extract_text()
                            if texto:
                                resultado[num_pag] = limpiar_texto(texto)
                        else:
                            logger.warning(f"   [WARN]? Página {num_pag} fuera de rango (1-{total_paginas})")

            elif PYPDF2_AVAILABLE:
                with open(pdf_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    total_paginas = len(reader.pages)

                    if paginas is None:
                        paginas = list(range(1, total_paginas + 1))

                    for num_pag in paginas:
                        if 1 <= num_pag <= total_paginas:
                            texto = reader.pages[num_pag - 1].extract_text()
                            if texto:
                                resultado[num_pag] = limpiar_texto(texto)

            logger.info(f"   [OK] Extraídas {len(resultado)} páginas")

        except Exception as e:
            logger.error(f"? Error extrayendo páginas: {e}")
            raise

        return resultado


# Interfaz funcional de acceso rápido al pipeline de extracción # v7
def extraer_texto_pdf(pdf_path: str, limpiar: bool = True) -> str:
    """Extrae el texto completo de un PDF mediante la configuración automática de PDFProcessor.

    Provee una interfaz simplificada para módulos que solo requieren el texto extraído
    sin acceder a los metadatos del documento procesado.

    Example:
        >>> from src.pdf_processor import extraer_texto_pdf
        >>> texto = extraer_texto_pdf("sentencia.pdf")
    """ # v7
    processor = PDFProcessor()
    texto, _ = processor.extraer_texto(pdf_path, limpiar)
    return texto