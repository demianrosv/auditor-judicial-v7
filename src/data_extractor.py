"""
data_extractor.py - Extracción de datos estructurales de sentencias penales ecuatorianas

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Implementa el Motor de Extracción v4 mediante expresiones regulares compiladas
y optimizadas para el formato documental del sistema judicial ecuatoriano (COIP).
Extrae los campos críticos que identifican la sentencia antes del análisis de
motivación: fecha, número de juicio, procesado, víctima, tipo de delito,
resultado y tribunal emisor.

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
""" # v7

import re
from typing import Dict, Optional, List, Tuple
from datetime import datetime

from .utils import setup_logger, limpiar_texto, validar_fecha, MESES_ESPAÑOL

logger = setup_logger(__name__)


class DataExtractor:
    """Extractor de metadatos estructurales de sentencias judiciales ecuatorianas.

    Aplica un conjunto de patrones regex compilados y optimizados para el léxico
    jurídico del COIP y del sistema de administración de justicia ecuatoriano.
    Los datos extraídos se integran en el pipeline de análisis de motivación judicial
    como contexto estructural complementario a la evaluación de componentes Atienza.

    La compilación anticipada de patrones en ``__init__`` reduce la latencia de
    extracción en análisis por lotes de múltiples sentencias.
    """ # v7

    def __init__(self):
        """Inicializa el extractor compilando los patrones regex en memoria.

        La compilación anticipada mejora el rendimiento en análisis por lotes,
        ya que los objetos ``re.Pattern`` se reutilizan entre llamadas sin
        recompilar la expresión en cada invocación.
        """ # v7
        logger.info("? Inicializando DataExtractor...")

        # Compilación anticipada para reutilización eficiente en análisis por lotes # v7
        self.patrones = self._compilar_patrones()

        logger.info("[OK] DataExtractor listo")

    def _compilar_patrones(self) -> Dict:
        """Construye y compila el diccionario de patrones regex para extracción de campos.

        Cada patrón está calibrado para las variantes ortográficas y tipográficas
        habituales en sentencias digitalizadas del sistema judicial ecuatoriano,
        incluyendo abreviaciones de cuerpos normativos (COIP, COFJ) y fórmulas
        procesales estándar.

        Returns:
            Diccionario de objetos ``re.Pattern`` indexados por nombre de campo.
        """ # v7
        return {
            # Captura fechas en formato textual: "Quito, 15 de marzo de 2023" # v7
            'fecha_textual': re.compile(
                r'(?:Quito|Guayaquil|Cuenca|[\w\s]+),?\s+'
                r'(\d{1,2})\s+de\s+(\w+)\s+de(?:l)?\s+(\d{4})',
                re.IGNORECASE
            ),
            # Captura fechas en formato numérico: "15/03/2023" # v7
            'fecha_numerica': re.compile(
                r'(\d{2})/(\d{2})/(\d{4})'
            ),

            # Captura el identificador único del proceso judicial: "17282-2021-02275" # v7
            'numero_juicio': re.compile(
                r'(?:Juicio\s+N[oº°]?\.?\s*)?(\d{5}-\d{4}-\d{5})',
                re.IGNORECASE
            ),

            # Captura el nombre del sujeto procesal activo según COIP: procesado/acusado/imputado # v7
            'procesado_nombre': re.compile(
                r'(?:procesad[oa]|acusad[oa]|imputad[oa]|sentenciad[oa])[:\s]+([A-Z?É?ÓÚÑ\s]{3,50})',
                re.IGNORECASE
            ),

            # Captura el número de cédula de identidad ecuatoriana (10 dígitos) # v7
            'cedula': re.compile(
                r'(?:C\.?[CI]\.?|c[eé]dula)\s*[:\s]*(\d{10})',
                re.IGNORECASE
            ),

            # Captura el nombre de la víctima en contexto sintáctico explícito (con : o -) # v7
            'victima': re.compile(
                r'(?:v[ií]ctima|occis[oa]|fallecid[oa]|agraviad[oa]|ofendid[oa])'
                r'\s*[:\-]\s*'
                r'([A-Z?É?ÓÚÑ][a-záéíóúñ]+(?:\s+[A-Z?É?ÓÚÑ][a-záéíóúñ]+){1,3})',
                re.IGNORECASE
            ),

            # Captura el tipo penal conforme al catálogo de delitos del COIP # v7
            'delito': re.compile(
                r'(?:delito\s+de\s+|tipo\s+penal\s+de\s+|infracción\s+de\s+)?'
                r'(femicidio|asesinato|homicidio(?:\s+culposo)?(?:\s+doloso)?|'
                r'robo(?:\s+agravado)?|hurto|violaci[óo]n|'
                r'tr[áa]fico(?:\s+de\s+drogas)?|extorsi[óo]n|secuestro|'
                r'lesiones(?:\s+graves)?(?:\s+leves)?|abuso\s+sexual|'
                r'muerte\s+culposa|privaci[óo]n\s+de\s+libertad)',
                re.IGNORECASE
            ),

            # Detecta fórmulas dispositivas de condena en la parte resolutiva # v7
            'resultado_condenatorio': re.compile(
                r'(?:sentencia\s+)?condenatoria|'
                r'(?:se\s+)?condena|'
                r'culpable|'
                r'(?:declara\s+)?responsable',
                re.IGNORECASE
            ),
            # Detecta fórmulas dispositivas de absolución en la parte resolutiva # v7
            'resultado_absolutorio': re.compile(
                r'(?:sentencia\s+)?absolutoria|'
                r'(?:se\s+)?absuelve|'
                r'inocente|'
                r'no\s+responsable|'
                r'ratifica\s+estado\s+de\s+inocencia',
                re.IGNORECASE
            ),

            # Captura la denominación completa del Tribunal de Garantías Penales emisor # v7
            'tribunal': re.compile(
                r'(TRIBUNAL\s+DE\s+GARANT[?I]AS\s+PENALES[^.]{0,100})',
                re.IGNORECASE
            )
        }

    def extraer_datos(self, texto: str) -> Dict:
        """Orquesta la extracción de todos los campos críticos de una sentencia judicial.

        Ejecuta los extractores individuales en secuencia y consolida los resultados
        en un diccionario con metadatos de completitud. El porcentaje de completitud
        sirve como indicador de calidad del documento antes de avanzar al análisis
        de los componentes Atienza.

        Args:
            texto: Texto completo de la sentencia, preferiblemente ya normalizado
                mediante ``limpiar_texto``.

        Returns:
            Diccionario con los 7 campos extraídos más la clave ``_metadata``,
            que incluye ``campos_extraidos``, ``campos_totales`` y
            ``completitud_porcentaje``.
        """ # v7
        logger.info("[METRICS] Extrayendo datos críticos de sentencia...")

        # Normalización previa para reducir falsos negativos en el matching regex # v7
        texto = limpiar_texto(texto)

        # Invocación secuencial de extractores por campo # v7
        datos = {
            'fecha': self.extraer_fecha(texto),
            'numero_juicio': self.extraer_numero_juicio(texto),
            'procesado': self.extraer_procesado(texto),
            'victima': self.extraer_victima(texto),
            'delito': self.extraer_delito(texto),
            'resultado': self.extraer_resultado(texto),
            'tribunal': self.extraer_tribunal(texto)
        }

        # Métrica de completitud para calificación de calidad documental # v7
        campos_extraidos = sum(1 for v in datos.values() if v is not None)
        completitud = (campos_extraidos / len(datos)) * 100

        datos['_metadata'] = {
            'campos_extraidos': campos_extraidos,
            'campos_totales': len(datos) - 1,  # -1 por metadata
            'completitud_porcentaje': round(completitud, 1)
        }

        logger.info(f"   [OK] Extraídos {campos_extraidos}/7 campos ({completitud:.1f}%)")

        return datos

    def extraer_fecha(self, texto: str) -> Optional[str]:
        """Extrae la fecha de emisión de la sentencia desde el encabezado del documento.

        Prioriza el formato textual ("15 de marzo de 2023") por su mayor frecuencia
        en sentencias ecuatorianas; recurre al formato numérico como alternativa.
        La búsqueda se limita a los primeros 2 000 caracteres para evitar capturas
        erróneas de fechas citadas en la fundamentación.

        Returns:
            Fecha en formato ``"dd/mm/yyyy"`` o ``None`` si no se detecta ninguna.
        """ # v7
        # La fecha de emisión se ubica invariablemente en el encabezado del documento # v7
        texto_busqueda = texto[:2000]

        # Intento prioritario con formato textual, más habitual en encabezados judiciales # v7
        match = self.patrones['fecha_textual'].search(texto_busqueda)
        if match:
            dia, mes_texto, año = match.groups()
            mes = MESES_ESPAÑOL.get(mes_texto.lower())

            if mes:
                fecha = f"{dia.zfill(2)}/{mes}/{año}"
                if validar_fecha(fecha):
                    logger.debug(f"   Fecha encontrada: {fecha}")
                    return fecha

        # Fallback a formato numérico cuando no se detecta la variante textual # v7
        match = self.patrones['fecha_numerica'].search(texto_busqueda)
        if match:
            dia, mes, año = match.groups()
            fecha = f"{dia}/{mes}/{año}"
            if validar_fecha(fecha):
                logger.debug(f"   Fecha encontrada: {fecha}")
                return fecha

        logger.debug("   Fecha no encontrada")
        return None

    def extraer_numero_juicio(self, texto: str) -> Optional[str]:
        """Extrae el identificador único del proceso judicial en formato SATJE.

        El número de juicio (formato ``XXXXX-YYYY-ZZZZZ``) es el campo de mayor
        valor identificativo para la trazabilidad del expediente dentro del
        Sistema Automático de Trámite Judicial Ecuatoriano (SATJE).

        Returns:
            Número en formato ``"XXXXX-YYYY-ZZZZZ"`` o ``None`` si no se detecta.
        """ # v7
        texto_busqueda = texto[:3000]

        match = self.patrones['numero_juicio'].search(texto_busqueda)
        if match:
            numero = match.group(1)
            logger.debug(f"   Número de juicio: {numero}")
            return numero

        logger.debug("   Número de juicio no encontrado")
        return None

    def extraer_procesado(self, texto: str) -> Optional[Dict]:
        """Extrae el nombre y cédula del sujeto procesal activo (procesado/acusado).

        Reconoce las denominaciones procesales alternativas admitidas por el COIP
        (procesado, acusado, imputado, sentenciado) para maximizar la cobertura
        en sentencias de distintas etapas procedimentales.

        Returns:
            Diccionario con claves ``'nombre'`` y ``'cedula'`` (si se detectan),
            o ``None`` si no se identifica ningún dato del procesado.
        """ # v7
        texto_busqueda = texto[:5000]

        procesado = {}

        # Extracción del nombre completo del sujeto procesal # v7
        match_nombre = self.patrones['procesado_nombre'].search(texto_busqueda)
        if match_nombre:
            nombre = match_nombre.group(1).strip().title()
            procesado['nombre'] = nombre
            logger.debug(f"   Procesado: {nombre}")

        # Extracción del número de cédula de identidad ecuatoriana # v7
        match_cedula = self.patrones['cedula'].search(texto_busqueda)
        if match_cedula:
            cedula = match_cedula.group(1)
            procesado['cedula'] = cedula
            logger.debug(f"   Cédula: {cedula}")

        return procesado if procesado else None

    def extraer_victima(self, texto: str) -> Optional[str]:
        """Extrae el nombre de la víctima o del sujeto pasivo del delito.

        El patrón exige un delimitador explícito (``:``, ``-``) para reducir
        falsos positivos ante menciones incidentales del término "víctima"
        en la fundamentación jurídica de la sentencia.

        Returns:
            Nombre de la víctima en formato título, o ``None`` si no se detecta.
        """ # v7
        texto_busqueda = texto[:5000]

        match = self.patrones['victima'].search(texto_busqueda)
        if match:
            victima = match.group(1).strip().title()
            logger.debug(f"   Víctima: {victima}")
            return victima

        logger.debug("   Víctima no encontrada")
        return None

    def extraer_delito(self, texto: str) -> Optional[str]:
        """Extrae el tipo penal principal conforme al catálogo de infracciones del COIP.

        La detección se realiza sobre los primeros 5 000 caracteres para capturar
        la calificación jurídica inicial, evitando solapamientos con citas doctrinales
        o referencias a delitos distintos en la fundamentación.

        Returns:
            Denominación del tipo penal en formato oración, o ``None`` si no se detecta.
        """ # v7
        texto_busqueda = texto[:5000]

        match = self.patrones['delito'].search(texto_busqueda)
        if match:
            delito = match.group(1).capitalize()
            logger.debug(f"   Delito: {delito}")
            return delito

        logger.debug("   Delito no encontrado")
        return None

    def extraer_resultado(self, texto: str) -> Optional[str]:
        """Extrae el sentido del fallo judicial (condenatorio o absolutorio).

        La búsqueda abarca el texto completo porque la parte resolutiva puede
        ubicarse en cualquier posición del documento según el formato de la
        unidad judicial emisora.

        Returns:
            ``"CONDENATORIA"``, ``"ABSOLUTORIA"`` o ``None`` si no se determina.
        """ # v7
        # Búsqueda sobre el documento completo: la parte resolutiva puede aparecer al final # v7

        # Prioridad al fallo condenatorio por mayor frecuencia en el corpus de entrenamiento # v7
        if self.patrones['resultado_condenatorio'].search(texto):
            logger.debug("   Resultado: CONDENATORIA")
            return "CONDENATORIA"

        if self.patrones['resultado_absolutorio'].search(texto):
            logger.debug("   Resultado: ABSOLUTORIA")
            return "ABSOLUTORIA"

        logger.debug("   Resultado no determinado")
        return None

    def extraer_tribunal(self, texto: str) -> Optional[str]:
        """Extrae la denominación completa del Tribunal de Garantías Penales emisor.

        La búsqueda se restringe a los primeros 3 000 caracteres porque la
        identificación del órgano jurisdiccional figura en el encabezado
        o en el preámbulo de la sentencia.

        Returns:
            Denominación completa del tribunal, o ``None`` si no se detecta.
        """ # v7
        texto_busqueda = texto[:3000]

        match = self.patrones['tribunal'].search(texto_busqueda)
        if match:
            tribunal = match.group(1).strip()
            logger.debug(f"   Tribunal: {tribunal[:50]}...")
            return tribunal

        logger.debug("   Tribunal no encontrado")
        return None

    def validar_datos_extraidos(self, datos: Dict) -> Tuple[bool, List[str]]:
        """Verifica la coherencia e integridad mínima de los datos extraídos.

        Evalúa la presencia de los campos obligatorios para el análisis de
        motivación judicial y comprueba que el índice de completitud supere
        el umbral mínimo operativo del sistema (4 de 7 campos).

        Args:
            datos: Diccionario producido por ``extraer_datos()``.

        Returns:
            Tupla ``(es_valido, lista_de_errores)`` donde ``es_valido`` es ``True``
            únicamente si no se registra ningún error de validación.
        """ # v7
        errores = []

        # Verificación de campos obligatorios para la identificación unívoca del expediente # v7
        if not datos.get('numero_juicio'):
            errores.append("Falta número de juicio")

        if not datos.get('fecha'):
            errores.append("Falta fecha de sentencia")

        if not datos.get('procesado'):
            errores.append("Falta datos del procesado")

        if not datos.get('delito'):
            errores.append("Falta tipo de delito")

        if not datos.get('resultado'):
            errores.append("Falta resultado de sentencia")

        # Umbral mínimo de completitud para garantizar la calidad del análisis posterior # v7
        if datos.get('_metadata', {}).get('campos_extraidos', 0) < 4:
            errores.append("Completitud insuficiente (< 4 campos)")

        es_valido = len(errores) == 0

        return es_valido, errores

    def generar_resumen(self, datos: Dict) -> str:
        """Genera una representación textual formateada de los datos extraídos.

        Produce un bloque de texto legible para su presentación en la interfaz
        Streamlit o para su inclusión en los registros de auditoría del sistema.

        Args:
            datos: Diccionario producido por ``extraer_datos()``.

        Returns:
            Cadena multilínea con los campos extraídos y el índice de completitud.
        """ # v7
        lineas = ["[DATA] DATOS CR?TICOS EXTRA?DOS", "=" * 50]

        if datos.get('numero_juicio'):
            lineas.append(f"Juicio No: {datos['numero_juicio']}")

        if datos.get('fecha'):
            lineas.append(f"Fecha: {datos['fecha']}")

        if datos.get('tribunal'):
            lineas.append(f"Tribunal: {datos['tribunal'][:60]}...")

        if datos.get('procesado'):
            proc = datos['procesado']
            if isinstance(proc, dict):
                nombre = proc.get('nombre', 'N/A')
                cedula = proc.get('cedula', 'N/A')
                lineas.append(f"Procesado: {nombre} (CI: {cedula})")
            else:
                lineas.append(f"Procesado: {proc}")

        if datos.get('victima'):
            lineas.append(f"Víctima: {datos['victima']}")

        if datos.get('delito'):
            lineas.append(f"Delito: {datos['delito']}")

        if datos.get('resultado'):
            lineas.append(f"Resultado: {datos['resultado']}")

        if datos.get('_metadata'):
            meta = datos['_metadata']
            lineas.append("")
            lineas.append(f"Completitud: {meta['completitud_porcentaje']}% "
                         f"({meta['campos_extraidos']}/{meta['campos_totales']} campos)")

        return "\n".join(lineas)


# Interfaz funcional de acceso rápido al Motor de Extracción v4 # v7
def extraer_datos_sentencia(texto: str) -> Dict:
    """Extrae los datos críticos de una sentencia mediante la configuración por defecto de DataExtractor.

    Provee una interfaz simplificada para módulos que consumen los metadatos
    estructurales sin necesidad de instanciar ni configurar el extractor directamente.

    Example:
        >>> from src.data_extractor import extraer_datos_sentencia
        >>> datos = extraer_datos_sentencia(texto_sentencia)
        >>> print(datos['numero_juicio'])
    """ # v7
    extractor = DataExtractor()
    return extractor.extraer_datos(texto)