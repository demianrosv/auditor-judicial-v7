"""
validador_coherencia.py - Validación de fidelidad factual del análisis de motivación judicial

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Verifica la consistencia entre el análisis generado por el LLM y los datos
estructurales extraídos de la sentencia original (DataExtractor), detectando
alucinaciones, contradicciones y referencias normativas fuera de rango.

Las validaciones producen el Score Coherencia (0-100) como componente del
Score Global Atienza, con penalización diferenciada: -10 por problema crítico
(inconsistencia de fecha, número de juicio o resultado) y -5 por advertencia
(nombre no verificado, delito no mencionado, posible contradicción).

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
""" # v7

import re
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from .utils import setup_logger, validar_fecha

logger = setup_logger(__name__)


class ValidadorCoherenciaFactual:
    """Validador de fidelidad factual del análisis de motivación judicial generado por el LLM.

    Compara el texto producido por el modelo Mistral fine-tuned contra los metadatos
    estructurales extraídos por ``DataExtractor``, ejecutando siete validaciones
    independientes que cubren los campos de mayor riesgo de alucinación:

        1. Fechas mencionadas vs. fecha real de la sentencia
        2. Nombres de personas vs. procesado y víctima registrados
        3. Número de juicio SATJE vs. identificador real del expediente
        4. Tipo penal mencionado vs. delito extraído del documento
        5. Sentido del fallo (condenatorio/absolutorio) vs. resultado real
        6. Contradicciones lógicas internas en el texto del análisis
        7. Números de artículos legales fuera del rango COIP (1-710)

    El Score Coherencia resultante (0-100) integra la validación dual del sistema
    junto con el Score Estructura del ``ValidadorEstructuraAtienza``.
    """ # v7

    def __init__(self):
        """Inicializa el validador de coherencia factual.""" # v7
        logger.info("🔍 Inicializando ValidadorCoherenciaFactual...")
        logger.info("✅ ValidadorCoherenciaFactual listo")

    def validar(
        self,
        texto_analisis: str,
        datos_extraidos: Optional[Dict] = None,
        texto_original: Optional[str] = None
    ) -> Dict:
        """Ejecuta las siete validaciones de coherencia factual sobre el análisis generado.

        Acumula problemas críticos y advertencias en listas separadas, aplica la
        penalización diferenciada y determina si el análisis supera el umbral mínimo
        de coherencia (score ≥ 70) requerido para integrar el Score Global Atienza.

        Args:
            texto_analisis: Texto del análisis de motivación judicial generado por el LLM.
            datos_extraidos: Diccionario de metadatos estructurales producido por
                ``DataExtractor.extraer_datos()`` (opcional).
            texto_original: Texto completo de la sentencia judicial de referencia (opcional).

        Returns:
            Diccionario con ``coherente`` (bool), ``score_coherencia`` (float 0-100),
            ``problemas`` (lista de problemas críticos), ``advertencias`` (lista de
            advertencias) y ``validaciones_realizadas`` (contador de validaciones ejecutadas).
        """ # v7
        logger.info("🔎 Validando coherencia factual...")

        resultados = {
            'coherente': True,
            'score_coherencia': 100.0,
            'problemas': [],
            'advertencias': [],
            'validaciones_realizadas': 0
        }

        # Validación 1: consistencia de fechas entre análisis y sentencia original # v7
        if datos_extraidos and datos_extraidos.get('fecha'):
            self._validar_fechas(
                texto_analisis,
                datos_extraidos['fecha'],
                resultados
            )

        # Validación 2: verificación de nombres de sujetos procesales # v7
        if datos_extraidos:
            self._validar_nombres(
                texto_analisis,
                datos_extraidos,
                resultados
            )

        # Validación 3: integridad del identificador SATJE del expediente # v7
        if datos_extraidos and datos_extraidos.get('numero_juicio'):
            self._validar_numero_juicio(
                texto_analisis,
                datos_extraidos['numero_juicio'],
                resultados
            )

        # Validación 4: presencia explícita del tipo penal en el análisis # v7
        if datos_extraidos and datos_extraidos.get('delito'):
            self._validar_delito(
                texto_analisis,
                datos_extraidos['delito'],
                resultados
            )

        # Validación 5: consistencia del sentido del fallo con el resultado real # v7
        if datos_extraidos and datos_extraidos.get('resultado'):
            self._validar_resultado(
                texto_analisis,
                datos_extraidos['resultado'],
                resultados
            )

        # Validación 6: detección de contradicciones lógicas internas en el análisis # v7
        self._detectar_contradicciones(texto_analisis, resultados)

        # Validación 7: rango de artículos del COIP mencionados en el análisis # v7
        self._validar_articulos_legales(texto_analisis, resultados)

        # Penalización diferenciada: -10 por problema crítico, -5 por advertencia # v7
        num_problemas = len(resultados['problemas'])
        num_advertencias = len(resultados['advertencias'])

        penalizacion = (num_problemas * 10) + (num_advertencias * 5)
        resultados['score_coherencia'] = max(0, 100 - penalizacion)

        # Umbral mínimo de coherencia para integración en el Score Global Atienza # v7
        resultados['coherente'] = resultados['score_coherencia'] >= 70

        logger.info(f"   ✔ Score coherencia: {resultados['score_coherencia']:.1f}/100")
        logger.info(f"   ✔ Problemas: {num_problemas}, Advertencias: {num_advertencias}")

        return resultados

    def _validar_fechas(
        self,
        texto: str,
        fecha_real: str,
        resultados: Dict
    ):
        """Detecta fechas en el análisis inconsistentes con la fecha real de la sentencia.

        Cualquier fecha en formato numérico que difiera de la fecha extraída por
        ``DataExtractor`` se registra como problema crítico, ya que indica que el
        modelo fabricó una fecha no presente en el documento original.

        Args:
            texto: Texto del análisis generado por el LLM.
            fecha_real: Fecha real de la sentencia en formato ``dd/mm/yyyy``.
            resultados: Diccionario acumulador de problemas y advertencias.
        """ # v7
        resultados['validaciones_realizadas'] += 1

        # Captura fechas en formato dd/mm/yyyy y dd-mm-yyyy en el análisis # v7
        patron_fecha = r'\d{1,2}[/\-]\d{1,2}[/\-]\d{4}'
        fechas_encontradas = re.findall(patron_fecha, texto)

        fecha_real_normalizada = fecha_real.replace('/', '-')

        for fecha in fechas_encontradas:
            fecha_normalizada = fecha.replace('/', '-')

            if fecha_normalizada != fecha_real_normalizada:
                resultados['problemas'].append({
                    'tipo': 'fecha_incorrecta',
                    'gravedad': 'CRÍTICO',
                    'mensaje': f"Fecha inventada: {fecha} (real: {fecha_real})"
                })

    def _validar_nombres(
        self,
        texto: str,
        datos: Dict,
        resultados: Dict
    ):
        """Detecta nombres propios en el análisis no verificables contra los datos del expediente.

        Extrae nombres propios con al menos dos componentes (nombre + apellido) del
        análisis y los compara contra el procesado y la víctima registrados. Los nombres
        sin correspondencia verificable se reportan como advertencias de posible
        alucinación, excluyendo topónimos e instituciones judiciales conocidas.

        Args:
            texto: Texto del análisis generado por el LLM.
            datos: Diccionario de metadatos con ``procesado`` y ``victima``.
            resultados: Diccionario acumulador de problemas y advertencias.
        """ # v7
        resultados['validaciones_realizadas'] += 1

        # Recupera los nombres reales del procesado y la víctima para contraste # v7
        procesado_real = datos.get('procesado', {})
        victima_real = datos.get('victima')

        if isinstance(procesado_real, dict):
            nombre_procesado = procesado_real.get('nombre', '')
        else:
            nombre_procesado = str(procesado_real) if procesado_real else ''

        # Extrae secuencias de nombres propios en formato título del análisis # v7
        patron_nombres = r'\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)?)\b'
        nombres_encontrados = set(re.findall(patron_nombres, texto))

        # Construye el conjunto de nombres verificados con variantes de dos componentes # v7
        nombres_conocidos = set()
        if nombre_procesado:
            partes = nombre_procesado.title().split()
            nombres_conocidos.add(nombre_procesado.title())
            if len(partes) >= 2:
                nombres_conocidos.add(f"{partes[0]} {partes[-1]}")

        if victima_real:
            nombres_conocidos.add(victima_real.title())

        # Topónimos e instituciones judiciales excluidos de la detección de alucinaciones # v7
        nombres_genericos = {
            'Quito', 'Guayaquil', 'Cuenca', 'Ecuador',
            'Tribunal De', 'Garantías Penales', 'Corte Provincial',
            'Unidad Judicial', 'Ministerio Público'
        }

        for nombre in nombres_encontrados:
            if (nombre not in nombres_conocidos and
                nombre not in nombres_genericos and
                len(nombre.split()) >= 2):  # Al menos nombre + apellido

                # Nombre sin correspondencia verificable: posible alucinación # v7
                resultados['advertencias'].append({
                    'tipo': 'nombre_no_verificado',
                    'gravedad': 'ADVERTENCIA',
                    'mensaje': f"Nombre no verificado: {nombre}"
                })

    def _validar_numero_juicio(
        self,
        texto: str,
        numero_real: str,
        resultados: Dict
    ):
        """Detecta números de juicio en el análisis inconsistentes con el identificador SATJE real.

        Un número de juicio fabricado indica que el modelo generó un identificador
        de expediente no presente en el documento, lo que constituye un problema
        crítico de fidelidad factual en el análisis de motivación judicial.

        Args:
            texto: Texto del análisis generado por el LLM.
            numero_real: Número de juicio real en formato ``XXXXX-YYYY-ZZZZZ``.
            resultados: Diccionario acumulador de problemas y advertencias.
        """ # v7
        resultados['validaciones_realizadas'] += 1

        # Captura identificadores en formato SATJE: XXXXX-YYYY-ZZZZZ # v7
        patron = r'\d{5}-\d{4}-\d{5}'
        numeros = re.findall(patron, texto)

        for numero in numeros:
            if numero != numero_real:
                resultados['problemas'].append({
                    'tipo': 'numero_juicio_incorrecto',
                    'gravedad': 'CRÍTICO',
                    'mensaje': f"Número de juicio incorrecto: {numero} (real: {numero_real})"
                })

    def _validar_delito(
        self,
        texto: str,
        delito_real: str,
        resultados: Dict
    ):
        """Verifica que el tipo penal extraído del expediente sea mencionado en el análisis.

        La ausencia del tipo penal en el análisis sugiere que el modelo omitió la
        calificación jurídica central de la sentencia, lo que compromete la calidad
        del Componente 2 (Problema Jurídico) de la metodología Atienza.

        Args:
            texto: Texto del análisis generado por el LLM.
            delito_real: Tipo penal extraído por ``DataExtractor`` del documento original.
            resultados: Diccionario acumulador de problemas y advertencias.
        """ # v7
        resultados['validaciones_realizadas'] += 1

        # Normalización a minúsculas para comparación insensible a mayúsculas # v7
        delito_normalizado = delito_real.lower()

        # La ausencia del tipo penal en el análisis se reporta como advertencia # v7
        if delito_normalizado not in texto.lower():
            resultados['advertencias'].append({
                'tipo': 'delito_no_mencionado',
                'gravedad': 'ADVERTENCIA',
                'mensaje': f"El delito '{delito_real}' no se menciona explícitamente"
            })

    def _validar_resultado(
        self,
        texto: str,
        resultado_real: str,
        resultados: Dict
    ):
        """Verifica la consistencia entre el sentido del fallo real y el análisis generado.

        Detecta dos tipos de inconsistencia crítica: ausencia del vocabulario
        dispositivo esperado (condena sin mencionar condena; absolución sin mencionar
        inocencia) y contradicción directa (sentencia condenatoria que menciona
        absolución o viceversa).

        Args:
            texto: Texto del análisis generado por el LLM.
            resultado_real: Sentido del fallo real: ``"CONDENATORIA"`` o ``"ABSOLUTORIA"``.
            resultados: Diccionario acumulador de problemas y advertencias.
        """ # v7
        resultados['validaciones_realizadas'] += 1

        texto_lower = texto.lower()

        if resultado_real == "CONDENATORIA":
            # El análisis debe contener vocabulario dispositivo de condena # v7
            palabras_condena = ['condena', 'condenatoria', 'culpable', 'responsable']
            if not any(palabra in texto_lower for palabra in palabras_condena):
                resultados['problemas'].append({
                    'tipo': 'resultado_inconsistente',
                    'gravedad': 'CRÍTICO',
                    'mensaje': "Sentencia condenatoria pero no se menciona condena"
                })

            # La mención de absolución en sentencia condenatoria es contradicción directa # v7
            palabras_absolucion = ['absuelve', 'absolutoria', 'inocente']
            if any(palabra in texto_lower for palabra in palabras_absolucion):
                resultados['problemas'].append({
                    'tipo': 'contradiccion_resultado',
                    'gravedad': 'CRÍTICO',
                    'mensaje': "Contradicción: sentencia condenatoria menciona absolución"
                })

        elif resultado_real == "ABSOLUTORIA":
            # El análisis debe contener vocabulario dispositivo de absolución o inocencia # v7
            palabras_absolucion = [
                'absuelve', 'absolutoria', 'inocente',
                'inocencia',
                'ratificar',
                'insuficiencia probatoria',
                'duda razonable',
                'presuncion de inocencia',
                'presunción de inocencia',
            ]
            if not any(palabra in texto_lower for palabra in palabras_absolucion):
                resultados['problemas'].append({
                    'tipo': 'resultado_inconsistente',
                    'gravedad': 'CRITICO',
                    'mensaje': 'Sentencia absolutoria pero no se menciona absolucion ni inocencia'
                })

    def _detectar_contradicciones(self, texto: str, resultados: Dict):
        """Detecta contradicciones lógicas internas en el texto del análisis generado.

        Identifica la coexistencia de términos mutuamente excluyentes dentro del
        mismo análisis, como la afirmación simultánea de culpabilidad e inocencia
        del procesado, que indicaría incoherencia argumentativa en el Componente 5
        (Ratio Decidendi) o el Componente 7 (Decisión) de la metodología Atienza.

        Args:
            texto: Texto del análisis generado por el LLM.
            resultados: Diccionario acumulador de problemas y advertencias.
        """ # v7
        resultados['validaciones_realizadas'] += 1

        texto_lower = texto.lower()

        # La coexistencia de "probado"/"no probado" requiere análisis contextual más profundo # v7
        if 'no probado' in texto_lower and 'probado' in texto_lower:
            pass

        # Coexistencia de términos dispositivos opuestos: posible alucinación en la Decisión # v7
        if 'culpable' in texto_lower and 'inocente' in texto_lower:
            resultados['advertencias'].append({
                'tipo': 'posible_contradiccion',
                'gravedad': 'ADVERTENCIA',
                'mensaje': "Texto menciona tanto 'culpable' como 'inocente'"
            })

    def _validar_articulos_legales(self, texto: str, resultados: Dict):
        """Detecta referencias a artículos del COIP fuera del rango normativo válido.

        El COIP ecuatoriano comprende aproximadamente 710 artículos (rango 1-710).
        Números superiores a 800 o iguales a cero se registran como advertencias de
        posible alucinación numérica, sin penalización crítica dado que el análisis
        puede citar otros cuerpos normativos con numeración distinta.

        Args:
            texto: Texto del análisis generado por el LLM.
            resultados: Diccionario acumulador de problemas y advertencias.
        """ # v7
        resultados['validaciones_realizadas'] += 1

        # Rango de artículos válidos del COIP ecuatoriano (aproximadamente 1-710) # v7
        articulos_validos_coip = set(range(1, 711))

        # Captura referencias normativas con o sin mención explícita del COIP # v7
        patron = r'art(?:ículo)?\.?\s*(\d+)(?:\s+(?:del\s+)?COIP)?'
        menciones = re.findall(patron, texto, re.IGNORECASE)

        for articulo_str in menciones:
            try:
                articulo_num = int(articulo_str)

                # Artículos con número fuera del rango COIP se marcan como sospechosos # v7
                if articulo_num > 800 or articulo_num == 0:
                    resultados['advertencias'].append({
                        'tipo': 'articulo_sospechoso',
                        'gravedad': 'ADVERTENCIA',
                        'mensaje': f"Artículo {articulo_num} parece inusual (fuera de rango típico)"
                    })

                # Catálogo de referencia de artículos COIP de alta frecuencia en sentencias # v7
                articulos_conocidos = {
                    140, 141, 142,  # Asesinato, Femicidio, Parricidio
                    76, 77,          # Debido proceso
                    152, 153,        # Lesiones
                    189, 190         # Robo, Hurto
                }

            except ValueError:
                pass

    def generar_reporte(self, resultados: Dict) -> str:
        """Genera un reporte textual estructurado con los resultados de la validación de coherencia.

        Produce un bloque legible con el Score Coherencia, el estado general y el
        detalle de cada problema crítico y advertencia detectados, para su presentación
        en la interfaz Streamlit o inclusión en los registros de auditoría del sistema.

        Args:
            resultados: Diccionario producido por ``validar()``.

        Returns:
            Cadena multilínea con el reporte completo de coherencia factual.
        """ # v7
        lineas = [
            "=" * 70,
            "VALIDACIÓN DE COHERENCIA FACTUAL",
            "=" * 70,
            "",
            f"Score Coherencia: {resultados['score_coherencia']:.1f}/100",
            f"Estado: {'✅ COHERENTE' if resultados['coherente'] else '❌ INCOHERENTE'}",
            f"Validaciones Realizadas: {resultados['validaciones_realizadas']}",
            ""
        ]

        if resultados['problemas']:
            lineas.extend([
                "PROBLEMAS CRÍTICOS:",
                "-" * 70
            ])
            for i, prob in enumerate(resultados['problemas'], 1):
                lineas.append(
                    f"  {i}. [{prob['gravedad']}] {prob['tipo']}: {prob['mensaje']}"
                )
            lineas.append("")

        if resultados['advertencias']:
            lineas.extend([
                "ADVERTENCIAS:",
                "-" * 70
            ])
            for i, adv in enumerate(resultados['advertencias'], 1):
                lineas.append(
                    f"  {i}. [{adv['gravedad']}] {adv['tipo']}: {adv['mensaje']}"
                )
            lineas.append("")

        if not resultados['problemas'] and not resultados['advertencias']:
            lineas.append("✅ No se detectaron problemas de coherencia")
            lineas.append("")

        lineas.append("=" * 70)

        return "\n".join(lineas)


# Interfaz funcional de acceso rápido al validador de coherencia factual # v7
def validar_coherencia_rapido(
    texto_analisis: str,
    datos_extraidos: Optional[Dict] = None
) -> Dict:
    """Valida la coherencia factual de un análisis instanciando el validador con configuración por defecto.

    Interfaz simplificada para módulos que ejecutan validaciones puntuales sin
    necesidad de mantener una instancia persistente de ``ValidadorCoherenciaFactual``.

    Example:
        >>> from src.validador_coherencia import validar_coherencia_rapido
        >>> resultado = validar_coherencia_rapido(analisis, datos)
        >>> print(resultado['coherente'])
    """ # v7
    validador = ValidadorCoherenciaFactual()
    return validador.validar(texto_analisis, datos_extraidos)