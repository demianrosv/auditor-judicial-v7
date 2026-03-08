"""
validador_estructura.py - Validación de los 7 componentes estructurales de Atienza en análisis LLM

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Evalúa la presencia y calidad de cada componente en el texto generado por el LLM,
detectando títulos de sección en múltiples variantes tipográficas habituales en
la salida del modelo Mistral fine-tuned:

    **N. NOMBRE DEL COMPONENTE:**
    **N. NOMBRE DEL COMPONENTE**
    N. NOMBRE DEL COMPONENTE:
    N. NOMBRE DEL COMPONENTE
    NOMBRE DEL COMPONENTE:

El score por componente pondera presencia del título (50 %), extensión mínima (30 %)
y cobertura de palabras clave jurídicas (20 %), acumulando el Score Estructura
como parte del Score Global Atienza del sistema.

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
""" # v7

import re
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from .utils import setup_logger

logger = setup_logger(__name__)


@dataclass
class ComponenteAtienza:
    """Especificación de un componente de la metodología de Manuel Atienza.

    Encapsula los parámetros necesarios para detectar y evaluar cada uno de los
    7 componentes estructurales del análisis de motivación judicial: identificador
    numérico, nombre canónico, alias tipográficos aceptados, vocabulario jurídico
    esperado, peso relativo en el Score Estructura y extensión mínima requerida.
    """ # v7
    numero: int
    nombre: str
    nombre_corto: str
    palabras_clave: List[str]
    peso: float
    min_palabras: int
    # Variantes ortográficas y tipográficas del título aceptadas como marcadores de sección # v7
    aliases: List[str] = field(default_factory=list)


class ValidadorEstructuraAtienza:
    """Validador de los 7 componentes estructurales de la metodología de Manuel Atienza.

    Analiza el texto generado por el LLM para determinar si cada componente está
    presente, es suficientemente extenso y contiene el vocabulario jurídico esperado.
    Produce el Score Estructura (0-100) como componente del Score Global Atienza,
    junto con alertas de calidad para los componentes ausentes o incompletos.

    La detección de títulos mediante patrones flexibles garantiza cobertura ante
    variaciones tipográficas en la salida del modelo Mistral fine-tuned.
    """ # v7

    def __init__(self):
        """Inicializa el validador instanciando las especificaciones de los 7 componentes Atienza.""" # v7
        logger.info("Inicializando ValidadorEstructuraAtienza...")
        self.componentes = self._definir_componentes()
        logger.info(f"   [OK] {len(self.componentes)} componentes configurados")
        logger.info("[OK] ValidadorEstructuraAtienza listo")

    def _definir_componentes(self) -> List[ComponenteAtienza]:
        """Construye la lista canónica de los 7 componentes Atienza con sus parámetros de evaluación.

        Cada componente define el vocabulario jurídico esperado en el análisis,
        el peso relativo que aporta al Score Estructura y la extensión mínima en
        palabras requerida para considerarlo completo.

        Returns:
            Lista ordenada de ``ComponenteAtienza`` del 1 al 7.
        """ # v7
        return [
            ComponenteAtienza(
                numero=1,
                nombre="NARRACIÓN DE HECHOS",
                nombre_corto="Narración de Hechos",
                aliases=["NARRACION DE HECHOS", "NARRACIÓN DE HECHOS",
                         "HECHOS PROBADOS", "ANTECEDENTES DE HECHO"],
                palabras_clave=[
                    "hechos probados", "verdad procesal", "hechos acreditados",
                    "materialidad", "ocurrieron", "se estableció",
                    "se produjo", "madrugada", "domicilio", "víctima", "occiso",
                ],
                peso=15.0,
                min_palabras=60,
            ),
            ComponenteAtienza(
                numero=2,
                nombre="PROBLEMA JURÍDICO",
                nombre_corto="Problema Jurídico",
                aliases=["PROBLEMA JURIDICO", "PROBLEMA JURÍDICO",
                         "CUESTIÓN CENTRAL", "CUESTION CENTRAL"],
                palabras_clave=[
                    "problema jurídico", "interrogante", "cuestión central",
                    "debe resolver", "¿", "determinar si", "se subsume",
                    "tipo penal", "ratificarse", "inocencia",
                ],
                peso=12.0,
                min_palabras=30,
            ),
            ComponenteAtienza(
                numero=3,
                nombre="CUESTIONES Y SUBCUESTIONES",
                nombre_corto="Cuestiones",
                aliases=["CUESTIONES Y SUBCUESTIONES", "CUESTIONES",
                         "SUBCUESTIONES"],
                palabras_clave=[
                    "cuestión normativa", "cuestión fáctica",
                    "subcuestiones", "pasos lógicos", "requisitos",
                    "normativa", "fáctica", "derecho",
                ],
                peso=15.0,
                min_palabras=50,
            ),
            ComponenteAtienza(
                numero=4,
                nombre="RESPUESTAS A LAS CUESTIONES",
                nombre_corto="Respuestas",
                aliases=["RESPUESTAS A LAS CUESTIONES", "RESPUESTAS",
                         "FUNDAMENTACIÓN", "FUNDAMENTACION"],
                palabras_clave=[
                    "fundamentación normativa", "fundamentación fáctica",
                    "respuesta", "artículo", "prueba", "valoración",
                    "tribunal determinó", "tribunal concluyó", "art.", "coip",
                ],
                peso=18.0,
                min_palabras=80,
            ),
            ComponenteAtienza(
                numero=5,
                nombre="RATIO DECIDENDI Y OBITER DICTA",
                nombre_corto="Ratio y Obiter",
                aliases=["RATIO DECIDENDI Y OBITER DICTA",
                         "RATIO DECIDENDI Y OBITER DICTUM",
                         "RATIO DECIDENDI", "RATIO Y OBITER"],
                palabras_clave=[
                    "ratio decidendi", "obiter dicta", "obiter dictum",
                    "razón vinculante", "doctrina", "reflexiones",
                    "fundamento necesario", "fundamento vinculante",
                    "fundamento central",
                ],
                peso=15.0,
                min_palabras=60,
            ),
            ComponenteAtienza(
                numero=6,
                nombre="SOLUCIÓN AL PROBLEMA",
                nombre_corto="Solución",
                aliases=["SOLUCIÓN AL PROBLEMA", "SOLUCION AL PROBLEMA",
                         "SOLUCIÓN", "SOLUCION"],
                palabras_clave=[
                    "solución", "síntesis", "se declara", "se concluye",
                    "responsabilidad", "materialidad comprobada",
                    "ratificar", "estado de inocencia", "culpabilidad",
                    "insuficiencia probatoria",
                ],
                peso=12.0,
                min_palabras=40,
            ),
            ComponenteAtienza(
                numero=7,
                nombre="DECISIÓN",
                nombre_corto="Decisión",
                aliases=["DECISIÓN", "DECISION", "DISPOSITIVO",
                         "RESOLUCIÓN JUDICIAL", "RESOLUCION JUDICIAL"],
                palabras_clave=[
                    "decisión", "dispositivo", "condena", "absuelve",
                    "pena", "reparación integral", "se impone",
                    "ratificar el estado de inocencia",
                    "declara la culpabilidad",
                    "cúmplase", "notifíquese",
                ],
                peso=13.0,
                min_palabras=30,
            ),
        ]

    # ──────────────────────────────────────────────────────────────────────────

    def validar(self, texto_analisis: str) -> Dict:
        """Evalúa la presencia y calidad de los 7 componentes Atienza en el texto del análisis LLM.

        Itera sobre cada componente, acumula el score parcial y determina si el
        análisis cumple el umbral mínimo de operación (al menos 5 componentes presentes).

        Args:
            texto_analisis: Texto generado por el LLM con el análisis de motivación judicial.

        Returns:
            Diccionario con las claves ``componentes`` (lista de resultados individuales),
            ``score_total`` (Score Estructura 0-100), ``componentes_presentes``,
            ``componentes_completos``, ``cumple_minimo`` y ``alertas``.
        """ # v7
        logger.info("[METRICS] Validando estructura metodológica...")

        resultados = {
            "componentes":            [],
            "score_total":            0.0,
            "componentes_presentes":  0,
            "componentes_completos":  0,
            "cumple_minimo":          False,
            "alertas":                [],
        }

        for comp in self.componentes:
            r = self._validar_componente(comp, texto_analisis)
            resultados["componentes"].append(r)
            if r["presente"]:
                resultados["componentes_presentes"] += 1
            if r["completo"]:
                resultados["componentes_completos"] += 1
            resultados["score_total"] += r["score"]

        resultados["cumple_minimo"] = resultados["componentes_presentes"] >= 5
        resultados["alertas"]       = self._generar_alertas(resultados)

        logger.info(f"   [OK] Score: {resultados['score_total']:.1f}/100")
        logger.info(f"   [OK] Componentes: {resultados['componentes_presentes']}/10")

        return resultados

    def _patron_titulo(self, comp: ComponenteAtienza) -> re.Pattern:
        """Construye un patrón regex flexible para detectar el título de un componente Atienza.

        El patrón admite las variantes tipográficas habituales en la salida del modelo
        Mistral fine-tuned, combinando el nombre canónico con todos los alias definidos
        en la especificación del componente. La numeración y el formato Markdown
        (asteriscos, dos puntos) son opcionales para maximizar la cobertura.

        Formatos reconocidos:
            ``**N. NOMBRE:**``, ``**N. NOMBRE**``,
            ``N. NOMBRE:``, ``N. NOMBRE``, ``NOMBRE:``

        Args:
            comp: Especificación del componente Atienza a detectar.

        Returns:
            Objeto ``re.Pattern`` compilado con flag ``IGNORECASE``.
        """ # v7
        # Combina el nombre canónico con todos los alias para máxima cobertura tipográfica # v7
        terminos = [comp.nombre] + comp.aliases
        # Construye alternativas regex para cada término con formato flexible # v7
        alts = []
        for t in terminos:
            t_esc = re.escape(t)
            alts.append(
                r"(?:\*\*\s*)?" +                           # **  (opcional)
                r"(?:" + str(comp.numero) + r"\.?\s*)?" +   # N.  (opcional)
                t_esc +
                r"(?:\s*\*\*)?(?:\s*:)?"                    # ** y/o : (opcionales)
            )
        pattern = "|".join(alts)
        return re.compile(pattern, re.IGNORECASE)

    def _validar_componente(self, comp: ComponenteAtienza, texto: str) -> Dict:
        """Evalúa la presencia, extensión y cobertura léxica de un componente individual.

        Localiza el marcador de sección mediante el patrón flexible, extrae el
        contenido hasta el inicio del siguiente componente y calcula el score
        ponderado según los criterios de la rúbrica Atienza.

        Args:
            comp: Especificación del componente Atienza a evaluar.
            texto: Texto completo del análisis generado por el LLM.

        Returns:
            Diccionario con ``numero``, ``nombre``, ``presente``, ``completo``,
            ``score``, ``num_palabras`` y ``palabras_clave_encontradas``.
        """ # v7
        patron = self._patron_titulo(comp)
        match  = patron.search(texto)
        presente = match is not None

        if not presente:
            return {
                "numero":                    comp.numero,
                "nombre":                    comp.nombre_corto,
                "presente":                  False,
                "completo":                  False,
                "score":                     0.0,
                "num_palabras":              0,
                "palabras_clave_encontradas": 0,
            }

        contenido = self._extraer_contenido(texto, match.end(), comp.numero)
        num_palabras = len(contenido.split())
        kws_encontradas = sum(
            1 for kw in comp.palabras_clave
            if kw.lower() in contenido.lower()
        )
        score = self._calcular_score(comp, num_palabras, kws_encontradas)
        completo = num_palabras >= comp.min_palabras and kws_encontradas >= 1

        return {
            "numero":                    comp.numero,
            "nombre":                    comp.nombre_corto,
            "presente":                  True,
            "completo":                  completo,
            "score":                     score,
            "num_palabras":              num_palabras,
            "palabras_clave_encontradas": kws_encontradas,
        }

    def _extraer_contenido(self, texto: str, inicio: int, numero_actual: int) -> str:
        """Extrae el contenido de un componente delimitándolo hasta el inicio del siguiente.

        Localiza el marcador del componente siguiente (N+1) para determinar el límite
        de extracción. Si no se detecta el siguiente marcador, aplica un límite de
        2 000 caracteres para evitar la captura de contenido de componentes distantes.

        Args:
            texto: Texto completo del análisis generado por el LLM.
            inicio: Posición en el texto donde comienza el contenido del componente actual.
            numero_actual: Número del componente cuyo contenido se extrae (1-7).

        Returns:
            Texto del componente hasta el inicio del siguiente, o hasta 2 000 caracteres.
        """ # v7
        siguiente_numero = numero_actual + 1

        # Detecta el marcador del componente siguiente para delimitar la extracción # v7
        patron_siguiente = re.compile(
            r"(?:\*\*\s*)?(?:" + str(siguiente_numero) + r"\.?\s+)[A-ZÁÉÍÓÚÑ]",
            re.IGNORECASE,
        )
        match_siguiente = patron_siguiente.search(texto, inicio)

        if match_siguiente:
            return texto[inicio:match_siguiente.start()].strip()
        return texto[inicio:inicio + 2000].strip()

    def _calcular_score(self, comp: ComponenteAtienza, num_palabras: int,
                        kws: int) -> float:
        """Calcula el score ponderado de un componente según la rúbrica de evaluación Atienza.

        Aplica tres criterios con pesos fijos sobre el peso relativo del componente:
        presencia del título (50 %), extensión mínima (30 %) y cobertura de palabras
        clave jurídicas (20 %). Los criterios de extensión y palabras clave admiten
        puntuación parcial proporcional cuando no se alcanza el umbral completo.

        Args:
            comp: Especificación del componente con peso y umbrales de evaluación.
            num_palabras: Número de palabras del contenido extraído del componente.
            kws: Número de palabras clave jurídicas detectadas en el contenido.

        Returns:
            Score numérico del componente, acotado al peso máximo definido en ``comp.peso``.
        """ # v7
        score = 0.0

        # Presencia del marcador de sección: condición necesaria para puntuar (50 %) # v7
        score += comp.peso * 0.50

        # Extensión mínima: puntuación completa o proporcional al umbral requerido (30 %) # v7
        if num_palabras >= comp.min_palabras:
            score += comp.peso * 0.30
        elif num_palabras > 0:
            score += comp.peso * 0.30 * (num_palabras / comp.min_palabras)

        # Cobertura léxica jurídica: normalizada al 30 % del vocabulario esperado (20 %) # v7
        kw_total = len(comp.palabras_clave)
        if kw_total > 0:
            ratio = min(kws / max(kw_total * 0.3, 1), 1.0)
            score += comp.peso * 0.20 * ratio

        return round(score, 2)

    def _generar_alertas(self, resultados: Dict) -> List[str]:
        """Genera mensajes de alerta para los componentes ausentes o estructuralmente incompletos.

        Las alertas se incluyen en el resultado de ``validar`` para orientar la
        revisión humana de los análisis que no superen los umbrales mínimos de
        extensión o cobertura léxica de cada componente Atienza.

        Args:
            resultados: Diccionario producido por ``validar`` con la lista de componentes evaluados.

        Returns:
            Lista de cadenas descriptivas, una por cada componente ausente o incompleto.
        """ # v7
        alertas = []
        for r in resultados["componentes"]:
            if not r["presente"]:
                alertas.append(f"Componente {r['numero']} ({r['nombre']}) ausente")
            elif not r["completo"]:
                alertas.append(
                    f"Componente {r['numero']} incompleto "
                    f"({r['num_palabras']} palabras, "
                    f"{r['palabras_clave_encontradas']} keywords)"
                )
        return alertas