"""
dashboard_analyzer.py - Análisis estadístico de evaluaciones HITL para el dashboard

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Lee evaluaciones almacenadas en formato JSONL y calcula estadísticas
agregadas para su visualización en el dashboard de Streamlit:
- Promedios de Score Global y Score Estructura por componente Atienza
- Distribución de calificaciones en intervalos (bins)
- Estadísticas desagregadas por evaluador (HITL)
- Resumen cronológico de las evaluaciones más recientes

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
"""  #

import json
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
from collections import defaultdict

from .utils import setup_logger

logger = setup_logger(__name__)


class DashboardAnalyzer:
    """
    Analizador de evaluaciones Human-in-the-Loop (HITL) para el dashboard.

    Deserializa el registro JSONL de evaluaciones acumuladas y produce
    estadísticas agregadas que alimentan los componentes de visualización
    del dashboard de Streamlit del sistema Auditor Judicial IA.
    """  #

    def __init__(self, evaluaciones_dir: str = "evaluaciones_hitl"):
        """
        Inicializa el analizador y configura la ruta al archivo de evaluaciones JSONL.

        Args:
            evaluaciones_dir: Directorio que contiene el archivo evaluaciones.jsonl.
        """  #
        logger.info("[METRICS] Inicializando DashboardAnalyzer...")

        self.evaluaciones_dir = Path(evaluaciones_dir)
        self.evaluaciones_file = self.evaluaciones_dir / "evaluaciones.jsonl"

        logger.info("[OK] DashboardAnalyzer listo")

    def cargar_evaluaciones(self) -> List[Dict]:
        """
        Deserializa todas las evaluaciones HITL desde el archivo JSONL.

        Cada línea del archivo corresponde a una evaluación independiente
        serializada por el módulo de Human-in-the-Loop. Retorna lista vacía
        si el archivo no existe o si ocurre un error de lectura.

        Returns:
            Lista de diccionarios con las evaluaciones cargadas.
        """  #
        evaluaciones = []

        if not self.evaluaciones_file.exists():
            logger.warning(f"[WARN] Archivo no encontrado: {self.evaluaciones_file}")
            return evaluaciones

        try:
            with open(self.evaluaciones_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        evaluacion = json.loads(line)
                        evaluaciones.append(evaluacion)

            logger.info(f"[OK] Cargadas {len(evaluaciones)} evaluaciones")

        except Exception as e:
            logger.error(f"[ERROR] Error cargando evaluaciones: {e}")

        return evaluaciones

    def calcular_estadisticas_globales(
        self,
        evaluaciones: List[Dict]
    ) -> Dict:
        """
        Calcula estadísticas agregadas sobre el conjunto completo de evaluaciones.

        Extrae el Score Global y el promedio de componentes de cada registro
        para derivar métricas de tendencia central y dispersión del corpus
        evaluado por los operadores jurídicos.

        Args:
            evaluaciones: Lista de evaluaciones cargadas desde el JSONL.

        Returns:
            Diccionario con total, promedios, evaluadores únicos y rango de scores.
        """  #
        if not evaluaciones:
            return {
                'total_evaluaciones': 0,
                'promedio_global': 0,
                'promedio_componentes': 0,
                'evaluadores_unicos': 0
            }

        # Extrae vectores de scores para cálculo de estadísticas descriptivas  #
        scores_globales = [e['evaluacion_global']['score'] for e in evaluaciones]
        promedios_componentes = [e['estadisticas']['promedio_componentes'] for e in evaluaciones]

        # Conjunto de evaluadores para conteo de participantes HITL únicos  #
        evaluadores = set(e['evaluador']['nombre'] for e in evaluaciones)

        return {
            'total_evaluaciones': len(evaluaciones),
            'promedio_global': sum(scores_globales) / len(scores_globales),
            'promedio_componentes': sum(promedios_componentes) / len(promedios_componentes),
            'evaluadores_unicos': len(evaluadores),
            'min_score': min(scores_globales),
            'max_score': max(scores_globales)
        }

    def calcular_estadisticas_por_componente(
        self,
        evaluaciones: List[Dict]
    ) -> Dict:
        """
        Calcula estadísticas desagregadas por cada uno de los 7 componentes de Atienza.

        Itera sobre los registros de evaluación para acumular calificaciones
        y frecuencia de presencia por componente, permitiendo identificar qué
        dimensiones de la motivación judicial presentan mayor debilidad sistemática.

        Args:
            evaluaciones: Lista de evaluaciones cargadas desde el JSONL.

        Returns:
            Diccionario indexado por nombre de componente con promedio, rango y presencia.
        """  #
        if not evaluaciones:
            return {}

        # Mapeo canónico de claves internas a etiquetas de los 7 componentes Atienza  #
        componentes_nombres = {
            '1_narracion_hechos': '1. Narración de Hechos',
            '2_problema_juridico': '2. Problema Jurídico',
            '3_cuestiones': '3. Cuestiones',
            '4_respuestas': '4. Respuestas',
            '5_ratio_obiter': '5. Ratio + Obiter',
            '6_solucion': '6. Solución',
            '7_decision': '7. Decisión'
        }

        # Acumula calificaciones y presencia para cada componente a través de todas las evaluaciones  #
        stats_componentes = {}

        for comp_key, comp_nombre in componentes_nombres.items():
            calificaciones = []
            presentes = 0

            for eval in evaluaciones:
                comp_data = eval['evaluacion_componentes'].get(comp_key, {})

                if comp_data.get('presente', False):
                    presentes += 1

                cal = comp_data.get('calificacion', 0)
                calificaciones.append(cal)

            if calificaciones:
                stats_componentes[comp_nombre] = {
                    'promedio': sum(calificaciones) / len(calificaciones),
                    'min': min(calificaciones),
                    'max': max(calificaciones),
                    'presencia': (presentes / len(evaluaciones)) * 100,
                    'total_evaluaciones': len(calificaciones)
                }

        return stats_componentes

    def calcular_estadisticas_por_evaluador(
        self,
        evaluaciones: List[Dict]
    ) -> Dict:
        """
        Calcula estadísticas de desempeño desagregadas por evaluador HITL.

        Agrupa los registros por nombre de evaluador para medir la distribución
        de la carga de trabajo y la variabilidad inter-evaluador en el Score Global.

        Args:
            evaluaciones: Lista de evaluaciones cargadas desde el JSONL.

        Returns:
            Diccionario indexado por nombre de evaluador con conteo y estadísticas de score.
        """  #
        if not evaluaciones:
            return {}

        # Agrupa scores por evaluador para cálculo de estadísticas individuales  #
        por_evaluador = defaultdict(list)

        for eval in evaluaciones:
            nombre = eval['evaluador']['nombre']
            score = eval['evaluacion_global']['score']
            por_evaluador[nombre].append(score)

        stats_evaluadores = {}

        for nombre, scores in por_evaluador.items():
            stats_evaluadores[nombre] = {
                'total_evaluaciones': len(scores),
                'promedio_score': sum(scores) / len(scores),
                'min_score': min(scores),
                'max_score': max(scores)
            }

        return stats_evaluadores

    def obtener_distribucion_scores(
        self,
        evaluaciones: List[Dict],
        bins: int = 10
    ) -> Dict:
        """
        Construye el histograma de distribución del Score Global en intervalos uniformes.

        Divide el rango [0, 100] en bins de tamaño igual para visualizar la
        concentración de calificaciones y detectar patrones de sesgo en las
        evaluaciones HITL acumuladas.

        Args:
            evaluaciones: Lista de evaluaciones cargadas desde el JSONL.
            bins: Número de intervalos del histograma (valor predeterminado: 10).

        Returns:
            Diccionario con etiquetas de intervalo como claves y frecuencias como valores.
        """  #
        if not evaluaciones:
            return {}

        scores = [e['evaluacion_global']['score'] for e in evaluaciones]

        # Asigna cada score al bin correspondiente por división entera  #
        bin_size = 100 / bins
        distribucion = defaultdict(int)

        for score in scores:
            bin_index = min(int(score / bin_size), bins - 1)
            bin_range = f"{int(bin_index * bin_size)}-{int((bin_index + 1) * bin_size)}"
            distribucion[bin_range] += 1

        return dict(distribucion)

    def generar_reporte_dashboard(
        self,
        evaluaciones: List[Dict]
    ) -> str:
        """
        Genera el reporte textual completo del dashboard de evaluaciones HITL.

        Consolida estadísticas globales, desglose por componente Atienza,
        estadísticas por evaluador y distribución de scores en un bloque
        de texto estructurado para su renderización en Streamlit.

        Args:
            evaluaciones: Lista de evaluaciones cargadas desde el JSONL.

        Returns:
            Cadena de texto con el reporte formateado listo para presentación.
        """  #
        if not evaluaciones:
            return self._generar_reporte_vacio()

        # Invoca los métodos de cálculo en secuencia para consolidar todas las dimensiones  #
        stats_globales = self.calcular_estadisticas_globales(evaluaciones)
        stats_componentes = self.calcular_estadisticas_por_componente(evaluaciones)
        stats_evaluadores = self.calcular_estadisticas_por_evaluador(evaluaciones)
        distribucion = self.obtener_distribucion_scores(evaluaciones)

        lineas = [
            "=" * 70,
            "DASHBOARD DE EVALUACIONES HUMAN-IN-THE-LOOP",
            "=" * 70,
            "",
            "[METRICS] ESTADÍSTICAS GLOBALES:",
            f"  Total de evaluaciones: {stats_globales['total_evaluaciones']}",
            f"  Evaluadores únicos: {stats_globales['evaluadores_unicos']}",
            f"  Promedio global: {stats_globales['promedio_global']:.2f}/100",
            f"  Promedio por componentes: {stats_globales['promedio_componentes']:.2f}/100",
            f"  Rango: {stats_globales['min_score']:.1f} - {stats_globales['max_score']:.1f}",
            "",
            "[STATS] ESTADÍSTICAS POR COMPONENTE:",
        ]

        for comp_nombre, stats in sorted(stats_componentes.items()):
            lineas.append(f"  {comp_nombre}:")
            lineas.append(f"    Promedio: {stats['promedio']:.2f}/100")
            lineas.append(f"    Rango: {stats['min']:.1f} - {stats['max']:.1f}")
            lineas.append(f"    Presencia: {stats['presencia']:.1f}%")

        lineas.append("")
        lineas.append("[EVALUADORES] ESTADÍSTICAS POR EVALUADOR:")  #

        for nombre, stats in sorted(stats_evaluadores.items()):
            lineas.append(f"  {nombre}:")
            lineas.append(f"    Evaluaciones: {stats['total_evaluaciones']}")
            lineas.append(f"    Promedio: {stats['promedio_score']:.2f}/100")
            lineas.append(f"    Rango: {stats['min_score']:.1f} - {stats['max_score']:.1f}")

        lineas.append("")
        lineas.append("[METRICS] DISTRIBUCIÓN DE SCORES:")

        for bin_range, count in sorted(distribucion.items()):
            barra = "█" * count
            lineas.append(f"  {bin_range}: {barra} ({count})")

        lineas.append("")
        lineas.append(f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lineas.append("=" * 70)

        return "\n".join(lineas)

    def _generar_reporte_vacio(self) -> str:
        """Retorna el reporte de estado vacío cuando no existen evaluaciones registradas."""  #
        return """
======================================================================
DASHBOARD DE EVALUACIONES HUMAN-IN-THE-LOOP
======================================================================

[WARN] NO HAY EVALUACIONES REGISTRADAS

Para comenzar:
1. Ve al tab "Análisis de Sentencia"
2. Procesa una sentencia
3. Ve al tab "Evaluación Human-in-the-Loop"
4. Completa y guarda una evaluación

Las evaluaciones se almacenan en:
evaluaciones_hitl/evaluaciones.jsonl

======================================================================
"""  #

    def obtener_ultimas_evaluaciones(
        self,
        evaluaciones: List[Dict],
        n: int = 5
    ) -> List[Dict]:
        """
        Retorna las N evaluaciones más recientes ordenadas por timestamp descendente.

        Permite al dashboard presentar la actividad HITL reciente sin requerir
        la carga completa del historial de evaluaciones acumulado.

        Args:
            evaluaciones: Lista de evaluaciones cargadas desde el JSONL.
            n: Número máximo de evaluaciones a retornar (valor predeterminado: 5).

        Returns:
            Lista de las N evaluaciones más recientes en orden cronológico inverso.
        """  #
        if not evaluaciones:
            return []

        # Ordena por campo timestamp para garantizar orden cronológico consistente  #
        evaluaciones_sorted = sorted(
            evaluaciones,
            key=lambda x: x.get('timestamp', ''),
            reverse=True
        )

        return evaluaciones_sorted[:n]

    def generar_resumen_ultimas(
        self,
        evaluaciones: List[Dict],
        n: int = 5
    ) -> str:
        """
        Genera un resumen textual de las N evaluaciones más recientes.

        Formatea los metadatos esenciales (timestamp, evaluador, identificador
        de sentencia y Score Global) para su presentación en el panel de
        actividad reciente del dashboard de Streamlit.

        Args:
            evaluaciones: Lista de evaluaciones cargadas desde el JSONL.
            n: Número de evaluaciones a incluir en el resumen (valor predeterminado: 5).

        Returns:
            Cadena de texto con el resumen formateado de las evaluaciones recientes.
        """  #
        ultimas = self.obtener_ultimas_evaluaciones(evaluaciones, n)

        if not ultimas:
            return "No hay evaluaciones recientes."

        lineas = [
            f"ÚLTIMAS {len(ultimas)} EVALUACIONES:",
            "-" * 60
        ]

        for i, eval in enumerate(ultimas, 1):
            timestamp = eval.get('timestamp', 'N/A')
            evaluador = eval['evaluador']['nombre']
            sentencia = eval.get('sentencia_id', 'N/A')
            score = eval['evaluacion_global']['score']

            lineas.append(f"{i}. [{timestamp}] {evaluador}")
            lineas.append(f"   Sentencia: {sentencia}")
            lineas.append(f"   Score: {score:.1f}/100")
            lineas.append("")

        return "\n".join(lineas)