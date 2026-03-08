"""
metrics_calculator.py - Cálculo de métricas de evaluación del análisis judicial

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Implementa métricas del dominio legal y métricas NLP estándar para
cuantificar la calidad del análisis generado por el modelo fine-tuned:

Métricas del dominio legal:
- F1-Score Atienza: Completitud de los 7 componentes metodológicos
- Precisión de Citación: Densidad de referencias normativas en el análisis

Métricas NLP estándar (requieren texto de referencia gold standard):
- BLEU-4: Similitud n-grama con texto de referencia (Papineni et al., 2002)
- ROUGE-L: Subsecuencia común más larga (Lin, 2004)

Referencias:
- Kosmopoulos et al. (2013): F-score jerárquica para evaluación estructurada
- Zhang et al. (2025): Precisión de citación en sistemas de IA legal
- Papineni et al. (2002): BLEU - Bilingual Evaluation Understudy
- Lin (2004): ROUGE - Recall-Oriented Understudy for Gisting Evaluation

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
"""  #

import re
from typing import Dict, List, Tuple, Optional
from collections import Counter
import math

from .utils import setup_logger

logger = setup_logger(__name__)


class MetricsCalculator:
    """
    Calculador de métricas técnicas para el pipeline de análisis judicial.

    Computa métricas del dominio legal (F1-Score Atienza, precisión de
    citación) y métricas NLP estándar (BLEU-4, ROUGE-L) para evaluar
    cuantitativamente la calidad del análisis de motivación generado.
    """  #

    def __init__(self):
        """Inicializa el calculador y compila los patrones de extracción de citaciones normativas."""  #
        logger.info("[METRICS] Inicializando MetricsCalculator...")

        # Expresiones regulares para identificar referencias normativas del ordenamiento jurídico ecuatoriano  #
        self.patrones_citacion = {
            'articulos': re.compile(r'\bart(?:ículo|iculo)?\.?\s*\d+', re.IGNORECASE),
            'coip': re.compile(r'\bCOIP\b', re.IGNORECASE),
            'constitucion': re.compile(r'\bConstituci[oó]n\b', re.IGNORECASE),
            'convenios': re.compile(r'\bConveni[oó]\b|\bBel[eé]m do Par[aá]\b', re.IGNORECASE),
            'jurisprudencia': re.compile(r'\bjurisprudencia\b|\bsentencia\s+n[°ºo]', re.IGNORECASE)
        }

        logger.info("[OK] MetricsCalculator listo")

    def calcular_todas(
        self,
        analisis_texto: str,
        validacion_estructura: Dict,
        validacion_coherencia: Dict,
        referencia_texto: Optional[str] = None
    ) -> Dict:
        """
        Orquesta el cálculo completo del conjunto de métricas de evaluación.

        Ejecuta en secuencia las métricas del dominio legal y, cuando se
        dispone de un texto de referencia gold standard, las métricas NLP
        estándar. Agrega los resultados en un Score Global ponderado.

        Args:
            analisis_texto: Texto del análisis de motivación generado por el modelo.
            validacion_estructura: Resultado estructurado de ValidadorEstructuraAtienza.
            validacion_coherencia: Resultado estructurado de ValidadorCoherenciaFactual.
            referencia_texto: Texto de referencia gold standard para BLEU/ROUGE (opcional).

        Returns:
            Diccionario con métricas del dominio legal, métricas NLP y Score Global.
        """  #
        logger.info("[METRICS] Calculando todas las métricas...")

        metricas = {}

        # Métricas específicas del dominio legal ecuatoriano  #
        metricas['dominio_legal'] = {
            'f1_score_atienza': self.calcular_f1_atienza(validacion_estructura),
            'precision_citacion': self.calcular_precision_citacion(analisis_texto),
            'coherencia_score': validacion_coherencia.get('score_coherencia', 0)
        }

        # Métricas NLP condicionadas a la disponibilidad de gold standard  #
        if referencia_texto:
            metricas['nlp_estandar'] = {
                'bleu_4': self.calcular_bleu(analisis_texto, referencia_texto),
                'rouge_l': self.calcular_rouge_l(analisis_texto, referencia_texto)
            }
        else:
            metricas['nlp_estandar'] = {
                'bleu_4': None,
                'rouge_l': None,
                'nota': 'Requiere texto de referencia (gold standard)'
            }

        # Score Global ponderado que integra las tres dimensiones de evaluación  #
        metricas['score_combinado'] = self._calcular_score_combinado(metricas)

        logger.info("[OK] Métricas calculadas")
        return metricas

    def calcular_f1_atienza(self, validacion_estructura: Dict) -> Dict:
        """
        Calcula el F1-Score de completitud sobre los 7 componentes de Atienza.

        Aplica la formulación de F-score jerárquica (Kosmopoulos et al., 2013)
        adaptada al modelo de validación dual del sistema. La precisión mide
        la proporción de componentes detectados que están completos; el recall
        mide la cobertura frente a los 7 componentes esperados por la metodología.

        Fórmula:
            Precision = componentes_completos / componentes_detectados
            Recall    = componentes_completos / 7
            F1        = 2 × (Precision × Recall) / (Precision + Recall)

        Args:
            validacion_estructura: Resultado de ValidadorEstructuraAtienza con
                campos 'componentes_presentes', 'componentes_completos' y 'componentes'.

        Returns:
            Dict con f1_score, precision, recall, conteos y detalle por componente.
        """  #
        logger.info("  [F1] Calculando F1-Score Atienza...")

        componentes_presentes = validacion_estructura.get('componentes_presentes', 0)
        componentes_completos = validacion_estructura.get('componentes_completos', 0)
        total_esperado = 7

        precision = componentes_completos / componentes_presentes if componentes_presentes > 0 else 0
        recall = componentes_completos / total_esperado

        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0

        # Construye el detalle individual para trazabilidad por componente Atienza  #
        componentes_detalle = []
        for comp in validacion_estructura.get('componentes', []):
            componentes_detalle.append({
                'numero': comp['numero'],
                'nombre': comp['nombre'],
                'presente': comp['presente'],
                'completo': comp['completo']
            })

        resultado = {
            'f1_score': round(f1_score, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'componentes_presentes': componentes_presentes,
            'componentes_completos': componentes_completos,
            'total_esperado': total_esperado,
            'detalle_componentes': componentes_detalle
        }

        logger.info(f"    [OK] F1-Score: {f1_score:.4f} (P={precision:.4f}, R={recall:.4f})")

        return resultado

    def calcular_precision_citacion(self, analisis_texto: str) -> Dict:
        """
        Calcula la precisión de citación normativa en el análisis generado.

        Cuantifica la densidad de referencias al ordenamiento jurídico ecuatoriano
        (artículos, COIP, Constitución, convenios internacionales, jurisprudencia)
        por cada 1 000 palabras, siguiendo la métrica propuesta en Zhang et al. (2025)
        para sistemas de IA legal.

        Densidad = (total_citaciones / palabras_totales) × 1000

        Args:
            analisis_texto: Texto del análisis de motivación generado por el modelo.

        Returns:
            Dict con total de citaciones, densidad por 1K palabras, nivel de
            fundamentación y desglose por tipo normativo.
        """  #
        logger.info("  [CIT] Calculando Precisión de Citación...")

        palabras = len(analisis_texto.split())

        # Aplica cada patrón compilado para contabilizar menciones normativas por categoría  #
        conteo = {}
        for tipo, patron in self.patrones_citacion.items():
            matches = patron.findall(analisis_texto)
            conteo[tipo] = len(matches)

        total_citaciones = sum(conteo.values())

        densidad = (total_citaciones / palabras * 1000) if palabras > 0 else 0

        # Umbrales de fundamentación definidos empíricamente para el dominio penal ecuatoriano  #
        if densidad >= 10:
            nivel = "Excelente"
        elif densidad >= 5:
            nivel = "Bien fundamentado"
        elif densidad >= 3:
            nivel = "Aceptable"
        else:
            nivel = "Insuficiente"

        resultado = {
            'total_citaciones': total_citaciones,
            'densidad_por_1k': round(densidad, 2),
            'nivel_fundamentacion': nivel,
            'desglose': {
                'articulos': conteo['articulos'],
                'coip': conteo['coip'],
                'constitucion': conteo['constitucion'],
                'convenios': conteo['convenios'],
                'jurisprudencia': conteo['jurisprudencia']
            },
            'palabras_totales': palabras
        }

        logger.info(f"    [OK] Citaciones: {total_citaciones} (densidad: {densidad:.2f}/1K palabras)")

        return resultado

    def calcular_bleu(
        self,
        candidato: str,
        referencia: str,
        max_n: int = 4
    ) -> Dict:
        """
        Calcula el BLEU-4 score entre el análisis generado y un texto de referencia.

        Implementa la métrica BLEU (Papineni et al., 2002) con n-gramas de orden
        1 a 4 y penalización por brevedad (BP). Utiliza media geométrica sobre
        las precisiones n-grama para obtener el score final.

        Args:
            candidato: Texto del análisis generado por el modelo.
            referencia: Texto de referencia gold standard.
            max_n: Orden máximo de n-grama (valor predeterminado: 4).

        Returns:
            Dict con scores por n-grama, brevity penalty y BLEU-4 final.
        """  #
        logger.info("  [BLEU] Calculando BLEU-4...")

        tokens_cand = candidato.lower().split()
        tokens_ref = referencia.lower().split()

        len_cand = len(tokens_cand)
        len_ref = len(tokens_ref)

        # Penalización por brevedad según la formulación original de Papineni et al. (2002)  #
        if len_cand > len_ref:
            bp = 1.0
        else:
            bp = math.exp(1 - len_ref / len_cand) if len_cand > 0 else 0.0

        # Precisión con clipping para cada orden de n-grama  #
        precisions = []
        for n in range(1, max_n + 1):
            cand_ngrams = self._get_ngrams(tokens_cand, n)
            ref_ngrams = self._get_ngrams(tokens_ref, n)

            matches = 0
            for ngram in cand_ngrams:
                if ngram in ref_ngrams:
                    matches += min(cand_ngrams[ngram], ref_ngrams[ngram])

            total = sum(cand_ngrams.values())
            precision = matches / total if total > 0 else 0.0
            precisions.append(precision)

        # Media geométrica sobre logaritmos de precisiones para estabilidad numérica  #
        if min(precisions) > 0:
            log_precisions = [math.log(p) for p in precisions]
            geo_mean = math.exp(sum(log_precisions) / len(log_precisions))
            bleu = bp * geo_mean
        else:
            bleu = 0.0

        resultado = {
            'bleu_score': round(bleu, 4),
            'brevity_penalty': round(bp, 4),
            'precisions': {
                f'{n}-gram': round(p, 4) for n, p in enumerate(precisions, 1)
            },
            'lengths': {
                'candidato': len_cand,
                'referencia': len_ref
            }
        }

        logger.info(f"    [OK] BLEU-4: {bleu:.4f} (BP={bp:.4f})")

        return resultado

    def calcular_rouge_l(
        self,
        candidato: str,
        referencia: str
    ) -> Dict:
        """
        Calcula el ROUGE-L score entre el análisis generado y un texto de referencia.

        Aplica la métrica ROUGE-L (Lin, 2004) basada en la longitud de la
        subsecuencia común más larga (LCS). Retorna F1-Score sobre precisión
        y recall del LCS normalizado por la longitud de cada secuencia.

        Args:
            candidato: Texto del análisis generado por el modelo.
            referencia: Texto de referencia gold standard.

        Returns:
            Dict con rouge_l_score (F1), precision, recall y longitud del LCS.
        """  #
        logger.info("  [ROUGE] Calculando ROUGE-L...")

        tokens_cand = candidato.lower().split()
        tokens_ref = referencia.lower().split()

        lcs_length = self._lcs_length(tokens_cand, tokens_ref)

        len_cand = len(tokens_cand)
        len_ref = len(tokens_ref)

        precision = lcs_length / len_cand if len_cand > 0 else 0.0
        recall = lcs_length / len_ref if len_ref > 0 else 0.0

        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0

        resultado = {
            'rouge_l_score': round(f1_score, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'lcs_length': lcs_length,
            'lengths': {
                'candidato': len_cand,
                'referencia': len_ref
            }
        }

        logger.info(f"    [OK] ROUGE-L: {f1_score:.4f} (P={precision:.4f}, R={recall:.4f})")

        return resultado

    def _calcular_score_combinado(self, metricas: Dict) -> Dict:
        """
        Calcula el Score Global ponderado integrando las tres dimensiones de evaluación.

        Ponderación definida en la metodología de la tesis:
        - F1-Score Atienza:    40 % (completitud estructural)
        - Precisión Citación:  30 % (fundamentación normativa)
        - Score Coherencia:    30 % (fidelidad factual)

        La densidad de citación se normaliza al rango [0, 1] con un techo de 20
        citaciones/1K palabras; el Score Coherencia se normaliza desde escala 0-100.

        Returns:
            Dict con Score Global en escala 0-100, clasificación y desglose por componente.
        """  #
        f1_atienza = metricas['dominio_legal']['f1_score_atienza']['f1_score']

        # Normalización de densidad de citación al rango [0, 1] con techo empírico de 20/1K  #
        densidad = metricas['dominio_legal']['precision_citacion']['densidad_por_1k']
        precision_norm = min(densidad / 20, 1.0)

        # Conversión del Score Coherencia de escala 0-100 a [0, 1]  #
        coherencia = metricas['dominio_legal']['coherencia_score'] / 100

        score_combinado = (
            f1_atienza * 0.4 +
            precision_norm * 0.3 +
            coherencia * 0.3
        )

        # Proyección al rango 0-100 para homogeneidad con las demás escalas del dashboard  #
        score_100 = score_combinado * 100

        # Umbrales de clasificación alineados con los criterios de la metodología Atienza  #
        if score_100 >= 90:
            clasificacion = "Excelente"
        elif score_100 >= 75:
            clasificacion = "Bueno"
        elif score_100 >= 60:
            clasificacion = "Aceptable"
        else:
            clasificacion = "Necesita mejora"

        return {
            'score': round(score_100, 2),
            'clasificacion': clasificacion,
            'componentes': {
                'f1_atienza': round(f1_atienza * 100, 2),
                'precision_citacion': round(precision_norm * 100, 2),
                'coherencia': round(coherencia * 100, 2)
            },
            'pesos': {
                'f1_atienza': 40,
                'precision_citacion': 30,
                'coherencia': 30
            }
        }

    def _get_ngrams(self, tokens: List[str], n: int) -> Counter:
        """
        Genera un Counter de n-gramas a partir de una lista de tokens.

        Args:
            tokens: Secuencia de tokens sobre la que se construyen los n-gramas.
            n: Orden del n-grama.

        Returns:
            Counter con frecuencia de cada n-grama como tupla.
        """  #
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n])
            ngrams.append(ngram)
        return Counter(ngrams)

    def _lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        """
        Calcula la longitud de la subsecuencia común más larga (LCS) mediante programación dinámica.

        Complejidad temporal O(m × n) donde m y n son las longitudes de las
        secuencias de entrada. Se utiliza como base para el cálculo de ROUGE-L.

        Args:
            seq1: Primera secuencia de tokens.
            seq2: Segunda secuencia de tokens.

        Returns:
            Longitud entera de la subsecuencia común más larga.
        """  #
        m, n = len(seq1), len(seq2)

        # Tabla DP de dimensiones (m+1) × (n+1) inicializada a cero  #
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])

        return dp[m][n]

    def generar_reporte(self, metricas: Dict) -> str:
        """
        Genera un reporte textual formateado con el resumen completo de métricas.

        Consolida Score Global, métricas del dominio legal y métricas NLP en
        un bloque de texto estructurado para su presentación en el dashboard
        de Streamlit o exportación a registros de auditoría.

        Args:
            metricas: Diccionario de métricas producido por calcular_todas().

        Returns:
            Cadena de texto con el reporte formateado listo para presentación.
        """  #
        lineas = [
            "=" * 70,
            "REPORTE DE MÉTRICAS TÉCNICAS",
            "=" * 70,
            ""
        ]

        # Sección de Score Global  #
        lineas.append("[METRICS] SCORE COMBINADO:")
        lineas.append(f"  Score: {metricas['score_combinado']['score']:.2f}/100")
        lineas.append(f"  Clasificación: {metricas['score_combinado']['clasificacion']}")
        lineas.append("")

        # Sección de métricas del dominio legal ecuatoriano  #
        lineas.append("MÉTRICAS DEL DOMINIO LEGAL:")
        lineas.append("")

        # F1-Score Atienza con desglose de precisión y recall  #
        f1_data = metricas['dominio_legal']['f1_score_atienza']
        lineas.append(f"  F1-Score Atienza: {f1_data['f1_score']:.4f}")
        lineas.append(f"    Precision: {f1_data['precision']:.4f}")
        lineas.append(f"    Recall: {f1_data['recall']:.4f}")
        lineas.append(f"    Componentes: {f1_data['componentes_completos']}/{f1_data['total_esperado']} completos")
        lineas.append("")

        # Densidad y desglose de citaciones normativas  #
        cit_data = metricas['dominio_legal']['precision_citacion']
        lineas.append(f"  Precisión de Citación:")
        lineas.append(f"    Total: {cit_data['total_citaciones']} citaciones")
        lineas.append(f"    Densidad: {cit_data['densidad_por_1k']:.2f} por 1K palabras")
        lineas.append(f"    Nivel: {cit_data['nivel_fundamentacion']}")
        lineas.append(f"    Desglose:")
        for tipo, count in cit_data['desglose'].items():
            lineas.append(f"      - {tipo.capitalize()}: {count}")
        lineas.append("")

        lineas.append(f"  Coherencia Score: {metricas['dominio_legal']['coherencia_score']:.2f}/100")
        lineas.append("")

        # Sección de métricas NLP estándar, condicional a disponibilidad de gold standard  #
        nlp_data = metricas.get('nlp_estandar', {})
        if nlp_data.get('bleu_4') is not None:
            lineas.append("MÉTRICAS NLP ESTÁNDAR:")
            lineas.append("")

            bleu_data = nlp_data['bleu_4']
            lineas.append(f"  BLEU-4: {bleu_data['bleu_score']:.4f}")
            lineas.append(f"    Brevity Penalty: {bleu_data['brevity_penalty']:.4f}")
            lineas.append("")

            rouge_data = nlp_data['rouge_l']
            lineas.append(f"  ROUGE-L: {rouge_data['rouge_l_score']:.4f}")
            lineas.append(f"    Precision: {rouge_data['precision']:.4f}")
            lineas.append(f"    Recall: {rouge_data['recall']:.4f}")
            lineas.append("")
        else:
            lineas.append("MÉTRICAS NLP ESTÁNDAR: N/A (requiere texto de referencia)")
            lineas.append("")

        lineas.append("=" * 70)

        return "\n".join(lineas)