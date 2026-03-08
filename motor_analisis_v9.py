#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
motor_analisis_v9.py - Motor principal de análisis de motivación judicial

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Implementa el pipeline completo de seis pasos que transforma un documento
PDF de sentencia penal ecuatoriana en un análisis estructurado de motivación:

  1. Extracción de texto (PDF real o ZIP+TXT formato SATJE)
  2. Segmentación estructural por secciones ordinales (PRIMERO...DÉCIMO)
  3. Extracción de datos críticos desde el dispositivo final
  4. Recuperación semántica de contexto normativo mediante RAG/FAISS
  5. Generación del análisis con el modelo fine-tuned (GGUF Q4_K_M)
  6. Post-procesamiento: validación dual y corrección de coherencia

La segmentación por secciones ordinales resuelve el problema de omisión
de secciones intermedias que afectaba al chunking por caracteres: en sentencias
de 79K chars, el análisis jurídico reside entre las posiciones 39K-74K y el
truncado ciego nunca entregaba SEXTO (valoración de prueba) ni SÉPTIMO
(análisis dogmático) al modelo. La extracción de resultado desde el dispositivo
final corrige la detección errónea en menciones previas de coacusados.

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
"""  #

import re
import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

# Configuración de logging con formato timestamp para trazabilidad de pipeline  #
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger('motor_v9')


# ─────────────────────────────────────────────────────────
# 1. EXTRACTOR DE TEXTO
# ─────────────────────────────────────────────────────────
class ExtractorTexto:
    """
    Extrae texto de sentencias en formato PDF o ZIP+TXT del SATJE ecuatoriano.

    Admite dos formatos de entrada del Sistema Automatizado de Trámite
    Judicial Ecuatoriano (SATJE): PDF con capa de texto embebida y
    archivo ZIP con páginas OCR en formato TXT numerado. Intenta pdfplumber
    como backend primario y pdfminer como fallback.
    """  #

    @staticmethod
    def extraer(ruta_pdf: str) -> str:
        """
        Detecta el formato del archivo y delega la extracción al método correspondiente.

        Args:
            ruta_pdf: Ruta al archivo PDF o ZIP de la sentencia.

        Returns:
            Texto completo extraído como cadena UTF-8.

        Raises:
            ValueError: Si ningún backend logra extraer texto del archivo.
        """  #
        ruta = Path(ruta_pdf)
        log.info(f"Extrayendo texto de: {ruta.name}")

        # Detección de formato ZIP con páginas OCR en TXT (formato SATJE)  #
        import zipfile
        if zipfile.is_zipfile(ruta):
            return ExtractorTexto._desde_zip(ruta)

        # Cascada de backends para PDFs: pdfplumber primero, pdfminer como fallback  #
        for backend in [ExtractorTexto._pdfplumber, ExtractorTexto._pdfminer]:
            try:
                texto = backend(ruta)
                if texto and len(texto) > 200:
                    log.info(f"  [OK] {len(texto):,} chars extraídos")
                    return texto
            except Exception as e:
                log.debug(f"  Backend falló: {e}")

        raise ValueError(f"No se pudo extraer texto de {ruta.name}")

    @staticmethod
    def _desde_zip(ruta: Path) -> str:
        """
        Extrae y concatena páginas TXT desde un ZIP del SATJE en orden numérico.

        Args:
            ruta: Ruta al archivo ZIP con páginas OCR numeradas.

        Returns:
            Texto completo concatenado en orden de página.

        Raises:
            ValueError: Si el ZIP no contiene archivos .txt de OCR válidos.
        """  #
        import zipfile
        pages = {}
        with zipfile.ZipFile(ruta) as z:
            for name in z.namelist():
                if name.endswith('.txt'):
                    try:
                        num = int(Path(name).stem)
                        content = z.read(name).decode('utf-8', errors='replace')
                        pages[num] = content
                    except (ValueError, UnicodeDecodeError):
                        pass
        if not pages:
            raise ValueError("ZIP sin archivos .txt de OCR")
        texto = '\n'.join(pages[k] for k in sorted(pages))
        log.info(f"  [OK] ZIP: {len(pages)} páginas, {len(texto):,} chars")
        return texto

    @staticmethod
    def _pdfplumber(ruta: Path) -> str:
        """Extrae texto con pdfplumber, preservando estructura tabular del documento."""  #
        import pdfplumber
        with pdfplumber.open(ruta) as pdf:
            return '\n'.join(p.extract_text() or '' for p in pdf.pages)

    @staticmethod
    def _pdfminer(ruta: Path) -> str:
        """Extrae texto con pdfminer como backend alternativo para PDFs sin capa textual."""  #
        from pdfminer.high_level import extract_text
        return extract_text(str(ruta))


# ─────────────────────────────────────────────────────────
# 2. SEGMENTADOR ESTRUCTURAL
# ─────────────────────────────────────────────────────────
class SegmentadorEstructural:
    """
    Segmenta el texto de la sentencia por secciones ordinales numeradas.

    Las sentencias penales ecuatorianas siguen la convención de secciones
    PRIMERO.-, SEGUNDO.-, ..., DÉCIMO.- El segmentador detecta estas
    marcas mediante expresiones regulares y extrae cada sección como
    unidad semántica independiente, asignándole una prioridad de relevancia
    para la selección posterior orientada a los 7 componentes de Atienza.
    """  #

    NUMEROS = [
        'PRIMERO', 'SEGUNDO', 'TERCERO', 'CUARTO', 'QUINTO',
        'SEXTO', 'SÉPTIMO', 'SÉPTIMA', 'OCTAVO', 'NOVENO', 'DÉCIMO',
        'DÉCIMO PRIMERO', 'DÉCIMO SEGUNDO',
    ]

    # Prioridad de cada sección según su relevancia para los 7 componentes de Atienza  #
    RELEVANCIA = {
        'PRIMERO':    'baja',    # Jurisdicción y competencia
        'SEGUNDO':    'baja',    # Validez procesal
        'TERCERO':    'alta',    # Identificación del procesado
        'CUARTO':     'alta',    # Tipo penal imputado
        'QUINTO':     'alta',    # Etapa de juicio: hechos y teoría del caso
        'SEXTO':      'critica', # Valoración de prueba
        'SÉPTIMO':    'critica', # Análisis técnico-jurídico y dogmático
        'SÉPTIMA':    'critica',
        'OCTAVO':     'critica', # Dispositivo de la resolución judicial
        'NOVENO':     'alta',
        'DÉCIMO':     'media',
    }

    def segmentar(self, texto: str) -> Dict[str, str]:
        """
        Divide el texto en secciones ordinales y retorna un mapa nombre→contenido.

        Args:
            texto: Texto completo de la sentencia extraído por ExtractorTexto.

        Returns:
            Diccionario ordenado con nombre de sección como clave y contenido como valor.
        """  #
        patron = re.compile(
            r'\b(' + '|'.join(self.NUMEROS) + r')\b[\.\-\s]+',
            re.IGNORECASE
        )

        posiciones = [(m.start(), m.group(1).upper()) for m in patron.finditer(texto)]

        if len(posiciones) < 2:
            log.warning("No se detectaron secciones numeradas. Usando segmentación alternativa.")
            return self._segmentacion_alternativa(texto)

        secciones = {}
        for i, (pos, nombre) in enumerate(posiciones):
            fin = posiciones[i+1][0] if i+1 < len(posiciones) else len(texto)
            contenido = texto[pos:fin].strip()
            secciones[nombre] = contenido
            log.debug(f"  Sección {nombre}: {len(contenido):,} chars")

        log.info(f"  [OK] {len(secciones)} secciones detectadas: {list(secciones.keys())}")
        return secciones

    def _segmentacion_alternativa(self, texto: str) -> Dict[str, str]:
        """
        Divide el texto en 4 bloques temáticos cuando no se detectan secciones ordinales.

        Actúa como fallback para documentos que no siguen la convención PRIMERO...
        del SATJE. La división cuatripartita aproxima las fases canónicas del proceso
        penal: antecedentes, prueba, análisis y resolución.

        Args:
            texto: Texto completo de la sentencia sin marcas de sección ordinal.

        Returns:
            Diccionario con 4 bloques temáticos de igual longitud aproximada.
        """  #
        n = len(texto)
        return {
            'ANTECEDENTES': texto[:n//4],
            'PRUEBA':        texto[n//4:n//2],
            'ANALISIS':      texto[n//2:3*n//4],
            'RESOLUCION':    texto[3*n//4:],
        }

    def seleccionar_para_atienza(self, secciones: Dict[str, str],
                                  max_chars: int = 16000) -> str:
        """
        Selecciona y concatena las secciones más relevantes para el análisis Atienza.

        Aplica la jerarquía de prioridad (critica > alta > media > baja) para
        garantizar que el texto entregado al modelo contenga siempre las secciones
        de valoración de prueba y resolución, respetando el límite de tokens de la
        ventana de contexto del modelo GGUF (n_ctx = 8192).

        Args:
            secciones: Mapa de secciones producido por segmentar().
            max_chars: Límite máximo de caracteres para el prompt (valor predeterminado: 16000).

        Returns:
            Texto seleccionado y etiquetado por sección, concatenado en orden de prioridad.
        """  #
        orden_prioridad = ['critica', 'alta', 'media', 'baja']
        por_prioridad = {p: [] for p in orden_prioridad}

        for nombre, contenido in secciones.items():
            relevancia = self.RELEVANCIA.get(nombre, 'media')
            por_prioridad[relevancia].append((nombre, contenido))

        resultado_partes = []
        chars_usados = 0

        for prioridad in orden_prioridad:
            for nombre, contenido in por_prioridad[prioridad]:
                if chars_usados >= max_chars:
                    break
                disponible = max_chars - chars_usados
                fragmento = contenido[:disponible]
                resultado_partes.append(f"[SECCIÓN {nombre}]\n{fragmento}")
                chars_usados += len(fragmento)

        texto_seleccionado = '\n\n'.join(resultado_partes)
        log.info(f"  [OK] Texto para prompt: {chars_usados:,}/{max_chars:,} chars "
                 f"({len(resultado_partes)} secciones)")
        return texto_seleccionado


# ─────────────────────────────────────────────────────────
# 3. EXTRACTOR DE DATOS CRÍTICOS
# ─────────────────────────────────────────────────────────
class ExtractorDatosCriticos:
    """
    Extrae metadatos estructurados de la sentencia desde el dispositivo final.

    Lee el resultado del fallo desde la sección de resolución (OCTAVO o última)
    en lugar de los antecedentes, evitando así la detección falsa positiva de
    'CONDENATORIA' en menciones a coacusados o hechos previos del proceso.
    """  #

    def extraer(self, texto: str, secciones: Dict[str, str] = None) -> Dict:
        """
        Extrae número de juicio, fecha, partes procesales, tipo penal y resultado.

        Args:
            texto: Texto completo de la sentencia.
            secciones: Mapa de secciones para priorizar la lectura del dispositivo.

        Returns:
            Diccionario con los metadatos extraídos mediante NLP basado en reglas.
        """  #
        datos = {}

        # Número de juicio mediante patrón de formato del SATJE  #
        m = re.search(r'(?:Juicio|proceso|causa)\s*No\.?\s*([\d\-]+)', texto, re.I)
        datos['numero_juicio'] = m.group(1).strip() if m else None

        # Fecha del fallo con normalización a formato ISO desde texto en español  #
        m = re.search(
            r'(?:Quito|fallo|sentencia)[^,\n]*,\s*\w+\s+(\d{1,2})\s+de\s+(\w+)\s+del?\s+(\d{4})',
            texto, re.I
        )
        if m:
            dia, mes_str, anio = m.group(1), m.group(2), m.group(3)
            MESES = {'enero':'01','febrero':'02','marzo':'03','abril':'04',
                     'mayo':'05','junio':'06','julio':'07','agosto':'08',
                     'septiembre':'09','octubre':'10','noviembre':'11','diciembre':'12'}
            mes = MESES.get(mes_str.lower(), '??')
            datos['fecha'] = f"{dia}/{mes}/{anio}"
        else:
            datos['fecha'] = None

        # Nombre del procesado mediante patrón de roles procesales en español  #
        m = re.search(
            r'(?:procesado|acusado|imputado)[^,\n]{0,20}?'
            r'([A-ZÁÉÍÓÚÑ][a-záéíóúñA-ZÁÉÍÓÚÑ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñA-ZÁÉÍÓÚÑ]+){1,4})',
            texto, re.I
        )
        if m:
            datos['procesado'] = {'nombre': m.group(1).strip(), 'cedula': None}
        else:
            datos['procesado'] = {'nombre': None, 'cedula': None}

        # Nombre de la víctima u occiso  #
        m = re.search(
            r'(?:víctima|occiso|ofendido)[^,\n]{0,20}?'
            r'([A-ZÁÉÍÓÚÑ][a-záéíóúñA-ZÁÉÍÓÚÑ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñA-ZÁÉÍÓÚÑ]+){1,4})',
            texto, re.I
        )
        datos['victima'] = m.group(1).strip() if m else None

        # Tipo penal extraído desde la calificación del delito en la sentencia  #
        m = re.search(
            r'(?:delito\s+de|tipificado\s+(?:y\s+sancionado\s+)?(?:como|en))'
            r'\s+([A-Za-záéíóúñÁÉÍÓÚÑ\s]{3,40}?)(?=\s*(?:,|\.|previsto|tipificado|\n))',
            texto, re.I
        )
        datos['delito'] = m.group(1).strip() if m else None

        # Artículo principal del COIP mediante patrones de tipificación normativa  #
        m_tipo = re.search(
            r'(?:tipificado|sancionado|previsto)\s+(?:y\s+sancionado\s+)?'
            r'en\s+(?:el\s+)?(?:numeral\s+\w+\s+del\s+)?[Aa]rt(?:ículo)?\.?\s*(\d+)'
            r'(?:[\.\s]+(\d+))?',
            texto
        )
        if not m_tipo:
            # Búsqueda directa del Art. 140 (asesinato) como caso frecuente  #
            m_tipo = re.search(r'[Aa]rt\.?\s*(140)(?:[\.\s]+(\d+))?', texto)
        if m_tipo:
            num = m_tipo.group(1)
            sub = m_tipo.group(2)
            datos['articulo_principal'] = f"Art. {num}" + (f".{sub}" if sub else "")
        else:
            datos['articulo_principal'] = None

        # Resultado del fallo leído desde el dispositivo para evitar falsos positivos  #
        datos['resultado'] = self._extraer_resultado_dispositivo(texto, secciones)

        # Identificación del tribunal emisor de la sentencia  #
        m = re.search(r'(TRIBUNAL[^,\n]{0,100})', texto, re.I)
        datos['tribunal'] = m.group(1).strip()[:100] if m else None

        log.info(f"  [OK] Datos extraídos: {sum(1 for v in datos.values() if v)}/{len(datos)} campos")
        return datos

    def _extraer_resultado_dispositivo(self, texto: str, secciones: Dict) -> str:
        """
        Determina el resultado del fallo leyendo prioritariamente el dispositivo final.

        Prioriza la sección OCTAVO o la última sección disponible antes de recurrir
        al texto completo, garantizando que la clasificación refleje la resolución
        definitiva y no menciones previas en los antecedentes del proceso.

        Args:
            texto: Texto completo de la sentencia.
            secciones: Mapa de secciones para localizar el dispositivo.

        Returns:
            'ABSOLUTORIA', 'CONDENATORIA' o 'INDETERMINADO'.
        """  #
        dispositivo = ""
        if secciones:
            for clave in ['OCTAVO', 'NOVENO', 'DÉCIMO', 'RESOLUCION']:
                if clave in secciones:
                    dispositivo = secciones[clave]
                    break

        # Fallback: últimos 3000 caracteres cuando no hay secciones disponibles  #
        if not dispositivo:
            dispositivo = texto[-3000:]

        texto_lower = dispositivo.lower()

        if any(p in texto_lower for p in [
            'ratificar el estado de inocencia', 'ratifica el estado de inocencia',
            'estado de inocencia', 'se absuelve', 'absolutoria',
        ]):
            return 'ABSOLUTORIA'
        elif any(p in texto_lower for p in [
            'declara culpable', 'se declara la culpabilidad', 'condena',
            'pena privativa', 'sanción penal', 'años de prisión',
        ]):
            return 'CONDENATORIA'
        else:
            # Búsqueda descendente sobre el texto completo como último recurso  #
            for segmento in [texto[-5000:], texto]:
                tl = segmento.lower()
                if 'estado de inocencia' in tl or 'absuelve' in tl:
                    return 'ABSOLUTORIA'
                if 'declara culpable' in tl or 'pena privativa' in tl:
                    return 'CONDENATORIA'
            return 'INDETERMINADO'


# ─────────────────────────────────────────────────────────
# 4. CONSTRUCTOR DE PROMPT
# ─────────────────────────────────────────────────────────
class ConstructorPrompt:
    """
    Construye el prompt en formato Mistral-Instruct para el modelo fine-tuned.

    Ancla los metadatos verificados de la sentencia como hechos procesales
    no negociables al inicio del prompt e incluye instrucciones condicionales
    según el resultado del fallo (ABSOLUTORIA / CONDENATORIA) para reducir
    la tasa de alucinaciones del modelo durante la inferencia en CPU.
    """  #

    def construir(self, texto_sentencia: str, datos: Dict,
                  contexto_rag: str = "") -> str:
        """
        Ensambla el prompt completo con datos anclados, contexto RAG y plantilla Atienza.

        Args:
            texto_sentencia: Texto seleccionado por SegmentadorEstructural.
            datos: Metadatos extraídos por ExtractorDatosCriticos.
            contexto_rag: Fragmentos normativos recuperados por RAGEngine (opcional).

        Returns:
            Prompt en formato [INST]...[/INST] listo para inferencia GGUF.
        """  #
        partes = []

        partes.append("[INST]")
        partes.append(
            "Eres un Juez de Segunda Instancia y Auditor Jurídico experto en derecho penal "
            "ecuatoriano y en la metodología de argumentación jurídica de Manuel Atienza. "
            "Tu única tarea es generar un análisis de motivación judicial estructurado en "
            "exactamente 7 componentes, basándote EXCLUSIVAMENTE en el texto de la sentencia."
        )
        partes.append("")

        # Bloque de datos anclados: fuerza al modelo a usar los metadatos verificados  #
        partes.append("=" * 60)
        partes.append("DATOS VERIFICADOS — DEBES USARLOS EXACTAMENTE COMO APARECEN")
        partes.append("ESTOS DATOS SON HECHOS PROCESALES VERIFICADOS, NO LOS IGNORES")
        partes.append("=" * 60)

        proc = datos.get('procesado', {})
        nombre_proc = proc.get('nombre', 'N/A') if isinstance(proc, dict) else str(proc or 'N/A')
        cedula_proc = proc.get('cedula', '') if isinstance(proc, dict) else ''

        partes.append(f"- Juicio No.: {datos.get('numero_juicio', 'N/A')}")
        partes.append(f"- Fecha del fallo: {datos.get('fecha', 'N/A')}")
        partes.append(f"- Procesado: {nombre_proc}" + (f" (CI: {cedula_proc})" if cedula_proc else ""))
        partes.append(f"- Víctima / Occiso: {datos.get('victima', 'no consta en la sentencia')}")
        partes.append(f"- Delito imputado: {datos.get('delito', 'N/A')}")
        partes.append(f"- Artículo COIP: {datos.get('articulo_principal', 'N/A')}")
        partes.append(f"- Tribunal: {datos.get('tribunal', 'N/A')}")

        resultado = datos.get('resultado', 'INDETERMINADO')
        partes.append(f"- RESULTADO DEL FALLO: {resultado}")
        partes.append("")

        # Instrucción condicional según resultado para minimizar alucinaciones de tipo  #
        if resultado == 'ABSOLUTORIA':
            partes.append(
                "INSTRUCCION CRÍTICA: La sentencia es ABSOLUTORIA. "
                "El procesado fue ABSUELTO / se ratificó su ESTADO DE INOCENCIA. "
                "NO menciones condena, pena privativa de libertad, ni culpabilidad. "
                "Tu análisis debe reflejar el razonamiento de insuficiencia probatoria."
            )
        elif resultado == 'CONDENATORIA':
            partes.append(
                "INSTRUCCION CRÍTICA: La sentencia es CONDENATORIA. "
                "El procesado fue declarado CULPABLE. "
                "NO menciones absolución, estado de inocencia, ni ratificación de inocencia. "
                "Tu análisis debe reflejar los elementos probados que sustentaron la condena."
            )
        partes.append("")

        # Contexto normativo recuperado por el motor RAG/FAISS  #
        if contexto_rag:
            partes.append("CONTEXTO NORMATIVO RELEVANTE (COIP, CRE, jurisprudencia):")
            partes.append(contexto_rag)
            partes.append("")

        partes.append("TEXTO DE LA SENTENCIA:")
        partes.append(texto_sentencia)
        partes.append("")

        # Plantilla de salida con los 7 componentes Atienza como estructura obligatoria  #
        abs_flag = (resultado == 'ABSOLUTORIA')
        partes.append("GENERA el análisis usando EXACTAMENTE este formato. "
                      "NO incluyas información que no esté en el texto de la sentencia:")
        partes.append("")

        partes.append("**1. NARRACIÓN DE HECHOS:**")
        if abs_flag:
            partes.append(
                f"   [3-5 oraciones. Describe los hechos imputados a {nombre_proc} "
                f"según la acusación fiscal, sin afirmar su ocurrencia como probada]"
            )
        else:
            partes.append(
                f"   [3-5 oraciones. Describe los hechos probados: qué ocurrió, "
                f"cuándo, dónde, quién fue {nombre_proc} y cuál fue su rol]"
            )
        partes.append("")

        partes.append("**2. PROBLEMA JURÍDICO:**")
        partes.append(
            "   [1-2 oraciones. ¿Cuál es la cuestión jurídica central que el Tribunal "
            "debía resolver? Incluye el tipo penal del COIP en disputa]"
        )
        partes.append("")

        partes.append("**3. CUESTIONES Y SUBCUESTIONES:**")
        partes.append("   Fáctica: [¿Qué hechos debía probar la Fiscalía? a) ... b) ... c) ...]")
        partes.append("   Derecho: [¿Qué normas jurídicas se debaten? Cita artículos del COIP y CRE]")
        partes.append("")

        partes.append("**4. RESPUESTAS A LAS CUESTIONES:**")
        if abs_flag:
            partes.append("   Fáctica: [El Tribunal determinó que la prueba de cargo fue insuficiente. Explica qué pruebas se valoraron y por qué no desvirtuaron la presunción de inocencia]")
            partes.append("   Derecho: [Normas aplicadas. Cita artículos reales del COIP que aparecen en el texto de la sentencia]")
        else:
            partes.append("   Fáctica: [Qué hechos se tuvieron por probados y con qué medios de prueba]")
            partes.append("   Derecho: [Normas aplicadas. Cita artículos reales del COIP que aparecen en el texto]")
        partes.append("")

        partes.append("**5. RATIO DECIDENDI Y OBITER DICTA:**")
        partes.append("   Ratio decidendi: [Máximo 3 oraciones. Fundamento jurídico vinculante y central del fallo]")
        partes.append("   Obiter dicta: [Máximo 2 oraciones. Consideraciones complementarias no vinculantes]")
        partes.append("")

        partes.append("**6. SOLUCIÓN AL PROBLEMA:**")
        if abs_flag:
            partes.append(f"   [Máximo 3 oraciones. El Tribunal resolvió RATIFICAR EL ESTADO DE INOCENCIA de {nombre_proc} por insuficiencia probatoria.]")
        else:
            partes.append(f"   [Máximo 3 oraciones. El Tribunal declaró la CULPABILIDAD de {nombre_proc} y la pena impuesta.]")
        partes.append("")

        partes.append("**7. DECISIÓN:**")
        if abs_flag:
            partes.append(
                "   Enumera en máximo 4 puntos los puntos resolutivos principales: "
                "1) Ratificación de inocencia de " + nombre_proc + " "
                "2) Levantamiento de medidas cautelares "
                "3) Archivo del proceso "
                "4) CÚMPLASE y NOTIFÍQUESE. "
                "NO agregues más puntos. Termina con CÚMPLASE."
            )
        else:
            partes.append(
                "   Enumera en máximo 4 puntos los puntos resolutivos principales: "
                "1) Declaratoria de culpabilidad y artículo del COIP "
                "2) Pena privativa de libertad impuesta "
                "3) Reparación integral a la víctima "
                "4) CÚMPLASE y NOTIFÍQUESE. "
                "NO agregues más puntos. Termina con CÚMPLASE."
            )
        partes.append("")
        partes.append("[/INST]")

        return "\n".join(partes)


# ─────────────────────────────────────────────────────────
# 5. POST-PROCESADOR
# ─────────────────────────────────────────────────────────
class PostProcesador:
    """
    Valida y corrige el análisis generado antes de entregarlo al pipeline.

    Detecta inconsistencias entre el resultado del fallo y el contenido del
    análisis (p. ej. menciones de condena en sentencias absolutorias) y aplica
    corrección automática del bucle de repetición en el componente 7, que se
    produce cuando el modelo agota los tokens disponibles generando listas
    infinitas de puntos resolutivos sin alcanzar el token EOS.
    """  #

    def procesar(self, analisis: str, datos: Dict) -> Tuple[str, List[str]]:
        """
        Valida coherencia resultado/contenido y corrige bucles en el componente 7.

        Aplica verificación con contexto negativo para evitar falsos positivos
        cuando frases de condena aparecen negadas (p. ej. 'no puede imponerse
        pena privativa'), lo que requiere inspeccionar los 30 caracteres previos
        al match antes de emitir la alerta.

        Args:
            analisis: Texto del análisis generado por el modelo.
            datos: Metadatos extraídos por ExtractorDatosCriticos.

        Returns:
            Tupla (texto_corregido, lista_de_alertas).
        """  #
        alertas = []
        texto = analisis

        resultado = datos.get('resultado', '')
        nombre = ""
        proc = datos.get('procesado', {})
        if isinstance(proc, dict):
            nombre = proc.get('nombre', '')

        # Verificación contextualizada para fallos absolutorios  #
        if resultado == 'ABSOLUTORIA':
            frases_invalidas_abs = [
                ('condena a',                    ['no ', 'sin ', 'no se ']),
                ('pena privativa',               ['no ', 'sin ', 'ninguna ', 'ausencia de ', 'no puede ']),
                ('años de prisión',              ['no ', 'sin ']),
                ('declara culpable',             ['no se ', 'no ']),
                ('responsabilidad penal probada',['no ']),
            ]
            for frase, negaciones in frases_invalidas_abs:
                idx = texto.lower().find(frase.lower())
                while idx != -1:
                    contexto_prev = texto[max(0, idx - 30):idx].lower()
                    if not any(neg in contexto_prev for neg in negaciones):
                        alertas.append(f"[ALERTA] Análisis menciona '{frase}' en contexto afirmativo pero fallo es ABSOLUTORIO")
                        break
                    idx = texto.lower().find(frase.lower(), idx + 1)

        elif resultado == 'CONDENATORIA':
            palabras_incorrectas = ['ratifica el estado de inocencia', 'estado de inocencia',
                                    'se absuelve', 'absolutoria']
            for p in palabras_incorrectas:
                if p.lower() in texto.lower():
                    alertas.append(f"[ALERTA] Análisis menciona '{p}' pero fallo es CONDENATORIO")

        # Verificación de presencia de los 7 componentes Atienza en el output  #
        componentes = [
            r'\*\*1\.',  r'\*\*2\.', r'\*\*3\.', r'\*\*4\.',
            r'\*\*5\.', r'\*\*6\.', r'\*\*7\.',
        ]
        faltantes = []
        for i, patron in enumerate(componentes, 1):
            if not re.search(patron, texto):
                faltantes.append(str(i))

        if faltantes:
            alertas.append(f"[ALERTA] Componentes faltantes: {', '.join(faltantes)}")

        # Verificación de presencia del nombre del procesado en el análisis  #
        if nombre and nombre.split()[0] not in texto:
            alertas.append(f"[ALERTA] El nombre '{nombre}' no aparece en el análisis")

        # Verificación de citación del artículo principal del COIP  #
        art = datos.get('articulo_principal', '')
        if art and art.replace('Art. ', 'Art. ') not in texto and art not in texto:
            alertas.append(f"[ADVERTENCIA] Artículo principal {art} no citado en el análisis")

        # Corrección del bucle de repetición en el componente 7 (dispositivo)  #
        texto = self._truncar_bucle_decision(texto)

        return texto, alertas

    def _truncar_bucle_decision(self, texto: str) -> str:
        """
        Detecta y trunca la repetición infinita de ítems en el componente 7.

        El modelo fine-tuned en CPU genera bucles cuando agota los tokens sin
        encontrar EOS, produciendo listas infinitas del tipo 'Se dispone la
        realización de la correspondiente notificación a la autoridad competente
        para la suspensión de la licencia de [N tipos]'. La corrección opera en
        dos capas: detección del patrón de bucle específico observado en producción
        y truncado por conteo de ítems numerados cuando superan 6 puntos resolutivos.

        Args:
            texto: Texto del análisis posiblemente con bucle en componente 7.

        Returns:
            Texto con el componente 7 truncado al máximo de 4 puntos resolutivos.
        """  #
        CIERRE = "\n   CUMPLASE Y NOTIFIQUESE."

        # Patrón del bucle de notificaciones observado en producción  #
        patron_bucle = re.compile(
            r'Se dispone la realizaci\w+n de la correspondiente '
            r'notificaci\w+n a la autoridad competente',
            re.IGNORECASE,
        )
        matches = list(patron_bucle.finditer(texto))
        if len(matches) >= 2:
            texto = texto[:matches[1].start()].rstrip()
            if not re.search(r'(CUMPLASE|NOTIFIQUESE)', texto, re.IGNORECASE):
                texto += CIERRE

        # Detección de exceso de ítems numerados en el bloque del componente 7  #
        bloque_7 = re.search(r'\*\*7[.].*', texto, re.DOTALL | re.IGNORECASE)
        if bloque_7:
            bloque_txt = bloque_7.group(0)
            items = re.findall(r'^\s{0,4}\d{1,2}[.)]\s', bloque_txt, re.MULTILINE)
            if len(items) > 6:
                inicio_bloque = bloque_7.start()
                lineas = bloque_txt.split('\n')
                resultado_lineas = []
                conteo = 0
                for linea in lineas:
                    if re.match(r'^\s{0,4}\d{1,2}[.)]\s', linea):
                        conteo += 1
                        if conteo > 4:
                            break
                    resultado_lineas.append(linea)
                if not any('CUMPLASE' in l.upper() for l in resultado_lineas):
                    resultado_lineas.append("   CUMPLASE Y NOTIFIQUESE.")
                texto = texto[:inicio_bloque] + '\n'.join(resultado_lineas)

        return texto


# ─────────────────────────────────────────────────────────
# 6. PIPELINE COMPLETO
# ─────────────────────────────────────────────────────────
class PipelineAnalisis:
    """
    Orquesta los seis pasos del pipeline de análisis de motivación judicial.

    Integra ExtractorTexto, SegmentadorEstructural, ExtractorDatosCriticos,
    RAGEngine, LLMInterface, PostProcesador, ValidadorEstructuraAtienza,
    ValidadorCoherenciaFactual y MetricsCalculator en una secuencia reproducible
    que transforma un PDF de sentencia en un análisis estructurado con métricas.
    """  #

    def __init__(self, ruta_proyecto: str = None):
        """
        Inicializa los componentes del pipeline e intenta cargar LLM y validadores.

        La carga del modelo GGUF y los validadores se realiza con manejo de
        excepciones para permitir ejecución degradada (modo mock) cuando el
        modelo no está disponible en el entorno de despliegue.

        Args:
            ruta_proyecto: Ruta al directorio raíz del proyecto. Se infiere desde
                           __file__ si no se especifica.
        """  #
        self.ruta_proyecto = Path(ruta_proyecto or Path(__file__).parent)
        self.extractor     = ExtractorTexto()
        self.segmentador   = SegmentadorEstructural()
        self.datos_ext     = ExtractorDatosCriticos()
        self.prompt_builder = ConstructorPrompt()
        self.post_proc     = PostProcesador()

        # Carga diferida con fallback a mock para tolerancia a fallos en runtime  #
        self._cargar_llm()
        self._cargar_validadores()

    def _cargar_llm(self):
        """
        Carga LLMInterface resolviendo la ruta al modelo GGUF según el entorno.

        Prioriza la variable de entorno GGUF_MODEL_PATH (HuggingFace Spaces)
        sobre la búsqueda local. Degrada a modo mock ante cualquier error de carga.
        """  #
        try:
            sys.path.insert(0, str(self.ruta_proyecto))
            from src.llm_interface import LLMInterface
            from src.config import Config

            modo = os.getenv('LLM_MODE', 'gguf')
            # Resolución de ruta GGUF antes de instanciar LLMInterface  #
            gguf_path = self._encontrar_gguf()
            if gguf_path:
                os.environ['GGUF_MODEL_PATH'] = str(gguf_path)

            self.llm = LLMInterface(modo=modo)
            log.info(f"[OK] LLM cargado (modo: {modo})")
        except Exception as e:
            log.warning(f"LLM no disponible: {e} — usando modo mock")
            self.llm = None

    def _encontrar_gguf(self) -> Optional[Path]:
        """
        Busca el archivo GGUF del modelo en la jerarquía de rutas del entorno.

        Aplica cuatro estrategias en orden de prioridad decreciente:
        variable de entorno explícita, directorio /tmp de HuggingFace Spaces,
        rutas locales conocidas (Windows/Linux) y búsqueda dinámica en models/.

        Returns:
            Path al primer archivo .gguf encontrado, o None si no existe ninguno.
        """  #
        candidatas = []

        # Prioridad 1: variable de entorno explícita configurada en HF Spaces  #
        env_path = os.getenv('GGUF_MODEL_PATH', '')
        if env_path:
            candidatas.append(Path(env_path))

        # Prioridad 2: directorio /tmp donde HuggingFace Spaces descarga el modelo en runtime  #
        tmp_models = Path('/tmp/auditor_judicial/models')
        if tmp_models.exists():
            candidatas.extend(tmp_models.rglob('*.gguf'))

        # Prioridad 3: rutas locales conocidas para desarrollo en Windows y Linux  #
        candidatas += [
            self.ruta_proyecto / 'models' / 'mistral-legal-v7-q4_k_m.gguf',
            self.ruta_proyecto / 'models' / 'mistral-legal-q6-k.gguf',
            self.ruta_proyecto / 'models' / 'mistral-legal-q4-k-m.gguf',
            Path('C:/mistral-legal-gguf/mistral_legal_v5/mistral-legal-q6-k.gguf'),
        ]

        # Prioridad 4: búsqueda dinámica recursiva en models/ del proyecto  #
        models_dir = self.ruta_proyecto / 'models'
        if models_dir.exists():
            candidatas.extend(models_dir.rglob('*.gguf'))

        for c in candidatas:
            if Path(c).exists():
                log.info(f"[OK] GGUF encontrado: {c}")
                return Path(c)

        log.warning("[WARN] Ningún GGUF encontrado — usando modo mock")
        return None

    def _cargar_validadores(self):
        """
        Carga los validadores duales y el calculador de métricas del sistema.

        Instancia ValidadorEstructuraAtienza, ValidadorCoherenciaFactual y
        MetricsCalculator. Ante cualquier error de importación establece los
        tres atributos a None para activar el cálculo de métricas básicas.
        """  #
        try:
            from src.validador_estructura import ValidadorEstructuraAtienza
            from src.validador_coherencia  import ValidadorCoherenciaFactual
            from src.metrics_calculator    import MetricsCalculator
            self.val_est  = ValidadorEstructuraAtienza()
            self.val_coh  = ValidadorCoherenciaFactual()
            self.calc     = MetricsCalculator()
            log.info("[OK] Validadores cargados")
        except Exception as e:
            log.warning(f"Validadores no disponibles: {e}")
            self.val_est = self.val_coh = self.calc = None

    def _generar_con_llm(self, prompt: str) -> str:
        """
        Delega la generación al LLM disponible con fallback a análisis mock.

        Intenta el método generar() como API primaria y generar_analisis()
        como compatibilidad con versiones anteriores de LLMInterface.

        Args:
            prompt: Prompt completo en formato [INST]...[/INST] construido por ConstructorPrompt.

        Returns:
            Texto del análisis generado o análisis placeholder si el LLM falla.
        """  #
        if self.llm is None:
            return self._mock_analisis(prompt)

        try:
            if hasattr(self.llm, 'generar'):
                return self.llm.generar(prompt)
            elif hasattr(self.llm, 'generar_analisis'):
                return self.llm.generar_analisis(prompt)
        except Exception as e:
            log.error(f"Error en LLM: {e}")
            return self._mock_analisis(prompt)

    def _mock_analisis(self, prompt: str) -> str:
        """
        Genera un análisis placeholder cuando el modelo GGUF no está disponible.

        Extrae los metadatos del prompt para producir un análisis estructurado
        coherente con los datos de la sentencia, manteniendo el formato de los
        7 componentes Atienza requerido por la validación dual.

        Args:
            prompt: Prompt completo del que se extraen los metadatos de la sentencia.

        Returns:
            Análisis placeholder con los 7 componentes en formato Markdown.
        """  #
        juicio = "N/A"
        nombre = "el procesado"
        delito = "el delito imputado"
        art = "el artículo del COIP"
        resultado = "INDETERMINADO"

        # Extracción de metadatos del prompt para análisis placeholder coherente  #
        for linea in prompt.split('\n'):
            if 'Juicio No.:' in linea:
                juicio = linea.split(':', 1)[-1].strip()
            elif 'Procesado:' in linea:
                nombre = linea.split(':', 1)[-1].strip().split('(')[0].strip()
            elif 'Delito imputado:' in linea:
                delito = linea.split(':', 1)[-1].strip()
            elif 'Artículo COIP:' in linea:
                art = linea.split(':', 1)[-1].strip()
            elif 'RESULTADO DEL FALLO:' in linea:
                resultado = linea.split(':', 1)[-1].strip()

        abs_flag = (resultado == 'ABSOLUTORIA')

        if abs_flag:
            return f"""**1. NARRACIÓN DE HECHOS:**
   La Fiscalía imputó a {nombre} el delito de {delito} en el juicio No. {juicio}.

**2. PROBLEMA JURÍDICO:**
   ¿Existió suficiente prueba de cargo para desvirtuar el estado de inocencia de {nombre}?

**3. CUESTIONES Y SUBCUESTIONES:**
   Fáctica: ¿Se probaron los elementos materiales del {delito}?
   Derecho: ¿Es aplicable {art} del COIP al caso concreto?

**4. RESPUESTAS A LAS CUESTIONES:**
   Fáctica: [Ver texto de sentencia — prueba insuficiente]
   Derecho: [{art} del COIP — inaplicable por insuficiencia probatoria]

**5. RATIO DECIDENDI Y OBITER DICTA:**
   Ratio decidendi: [Insuficiencia de prueba de cargo]
   Obiter dicta: [Consideraciones sobre la presunción de inocencia]

**6. SOLUCIÓN AL PROBLEMA:**
El Tribunal ratificó el estado de inocencia de {nombre} por insuficiencia probatoria.

**7. DECISIÓN:**
INOCENTE. Se ratifica el estado de inocencia conforme al Art. 76 de la CRE."""
        else:
            return f"""**1. NARRACIÓN DE HECHOS:**
   {nombre} fue procesado por el delito de {delito} en el juicio No. {juicio}.

**2. PROBLEMA JURÍDICO:**
   ¿Es {nombre} penalmente responsable del delito de {delito} tipificado en {art}?

**3. CUESTIONES Y SUBCUESTIONES:**
   Fáctica: ¿Se probó la materialidad del {delito} y la participación de {nombre}?
   Derecho: ¿Son aplicables los elementos del tipo penal del {art} del COIP?

**4. RESPUESTAS A LAS CUESTIONES:**
   Fáctica: [Ver texto de sentencia]
   Derecho: [{art} del COIP]

**5. RATIO DECIDENDI Y OBITER DICTA:**
   Ratio decidendi: [Fundamento de la condena]
   Obiter dicta: [Consideraciones complementarias]

**6. SOLUCIÓN AL PROBLEMA:**
El Tribunal declaró la culpabilidad de {nombre}.

**7. DECISIÓN:**
CULPABLE. Pena privativa de libertad conforme al {art} del COIP."""

    def analizar(self, ruta_pdf: str, usar_rag: bool = True,
                 max_chars_prompt: int = 16000) -> Dict:
        """
        Ejecuta el pipeline completo de análisis de motivación judicial.

        Orquesta los seis pasos en secuencia: extracción, segmentación,
        extracción de datos, recuperación RAG, generación LLM y validación dual.
        Registra tiempos de ejecución y retorna el resultado estructurado.

        Args:
            ruta_pdf: Ruta al archivo PDF o ZIP de la sentencia.
            usar_rag: Activa la recuperación semántica de contexto normativo (valor predeterminado: True).
            max_chars_prompt: Límite de caracteres del texto para el prompt (valor predeterminado: 16000).

        Returns:
            Diccionario con análisis, datos extraídos, secciones, métricas, alertas y duración.
        """  #
        t_inicio = datetime.now()
        log.info(f"\n{'='*60}")
        log.info(f"ANÁLISIS: {Path(ruta_pdf).name}")
        log.info(f"{'='*60}")

        log.info("\n[1/6] Extrayendo texto...")
        texto = self.extractor.extraer(ruta_pdf)

        log.info("\n[2/6] Segmentando por secciones...")
        secciones = self.segmentador.segmentar(texto)
        texto_para_prompt = self.segmentador.seleccionar_para_atienza(
            secciones, max_chars=max_chars_prompt
        )

        log.info("\n[3/6] Extrayendo datos críticos...")
        datos = self.datos_ext.extraer(texto, secciones)
        self._imprimir_datos(datos)

        contexto_rag = ""
        if usar_rag:
            log.info("\n[4/6] Recuperando contexto legal (RAG)...")
            contexto_rag = self._recuperar_rag(datos)
        else:
            log.info("\n[4/6] RAG desactivado.")

        log.info("\n[5/6] Generando análisis con LLM...")
        log.info(f"  Texto para prompt: {len(texto_para_prompt):,} chars")
        log.info("  (puede tardar 3-10 minutos en CPU...)")

        prompt = self.prompt_builder.construir(texto_para_prompt, datos, contexto_rag)
        analisis = self._generar_con_llm(prompt)
        log.info(f"  [OK] {len(analisis.split())} palabras generadas")

        log.info("\n[6/6] Validando análisis...")
        analisis_final, alertas = self.post_proc.procesar(analisis, datos)

        metricas = self._calcular_metricas(analisis_final, datos, texto)

        if alertas:
            log.warning(f"  {len(alertas)} alertas detectadas:")
            for a in alertas:
                log.warning(f"    {a}")
        else:
            log.info("  [OK] Sin alertas de coherencia")

        duracion = (datetime.now() - t_inicio).total_seconds()
        log.info(f"\n[OK] Análisis completado en {duracion:.1f}s")
        self._imprimir_metricas(metricas)

        return {
            'analisis':   analisis_final,
            'datos':      datos,
            'secciones':  list(secciones.keys()),
            'metricas':   metricas,
            'alertas':    alertas,
            'duracion_s': duracion,
        }

    def _recuperar_rag(self, datos: Dict) -> str:
        """
        Recupera fragmentos normativos relevantes mediante búsqueda semántica RAG/FAISS.

        Combina búsqueda por tipo penal (top_k=4) con búsqueda por presunción de
        inocencia (top_k=3) y deduplica los resultados por índice FAISS antes de
        formatear el contexto normativo para el prompt.

        Args:
            datos: Metadatos con el tipo penal para guiar la búsqueda semántica.

        Returns:
            Contexto normativo formateado en máximo 2000 caracteres, o cadena vacía ante error.
        """  #
        try:
            from src.rag_engine import RAGEngine
            rag    = RAGEngine()
            delito = datos.get('delito', '') or ''
            f1     = rag.buscar_por_delito(delito, top_k=4) if delito else []
            f2     = rag.buscar("presunción inocencia prueba Art 76 COIP", top_k=3)
            todos  = list({f.get('_faiss_index', id(f)): f for f in f1+f2}.values())
            ctx    = rag.formatear_contexto_legal(todos, max_chars=2000)
            log.info(f"  [OK] {len(todos)} fragmentos RAG → {len(ctx):,} chars")
            return ctx
        except Exception as e:
            log.warning(f"  RAG no disponible: {e}")
            return ""

    def _calcular_metricas(self, analisis: str, datos: Dict, texto_orig: str) -> Dict:
        """
        Calcula el conjunto completo de métricas o métricas básicas según disponibilidad.

        Cuando los validadores están cargados ejecuta la validación dual completa
        (ValidadorEstructuraAtienza + ValidadorCoherenciaFactual + MetricsCalculator).
        En modo degradado calcula únicamente el conteo de componentes presentes y el
        Score básico proporcional a 100.

        Args:
            analisis: Texto del análisis generado y post-procesado.
            datos: Metadatos de la sentencia para validación de coherencia factual.
            texto_orig: Texto original de la sentencia como referencia de coherencia.

        Returns:
            Diccionario de métricas completo o básico según disponibilidad de validadores.
        """  #
        if self.val_est and self.val_coh and self.calc:
            try:
                res_est = self.val_est.validar(analisis)
                res_coh = self.val_coh.validar(
                    texto_analisis=analisis,
                    datos_extraidos=datos,
                    texto_original=texto_orig
                )
                return self.calc.calcular_todas(
                    analisis_texto=analisis,
                    validacion_estructura=res_est,
                    validacion_coherencia=res_coh
                )
            except Exception as e:
                log.warning(f"Error calculando métricas: {e}")

        # Cálculo básico de componentes presentes sin validadores externos  #
        comps = sum(1 for i in range(1,8) if f'**{i}.' in analisis)
        return {
            'componentes_presentes': comps,
            'score_basico': round(comps/7*100, 1)
        }

    def _imprimir_datos(self, datos: Dict):
        """Imprime en consola los metadatos extraídos para trazabilidad del pipeline."""  #
        proc = datos.get('procesado', {})
        nombre = proc.get('nombre','N/A') if isinstance(proc, dict) else str(proc or 'N/A')
        print(f"      Juicio   : {datos.get('numero_juicio','N/A')}")
        print(f"      Delito   : {datos.get('delito','N/A')}")
        print(f"      Artículo : {datos.get('articulo_principal','N/A')}")
        print(f"      Fecha    : {datos.get('fecha','N/A')}")
        print(f"      Procesado: {nombre}")
        print(f"      Víctima  : {datos.get('victima','N/A')}")
        print(f"      Resultado: {datos.get('resultado','N/A')}")
        print(f"      Tribunal : {str(datos.get('tribunal','N/A'))[:70]}")

    def _imprimir_metricas(self, metricas: Dict):
        """Imprime en consola el resumen de métricas según el modo de cálculo disponible."""  #
        if 'score_basico' in metricas:
            print(f"\n      Componentes (7) : {metricas.get('componentes_presentes',0)}/7")
            print(f"      Score básico    : {metricas.get('score_basico',0):.1f}/100")
            return

        dominio = metricas.get('dominio_legal', {})
        f1_data = dominio.get('f1_score_atienza', {})
        f1_val  = float(f1_data.get('f1_score', 0)) if isinstance(f1_data, dict) else float(f1_data or 0)
        pc_data = dominio.get('precision_citacion', {})
        dens    = float(pc_data.get('densidad_por_1k', 0)) if isinstance(pc_data, dict) else 0
        sc_data = metricas.get('score_combinado', {})
        sc_val  = sc_data.get('score', 0) if isinstance(sc_data, dict) else 0

        print(f"\n      F1-Score Atienza: {f1_val:.4f}")
        print(f"      Densidad citas  : {dens:.1f}/1K palabras")
        print(f"      Score Combinado : {sc_val:.1f}/100")


# ─────────────────────────────────────────────────────────
# 7. CLI
# ─────────────────────────────────────────────────────────
def main():
    """
    Punto de entrada de la interfaz de línea de comandos del motor de análisis.

    Configura la codificación UTF-8 para salida en Windows, parsea argumentos,
    ejecuta el pipeline y persiste los resultados en archivos TXT y JSON en el
    directorio de salida especificado.
    """  #
    import argparse, sys, io, os

    # Forzar codificación UTF-8 en stdout/stderr para compatibilidad con Windows  #
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'buffer'):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

    parser = argparse.ArgumentParser(description='Motor de Análisis Judicial v9 — Definitivo')
    parser.add_argument('pdf',        nargs='?',     help='Ruta al PDF o ZIP de sentencia')
    parser.add_argument('--salida',   default=None,  help='Directorio de salida')
    parser.add_argument('--sin-rag',  action='store_true')
    parser.add_argument('--modo',     default=os.getenv('LLM_MODE','gguf'),
                        choices=['gguf','huggingface','mock'])
    parser.add_argument('--max-chars', type=int, default=12000,
                        help='Máximo de chars del texto para el prompt (default: 16000)')
    parser.add_argument('--solo-pantalla', action='store_true')
    parser.add_argument('--proyecto', default=None,
                        help='Ruta al directorio raíz del proyecto')
    args = parser.parse_args()

    if not args.pdf:
        parser.print_help()
        sys.exit(0)

    os.environ['LLM_MODE'] = args.modo

    pipeline = PipelineAnalisis(ruta_proyecto=args.proyecto)
    resultado = pipeline.analizar(
        args.pdf,
        usar_rag=not args.sin_rag,
        max_chars_prompt=args.max_chars
    )

    analisis = resultado['analisis']
    alertas  = resultado['alertas']

    print(f"\n{'='*60}")
    print("ANÁLISIS GENERADO")
    print(f"{'='*60}\n")
    print(analisis)

    if alertas:
        print(f"\n{'='*60}")
        print("ALERTAS DE VALIDACIÓN:")
        for a in alertas:
            print(f"  {a}")

    if not args.solo_pantalla:
        pdf_path  = Path(args.pdf)
        salida_dir = Path(args.salida) if args.salida else pdf_path.parent
        salida_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Persistencia del análisis textual como archivo UTF-8  #
        txt_path = salida_dir / f"analisis_{pdf_path.stem}_{ts}.txt"
        txt_path.write_text(analisis, encoding='utf-8')

        # Serialización del resultado completo con metadatos y métricas en JSON  #
        json_path = salida_dir / f"resultado_{pdf_path.stem}_{ts}.json"
        datos_serial = {}
        for k, v in resultado['datos'].items():
            if isinstance(v, dict):
                datos_serial[k] = v
            else:
                datos_serial[k] = v

        json_data = {
            'archivo':   pdf_path.name,
            'timestamp': ts,
            'datos':     datos_serial,
            'secciones': resultado['secciones'],
            'alertas':   resultado['alertas'],
            'metricas':  resultado['metricas'],
            'duracion_s': resultado['duracion_s'],
        }
        json_path.write_text(
            json.dumps(json_data, ensure_ascii=False, indent=2, default=str),
            encoding='utf-8'
        )

        print(f"\n{'='*60}")
        print(f"[OK] Análisis  : {txt_path}")
        print(f"     Resultado  : {json_path}")

if __name__ == '__main__':
    main()