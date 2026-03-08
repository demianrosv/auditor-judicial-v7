"""
utils.py - Funciones utilitarias comunes del sistema Auditor Judicial IA

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
""" # v7

import logging
import hashlib
import re
from pathlib import Path
from typing import Optional, Dict, Any
import json


def setup_logger(name: str, log_file: str = "logs/app.log", level=logging.INFO) -> logging.Logger:
    """Inicializa un logger con salida dual (archivo y consola) y formato estandarizado.

    Garantiza la creación del directorio de logs antes de registrar eventos,
    evitando errores de escritura en entornos de despliegue como HuggingFace Spaces.

    Args:
        name: Identificador del logger, usualmente ``__name__`` del módulo invocante.
        log_file: Ruta relativa o absoluta al archivo de persistencia de logs.
        level: Nivel mínimo de severidad para registrar eventos (logging.INFO por defecto).

    Returns:
        Instancia de ``logging.Logger`` configurada con handlers de archivo y consola.
    """ # v7
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Handler de persistencia para auditoría y depuración post-ejecución # v7
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)

    # Handler de salida estándar para monitoreo en tiempo real # v7
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def calcular_md5(filepath: str) -> str:
    """Calcula el hash MD5 de un archivo mediante lectura por bloques.

    La lectura en bloques de 8 KB permite procesar archivos de gran tamaño
    (p. ej., índices FAISS o modelos GGUF) sin saturar la memoria disponible.

    Args:
        filepath: Ruta al archivo sobre el que se calculará el hash.

    Returns:
        Representación hexadecimal del hash MD5 del archivo.
    """ # v7
    md5_hash = hashlib.md5()

    with open(filepath, "rb") as f:
        # Lectura por bloques para compatibilidad con archivos de gran tamaño # v7
        for chunk in iter(lambda: f.read(8192), b""):
            md5_hash.update(chunk)

    return md5_hash.hexdigest()


def calcular_sha256(filepath: str) -> str:
    """Calcula el hash SHA-256 de un archivo mediante lectura por bloques.

    Ofrece mayor resistencia a colisiones que MD5; indicado para verificación
    de integridad de artefactos críticos del pipeline (índices RAG, pesos GGUF).

    Args:
        filepath: Ruta al archivo sobre el que se calculará el hash.

    Returns:
        Representación hexadecimal del hash SHA-256 del archivo.
    """ # v7
    sha256_hash = hashlib.sha256()

    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)

    return sha256_hash.hexdigest()


def limpiar_texto(texto: str) -> str:
    """Normaliza texto eliminando caracteres de control y espacios redundantes.

    El preprocesamiento con esta función mejora la calidad de los fragmentos
    indexados en FAISS, reduciendo el ruido en la recuperación semántica (RAG).

    Args:
        texto: Cadena de texto proveniente de extracción PDF u otra fuente.

    Returns:
        Cadena normalizada, sin caracteres de control ASCII ni espacios múltiples.
    """ # v7
    # Suprime bytes de control no imprimibles que generan artefactos en la tokenización # v7
    texto = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', '', texto)

    # Consolida secuencias de espacios y saltos de línea en un único espacio # v7
    texto = re.sub(r'\s+', ' ', texto)

    texto = texto.strip()

    return texto


def extraer_numero_articulo(texto: str) -> Optional[int]:
    """Extrae el número de artículo referenciado en texto jurídico mediante expresión regular.

    Reconoce las formas abreviadas habituales en sentencias penales ecuatorianas
    (COIP, COFJ), incluyendo variantes con y sin punto y con tilde diacrítica.

    Ejemplos:
        ``"Art. 141 del COIP"`` → ``141``
        ``"artículo 23"`` → ``23``
        ``"art 456"`` → ``456``

    Args:
        texto: Fragmento de texto legal que puede contener una referencia normativa.

    Returns:
        Entero con el número del artículo, o ``None`` si no se detecta ninguna referencia.
    """ # v7
    patron = r'art(?:ículo)?\.?\s*(\d+)'
    match = re.search(patron, texto, re.IGNORECASE)

    if match:
        return int(match.group(1))
    return None


def validar_fecha(fecha_str: str) -> bool:
    """Verifica si una cadena corresponde a una fecha válida en formato dd/mm/yyyy.

    Aplica validación estructural (patrón regex) y semántica (rangos de mes y día),
    con cobertura de años bisiestos implícita en el límite de 29 días para febrero.

    Args:
        fecha_str: Cadena candidata a fecha en formato ``dd/mm/yyyy``.

    Returns:
        ``True`` si la cadena representa una fecha estructuralmente válida;
        ``False`` en caso contrario.
    """ # v7
    patron = r'^\d{2}/\d{2}/\d{4}$'
    if not re.match(patron, fecha_str):
        return False

    try:
        dia, mes, año = map(int, fecha_str.split('/'))

        if not (1 <= mes <= 12):
            return False

        if not (1900 <= año <= 2100):
            return False

        # Límites de días por mes; febrero admite 29 para cubrir años bisiestos # v7
        dias_por_mes = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        if not (1 <= dia <= dias_por_mes[mes - 1]):
            return False

        return True
    except:
        return False


def cargar_json(filepath: str) -> Dict[str, Any]:
    """Carga y deserializa un archivo JSON con codificación UTF-8.

    Args:
        filepath: Ruta al archivo JSON a deserializar.

    Returns:
        Diccionario con la estructura de datos del archivo.

    Raises:
        FileNotFoundError: Si la ruta especificada no existe en el sistema de archivos.
        json.JSONDecodeError: Si el contenido del archivo no es JSON válido.
    """ # v7
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def guardar_json(data: Dict[str, Any], filepath: str, indent: int = 2):
    """Serializa un diccionario como JSON con soporte para caracteres Unicode.

    Crea el directorio destino si no existe, garantizando la persistencia de
    resultados del análisis de motivación judicial en cualquier entorno de ejecución.

    Args:
        data: Diccionario a serializar como JSON.
        filepath: Ruta de destino para el archivo generado.
        indent: Nivel de indentación para legibilidad del JSON (2 por defecto).
    """ # v7
    # Garantiza la existencia del directorio destino antes de escribir # v7
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def truncar_texto(texto: str, max_chars: int, sufijo: str = "...") -> str:
    """Trunca una cadena de texto al límite de caracteres indicado, añadiendo un sufijo.

    Preserva la legibilidad de fragmentos en la interfaz Streamlit cuando el texto
    supera el ancho visual disponible en componentes como tablas o tarjetas de resultado.

    Args:
        texto: Cadena de texto a truncar.
        max_chars: Número máximo de caracteres permitidos en el resultado final.
        sufijo: Indicador de truncamiento añadido al final de la cadena (``"..."`` por defecto).

    Returns:
        Cadena original si no supera ``max_chars``; cadena truncada con sufijo en caso contrario.
    """ # v7
    if len(texto) <= max_chars:
        return texto

    return texto[:max_chars - len(sufijo)] + sufijo


# Mapeo de nombres de meses en español a su representación numérica de dos dígitos # v7
MESES_ESPAÑOL = {
    'enero': '01', 'febrero': '02', 'marzo': '03', 'abril': '04',
    'mayo': '05', 'junio': '06', 'julio': '07', 'agosto': '08',
    'septiembre': '09', 'octubre': '10', 'noviembre': '11', 'diciembre': '12'
}

# Catálogo de tipos penales frecuentes en el corpus de sentencias ecuatorianas (COIP) # v7
DELITOS_COMUNES = [
    'femicidio', 'asesinato', 'homicidio', 'lesiones', 'violación',
    'robo', 'hurto', 'estafa', 'tráfico de drogas', 'secuestro'
]