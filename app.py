#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py - Punto de entrada Streamlit del sistema Auditor Judicial IA

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Inicializa la interfaz Streamlit 1.42.0, gestiona el estado de sesión
y orquesta la interacción entre el usuario y el pipeline de análisis.
La interfaz organiza los resultados en cuatro pestañas: Análisis,
Métricas, Validaciones y Descargas. El pipeline se carga una sola vez
por servidor mediante @st.cache_resource para evitar la recarga del
modelo GGUF Q4_K_M (4.37 GB) en cada interacción del usuario.

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
"""  #

import streamlit as st
import sys
import os
import json
import tempfile
from pathlib import Path
from datetime import datetime

# st.set_page_config debe ejecutarse antes de cualquier otro comando st.*  #
st.set_page_config(
    page_title="Auditor Judicial IA — UTPL",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "Tesis de Maestría en IA Aplicada — UTPL 2025\nAutor: Damián Rosero"}
)

# Resolución de ROOT compatible con ejecución local y en HuggingFace Spaces  #
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# Estilos CSS para componentes de presentación de métricas y análisis  #
st.markdown("""
<style>
    .main-header { font-size:2.2rem; font-weight:700; color:#1f4788;
                   text-align:center; padding:0.5rem 0; margin-bottom:0.2rem; }
    .sub-header  { font-size:1.0rem; color:#555; text-align:center; margin-bottom:1.5rem; }
    .metric-ok   { border-left:4px solid #28a745; background:#f0fff4;
                   padding:0.8rem; border-radius:6px; margin:0.3rem 0; }
    .metric-warn { border-left:4px solid #ffc107; background:#fffdf0;
                   padding:0.8rem; border-radius:6px; margin:0.3rem 0; }
    .metric-err  { border-left:4px solid #dc3545; background:#fff5f5;
                   padding:0.8rem; border-radius:6px; margin:0.3rem 0; }
    .comp-badge  { display:inline-block; background:#1f4788; color:white;
                   border-radius:12px; padding:2px 10px; margin:2px; font-size:0.85rem; }
    .analisis-box { background:#fafafa; border:1px solid #e0e0e0; border-radius:8px;
                    padding:1.5rem; font-family:Georgia,serif; font-size:0.95rem; line-height:1.7; }
    .alerta-item { background:#fff3cd; border-left:3px solid #ffc107;
                   padding:0.4rem 0.8rem; margin:0.3rem 0; border-radius:4px; font-size:0.9rem; }
    .footer      { text-align:center; color:#888; font-size:0.8rem; margin-top:2rem; }
    #MainMenu { visibility:hidden; } footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES AUXILIARES
# ─────────────────────────────────────────────────────────────────────────────

def _safe_float(valor, default=0.0):
    """
    Convierte un valor a float tolerando entradas de tipo dict, None o inválidas.

    Necesario porque las métricas del pipeline pueden retornar dicts anidados
    (p. ej. f1_score_atienza como dict con clave 'f1_score') o valores escalares
    según la disponibilidad de los validadores en el entorno de ejecución.

    Args:
        valor: Valor a convertir; puede ser float, int, dict o None.
        default: Valor de retorno si la conversión falla.

    Returns:
        Valor numérico como float o default ante error de conversión.
    """  #
    if isinstance(valor, dict):
        valor = (valor.get('f1_score') or valor.get('score')
                 or valor.get('value') or default)
    try:
        return float(valor)
    except (TypeError, ValueError):
        return default


def _extraer_metricas(metricas: dict) -> dict:
    """
    Normaliza el diccionario de métricas del pipeline a una estructura plana.

    Abstrae la jerarquía variable del dict retornado por MetricsCalculator
    (modo completo con validadores vs. modo básico sin ellos) en un dict
    uniforme consumible por todos los componentes de la interfaz.

    Args:
        metricas: Diccionario de métricas retornado por PipelineAnalisis.analizar().

    Returns:
        Diccionario con claves: f1, componentes, score_estructura, score_coherencia,
        score_combinado, densidad_citas, num_citas.
    """  #
    dominio = metricas.get('dominio_legal', {})
    f1_data = dominio.get('f1_score_atienza', {})
    pc_data = dominio.get('precision_citacion', {})
    sc_data = metricas.get('score_combinado', {})
    struct  = metricas.get('estructura', {})
    return {
        'f1':              _safe_float(f1_data.get('f1_score') if isinstance(f1_data, dict) else f1_data),
        'componentes':     int(f1_data.get('componentes_encontrados', 0)) if isinstance(f1_data, dict)
                           else int(metricas.get('componentes_presentes', 0)),
        'score_estructura': _safe_float(struct.get('score_normalizado', metricas.get('score_basico', 0))),
        'score_coherencia': _safe_float(metricas.get('score_coherencia', 0)),
        'score_combinado':  _safe_float(sc_data.get('score') if isinstance(sc_data, dict) else sc_data),
        'densidad_citas':   _safe_float(pc_data.get('densidad_por_1k') if isinstance(pc_data, dict) else 0),
        'num_citas':        int(pc_data.get('total_citas', 0)) if isinstance(pc_data, dict) else 0,
    }


def _barra(score: float) -> str:
    """
    Genera el HTML de una barra de progreso con color semafórico según el score.

    Aplica el esquema de colores estándar del sistema: verde (≥80), amarillo
    (60-79), rojo (<60), alineado con los umbrales de aceptación del Score Global.

    Args:
        score: Valor numérico en el rango [0, 100].

    Returns:
        String HTML con el elemento div de la barra de progreso.
    """  #
    pct   = min(100.0, float(score))
    color = "#28a745" if pct >= 80 else ("#ffc107" if pct >= 60 else "#dc3545")
    return (f'<div style="background:#e9ecef;border-radius:4px;height:8px;margin:4px 0">'
            f'<div style="background:{color};width:{pct:.0f}%;height:8px;border-radius:4px"></div></div>')


def _color_resultado(r: str) -> str:
    """
    Retorna el color hexadecimal asociado al resultado del fallo judicial.

    Mapea CONDENATORIA a rojo (#dc3545) y ABSOLUTORIA a verde (#28a745)
    para mantener coherencia visual con el esquema semafórico de la interfaz.

    Args:
        r: Cadena con el resultado del fallo ('CONDENATORIA', 'ABSOLUTORIA' u otro).

    Returns:
        Código de color hexadecimal como string.
    """  #
    return {"CONDENATORIA": "#dc3545", "ABSOLUTORIA": "#28a745"}.get(r, "#6c757d")


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DEL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

# Decorador cache_resource garantiza una sola instancia del pipeline por servidor,
# evitando la recarga del modelo GGUF (4.37 GB) en cada interacción de usuario  #
@st.cache_resource(show_spinner=False)
def cargar_pipeline():
    """
    Instancia PipelineAnalisis una sola vez y lo almacena en caché del servidor.

    Retorna una tupla (pipeline, None) en caso de éxito o (None, mensaje_error)
    para permitir el manejo de errores en la interfaz sin detener el proceso.

    Returns:
        Tupla (PipelineAnalisis, None) o (None, str) ante fallo de carga.
    """  #
    try:
        from motor_analisis_v9 import PipelineAnalisis  # type: ignore
        return PipelineAnalisis(ruta_proyecto=str(ROOT)), None
    except Exception as exc:
        return None, str(exc)


# ─────────────────────────────────────────────────────────────────────────────
# ENCABEZADO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-header">⚖️ Auditor Judicial IA</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Análisis Automatizado de Motivación Judicial · '
    'Metodología Atienza (7 Componentes) · Fine-tuned Mistral-7B</p>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────────────────────────────────────
# BARRA LATERAL
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 UTPL — IA Aplicada")
    st.markdown("---")
    st.markdown("### ⚙️ Configuración")
    usar_rag = st.toggle("🔍 Activar RAG", value=True,
                         help="Recupera fragmentos relevantes del corpus COIP (19,584 fragmentos)")
    st.markdown("---")
    st.markdown("### 📋 Metodología Atienza")
    st.markdown("""
1. Narración de Hechos  
2. Problema Jurídico  
3. Cuestiones / Subcuestiones  
4. Respuestas  
5. Ratio Decidendi & Obiter Dicta  
6. Solución al Problema  
7. Decisión (Dispositivo)
""")
    st.markdown("---")
    st.markdown("**Autor:** Damián Rosero  \n**Directora:** Ph.D. Alexandra González  \n**Institución:** UTPL  \n**Versión:** v9 · 2025")

# ─────────────────────────────────────────────────────────────────────────────
# INICIALIZACIÓN DEL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("⏳ Cargando modelo LLM y RAGEngine..."):
    pipeline, error_carga = cargar_pipeline()

if pipeline is None:
    st.error(f"❌ Error al cargar el sistema: {error_carga}")
    st.info("Verifique que `motor_analisis_v9.py` y `src/` estén en la raíz del proyecto.")
    st.stop()

st.success("✅ Sistema listo · Modelo GGUF cargado · RAGEngine disponible")
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1 — CARGA DEL PDF
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 📄 1. Carga de Sentencia")

col_up, col_inf = st.columns([2, 1])
with col_up:
    pdf_file = st.file_uploader(
        "Seleccione el archivo PDF de la sentencia judicial",
        type=["pdf"],
        help="PDF con texto extraíble (no imágenes escaneadas). También acepta ZIP formato SATJE."
    )
with col_inf:
    st.info("**Formatos soportados:**\n- PDF estándar (capa de texto)\n- ZIP+TXT (SATJE Ecuador)\n\n**Alcance:** Sentencias penales de primer nivel · Ecuador · COIP")

boton = st.button("🚀 Analizar Sentencia", type="primary",
                  use_container_width=True, disabled=(pdf_file is None))

if pdf_file is None:
    st.caption("⬆️ Cargue un PDF para habilitar el análisis.")

# ─────────────────────────────────────────────────────────────────────────────
# EJECUCIÓN DEL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
if boton and pdf_file is not None:
    # Escritura a archivo temporal para compatibilidad con la API del pipeline  #
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_file.getvalue())
        tmp_path = tmp.name

    st.markdown("---")
    st.markdown("## ⏳ Procesando...")
    progress = st.progress(0)
    status   = st.empty()

    try:
        # Actualización secuencial de la barra de progreso por etapa del pipeline  #
        status.info("📖 [1/6] Extrayendo texto del PDF...")
        progress.progress(10)
        status.info("🗂️ [2/6] Segmentando secciones judiciales...")
        progress.progress(25)
        status.info("🔍 [3/6] Extrayendo datos críticos...")
        progress.progress(40)
        status.info("📚 [4/6] " + ("Recuperando contexto legal (RAG)..." if usar_rag else "RAG desactivado."))
        progress.progress(55)
        status.warning("🤖 [5/6] Generando análisis con Mistral-7B fine-tuned... (puede tardar 8-15 min en CPU)")
        progress.progress(65)

        t0 = datetime.now()
        resultado = pipeline.analizar(ruta_pdf=tmp_path, usar_rag=usar_rag, max_chars_prompt=12000)
        duracion  = (datetime.now() - t0).total_seconds()

        status.info("✅ [6/6] Validando estructura y coherencia...")
        progress.progress(95)

        # Persistencia del resultado en session_state para renderizado condicional  #
        st.session_state['resultado']  = resultado
        st.session_state['pdf_name']   = pdf_file.name
        st.session_state['timestamp']  = datetime.now().strftime('%Y%m%d_%H%M%S')
        st.session_state['usar_rag']   = usar_rag

        progress.progress(100)
        status.success(f"✅ Análisis completado en {duracion:.0f} s")

    except Exception as exc:
        import traceback
        status.error(f"❌ Error: {exc}")
        with st.expander("🔍 Detalles del error"):
            st.code(traceback.format_exc())
    finally:
        # Eliminación del archivo temporal independientemente del resultado  #
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2 — RESULTADOS
# ─────────────────────────────────────────────────────────────────────────────
if 'resultado' in st.session_state:
    res       = st.session_state['resultado']
    analisis  = res.get('analisis', '')
    datos     = res.get('datos', {})
    metricas  = res.get('metricas', {})
    alertas   = res.get('alertas', [])
    secciones = res.get('secciones', [])
    duracion  = res.get('duracion_s', 0)
    ts        = st.session_state.get('timestamp', datetime.now().strftime('%Y%m%d_%H%M%S'))
    pdf_name  = st.session_state.get('pdf_name', 'sentencia')
    stem      = Path(pdf_name).stem
    rag_usado = st.session_state.get('usar_rag', True)

    # Normalización de métricas a estructura plana para todos los componentes UI  #
    m = _extraer_metricas(metricas)

    proc = datos.get('procesado', {})
    nombre_proc = proc.get('nombre', 'N/A') if isinstance(proc, dict) else str(proc or 'N/A')
    resultado_fallo = datos.get('resultado', 'N/A')

    st.markdown("---")
    st.markdown("## 📊 2. Resultados del Análisis")

    # Ficha de metadatos de la sentencia con badge de resultado  #
    col_ficha, col_res = st.columns([3, 1])
    with col_ficha:
        st.markdown(f"""
<div style="background:#f8f9fa;border:1px solid #dee2e6;border-radius:8px;padding:1rem">
<b>📁 Juicio:</b> {datos.get('numero_juicio','N/A')} &nbsp;|&nbsp;
<b>⚖️ Delito:</b> {datos.get('delito','N/A')} &nbsp;|&nbsp;
<b>📅 Fecha:</b> {datos.get('fecha','N/A')}<br/>
<b>👤 Procesado:</b> {nombre_proc} &nbsp;|&nbsp;
<b>🏛️ Tribunal:</b> {str(datos.get('tribunal','N/A'))[:60]}
</div>""", unsafe_allow_html=True)
    with col_res:
        color_r = _color_resultado(resultado_fallo)
        st.markdown(f"""
<div style="background:{color_r};color:white;border-radius:8px;padding:1rem;
            text-align:center;font-size:1.2rem;font-weight:700">
{resultado_fallo}
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Panel de cuatro métricas principales con barras de progreso semafóricas  #
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("F1-Score Atienza", f"{m['f1']:.4f}", help="Completitud de los 7 componentes")
        st.markdown(_barra(m['f1'] * 100), unsafe_allow_html=True)
    with c2:
        st.metric("Estructura", f"{m['score_estructura']:.1f}/100", help="Calidad del formato")
        st.markdown(_barra(m['score_estructura']), unsafe_allow_html=True)
    with c3:
        st.metric("Coherencia", f"{m['score_coherencia']:.1f}/100", help="Consistencia factual")
        st.markdown(_barra(m['score_coherencia']), unsafe_allow_html=True)
    with c4:
        sc = m['score_combinado']
        st.metric("Score Global", f"{sc:.1f}/100",
                  delta=f"+{sc-70:.1f}" if sc >= 70 else f"{sc-70:.1f}",
                  help="Puntuación global ponderada")
        st.markdown(_barra(sc), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Cuatro pestañas de presentación de resultados del análisis  #
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Análisis", "📊 Métricas", "✅ Validaciones", "📥 Descargas"])

    # ── TAB 1: Texto del análisis Atienza generado por el modelo  #
    with tab1:
        st.markdown("### Análisis de Motivación Judicial — Metodología Atienza")
        if alertas:
            st.warning(f"⚠️ **{len(alertas)} alerta(s) de validación:**")
            for a in alertas:
                st.markdown(f'<div class="alerta-item">⚠️ {a}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
        else:
            st.success("✅ Sin alertas de validación")

        st.markdown(
            f'<div class="analisis-box">{analisis.replace(chr(10), "<br>")}</div>',
            unsafe_allow_html=True
        )

    # ── TAB 2: Dashboard de métricas del dominio legal y calidad del análisis  #
    with tab2:
        st.markdown("### Detalle de Métricas")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 🎯 Dominio Legal")
            st.markdown(f"""
| Métrica | Valor |
|---|---|
| **F1-Score Atienza** | `{m['f1']:.4f}` |
| Componentes detectados | `{m['componentes']}/7` |
| Densidad de citas | `{m['densidad_citas']:.1f} /1K palabras` |
| Total citas legales | `{m['num_citas']}` |
| RAG activado | `{"Sí" if rag_usado else "No"}` |
""")
        with col_b:
            st.markdown("#### 📐 Scores de Calidad")
            st.markdown(f"""
| Score | Valor |
|---|---|
| **Score Combinado** | `{m['score_combinado']:.1f}/100` |
| Score Estructura | `{m['score_estructura']:.1f}/100` |
| Score Coherencia | `{m['score_coherencia']:.1f}/100` |
| Duración análisis | `{duracion:.0f} s` |
""")
        if secciones:
            st.markdown("#### 📑 Secciones Detectadas")
            st.markdown(" ".join(
                f'<span class="comp-badge">{s}</span>' for s in secciones
            ), unsafe_allow_html=True)
        with st.expander("🔬 JSON completo de métricas"):
            st.json(metricas)

    # ── TAB 3: Validación dual — estructura Atienza y coherencia factual  #
    with tab3:
        st.markdown("### Validación Dual: Estructura + Coherencia")
        col_v1, col_v2 = st.columns(2)

        # Nombres canónicos de los 7 componentes de la metodología Atienza  #
        nombres_comp = [
            "Narración de Hechos", "Problema Jurídico",
            "Cuestiones / Subcuestiones", "Respuestas",
            "Ratio Decidendi & Obiter Dicta", "Solución al Problema", "Decisión"
        ]
        with col_v1:
            st.markdown("#### ✅ Estructura Atienza (7 componentes)")
            for i, nombre in enumerate(nombres_comp, 1):
                presente = f'**{i}.' in analisis
                st.markdown(f"{'✅' if presente else '❌'} **{i}.** {nombre}")
            clase = 'metric-ok' if m['componentes'] == 7 else 'metric-warn'
            st.markdown(
                f'<div class="{clase}"><strong>{m["componentes"]}/7 componentes presentes</strong></div>',
                unsafe_allow_html=True
            )

        with col_v2:
            st.markdown("#### 🔎 Coherencia Factual")
            sc_coh = m['score_coherencia']
            clase_c = 'metric-ok' if sc_coh >= 70 else ('metric-warn' if sc_coh >= 50 else 'metric-err')
            st.markdown(
                f'<div class="{clase_c}"><strong>Score coherencia: {sc_coh:.1f}/100</strong></div>',
                unsafe_allow_html=True
            )
            if not alertas:
                st.success("✅ Sin problemas de coherencia")
            else:
                st.warning(f"⚠️ {len(alertas)} alerta(s)")
                for a in alertas:
                    st.markdown(f'<div class="alerta-item">{a}</div>', unsafe_allow_html=True)
            st.markdown("""
**Validaciones realizadas:**
- Fechas y datos cronológicos
- Nombres de procesado y víctima  
- Coherencia resultado / contenido
- Artículos legales citados
- Contradicciones internas
""")

    # ── TAB 4: Exportación de resultados en TXT y JSON  #
    with tab4:
        st.markdown("### 📥 Descarga de Resultados")
        col_d1, col_d2 = st.columns(2)

        # Exportación TXT con encabezado de metadatos para legibilidad  #
        with col_d1:
            st.markdown("#### 📄 Análisis en texto plano (.txt)")
            st.markdown("Análisis completo de los 7 componentes con encabezado informativo.")
            encabezado = (
                f"ANÁLISIS DE MOTIVACIÓN JUDICIAL\n"
                f"Metodología: 7 Componentes de Manuel Atienza\n"
                f"{'='*60}\n"
                f"Juicio   : {datos.get('numero_juicio','N/A')}\n"
                f"Delito   : {datos.get('delito','N/A')}\n"
                f"Procesado: {nombre_proc}\n"
                f"Resultado: {resultado_fallo}\n"
                f"Fecha    : {datos.get('fecha','N/A')}\n"
                f"Generado : {ts}\n"
                f"{'='*60}\n\n"
            )
            if alertas:
                encabezado += "ALERTAS:\n" + "".join(f"  ⚠ {a}\n" for a in alertas) + "\n"
            txt_completo = encabezado + analisis
            st.download_button(
                "💾 Descargar Análisis (.txt)",
                data=txt_completo.encode('utf-8'),
                file_name=f"analisis_{stem}_{ts}.txt",
                mime="text/plain",
                use_container_width=True,
                type="primary"
            )

        # Exportación JSON con métricas completas para trazabilidad de auditoría  #
        with col_d2:
            st.markdown("#### 🗂️ Resultado completo (.json)")
            st.markdown("Datos extraídos, métricas, alertas y análisis. Ideal para trazabilidad.")
            reporte = {
                'archivo':          pdf_name,
                'timestamp':        ts,
                'datos_extraidos':  {k: v for k, v in datos.items()},
                'secciones':        secciones,
                'metricas': {
                    'f1_score_atienza': m['f1'],
                    'score_estructura': m['score_estructura'],
                    'score_coherencia': m['score_coherencia'],
                    'score_combinado':  m['score_combinado'],
                    'componentes':      m['componentes'],
                    'densidad_citas':   m['densidad_citas'],
                    'num_citas':        m['num_citas'],
                },
                'alertas':   alertas,
                'analisis':  analisis,
                'duracion_s': duracion,
                'rag_usado': rag_usado,
            }
            reporte_json = json.dumps(reporte, ensure_ascii=False, indent=2, default=str)
            st.download_button(
                "💾 Descargar Reporte (.json)",
                data=reporte_json.encode('utf-8'),
                file_name=f"reporte_{stem}_{ts}.json",
                mime="application/json",
                use_container_width=True
            )
            with st.expander("👁️ Vista previa JSON"):
                st.json(reporte)

# ─────────────────────────────────────────────────────────────────────────────
# PIE DE PÁGINA
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">Auditor Judicial IA · Tesis UTPL 2025 · '
    'Damián Rosero · Mistral-7B fine-tuned · Metodología Atienza</div>',
    unsafe_allow_html=True
)