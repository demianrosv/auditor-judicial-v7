#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deploy_to_huggingface.py - Script de despliegue CI/CD a HuggingFace Spaces

Módulo del sistema Auditor Judicial IA para análisis de motivación
judicial basado en la metodología de Manuel Atienza (7 componentes).

Automatiza la publicación del código fuente del prototipo en HuggingFace
Spaces mediante la API de huggingface_hub. Copia y renombra los archivos
fuente según la estructura requerida por el Space Docker, elimina artefactos
incompatibles (packages.txt) y ejecuta upload_folder en cuatro pasos
secuenciales. El modelo GGUF no se sube al repositorio; se descarga en
runtime desde demianros/mistral-7b-legal-ecuatoriano-v5-gguf para evitar
superar el límite de Git LFS en HuggingFace Spaces.

Uso:
    export HF_TOKEN=hf_<token_write>
    python deploy_to_huggingface.py

Proyecto: Tesis de Maestría en IA Aplicada - UTPL
Autor: Damián de Paul Rosero Vinueza
Directora: Dra. Alexandra Cristina González Eras, Ph.D.
"""  #

import os
import sys
import shutil
import tempfile
from pathlib import Path
from datetime import datetime

TOKEN       = os.getenv("HF_TOKEN", "")
SPACE_REPO  = "demianros/auditor-judicial-ia"
PROJECT_DIR = Path(__file__).parent.resolve()

# Mapa de archivos fuente → destino en el Space; las tuplas indican renombrado  #
ARCHIVOS = [
    ("app_hf.py",              "app.py"),
    ("requirements_hf.txt",    "requirements.txt"),
    ("requirements_docker.txt","requirements_docker.txt"),
    ("Dockerfile",             "Dockerfile"),
    ("README_hf.md",           "README.md"),
    "motor_analisis_v9.py",
    "src/__init__.py",
    "src/config.py",
    "src/llm_interface.py",
    "src/rag_engine.py",
    "src/pdf_processor.py",
    "src/data_extractor.py",
    "src/validador_estructura.py",
    "src/validador_coherencia.py",
    "src/metrics_calculator.py",
    "src/dashboard_analyzer.py",
    "src/utils.py",
]


def main():
    print(f"\n{'='*60}")
    print("DEPLOY A HUGGINGFACE SPACES")
    print(f"{'='*60}")

    if not TOKEN:
        print("\nERROR: set HF_TOKEN=hf_TuToken")
        sys.exit(1)

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("ERROR: pip install huggingface-hub")
        sys.exit(1)

    print(f"Space   : {SPACE_REPO}")
    print(f"Proyecto: {PROJECT_DIR}\n")

    # Verificación de archivos críticos antes de iniciar la copia  #
    criticos = ["app_hf.py", "requirements_hf.txt", "README_hf.md", "motor_analisis_v9.py"]
    faltantes = [f for f in criticos if not (PROJECT_DIR / f).exists()]
    if faltantes:
        print("ERROR: Archivos faltantes:")
        for f in faltantes: print(f"  - {f}")
        sys.exit(1)

    upload_dir = Path(tempfile.mkdtemp(prefix="hf_space_"))
    print(f"[1/4] Preparando archivos en {upload_dir}")

    copiados = []
    for entrada in ARCHIVOS:
        src_rel, dst_rel = entrada if isinstance(entrada, tuple) else (entrada, entrada)
        src = PROJECT_DIR / src_rel
        dst = upload_dir  / dst_rel
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            label = f"{src_rel} → {dst_rel}" if src_rel != dst_rel else src_rel
            print(f"  [OK] {label}")
            copiados.append(dst_rel)
        else:
            print(f"  [--] No encontrado: {src_rel}")

    # Copia incremental de src/ para incluir módulos no listados explícitamente  #
    src_dir = PROJECT_DIR / "src"
    if src_dir.exists():
        for py_file in src_dir.glob("*.py"):
            dst_py = upload_dir / "src" / py_file.name
            dst_py.parent.mkdir(parents=True, exist_ok=True)
            if not dst_py.exists():
                shutil.copy2(py_file, dst_py)
                print(f"  [OK] src/{py_file.name} (auto)")

    # .gitignore excluye packages.txt para evitar conflictos con el builder de HF  #
    (upload_dir / ".gitignore").write_text(
        "models/\ndata/\nresultados/\n__pycache__/\n"
        "*.pyc\n*.gguf\n*.index\n*.pkl\n*.jsonl\n.env\ntemp_*.pdf\n",
        encoding="utf-8"
    )
    print(f"  [OK] .gitignore (sin packages.txt)")
    print(f"\n  Total: {len(copiados)} archivos listos")

    # Eliminación preventiva de packages.txt del Space para evitar fallos de build  #
    api = HfApi(token=TOKEN)
    print(f"\n[2/4] Eliminando packages.txt del Space (si existe)...")
    try:
        api.delete_file(
            path_in_repo="packages.txt",
            repo_id=SPACE_REPO,
            repo_type="space",
            commit_message="Remove packages.txt to fix build",
        )
        print("  [OK] packages.txt eliminado del Space")
    except Exception:
        print("  [OK] packages.txt no existía en el Space (o ya eliminado)")

    print(f"\n[3/4] Subiendo archivos a HuggingFace Hub...")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        api.upload_folder(
            folder_path=str(upload_dir),
            repo_id=SPACE_REPO,
            repo_type="space",
            commit_message=f"Deploy auditor-judicial-ia v9 [{ts}]",
            ignore_patterns=[
                "*.gguf", "*.index", "*.pkl", "*.jsonl",
                "models/*", "data/*", "__pycache__/*",
                "packages.txt",   # excluido explícitamente del upload  #
            ],
        )
    except Exception as e:
        print(f"\nERROR en upload_folder: {e}")
        shutil.rmtree(upload_dir, ignore_errors=True)
        sys.exit(1)

    shutil.rmtree(upload_dir, ignore_errors=True)
    print("[4/4] Limpieza completada")

    print(f"\n{'='*60}")
    print("DEPLOY COMPLETADO")
    print(f"Space: https://huggingface.co/spaces/{SPACE_REPO}")
    print("El build tardará ~5-8 min. Si falla → copie los Logs.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()