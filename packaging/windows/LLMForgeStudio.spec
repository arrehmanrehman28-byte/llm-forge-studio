# PyInstaller one-folder build for Windows. Run from the repository root.
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata


project_root = Path(SPECPATH).resolve().parents[1]
datas = [(str(project_root / "sample_data.csv"), ".")]
binaries = []
hiddenimports = []

# Gradio resolves component assets and some package modules dynamically. Plotly's
# PyInstaller hook already collects its package data and validators efficiently.
for package in ("gradio", "gradio_client", "huggingface_hub"):
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

# Keep distribution metadata available to importlib.metadata at runtime.
for distribution in (
    "gradio",
    "gradio_client",
    "fastapi",
    "starlette",
    "uvicorn",
    "pandas",
    "numpy",
    "plotly",
    "huggingface_hub",
):
    datas += copy_metadata(distribution)

analysis = Analysis(
    [str(project_root / "desktop_launcher.py")],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "transformers", "datasets", "optuna", "trl", "peft"],
    noarchive=False,
    optimize=0,
)
archive = PYZ(analysis.pure)

executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="LLMForgeStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="LLMForgeStudio",
)
