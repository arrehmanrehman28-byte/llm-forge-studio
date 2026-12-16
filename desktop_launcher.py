"""Desktop entry point used by the Windows PyInstaller build.

The portable Windows build includes the UI runtime, but not PyTorch, model
weights, or the optional training stack. Use the Python setup for real training.
"""

import os
import shutil
import sys
from pathlib import Path

APP_NAME = "LLM Forge Studio"


def _bundle_root() -> Path:
    """Return the directory containing bundled read-only assets."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def _user_data_dir() -> Path:
    """Choose a writable directory for datasets, checkpoints, and exports."""
    override = os.environ.get("LLM_FORGE_HOME")
    if override:
        return Path(override).expanduser().resolve()

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / APP_NAME
    return Path.home() / ".local" / "share" / "llm-forge-studio"


def _prepare_user_data_directory() -> Path:
    """Create app output folders and copy the bundled sample on first launch."""
    data_dir = _user_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoints", "exports", "scratch_models"):
        (data_dir / name).mkdir(exist_ok=True)

    bundled_sample = _bundle_root() / "sample_data.csv"
    user_sample = data_dir / "sample_data.csv"
    if bundled_sample.is_file() and not user_sample.exists():
        shutil.copy2(bundled_sample, user_sample)
    return data_dir


def main() -> None:
    """Launch the local UI and open it in the default browser."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    data_dir = _prepare_user_data_directory()
    os.chdir(data_dir)

    from app import app

    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    print(f"Starting {APP_NAME} at http://127.0.0.1:{port}")
    print(f"Application data: {data_dir}")
    print("Keep this window open while using the studio. Press Ctrl+C to stop it.")
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=True,
        show_error=True,
    )


if __name__ == "__main__":
    main()
