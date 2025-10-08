"""
Bootstrapper for the waste classifier server.

Usage:
    python run_server.py

The script will:
    1. Create a local virtual environment under .autovenv/ if missing.
    2. Install/upgrade dependencies from requirements.txt when needed.
    3. Launch the FastAPI server via uvicorn on 0.0.0.0:<PORT> (default 8000).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from server import resolve_port

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".autovenv"
REQUIREMENTS_FILE = BASE_DIR / "requirements.txt"
MARKER_FILE = VENV_DIR / ".deps_hash"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _ensure_venv() -> None:
    if VENV_DIR.exists():
        return
    print(f"[bootstrap] Creating virtual environment at {VENV_DIR} ...")
    subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])


def _requirements_hash() -> str:
    data = REQUIREMENTS_FILE.read_bytes()
    return hashlib.sha256(data).hexdigest()


def _dependencies_installed() -> bool:
    if not MARKER_FILE.exists():
        return False
    try:
        installed_hash = MARKER_FILE.read_text().strip()
    except OSError:
        return False
    current_hash = _requirements_hash()
    return installed_hash == current_hash


def _install_dependencies(python_bin: Path) -> None:
    print("[bootstrap] Installing dependencies (this may take a while)...")
    subprocess.check_call([str(python_bin), "-m", "pip", "install", "--upgrade", "pip"])
    subprocess.check_call(
        [str(python_bin), "-m", "pip", "install", "--no-cache-dir", "-r", str(REQUIREMENTS_FILE)]
    )
    MARKER_FILE.write_text(_requirements_hash())


def _launch_server(python_bin: Path, port: int) -> None:
    print(f"[bootstrap] Starting server on http://127.0.0.1:{port} ...")
    subprocess.check_call(
        [
            str(python_bin),
            "-m",
            "uvicorn",
            "server:app",
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
        ]
    )


def main() -> None:
    if not REQUIREMENTS_FILE.exists():
        raise SystemExit("requirements.txt not found; please run from the moondream directory.")

    _ensure_venv()
    python_bin = _venv_python()

    if not python_bin.exists():
        raise SystemExit("Virtual environment creation failed; Python executable not found.")

    if not _dependencies_installed():
        _install_dependencies(python_bin)
    else:
        print("[bootstrap] Dependencies already satisfied.")

    try:
        port = resolve_port()
    except ValueError as exc:
        raise SystemExit(f"[bootstrap] {exc}") from exc

    _launch_server(python_bin, port)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"[bootstrap] Command failed with exit code {exc.returncode}") from exc
