"""Closed command catalogue: never resolve executables against the workspace PATH."""
import subprocess
import sys
from pathlib import Path


def run(command: str, root: Path) -> dict:
    if command != 'python-version':
        raise ValueError('Command not allowlisted')
    proc = subprocess.run([sys.executable, '-I', '--version'], cwd=root, capture_output=True,
                          text=True, timeout=5, shell=False)
    return dict(stdout=proc.stdout, stderr=proc.stderr, exit_code=proc.returncode)
