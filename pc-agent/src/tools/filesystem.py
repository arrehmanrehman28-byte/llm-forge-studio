from itertools import islice
from pathlib import Path


def listing(root: Path, query: str = '') -> list[str]:
    return sorted(islice((p.name for p in root.iterdir() if query in p.name), 100))


def read(path: Path) -> str:
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError('Expected a regular unshared file')
    with path.open('rb') as f:
        return f.read(8192).decode('utf8', errors='replace')


def write(path: Path, text: str) -> str:
    with path.open('x', encoding='utf8') as f:
        f.write(text)
    return 'created'
