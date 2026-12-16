from pathlib import Path
import re


def inside(root: Path, name: str) -> Path:
    """Accept portable relative names only, excluding links and device names."""
    path = root
    for part in name.split('/'):
        if (not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_. -]{0,99}', part)
                or part.endswith((' ', '.')) or re.match(r'(?i)^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\.|$)', part)):
            raise ValueError('Unsafe workspace path')
        path /= part
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Workspace escape')
    return path
