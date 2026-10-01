"""Content identity for checking that the tested bridge is actually running."""

from __future__ import annotations

import hashlib
from pathlib import Path


def build_id(package_dir: Path | None = None) -> str:
    """Hash Python sources identically in a checkout and its installed wheel."""
    root = package_dir or Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
