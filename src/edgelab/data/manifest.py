"""Hashing helpers so every derived file can be traced to its exact content."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_manifest(files: Iterable[str | Path], out: str | Path) -> dict[str, str]:
    """Write a JSON manifest {relative_name: sha256} and return it.

    Names are file names only, so the manifest does not leak local directory layout.
    """
    manifest = {Path(f).name: sha256_file(f) for f in sorted(map(str, files))}
    Path(out).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
