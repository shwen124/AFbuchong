"""SHA-256 of a file actually loaded by a PPL run.

Shared by the prefix-continuation queue and the evaluator so the cache
fingerprint cannot drift between the producer and the consumer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: str | Path | None) -> str | None:
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
