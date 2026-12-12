"""The one definition of a document's content fingerprint (ADR-044).

md5, and deliberately: it is what `documents.file_hash` has held since ADR-008, so changing
the digest would make every stored hash unmatchable and the dedupe check silently useless on
the existing corpus. This is a FINGERPRINT, not a security primitive - the consequence of a
crafted collision is that a tenant's upload is treated as a copy of a file that tenant
already has, which is not an attack on anybody.

One function, used by both the upload seam (which has the bytes) and the parser port (which
has a path), so the two can never drift into computing different digests for one file.
"""
import hashlib
from pathlib import Path

CHUNK = 1024 * 1024


def content_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def file_hash(path: str | Path) -> str:
    """The same digest, read incrementally - a 50 MB upload need not be held twice."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()
