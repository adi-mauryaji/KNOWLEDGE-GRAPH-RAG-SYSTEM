"""API keys: minting, hashing and parsing the credential itself. No database, no framework.

Why a plain SHA-256, where this file would use scrypt or bcrypt for a *password*: a password
is low-entropy and guessable, so the stored hash has to be expensive to compute or whoever
steals the table brute-forces it offline. A key minted here carries 256 bits from
`secrets.token_urlsafe`, which no amount of offline computation reaches, so a slow KDF would
buy nothing and would cost ~100 ms on every authenticated request - on the hot path, once per
call. The large API vendors store their own tokens this way for the same reason.
"""
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime

# `kgr_` so a key that leaks into a log, a commit or a paste is recognisable as this
# system's credential: secret scanners match on exactly such a marker.
SCHEME = "kgr"
PREFIX_BYTES = 6   # 12 hex characters: the lookup handle, not a secret
SECRET_BYTES = 32  # 256 bits, the part that actually authenticates


@dataclass(frozen=True)
class MintedKey:
    """The one moment the key exists: the caller shows it once and stores only the hash."""
    key: str
    prefix: str
    key_hash: str


@dataclass(frozen=True)
class ApiKeyInfo:
    """A key as an operator may see it afterwards - everything except the key."""
    prefix: str
    tenant_id: str
    label: str
    created_at: datetime
    revoked_at: datetime | None = None

    @property
    def active(self) -> bool:
        return self.revoked_at is None


def mint() -> MintedKey:
    prefix = secrets.token_hex(PREFIX_BYTES)
    key = f"{SCHEME}_{prefix}_{secrets.token_urlsafe(SECRET_BYTES)}"
    return MintedKey(key=key, prefix=prefix, key_hash=hash_key(key))


def hash_key(key: str) -> str:
    """The whole key, prefix included, so a row cannot be matched by its handle alone."""
    return hashlib.sha256(key.encode()).hexdigest()


def prefix_of(key: str) -> str | None:
    """The lookup handle inside a presented key, or None when it is not one of ours.

    The prefix is hex and therefore never contains the `_` that separates the fields, but
    the secret is url-safe base64 and may: splitting on every separator would read the
    prefix as a fragment of the secret and look up a row that does not exist.
    """
    parts = key.split("_", 2)
    if len(parts) != 3 or parts[0] != SCHEME or not parts[1] or not parts[2]:
        return None
    return parts[1]


def matches(key: str, key_hash: str) -> bool:
    """Constant-time: a wrong key must not be sharpened one byte at a time from the timing."""
    return hmac.compare_digest(hash_key(key), key_hash)
