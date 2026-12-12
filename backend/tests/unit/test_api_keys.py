"""The credential itself: minting, hashing, parsing, comparing.

These are the tests for the part that has no database and no HTTP in it, so they also
document the key's shape: `kgr_<12 hex>_<url-safe secret>`. The store that resolves a key
to a tenant is tested in test_api_key_store.py, and the HTTP seam in test_auth.py.
"""
import re

from core.api_keys import SCHEME, hash_key, matches, mint, prefix_of


def test_a_minted_key_carries_its_own_lookup_prefix():
    minted = mint()

    assert minted.key.startswith(f"{SCHEME}_{minted.prefix}_")
    assert prefix_of(minted.key) == minted.prefix
    assert re.fullmatch(r"[0-9a-f]{12}", minted.prefix), "hex, so it never contains the separator"
    assert minted.key_hash == hash_key(minted.key)
    assert re.fullmatch(r"[0-9a-f]{64}", minted.key_hash)


def test_the_secret_half_is_long_enough_to_be_unguessable():
    """The whole security argument for storing a fast hash is the entropy of this half:
    43 url-safe characters is 256 bits. If this shrinks, the SHA-256 stops being enough."""
    secret = mint().key.split("_", 2)[2]

    assert len(secret) >= 43
    assert re.fullmatch(r"[A-Za-z0-9_-]+", secret)


def test_two_keys_are_never_the_same():
    minted = [mint() for _ in range(200)]

    assert len({m.key for m in minted}) == 200
    assert len({m.key_hash for m in minted}) == 200
    assert len({m.prefix for m in minted}) == 200, "a prefix collision is allowed, but not at 200"


def test_a_string_that_is_not_one_of_our_keys_has_no_prefix():
    for presented in ("", "   ", SCHEME, f"{SCHEME}_", f"{SCHEME}_abc", f"{SCHEME}__secret",
                      f"{SCHEME}_abc_", "other_abc_secret", "eyJhbGciOiJIUzI1NiJ9.e30.x",
                      "Bearer kgr_abc_secret"):
        assert prefix_of(presented) is None, presented


def test_the_secret_may_contain_the_separator():
    """url-safe base64 includes `_`, so splitting on every separator would read the prefix
    as the first fragment of the secret and look up a row that does not exist. Only the
    first two separators are field separators; everything after them is the secret."""
    assert prefix_of("kgr_aabbccddeeff_se_cr_et") == "aabbccddeeff"
    assert prefix_of("kgr_aabbccddeeff_s-_-s") == "aabbccddeeff"


def test_matches_accepts_the_key_it_was_made_from_and_nothing_else():
    minted, other = mint(), mint()

    assert matches(minted.key, minted.key_hash)
    assert not matches(minted.key, other.key_hash)
    assert not matches(other.key, minted.key_hash)
    # the prefix alone, and the key with one character changed, are both wrong
    assert not matches(f"{SCHEME}_{minted.prefix}_", minted.key_hash)
    assert not matches(minted.key[:-1] + ("A" if minted.key[-1] != "A" else "B"), minted.key_hash)


def test_the_hash_does_not_contain_the_key():
    """Stated because the whole point of the column is that the table is not a key list."""
    minted = mint()

    assert minted.key not in minted.key_hash
    assert minted.key.split("_", 2)[2] not in minted.key_hash
