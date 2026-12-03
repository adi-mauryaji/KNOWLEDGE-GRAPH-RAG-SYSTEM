"""Time-ordered UUIDs (RFC 9562 version 7) for primary keys.

Random v4 keys scatter inserts across a B-tree index; v7 keys start with a
millisecond timestamp, so new rows land at the end of the index. Python 3.14
has uuid.uuid7(); this project runs Python 3.12 (ADR-004).
"""
import os
import time
import uuid


def uuid7() -> uuid.UUID:
    ms = time.time_ns() // 1_000_000
    rand = int.from_bytes(os.urandom(10), "big")
    rand_a = (rand >> 62) & 0xFFF
    rand_b = rand & ((1 << 62) - 1)
    value = (ms & ((1 << 48) - 1)) << 80 | 0x7 << 76 | rand_a << 64 | 0b10 << 62 | rand_b
    return uuid.UUID(int=value)
