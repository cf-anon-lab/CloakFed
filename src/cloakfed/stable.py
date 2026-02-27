from __future__ import annotations

import hashlib
import math
from typing import Iterable


def sha256_u64(s: str) -> int:
    """Return a stable unsigned 64-bit integer derived from SHA-256(s)."""
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="little", signed=False)


def stable_u64(fields: Iterable[object], *, salt: int) -> int:
    """Return a stable uint64 derived from a tuple of fields + an explicit salt."""
    parts = [str(int(salt))]
    for f in fields:
        parts.append(str(f))
    return sha256_u64("|".join(parts))


def stable_uniform_0_1(*fields: object, salt: int) -> float:
    """Deterministic U[0,1) based on SHA-256."""
    u = stable_u64(fields, salt=salt)
    return float(u) / float(2**64)


def stable_standard_normal(*fields: object, salt: int) -> float:
    """Deterministic N(0,1) via Box-Muller on two stable uniforms."""
    # Avoid u1==0 which would yield inf.
    u1 = max(1e-12, stable_uniform_0_1(*fields, "bm_u1", salt=salt))
    u2 = stable_uniform_0_1(*fields, "bm_u2", salt=salt)
    r = math.sqrt(-2.0 * math.log(u1))
    theta = 2.0 * math.pi * u2
    return r * math.cos(theta)


def round_half_up_nonneg(x: float) -> int:
    """Deterministic 'round half up' for non-negative values."""
    return int(math.floor(float(x) + 0.5))

