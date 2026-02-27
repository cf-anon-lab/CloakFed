from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np

from .stable import sha256_u64


def stable_bucket_id(client_id: int, num_buckets: int, *, salt: int = 0) -> int:
    """Return a stable internal bucket id in [1..num_buckets] (1-based)."""
    num_buckets = int(num_buckets)
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be positive, got {num_buckets}")
    u = sha256_u64(f"{int(salt)}:{int(client_id)}")
    return 1 + (u % num_buckets)


def _round_seed(global_seed: int, round_index_1based: int, *, salt: int = 0) -> int:
    # Use a stable hash so results do not depend on Python's hash randomization.
    u = sha256_u64(f"{int(salt)}:{int(global_seed)}:{int(round_index_1based)}")
    return int(u % (2**32))


def round_rng(global_seed: int, round_index_1based: int, *, salt: int = 0) -> np.random.Generator:
    """Return a deterministic NumPy RNG for a given (seed, round)."""
    return np.random.default_rng(_round_seed(global_seed, round_index_1based, salt=salt))


def sample_clients(
    *,
    total_clients: int,
    clients_per_round: int,
    global_seed: int,
    round_index_1based: int,
    salt: int = 0,
) -> List[int]:
    """Deterministically sample a client subset for a given round (sorted)."""
    total_clients = int(total_clients)
    clients_per_round = int(clients_per_round)
    if clients_per_round > total_clients:
        raise ValueError(f"clients_per_round must be <= total_clients ({clients_per_round} > {total_clients})")
    rng = round_rng(global_seed, round_index_1based, salt=salt)
    picked = rng.choice(total_clients, size=clients_per_round, replace=False).tolist()
    picked.sort()
    return [int(x) for x in picked]


def bucket_permutation(
    *,
    num_buckets: int,
    global_seed: int,
    round_index_1based: int,
    salt: int,
) -> np.ndarray:
    """Return a per-round permutation pi as an array of shape (B,) with values in [1..B] (1-based)."""
    num_buckets = int(num_buckets)
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be positive, got {num_buckets}")
    rng = round_rng(global_seed, round_index_1based, salt=int(salt))
    perm0 = rng.permutation(num_buckets)  # 0..B-1
    return perm0.astype(np.int64) + 1


def invert_permutation(pi_1based: np.ndarray) -> np.ndarray:
    """Return inverse permutation inv such that inv[pi[b]-1] = b (1-based values)."""
    B = int(pi_1based.shape[0])
    inv = np.empty((B,), dtype=np.int64)
    for b_int_1based, b_out_1based in enumerate(pi_1based.tolist(), start=1):
        inv[int(b_out_1based) - 1] = b_int_1based
    return inv


@dataclass(frozen=True)
class TaskClientInfo:
    client_id: int
    client_type: str  # "I" | "T" | "IT"


def harmonic_mean(xs: Iterable[float], *, eps: float = 1e-12) -> float:
    vals = [float(x) for x in xs]
    if not vals:
        return float("nan")
    denom = 0.0
    for x in vals:
        denom += 1.0 / max(eps, x)
    return float(len(vals)) / denom

