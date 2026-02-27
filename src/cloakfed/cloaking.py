from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

from .stable import round_half_up_nonneg, stable_standard_normal, stable_uniform_0_1


@dataclass(frozen=True)
class ProxyScales:
    """Per-dataset scales used by ProxyCloak for clipping/normalization."""

    s_scale: float
    u_scale: float
    percentile: float | None = None
    source: str = ""

    @staticmethod
    def load_json(path: Path) -> "ProxyScales":
        obj = json.loads(path.read_text(encoding="utf-8"))
        # Accept a few common key variants.
        s = float(obj.get("s_scale", obj.get("S_s")))
        u = float(obj.get("u_scale", obj.get("S_u")))
        return ProxyScales(
            s_scale=s,
            u_scale=u,
            percentile=(float(obj["percentile"]) if "percentile" in obj else None),
            source=str(obj.get("source", obj.get("source_run_dir", ""))),
        )

    def to_json_dict(self) -> dict:
        return {
            "schema_version": 1,
            "s_scale": float(self.s_scale),
            "u_scale": float(self.u_scale),
            "percentile": (None if self.percentile is None else float(self.percentile)),
            "source": str(self.source),
        }


def estimate_proxy_scales(
    *,
    s_values: Iterable[float],
    u_values: Iterable[float],
    percentile: float = 0.99,
    source: str = "",
) -> ProxyScales:
    """Estimate ProxyCloak scales from observed proxy values (non-empty buckets only)."""
    pct = float(percentile)
    if not (0.0 < pct < 1.0):
        raise ValueError(f"percentile must be in (0,1), got {pct}")
    s = np.asarray(list(s_values), dtype=np.float64)
    u = np.asarray(list(u_values), dtype=np.float64)
    if s.size == 0 or u.size == 0:
        raise ValueError("Empty scale estimation set.")
    return ProxyScales(
        s_scale=float(np.quantile(s, pct)),
        u_scale=float(np.quantile(u, pct)),
        percentile=pct,
        source=str(source),
    )


def proxy_cloak_scalar(
    x: float,
    *,
    scale: float,
    levels: int | None,
    seed: int,
    round_index_1based: int,
    bucket_id_out: int,
    column: str,
    salt: int,
) -> float:
    """ProxyCloak for a single non-negative scalar.

    Clip -> normalize -> quantize(+dither) -> denormalize, with deterministic dithering
    keyed by (seed, round, bucket_id_out, column).
    """
    x = float(x)
    scale = float(scale)
    if not (scale > 0.0):
        return x

    if levels is None:
        return x
    levels = int(levels)
    if levels <= 0:
        return x
    if levels <= 1:
        return 0.0

    # Clip to [0, scale].
    if x < 0.0:
        x = 0.0
    if x > scale:
        x = scale

    # Normalize to [0,1].
    z = x / scale
    # Deterministic dither in [-0.5, 0.5).
    u = stable_uniform_0_1(seed, int(round_index_1based), int(bucket_id_out), str(column), "dither", salt=int(salt)) - 0.5
    z_tilde = z + u / float(levels - 1)

    # Quantize to integer 0..levels-1.
    q = round_half_up_nonneg(z_tilde * float(levels - 1))
    q = max(0, min(int(q), int(levels - 1)))
    return float((float(q) / float(levels - 1)) * scale)


def proxy_cloak_vector(
    values: Sequence[float],
    *,
    scale: float,
    levels: int | None,
    seed: int,
    round_index_1based: int,
    bucket_id_outs: Sequence[int],
    column: str,
    salt: int,
) -> List[float]:
    """ProxyCloak for a vector of values aligned with bucket_id_outs."""
    if len(values) != len(bucket_id_outs):
        raise ValueError("values length mismatch")
    return [
        proxy_cloak_scalar(
            v,
            scale=scale,
            levels=levels,
            seed=seed,
            round_index_1based=round_index_1based,
            bucket_id_out=int(b_out),
            column=column,
            salt=salt,
        )
        for v, b_out in zip(values, bucket_id_outs)
    ]


def count_cloak_vector(
    *,
    bucket_id_outs: Sequence[int],
    counts: Sequence[int],
    sigma: float,
    seed: int,
    round_index_1based: int,
    salt: int,
) -> List[int]:
    """CountCloak for one round (vector over buckets).

    Adds rounded Gaussian noise, clips to [0, m_eff], then applies deterministic correction
    to ensure sum(counts_tilde) == m_eff. Tie-break uses bucket_id_out.
    """
    if len(bucket_id_outs) != len(counts):
        raise ValueError("bucket_id_outs length mismatch")
    if not bucket_id_outs:
        return []

    m_eff = int(sum(int(x) for x in counts))
    if m_eff < 0:
        raise ValueError(f"Invalid m_eff={m_eff}")

    sigma = float(sigma)
    counts_tilde: List[int] = []
    for b_out, n in zip(bucket_id_outs, counts):
        n = int(n)
        if sigma > 0:
            z = stable_standard_normal(seed, int(round_index_1based), int(b_out), "n_b", salt=int(salt))
            eps = round_half_up_nonneg(sigma * z)
        else:
            eps = 0
        v = int(n + eps)
        v = max(0, min(v, m_eff))
        counts_tilde.append(v)

    # Deterministic correction to preserve sum.
    order = list(range(len(bucket_id_outs)))

    def argmax_idx() -> int:
        best_i = order[0]
        for i in order[1:]:
            if counts_tilde[i] > counts_tilde[best_i]:
                best_i = i
            elif counts_tilde[i] == counts_tilde[best_i]:
                if int(bucket_id_outs[i]) < int(bucket_id_outs[best_i]):
                    best_i = i
        return best_i

    def argmin_idx() -> int:
        best_i = order[0]
        for i in order[1:]:
            if counts_tilde[i] < counts_tilde[best_i]:
                best_i = i
            elif counts_tilde[i] == counts_tilde[best_i]:
                if int(bucket_id_outs[i]) < int(bucket_id_outs[best_i]):
                    best_i = i
        return best_i

    s = int(sum(counts_tilde))
    while s > m_eff:
        i = argmax_idx()
        if counts_tilde[i] <= 0:
            break
        counts_tilde[i] -= 1
        s -= 1
    while s < m_eff:
        i = argmin_idx()
        if counts_tilde[i] >= m_eff:
            break
        counts_tilde[i] += 1
        s += 1

    if sum(counts_tilde) != m_eff:
        raise AssertionError(f"CountCloak invariant failed: sum={sum(counts_tilde)} != m_eff={m_eff}")
    for v in counts_tilde:
        if not (0 <= int(v) <= m_eff):
            raise AssertionError(f"CountCloak bounds failed: v={v}, m_eff={m_eff}")

    return [int(x) for x in counts_tilde]

