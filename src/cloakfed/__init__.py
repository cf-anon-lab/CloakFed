"""CloakFed: output-side conditional cloaking for observable control-plane statistics."""

from .bucketing import bucket_permutation, invert_permutation, sample_clients, stable_bucket_id
from .cloaking import (
    ProxyScales,
    count_cloak_vector,
    estimate_proxy_scales,
    proxy_cloak_scalar,
    proxy_cloak_vector,
)
from .condleak import CondLeakSplit, build_label_and_link_maps, evaluate_condleak

__all__ = [
    "bucket_permutation",
    "invert_permutation",
    "sample_clients",
    "stable_bucket_id",
    "ProxyScales",
    "estimate_proxy_scales",
    "proxy_cloak_scalar",
    "proxy_cloak_vector",
    "count_cloak_vector",
    "CondLeakSplit",
    "build_label_and_link_maps",
    "evaluate_condleak",
]

