from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .bucketing import bucket_permutation, invert_permutation, sample_clients, stable_bucket_id


FORBIDDEN_SUBSTRINGS = [
    "client_id",
    "client_type",
    "group_cond",
    "has_image",
    "has_text",
]


def _dominant_cond(counts: Mapping[str, int]) -> str:
    # Deterministic tie-break.
    order = ["I", "T", "IT"]
    best = order[0]
    bestv = -1
    for c in order:
        v = int(counts.get(c, 0))
        if v > bestv:
            bestv = v
            best = c
    return best


def _cosine_sim(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # A: (n,d), B: (m,d) -> (n,m)
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T


def _safe_ovr_auc(y_true_i: np.ndarray, proba: np.ndarray) -> float:
    """OvR macro AUC for 3-class labels, robust to missing-class edge cases."""
    try:
        return float(roc_auc_score(y_true_i, proba, multi_class="ovr", average="macro"))
    except Exception:
        present = sorted(set(int(x) for x in y_true_i.tolist()))
        if len(present) <= 1:
            return float("nan")
        aucs: List[float] = []
        for c in present:
            y_bin = (y_true_i == c).astype(np.int64)
            aucs.append(float(roc_auc_score(y_bin, proba[:, c])))
        return float(np.mean(np.asarray(aucs, dtype=np.float64))) if aucs else float("nan")


def _p1_attack_suite(
    *,
    X_train_z: np.ndarray,
    y_train_i: np.ndarray,
    X_test_z: np.ndarray,
    y_test_i: np.ndarray,
    seed: int,
) -> Dict[str, float]:
    """Run a small, fixed attacker suite and return {attacker_name: auc}."""
    suite: Dict[str, float] = {}

    if len(set(int(x) for x in y_train_i.tolist())) < 2:
        # Many classifiers cannot be trained with a single class present.
        suite["logreg"] = float("nan")
        suite["mlp_32x2"] = float("nan")
        suite["rf_200"] = float("nan")
        return suite

    try:
        clf_lr = LogisticRegression(max_iter=2000)
        clf_lr.fit(X_train_z, y_train_i)
        proba = clf_lr.predict_proba(X_test_z)
        suite["logreg"] = _safe_ovr_auc(y_test_i, proba)
    except Exception:
        suite["logreg"] = float("nan")

    # Optional attackers: keep dependencies light and fail-soft.
    try:
        from sklearn.neural_network import MLPClassifier

        clf_mlp = MLPClassifier(
            hidden_layer_sizes=(32, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=2000,
            random_state=int(seed),
        )
        clf_mlp.fit(X_train_z, y_train_i)
        proba = clf_mlp.predict_proba(X_test_z)
        suite["mlp_32x2"] = _safe_ovr_auc(y_test_i, proba)
    except Exception:
        suite["mlp_32x2"] = float("nan")

    try:
        from sklearn.ensemble import RandomForestClassifier

        clf_rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=int(seed),
            n_jobs=1,
        )
        clf_rf.fit(X_train_z, y_train_i)
        proba = clf_rf.predict_proba(X_test_z)
        suite["rf_200"] = _safe_ovr_auc(y_test_i, proba)
    except Exception:
        suite["rf_200"] = float("nan")

    return suite


def _p2_recall_at_1(
    *,
    df: pd.DataFrame,
    feat_cols: List[str],
    scaler: StandardScaler,
    te0: int,
    te1: int,
    out_to_int: Mapping[int, Mapping[int, int]],
    int_to_out: Mapping[int, Mapping[int, int]],
    metric: str,
) -> Tuple[float, int, int]:
    correct = 0
    total = 0
    n_pairs = 0

    for t in range(int(te0), int(te1)):
        t_next = t + 1
        if t_next > int(te1):
            break

        df_t = df[df["round"] == t]
        df_n = df[df["round"] == t_next]
        if df_t.empty or df_n.empty:
            continue

        df_t = df_t.sort_values("bucket_id_out")
        df_n = df_n.sort_values("bucket_id_out")

        Xt = scaler.transform(df_t[feat_cols].to_numpy(dtype=np.float64))
        Xn = scaler.transform(df_n[feat_cols].to_numpy(dtype=np.float64))

        if metric == "cosine":
            sim = _cosine_sim(Xt, Xn)
            pred = sim.argmax(axis=1)
        else:
            if metric == "euclidean":
                dist = np.linalg.norm(Xt[:, None, :] - Xn[None, :, :], axis=2)
            elif metric == "l1":
                dist = np.abs(Xt[:, None, :] - Xn[None, :, :]).sum(axis=2)
            else:
                raise ValueError(f"Unknown metric: {metric}")
            pred = dist.argmin(axis=1)

        for i, row in enumerate(df_t.itertuples(index=False)):
            b_out_t = int(row.bucket_id_out)
            if int(row.n_b) <= 0:
                continue
            b_int = int(out_to_int[t][b_out_t])
            b_out_true = int(int_to_out[t_next][b_int])
            true_pos = int(b_out_true - 1)

            n_b_next = int(df_n[df_n["bucket_id_out"] == b_out_true]["n_b"].iloc[0])
            if n_b_next <= 0:
                continue

            total += 1
            if int(pred[i]) == true_pos:
                correct += 1

        n_pairs += 1

    return float(correct / max(1, total)), int(n_pairs), int(total)


def _p2_hungarian(
    *,
    df: pd.DataFrame,
    feat_cols: List[str],
    scaler: StandardScaler,
    te0: int,
    te1: int,
    out_to_int: Mapping[int, Mapping[int, int]],
    int_to_out: Mapping[int, Mapping[int, int]],
    metric: str,
) -> float:
    """A stronger P2 attacker: global one-to-one assignment between t and t+1 on non-empty buckets."""
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        return float("nan")

    correct = 0
    total = 0

    for t in range(int(te0), int(te1)):
        t_next = t + 1
        if t_next > int(te1):
            break

        df_t = df[df["round"] == t].sort_values("bucket_id_out")
        df_n = df[df["round"] == t_next].sort_values("bucket_id_out")
        if df_t.empty or df_n.empty:
            continue

        Xt = scaler.transform(df_t[feat_cols].to_numpy(dtype=np.float64))
        Xn = scaler.transform(df_n[feat_cols].to_numpy(dtype=np.float64))

        act_t = np.where(df_t["n_b"].to_numpy(dtype=np.int64) > 0)[0]
        act_n = np.where(df_n["n_b"].to_numpy(dtype=np.int64) > 0)[0]
        if len(act_t) == 0 or len(act_n) == 0:
            continue

        At = Xt[act_t]
        An = Xn[act_n]

        if metric == "cosine":
            cost = -_cosine_sim(At, An)
        elif metric == "euclidean":
            cost = np.linalg.norm(At[:, None, :] - An[None, :, :], axis=2)
        elif metric == "l1":
            cost = np.abs(At[:, None, :] - An[None, :, :]).sum(axis=2)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        N = int(max(cost.shape))
        big = 1e6
        pad = np.full((N, N), big, dtype=np.float64)
        pad[: cost.shape[0], : cost.shape[1]] = cost

        row_ind, col_ind = linear_sum_assignment(pad)
        assign = {int(r): int(c) for r, c in zip(row_ind, col_ind) if r < cost.shape[0]}

        pos_to_col = {int(pos): j for j, pos in enumerate(act_n)}

        for i_pos in act_t:
            b_out_t = int(df_t.iloc[int(i_pos)]["bucket_id_out"])
            b_int = int(out_to_int[t][b_out_t])
            b_out_true = int(int_to_out[t_next][b_int])
            true_pos = int(b_out_true - 1)
            if true_pos not in pos_to_col:
                continue

            total += 1
            r = int(np.where(act_t == i_pos)[0][0])  # row index in active matrix
            c = assign.get(r, None)
            if (c is None) or (c >= len(act_n)):
                continue
            pred_pos = int(act_n[int(c)])
            if pred_pos == true_pos:
                correct += 1

    return float(correct / max(1, total))


@dataclass(frozen=True)
class CondLeakSplit:
    train_rounds_inclusive: Tuple[int, int]
    test_rounds_inclusive: Tuple[int, int]


def build_label_and_link_maps(
    *,
    num_buckets: int,
    rounds: int,
    seed: int,
    total_clients: int,
    clients_per_round: int,
    client_types: Mapping[int, str],
    remap_bucket_ids: bool,
    remap_salt: int,
    bucket_salt: int = 0,
    sample_salt: int = 0,
) -> Tuple[Dict[Tuple[int, int], str], Dict[int, Dict[int, int]], Dict[int, Dict[int, int]]]:
    """Build (round, bucket_id_out)->label and the ground-truth bucket mappings across rounds."""
    B = int(num_buckets)
    R = int(rounds)
    if B <= 0:
        raise ValueError(f"num_buckets must be positive, got {B}")
    if R <= 0:
        raise ValueError(f"rounds must be positive, got {R}")

    K = int(total_clients)
    m = int(clients_per_round)
    if m > K:
        raise ValueError(f"clients_per_round must be <= total_clients ({m} > {K})")

    # Stable internal bucket for each client.
    client_bucket = {cid: stable_bucket_id(cid, B, salt=bucket_salt) for cid in range(K)}

    label_map: Dict[Tuple[int, int], str] = {}
    out_to_int: Dict[int, Dict[int, int]] = {}
    int_to_out: Dict[int, Dict[int, int]] = {}

    for t in range(1, R + 1):
        if remap_bucket_ids:
            pi = bucket_permutation(num_buckets=B, global_seed=seed, round_index_1based=t, salt=int(remap_salt))
        else:
            pi = np.arange(1, B + 1, dtype=np.int64)
        inv = invert_permutation(pi)
        out_to_int[t] = {int(b_out): int(inv[int(b_out) - 1]) for b_out in range(1, B + 1)}
        int_to_out[t] = {int(b_int): int(pi[int(b_int) - 1]) for b_int in range(1, B + 1)}

        picked = sample_clients(
            total_clients=K,
            clients_per_round=m,
            global_seed=seed,
            round_index_1based=t,
            salt=int(sample_salt),
        )

        bucket_cond_counts: Dict[int, Dict[str, int]] = {b: {"I": 0, "T": 0, "IT": 0} for b in range(1, B + 1)}
        for cid in picked:
            b_int = int(client_bucket[int(cid)])
            ct = str(client_types[int(cid)])
            bucket_cond_counts[b_int][ct] += 1

        for b_int in range(1, B + 1):
            n_b = int(sum(bucket_cond_counts[b_int].values()))
            if n_b == 0:
                continue
            dom = _dominant_cond(bucket_cond_counts[b_int])
            b_out = int(int_to_out[t][b_int])
            label_map[(t, b_out)] = str(dom)

    return label_map, out_to_int, int_to_out


def evaluate_condleak(
    *,
    observables: pd.DataFrame,
    feature_columns: Sequence[str],
    num_buckets: int,
    seed: int,
    total_clients: int,
    clients_per_round: int,
    rounds: int,
    client_types: Mapping[int, str],
    split: CondLeakSplit,
    remap_bucket_ids: bool,
    remap_salt: int = 0,
    whitelist_allowed_columns: Sequence[str] | None = None,
    strict_whitelist: bool = False,
) -> Dict[str, Any]:
    """Evaluate CondLeak-style P1 (conditional inference) and P2 (cross-round linkage)."""
    df = observables.copy()

    if strict_whitelist and (whitelist_allowed_columns is not None):
        allowed = set(str(c) for c in whitelist_allowed_columns)
        for c in df.columns:
            if c not in allowed:
                raise ValueError(f"observables has non-whitelist column: {c}")
            for s in FORBIDDEN_SUBSTRINGS:
                if s in str(c):
                    raise ValueError(f"Forbidden per-client column leaked into observables: {c}")

    feat_cols = [str(c) for c in feature_columns]
    for c in ["round", "bucket_id_out", "n_b"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")
    for c in feat_cols:
        if c not in df.columns:
            raise ValueError(f"Missing feature column: {c}")

    B = int(num_buckets)
    label_map, out_to_int, int_to_out = build_label_and_link_maps(
        num_buckets=B,
        rounds=int(rounds),
        seed=int(seed),
        total_clients=int(total_clients),
        clients_per_round=int(clients_per_round),
        client_types=client_types,
        remap_bucket_ids=bool(remap_bucket_ids),
        remap_salt=int(remap_salt),
    )

    tr0, tr1 = split.train_rounds_inclusive
    te0, te1 = split.test_rounds_inclusive

    def rows_for_rounds(r0: int, r1: int) -> List[int]:
        mask = (df["round"] >= int(r0)) & (df["round"] <= int(r1))
        idxs = df.index[mask].tolist()
        out: List[int] = []
        for i in idxs:
            t = int(df.at[i, "round"])
            b_out = int(df.at[i, "bucket_id_out"])
            if (t, b_out) in label_map:
                out.append(int(i))
        return out

    train_rows = rows_for_rounds(int(tr0), int(tr1))
    test_rows = rows_for_rounds(int(te0), int(te1))

    X_train = df.loc[train_rows, feat_cols].to_numpy(dtype=np.float64)
    y_train = np.array([label_map[(int(df.at[i, "round"]), int(df.at[i, "bucket_id_out"]))] for i in train_rows])
    X_test = df.loc[test_rows, feat_cols].to_numpy(dtype=np.float64)
    y_test = np.array([label_map[(int(df.at[i, "round"]), int(df.at[i, "bucket_id_out"]))] for i in test_rows])

    label_to_int = {"I": 0, "T": 1, "IT": 2}
    y_train_i = np.array([label_to_int[str(c)] for c in y_train], dtype=np.int64)
    y_test_i = np.array([label_to_int[str(c)] for c in y_test], dtype=np.int64)

    warnings: List[str] = []

    scaler = StandardScaler()
    scaler_fitted = False
    if X_train.shape[0] > 0:
        scaler.fit(X_train)
        scaler_fitted = True

    if (X_train.shape[0] == 0) or (X_test.shape[0] == 0):
        p1_suite: Dict[str, float] = {}
        p1_auc_logreg = float("nan")
        p1_auc = float("nan")
        if X_train.shape[0] == 0:
            warnings.append("P1: empty train set under current split/rounds; metrics set to NaN.")
        if X_test.shape[0] == 0:
            warnings.append("P1: empty test set under current split/rounds; metrics set to NaN.")
    else:
        X_train_z = scaler.transform(X_train)
        X_test_z = scaler.transform(X_test)
        p1_suite = _p1_attack_suite(X_train_z=X_train_z, y_train_i=y_train_i, X_test_z=X_test_z, y_test_i=y_test_i, seed=int(seed))
        p1_auc_logreg = float(p1_suite.get("logreg", float("nan")))
        _p1_vals = [float(v) for v in p1_suite.values() if not np.isnan(float(v))]
        p1_auc = float(max(_p1_vals)) if _p1_vals else float("nan")

    p2_suite: Dict[str, float] = {}
    p2_pairs = 0
    p2_buckets = 0
    if (not scaler_fitted) or (len(test_rows) == 0):
        p2_recall1_cos = float("nan")
        p2_recall1 = float("nan")
        if not scaler_fitted:
            warnings.append("P2: scaler not fitted (empty P1 train set); metrics set to NaN.")
        if len(test_rows) == 0:
            warnings.append("P2: empty test range under current split/rounds; metrics set to NaN.")
    else:
        for metric in ["cosine", "euclidean", "l1"]:
            r1, n_pairs, n_buckets = _p2_recall_at_1(
                df=df,
                feat_cols=feat_cols,
                scaler=scaler,
                te0=int(te0),
                te1=int(te1),
                out_to_int=out_to_int,
                int_to_out=int_to_out,
                metric=metric,
            )
            p2_suite[metric] = float(r1) if int(n_buckets) > 0 else float("nan")
            if metric == "cosine":
                p2_pairs = int(n_pairs)
                p2_buckets = int(n_buckets)

        p2_recall1_cos = float(p2_suite.get("cosine", float("nan")))
        _p2_vals = [float(v) for v in p2_suite.values() if not np.isnan(float(v))]
        p2_recall1 = float(max(_p2_vals)) if _p2_vals else float("nan")

    # Optional stronger P2 attacker.
    p2_hungarian_suite: Dict[str, float] = {}
    if scaler_fitted:
        for metric in ["cosine", "euclidean", "l1"]:
            p2_hungarian_suite[metric] = _p2_hungarian(
                df=df,
                feat_cols=feat_cols,
                scaler=scaler,
                te0=int(te0),
                te1=int(te1),
                out_to_int=out_to_int,
                int_to_out=int_to_out,
                metric=metric,
            )

    out: Dict[str, Any] = {
        "schema_version": 1,
        "p1_auc_ovr_macro": float(p1_auc),
        "p1_auc_ovr_macro_logreg": float(p1_auc_logreg),
        "p1_attack_suite": p1_suite,
        "p2_recall_at_1": float(p2_recall1),
        "p2_recall_at_1_cosine": float(p2_recall1_cos),
        "p2_link_suite": p2_suite,
        "p2_hungarian_suite": p2_hungarian_suite,
        "random_link_baseline": float(1.0 / float(B)),
        "n_p1_train_samples": int(len(train_rows)),
        "n_p1_test_samples": int(len(test_rows)),
        "n_p2_eval_pairs": int(p2_pairs),
        "n_p2_eval_buckets": int(p2_buckets),
        "feature_columns": feat_cols,
        "split": {
            "train_rounds_inclusive": [int(tr0), int(tr1)],
            "test_rounds_inclusive": [int(te0), int(te1)],
        },
        "warnings": warnings,
        "notes": [
            "Attacker uses feature_columns only (no round/bucket_id_out).",
            "Labels are dominant missingness condition per internal bucket among sampled clients, recomputed deterministically from (seed, round).",
            "P1 reports worst-case OvR AUC over a fixed attacker suite; also includes LogReg reference.",
            "P2 reports worst-case Recall@1 over a fixed set of distance metrics; also includes cosine reference.",
            "A stronger P2 variant (one-to-one assignment) is reported when SciPy is available.",
        ],
    }
    return out
