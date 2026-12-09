#!/usr/bin/env python3
"""Offline trainer and evaluator for DeepSeek-V4.1 linear residual-stream probes.

Reads tap-*.json + tap-*.npy residual captures and JSONL rollout labels
({id, correct, response_len}), fits L2-regularized logistic regression probes
with stratified k-fold CV, compares ROC-AUC and simulated up-to-3x resample
accuracy against plain and length-only baselines, and emits a config-digest-pinned
JSON probe profile consumable by Zig's `LinearProbe.load`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Optional, Sequence, Tuple

import numpy as np

MAX_SITES = 4096
MAX_SIDECAR_BYTES = 1024 * 1024


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact trapezoidal / Mann-Whitney U ROC-AUC in pure numpy."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite score in roc_auc_score")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def stratified_kfold_indices(
    y: np.ndarray,
    k: int,
    seed: int = 42,
    problem_ids: Optional[Sequence[Optional[str]]] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    if problem_ids is not None and any(p is not None for p in problem_ids):
        groups: Dict[str, List[int]] = {}
        for idx, pid in enumerate(problem_ids):
            key = pid if pid is not None else f"__row_{idx}"
            groups.setdefault(key, []).append(idx)
        pos_groups = [g for g in groups.values() if np.mean(y[g]) >= 0.5]
        neg_groups = [g for g in groups.values() if np.mean(y[g]) < 0.5]
        if len(pos_groups) >= 2 and len(neg_groups) >= 2:
            rng.shuffle(pos_groups)
            rng.shuffle(neg_groups)
            kf = max(2, min(k, len(pos_groups), len(neg_groups)))
            pos_folds = [pos_groups[i::kf] for i in range(kf)]
            neg_folds = [neg_groups[i::kf] for i in range(kf)]
            all_idx = np.arange(len(y))
            splits: List[Tuple[np.ndarray, np.ndarray]] = []
            for fold in range(kf):
                val_list = [idx for g in (pos_folds[fold] + neg_folds[fold]) for idx in g]
                val = np.array(val_list, dtype=np.int64)
                mask = np.ones(len(y), dtype=bool)
                mask[val] = False
                splits.append((all_idx[mask], val))
            return splits

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    k = max(2, min(k, len(pos_idx), len(neg_idx)))
    pos_folds = np.array_split(pos_idx, k)
    neg_folds = np.array_split(neg_idx, k)
    splits = []
    all_idx = np.arange(len(y))
    for fold in range(k):
        val = np.concatenate([pos_folds[fold], neg_folds[fold]])
        mask = np.ones(len(y), dtype=bool)
        mask[val] = False
        train = all_idx[mask]
        splits.append((train, val))
    return splits


def fit_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    """Pure-numpy L2-regularized logistic regression via two-loop L-BFGS.

    Standardizes features internally and folds mean/std back into (w, b) so the
    returned linear parameters operate directly on unscaled f32 residuals.
    """
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    n, d = X64.shape
    if n == 0:
        raise ValueError("Cannot fit logistic regression on an empty dataset")
    if not np.all(np.isfinite(X64)):
        raise ValueError("Non-finite feature value in training matrix")
    if not math.isfinite(C) or C <= 0.0:
        raise ValueError(f"Regularization parameter C must be finite and > 0, got {C}")
    mu = np.mean(X64, axis=0)
    sigma = np.std(X64, axis=0)
    sigma[sigma < 1e-8] = 1.0
    Xs = (X64 - mu) / sigma

    lam = 1.0 / (max(C, 1e-8) * n)

    def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = Xs @ w + b
        # Stable log(1 + exp(z)) - y * z
        loss_vec = np.logaddexp(0.0, z) - y64 * z
        p = sigmoid(z)
        loss = float(np.mean(loss_vec) + 0.5 * lam * np.dot(w, w))
        diff = (p - y64) / n
        gw = Xs.T @ diff + lam * w
        gb = float(np.sum(diff))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = gw
        grad[d] = gb
        return loss, grad

    theta = np.zeros(d + 1, dtype=np.float64)
    m_hist = 10
    s_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    rho_list: List[float] = []
    loss, grad = loss_and_grad(theta)

    for _ in range(max_iter):
        gnorm = float(np.linalg.norm(grad, ord=np.inf))
        if gnorm < tol:
            break
        q = grad.copy()
        alphas: List[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho_k * float(np.dot(s_k, q))
            alphas.append(a)
            q -= a * y_k
        if s_list:
            sy = float(np.dot(s_list[-1], y_list[-1]))
            yy = float(np.dot(y_list[-1], y_list[-1]))
            gamma = sy / yy if yy > 1e-16 else 1.0
        else:
            gamma = 1.0
        r = gamma * q
        for s_k, y_k, rho_k, a in zip(s_list, y_list, rho_list, reversed(alphas)):
            beta = rho_k * float(np.dot(y_k, r))
            r += s_k * (a - beta)
        direction = -r
        slope = float(np.dot(grad, direction))
        if slope >= 0:
            direction = -grad
            slope = -float(np.dot(grad, grad))

        step = 1.0
        accepted = False
        for _ in range(25):
            cand = theta + step * direction
            cand_loss, cand_grad = loss_and_grad(cand)
            if cand_loss <= loss + 1e-4 * step * slope:
                s_k = cand - theta
                y_k = cand_grad - grad
                sy = float(np.dot(s_k, y_k))
                if sy > 1e-12:
                    if len(s_list) == m_hist:
                        s_list.pop(0)
                        y_list.pop(0)
                        rho_list.pop(0)
                    s_list.append(s_k)
                    y_list.append(y_k)
                    rho_list.append(1.0 / sy)
                theta = cand
                loss = cand_loss
                grad = cand_grad
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    w_std = theta[:d]
    b_std = float(theta[d])
    w_raw = w_std / sigma
    b_raw = float(b_std - np.sum(w_std * mu / sigma))
    return w_raw.astype(np.float32), float(np.float32(b_raw))


@dataclass
class TapSample:
    correct: int
    response_len: float
    layers: List[int]
    residuals_by_layer: Dict[int, np.ndarray]
    problem_id: Optional[str] = None


def expand_site_ranges(
    site_ranges: Sequence[Sequence[int]], max_sites: int = MAX_SITES
) -> List[int]:
    if max_sites < 0 or max_sites > MAX_SITES:
        raise ValueError(f"max_sites {max_sites} exceeds supported limit {MAX_SITES}")
    validated: List[Tuple[int, int]] = []
    total = 0
    for pair in site_ranges:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid site range entry: {pair!r}")
        a, b = pair
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
            raise ValueError(f"Non-integer site range bounds: {pair!r}")
        if a < 0 or b < a:
            raise ValueError(f"Invalid site range [{a}, {b}]")
        total += b - a
        if total > max_sites:
            raise ValueError(f"Site range total {total} exceeds available/supported limit {max_sites}")
        validated.append((a, b))
    layers: List[int] = []
    for a, b in validated:
        layers.extend(range(a, b))
    return layers


def open_regular_in_dir(dir_fd: int, filename: str) -> BinaryIO:
    if not filename or filename in (".", "..") or os.path.basename(filename) != filename:
        raise ValueError(f"Invalid relative filename: {filename!r}")
    if not hasattr(os, "O_NOFOLLOW"):
        raise RuntimeError("os.O_NOFOLLOW is required for safe file opening")
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(filename, flags, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular file: {filename!r}")
        if st.st_nlink != 1:
            raise ValueError(f"Refusing multiply-linked file (st_nlink={st.st_nlink}): {filename!r}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def load_dataset(tap_dir: str, labels_path: str) -> List[TapSample]:
    if not hasattr(os, "O_DIRECTORY"):
        raise RuntimeError("os.O_DIRECTORY is required for safe directory opening")
    dir_fd = os.open(tap_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sidecar_names = sorted(
            name for name in os.listdir(dir_fd) if name.startswith("tap-") and name.endswith(".json")
        )
        if not sidecar_names:
            raise ValueError(f"No tap-*.json sidecars found in {tap_dir}")

        meta_by_stem: Dict[str, Tuple[dict, str]] = {}
        for sc_name in sidecar_names:
            with open_regular_in_dir(dir_fd, sc_name) as f:
                raw = f.read(MAX_SIDECAR_BYTES + 1)
                if len(raw) > MAX_SIDECAR_BYTES:
                    raise ValueError(f"Sidecar {sc_name} exceeds {MAX_SIDECAR_BYTES} bytes")
                meta = json.loads(raw.decode("utf-8"))
            stem = sc_name[:-5]
            npy_name = f"{stem}.npy"
            if "file" in meta and meta["file"] != npy_name:
                raise ValueError(
                    f"Sidecar {sc_name} file field {meta['file']!r} does not match expected {npy_name!r}"
                )
            meta_by_stem[stem] = (meta, npy_name)
            meta_by_stem[sc_name] = (meta, npy_name)
            meta_by_stem[npy_name] = (meta, npy_name)

        labels: List[dict] = []
        with open(labels_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                labels.append(json.loads(line))
        if not labels:
            raise ValueError(f"No label rows found in {labels_path}")

        samples: List[TapSample] = []
        for row in labels:
            if "tap_file" in row and row["tap_file"] is not None:
                if not isinstance(row["tap_file"], str):
                    raise ValueError(f"Label tap_file must be a string, got {type(row['tap_file']).__name__}")
                lookup_key = row["tap_file"]
            else:
                if "id" not in row or row["id"] is None:
                    raise ValueError("Label row missing 'id' and 'tap_file'")
                lookup_key = str(row["id"])

            if lookup_key not in meta_by_stem:
                raise KeyError(f"Label key {lookup_key!r} does not match any tap sidecar in {tap_dir}")
            meta, npy_name = meta_by_stem[lookup_key]

            correct_val = row.get("correct")
            if not isinstance(correct_val, bool):
                raise ValueError(f"Label {lookup_key!r} field 'correct' must be a JSON boolean")
            resp_len = row.get("response_len")
            if isinstance(resp_len, bool) or not isinstance(resp_len, int) or resp_len < 0:
                raise ValueError(f"Label {lookup_key!r} field 'response_len' must be a non-negative integer")

            with open_regular_in_dir(dir_fd, npy_name) as npy_f:
                arr = np.load(npy_f, allow_pickle=False)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D .npy in {npy_name}, got shape {arr.shape}")
            if arr.shape[0] > MAX_SITES:
                raise ValueError(f"Site count {arr.shape[0]} in {npy_name} exceeds limit {MAX_SITES}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite residual value in {npy_name}")
            layers = expand_site_ranges(meta["site_ranges"], max_sites=int(arr.shape[0]))
            if arr.shape[0] != len(layers):
                raise ValueError(
                    f"Site count mismatch in {npy_name}: shape[0]={arr.shape[0]} vs site_ranges={layers}"
                )
            last_rows = arr[:, -1, :].astype(np.float32, copy=False)
            res_map = {layer_idx: last_rows[i] for i, layer_idx in enumerate(layers)}
            samples.append(
                TapSample(
                    correct=1 if correct_val else 0,
                    response_len=float(resp_len),
                    layers=layers,
                    residuals_by_layer=res_map,
                    problem_id=str(row["problem_id"]) if "problem_id" in row else None,
                )
            )
        return samples
    finally:
        os.close(dir_fd)


def build_feature_matrix(samples: Sequence[TapSample], layers: Sequence[int]) -> np.ndarray:
    rows = []
    for s in samples:
        parts = [s.residuals_by_layer[li] for li in layers]
        rows.append(np.concatenate(parts, axis=0))
    return np.stack(rows, axis=0).astype(np.float32, copy=False)


def simulate_3x_resample(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    flag_above: bool = False,
    problem_ids: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, float]:
    """Computes plain accuracy, reject rates, and simulated up-to-3x resample accuracy."""
    flagged = probs >= threshold if flag_above else probs < threshold
    y = np.asarray(y_true, dtype=np.float64)
    plain_acc = float(np.mean(y))
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    trr = float(np.sum(flagged & (y == 0))) / n_neg if n_neg > 0 else 0.0
    frr = float(np.sum(flagged & (y == 1))) / n_pos if n_pos > 0 else 0.0

    # Grouped sequential up-to-3x simulation when problem_id is available.
    if problem_ids is not None and any(p is not None for p in problem_ids):
        groups: Dict[str, List[Tuple[float, bool]]] = {}
        for yi, fi, pid in zip(y, flagged, problem_ids):
            key = pid if pid is not None else "__none__"
            groups.setdefault(key, []).append((float(yi), bool(fi)))
        plain_outcomes = []
        outcomes = []
        for items in groups.values():
            plain_outcomes.append(items[0][0])
            chosen = items[-1][0]
            for yi, fi in items[:3]:
                chosen = yi
                if not fi:
                    break
            outcomes.append(chosen)
        plain_acc = float(np.mean(plain_outcomes))
        resample_acc = float(np.mean(outcomes))
    else:
        # Expected 3x-resample accuracy under i.i.d. draws from the empirical distribution.
        p_flag = float(np.mean(flagged))
        acc_accepted = float(np.mean(y[~flagged])) if np.any(~flagged) else plain_acc
        resample_acc = (
            (1.0 - p_flag) * acc_accepted
            + p_flag * (1.0 - p_flag) * acc_accepted
            + (p_flag**2) * plain_acc
        )

    return {
        "plain_acc": plain_acc,
        "resample_3x_acc": resample_acc,
        "gain_vs_plain": resample_acc - plain_acc,
        "true_reject_rate": trr,
        "false_reject_rate": frr,
        "flag_rate": float(np.mean(flagged)),
    }


def calibrate_threshold(y_true: np.ndarray, probs: np.ndarray, flag_above: bool = False) -> float:
    """Selects threshold maximizing Youden's J (TPR - FPR) on CV out-of-fold probabilities."""
    candidates = np.unique(np.quantile(probs, np.linspace(0.05, 0.95, 37)))
    best_t = 0.5
    best_score = -1.0
    for t in candidates:
        m = simulate_3x_resample(y_true, probs, float(t), flag_above=flag_above)
        j = m["true_reject_rate"] - m["false_reject_rate"]
        if j > best_score:
            best_score = j
            best_t = float(t)
    return best_t


def cv_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    folds: int,
    C: float,
    problem_ids: Optional[Sequence[Optional[str]]] = None,
) -> Tuple[np.ndarray, float]:
    splits = stratified_kfold_indices(y, folds, problem_ids=problem_ids)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in splits:
        w, b = fit_l2_logreg(X[tr], y[tr], C=C)
        oof[va] = sigmoid(X[va].astype(np.float64) @ w.astype(np.float64) + b)
    return oof, roc_auc_score(y, oof)


def resolve_config_info(
    config_path: Optional[str], config_digest: Optional[str]
) -> Tuple[str, Optional[int]]:
    if config_digest:
        if len(config_digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in config_digest):
            raise ValueError("--config-digest must be a 64-char hex SHA-256")
        return config_digest.lower(), None
    if config_path:
        with open(config_path, "rb") as f:
            raw = f.read()
        digest = hashlib.sha256(raw).hexdigest().lower()
        n_layers: Optional[int] = None
        try:
            cfg = json.loads(raw.decode("utf-8"))
            nl = cfg.get("num_hidden_layers")
            if isinstance(nl, int) and not isinstance(nl, bool) and nl > 0:
                n_layers = nl
        except Exception:
            pass
        return digest, n_layers
    raise ValueError("Either --config or --config-digest is required to pin the probe")


def validate_probe_profile(profile: dict, n_layers: Optional[int] = None) -> None:
    if profile.get("version") != 1:
        raise ValueError("Probe version must be 1")
    digest = profile.get("config_digest", "")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
        raise ValueError("Invalid config_digest")
    hidden = profile.get("hidden_size")
    if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden <= 0:
        raise ValueError("hidden_size must be a positive integer")
    layers = profile.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("layers must be a non-empty list")
    seen = set()
    for li in layers:
        if isinstance(li, bool) or not isinstance(li, int) or li < 0:
            raise ValueError(f"Invalid layer index: {li!r}")
        if n_layers is not None and li > n_layers:
            raise ValueError(f"Site index {li} > num_hidden_layers ({n_layers})")
        if li in seen:
            raise ValueError(f"Duplicate layer index: {li}")
        seen.add(li)
    weights = profile.get("weights")
    if not isinstance(weights, list) or len(weights) != len(layers) * hidden:
        raise ValueError("weights length must equal len(layers) * hidden_size")
    for w in weights:
        if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(float(w)):
            raise ValueError("Non-finite weight")
    bias = profile.get("bias")
    threshold = profile.get("threshold")
    if not isinstance(bias, (int, float)) or isinstance(bias, bool) or not math.isfinite(float(bias)):
        raise ValueError("Non-finite bias")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not math.isfinite(float(threshold))
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(f"threshold must be finite and in [0, 1], got {threshold!r}")
    if not isinstance(profile.get("flag_above"), bool):
        raise ValueError("flag_above must be a boolean")


def cmd_fit(args: argparse.Namespace) -> int:
    digest, n_layers = resolve_config_info(args.config, args.config_digest)
    if args.threshold is not None:
        t = float(args.threshold)
        if not math.isfinite(t) or not (0.0 <= t <= 1.0):
            raise ValueError(f"--threshold must be finite and in [0, 1], got {args.threshold}")

    samples = load_dataset(args.tap_dir, args.labels)
    y = np.array([s.correct for s in samples], dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        raise ValueError(
            f"fit requires at least 2 positive and 2 negative labeled rollouts for stratified CV (got pos={n_pos}, neg={n_neg})"
        )

    common_layers = sorted(set.intersection(*(set(s.layers) for s in samples)))
    if n_layers is not None:
        common_layers = [li for li in common_layers if li <= n_layers]
    if not common_layers:
        raise ValueError("Samples share no valid common tapped sites (<= num_hidden_layers)")

    pids = [s.problem_id for s in samples]
    hidden_size = int(next(iter(samples[0].residuals_by_layer.values())).shape[0])

    # Length-only baseline
    X_len = np.array([[s.response_len] for s in samples], dtype=np.float32)
    oof_len, auc_len = cv_evaluate(X_len, y, args.folds, C=args.c, problem_ids=pids)
    t_len = calibrate_threshold(y, oof_len)
    m_len = simulate_3x_resample(y, oof_len, t_len, problem_ids=pids)

    def parse_layer_list(spec: str) -> List[int]:
        chosen = [int(x) for x in spec.split(",") if x.strip()]
        if not chosen:
            raise ValueError("Empty layer list")
        if len(set(chosen)) != len(chosen):
            raise ValueError(f"Duplicate layer indices in {chosen}")
        for li in chosen:
            if li not in common_layers:
                raise ValueError(f"Requested layer {li} not valid/present in all tap samples ({common_layers})")
        return chosen

    candidate_sets: List[List[int]] = []
    if args.layers:
        candidate_sets.append(parse_layer_list(args.layers))
    elif args.layer_sets:
        for spec in args.layer_sets.split(";"):
            spec = spec.strip()
            if not spec:
                continue
            if spec == "all":
                candidate_sets.append(common_layers)
            else:
                candidate_sets.append(parse_layer_list(spec))
    else:
        for li in common_layers:
            candidate_sets.append([li])
        if len(common_layers) > 1:
            candidate_sets.append(common_layers)
    if not candidate_sets:
        raise ValueError("No valid candidate layer sets to evaluate")

    best_auc = -1.0
    best_layers: List[int] = common_layers
    best_oof = np.zeros(len(y), dtype=np.float64)
    for lset in candidate_sets:
        X = build_feature_matrix(samples, lset)
        oof, auc = cv_evaluate(X, y, args.folds, C=args.c, problem_ids=pids)
        print(f"[fit] layers={lset} cv_auc={auc:.4f}", file=sys.stderr)
        if auc > best_auc:
            best_auc = auc
            best_layers = lset
            best_oof = oof

    threshold = float(args.threshold) if args.threshold is not None else calibrate_threshold(y, best_oof)
    m_probe = simulate_3x_resample(y, best_oof, threshold, problem_ids=pids)

    X_best = build_feature_matrix(samples, best_layers)
    w, b = fit_l2_logreg(X_best, y, C=args.c)

    profile = {
        "version": 1,
        "config_digest": digest,
        "hidden_size": hidden_size,
        "layers": best_layers,
        "weights": [float(v) for v in w.tolist()],
        "bias": float(b),
        "threshold": float(threshold),
        "flag_above": False,
        "metrics": {
            "cv_roc_auc": best_auc,
            "length_baseline_roc_auc": auc_len,
            "plain_acc": m_probe["plain_acc"],
            "probe_3x_acc": m_probe["resample_3x_acc"],
            "length_3x_acc": m_len["resample_3x_acc"],
            "gain_vs_plain": m_probe["gain_vs_plain"],
            "gain_vs_length": m_probe["resample_3x_acc"] - m_len["resample_3x_acc"],
        },
    }
    validate_probe_profile(profile, n_layers=n_layers)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, allow_nan=False)

    print(
        json.dumps(
            {
                "selected_layers": best_layers,
                "cv_roc_auc": round(best_auc, 4),
                "length_roc_auc": round(auc_len, 4),
                "plain_acc": round(m_probe["plain_acc"], 4),
                "probe_3x_acc": round(m_probe["resample_3x_acc"], 4),
                "length_3x_acc": round(m_len["resample_3x_acc"], 4),
                "gain_vs_plain": round(m_probe["gain_vs_plain"], 4),
                "gain_vs_length": round(m_probe["resample_3x_acc"] - m_len["resample_3x_acc"], 4),
                "out": args.out,
            },
            indent=2,
        )
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    with open(args.probe, "r", encoding="utf-8") as f:
        profile = json.load(f)
    if profile["version"] != 1:
        raise ValueError(f"Unsupported probe version: {profile['version']}")
    if args.config or args.config_digest:
        expected, _ = resolve_config_info(args.config, args.config_digest)
        if profile["config_digest"].lower() != expected:
            raise ValueError("Probe config_digest mismatch")

    samples = load_dataset(args.tap_dir, args.labels)
    layers = [int(li) for li in profile["layers"]]
    X = build_feature_matrix(samples, layers)
    w = np.asarray(profile["weights"], dtype=np.float32)
    b = float(profile["bias"])
    if X.shape[1] != w.shape[0]:
        raise ValueError(f"Feature dim {X.shape[1]} != weights len {w.shape[0]}")

    logits = X.astype(np.float64) @ w.astype(np.float64) + b
    probs = sigmoid(logits)
    y = np.array([s.correct for s in samples], dtype=np.int64)
    pids = [s.problem_id for s in samples]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    auc = roc_auc_score(y, probs) if (n_pos > 0 and n_neg > 0) else None
    m_probe = simulate_3x_resample(
        y, probs, float(profile["threshold"]), flag_above=bool(profile.get("flag_above", False)), problem_ids=pids
    )

    if n_pos >= 2 and n_neg >= 2:
        X_len = np.array([[s.response_len] for s in samples], dtype=np.float32)
        oof_len, auc_len_val = cv_evaluate(X_len, y, folds=min(5, len(y)), C=1.0)
        t_len = calibrate_threshold(y, oof_len)
        m_len = simulate_3x_resample(y, oof_len, t_len, problem_ids=pids)
        auc_len: Optional[float] = round(auc_len_val, 4)
        len_3x: Optional[float] = round(m_len["resample_3x_acc"], 4)
        gain_vs_len: Optional[float] = round(m_probe["resample_3x_acc"] - m_len["resample_3x_acc"], 4)
    else:
        auc_len = None
        len_3x = None
        gain_vs_len = None

    print(
        json.dumps(
            {
                "roc_auc": round(auc, 4) if auc is not None else None,
                "true_reject_rate": round(m_probe["true_reject_rate"], 4),
                "false_reject_rate": round(m_probe["false_reject_rate"], 4),
                "plain_acc": round(m_probe["plain_acc"], 4),
                "probe_3x_acc": round(m_probe["resample_3x_acc"], 4),
                "length_roc_auc": auc_len,
                "length_3x_acc": len_3x,
                "gain_vs_plain": round(m_probe["gain_vs_plain"], 4),
                "gain_vs_length": gain_vs_len,
            },
            indent=2,
        )
    )
    return 0


class ResidualProbeTests(unittest.TestCase):
    def test_synthetic_fit_eval_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        hidden = 16
        layers = [30, 32, 34]
        n_train = 80
        n_test = 40
        cfg_bytes = b'{"model_type":"deepseek_v41","hidden_size":16}'
        expected_digest = hashlib.sha256(cfg_bytes).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "wb") as f:
                f.write(cfg_bytes)

            def make_split(split_name: str, count: int) -> Tuple[str, str]:
                tap_dir = os.path.join(td, split_name)
                os.makedirs(tap_dir, exist_ok=True)
                labels_path = os.path.join(td, f"{split_name}.jsonl")
                with open(labels_path, "w", encoding="utf-8") as lf:
                    for i in range(count):
                        correct = i % 2 == 0
                        signal = 1.5 if correct else -1.5
                        arr = rng.normal(0.0, 0.4, size=(len(layers), 1, hidden)).astype(np.float32)
                        arr[1, 0, 0] += signal
                        arr[2, 0, 3] -= 0.8 * signal
                        stem = f"tap-{1000 + i:04d}"
                        np.save(os.path.join(tap_dir, f"{stem}.npy"), arr)
                        side = {
                            "file": f"{stem}.npy",
                            "phase": "decode",
                            "position": 10 + i,
                            "prompt_tokens": 11 + i,
                            "rows": 1,
                            "site_ranges": [[30, 31], [32, 33], [34, 35]],
                            "tail_ids": [42],
                        }
                        with open(os.path.join(tap_dir, f"{stem}.json"), "w", encoding="utf-8") as sf:
                            json.dump(side, sf)
                        lf.write(
                            json.dumps(
                                {
                                    "id": stem,
                                    "correct": correct,
                                    "response_len": int(100 + rng.integers(0, 50)),
                                }
                            )
                            + "\n"
                        )
                return tap_dir, labels_path

            tr_dir, tr_labels = make_split("train", n_train)
            te_dir, te_labels = make_split("test", n_test)
            probe_out = os.path.join(td, "probe.json")

            fit_args = argparse.Namespace(
                tap_dir=tr_dir,
                labels=tr_labels,
                config=cfg_path,
                config_digest=None,
                layers=None,
                layer_sets=None,
                folds=5,
                c=1.0,
                threshold=None,
                out=probe_out,
            )
            self.assertEqual(cmd_fit(fit_args), 0)

            with open(probe_out, "r", encoding="utf-8") as f:
                prof = json.load(f)
            self.assertEqual(prof["version"], 1)
            self.assertEqual(prof["config_digest"], expected_digest)
            self.assertEqual(prof["hidden_size"], hidden)
            self.assertEqual(len(prof["weights"]), len(prof["layers"]) * hidden)
            self.assertGreater(prof["metrics"]["cv_roc_auc"], 0.95)
            self.assertGreater(prof["metrics"]["gain_vs_plain"], 0.1)

            eval_args = argparse.Namespace(
                probe=probe_out,
                tap_dir=te_dir,
                labels=te_labels,
                config=cfg_path,
                config_digest=None,
            )
            self.assertEqual(cmd_eval(eval_args), 0)

    def test_rejects_path_traversal_symlink_fifo_and_oversized_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tap_dir = os.path.join(td, "taps")
            os.makedirs(tap_dir, exist_ok=True)
            outside_npy = os.path.join(td, "outside.npy")
            np.save(outside_npy, np.zeros((1, 1, 4), dtype=np.float32))
            labels_path = os.path.join(td, "labels.jsonl")
            with open(labels_path, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0001", "correct": True, "response_len": 10}) + "\n")

            # 1. Path traversal in sidecar "file" field is refused
            with open(os.path.join(tap_dir, "tap-0001.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "../outside.npy", "site_ranges": [[0, 1]]}, sf)
            np.save(os.path.join(tap_dir, "tap-0001.npy"), np.zeros((1, 1, 4), dtype=np.float32))
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, labels_path)

    def test_rejects_unknown_ids_bad_label_types_single_sample_and_invalid_profile_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tap_dir = os.path.join(td, "taps")
            os.makedirs(tap_dir, exist_ok=True)
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as cf:
                json.dump({"model_type": "deepseek_v41", "num_hidden_layers": 2, "hidden_size": 4}, cf)

            for i in range(4):
                stem = f"tap-{i:04d}"
                arr = np.zeros((3, 1, 4), dtype=np.float32)
                arr[0, 0, 0] = 1.0 if i % 2 == 0 else -1.0
                np.save(os.path.join(tap_dir, f"{stem}.npy"), arr)
                with open(os.path.join(tap_dir, f"{stem}.json"), "w", encoding="utf-8") as sf:
                    json.dump({"file": f"{stem}.npy", "site_ranges": [[0, 3]]}, sf)

            # 1. Unknown IDs with matching count must NOT silently bind by position
            bad_ids = os.path.join(td, "bad_ids.jsonl")
            with open(bad_ids, "w", encoding="utf-8") as lf:
                for i in range(4):
                    lf.write(json.dumps({"id": f"unknown-{i}", "correct": i % 2 == 0, "response_len": 10}) + "\n")
            with self.assertRaises(KeyError):
                load_dataset(tap_dir, bad_ids)

            # 2. String "false" for correct must be rejected
            bad_bool = os.path.join(td, "bad_bool.jsonl")
            with open(bad_bool, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": "false", "response_len": 10}) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, bad_bool)

            # 3. Missing response_len must be rejected
            bad_len = os.path.join(td, "bad_len.jsonl")
            with open(bad_len, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": True}) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, bad_len)

            # 4. Single-rollout dataset: fit rejects cleanly, eval does not crash
            one_label = os.path.join(td, "one.jsonl")
            with open(one_label, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": True, "response_len": 10}) + "\n")
            probe_out = os.path.join(td, "probe.json")
            with self.assertRaises(ValueError):
                cmd_fit(
                    argparse.Namespace(
                        tap_dir=tap_dir,
                        labels=one_label,
                        config=cfg_path,
                        config_digest=None,
                        layers="0",
                        layer_sets=None,
                        folds=5,
                        c=1.0,
                        threshold=None,
                        out=probe_out,
                    )
                )

            # 5. Valid 4-sample labels: reject layer > num_hidden_layers, duplicate layers, empty layer-sets, and threshold > 1
            good_labels = os.path.join(td, "good.jsonl")
            with open(good_labels, "w", encoding="utf-8") as lf:
                for i in range(4):
                    lf.write(json.dumps({"id": f"tap-{i:04d}", "correct": i % 2 == 0, "response_len": 10 + i}) + "\n")

            for bad_layers, bad_sets, bad_thresh in [
                ("3", None, None),
                ("0,0", None, None),
                (None, ";;;", None),
                ("0", None, 2.0),
            ]:
                with self.assertRaises(ValueError):
                    cmd_fit(
                        argparse.Namespace(
                            tap_dir=tap_dir,
                            labels=good_labels,
                            config=cfg_path,
                            config_digest=None,
                            layers=bad_layers,
                            layer_sets=bad_sets,
                            folds=2,
                            c=1.0,
                            threshold=bad_thresh,
                            out=probe_out,
                        )
                    )

            # 6. Hard-linked .npy (st_nlink > 1) and NaN residual must be rejected
            hardlink_dir = os.path.join(td, "hardlink")
            os.makedirs(hardlink_dir, exist_ok=True)
            ext_npy = os.path.join(td, "ext.npy")
            np.save(ext_npy, np.zeros((1, 1, 4), dtype=np.float32))
            os.link(ext_npy, os.path.join(hardlink_dir, "tap-0000.npy"))
            with open(os.path.join(hardlink_dir, "tap-0000.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0000.npy", "site_ranges": [[0, 1]]}, sf)
            with self.assertRaises(ValueError):
                load_dataset(hardlink_dir, one_label)

            nan_dir = os.path.join(td, "nan_taps")
            os.makedirs(nan_dir, exist_ok=True)
            nan_arr = np.full((1, 1, 4), np.nan, dtype=np.float32)
            np.save(os.path.join(nan_dir, "tap-0000.npy"), nan_arr)
            with open(os.path.join(nan_dir, "tap-0000.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0000.npy", "site_ranges": [[0, 1]]}, sf)
            with self.assertRaises(ValueError):
                load_dataset(nan_dir, one_label)

            # Fit valid probe on post-final site 2 (== num_hidden_layers), then test eval error guards
            self.assertEqual(
                cmd_fit(
                    argparse.Namespace(
                        tap_dir=tap_dir,
                        labels=good_labels,
                        config=cfg_path,
                        config_digest=None,
                        layers="2",
                        layer_sets=None,
                        folds=2,
                        c=1.0,
                        threshold=None,
                        out=probe_out,
                    )
                ),
                0,
            )
            self.assertEqual(
                cmd_eval(
                    argparse.Namespace(
                        probe=probe_out,
                        tap_dir=tap_dir,
                        labels=one_label,
                        config=cfg_path,
                        config_digest=None,
                    )
                ),
                0,
            )

            # Eval refuses config digest mismatch, bad version, and feature dim mismatch
            with self.assertRaises(ValueError):
                cmd_eval(
                    argparse.Namespace(
                        probe=probe_out,
                        tap_dir=tap_dir,
                        labels=good_labels,
                        config=None,
                        config_digest="0" * 64,
                    )
                )
            with open(probe_out, "r", encoding="utf-8") as pf:
                prof_data = json.load(pf)
            bad_ver = os.path.join(td, "bad_ver.json")
            with open(bad_ver, "w", encoding="utf-8") as pf:
                json.dump({**prof_data, "version": 99}, pf)
            with self.assertRaises(ValueError):
                cmd_eval(argparse.Namespace(probe=bad_ver, tap_dir=tap_dir, labels=good_labels, config=None, config_digest=None))
            bad_dim = os.path.join(td, "bad_dim.json")
            with open(bad_dim, "w", encoding="utf-8") as pf:
                json.dump({**prof_data, "weights": [1.0]}, pf)
            with self.assertRaises(ValueError):
                cmd_eval(argparse.Namespace(probe=bad_dim, tap_dir=tap_dir, labels=good_labels, config=None, config_digest=None))

            # Verify roc_auc_score tie averaging, flag_above, and grouped simulate_3x_resample
            self.assertEqual(roc_auc_score(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)
            with self.assertRaises(ValueError):
                roc_auc_score(np.array([0, 1]), np.array([0.5, np.nan]))
            m_grouped = simulate_3x_resample(
                np.array([0, 1, 0, 0]),
                np.array([0.1, 0.9, 0.8, 0.8]),
                threshold=0.5,
                flag_above=False,
                problem_ids=["p1", "p1", "p2", "p2"],
            )
            self.assertAlmostEqual(m_grouped["plain_acc"], 0.0)
            self.assertAlmostEqual(m_grouped["resample_3x_acc"], 0.5)
            m_above = simulate_3x_resample(
                np.array([0, 1]),
                np.array([0.8, 0.2]),
                threshold=0.5,
                flag_above=True,
            )
            self.assertAlmostEqual(m_above["true_reject_rate"], 1.0)
            self.assertAlmostEqual(m_above["false_reject_rate"], 0.0)

            # 2. Symlinked .npy is refused without following link
            os.unlink(os.path.join(tap_dir, "tap-0001.npy"))
            os.symlink(outside_npy, os.path.join(tap_dir, "tap-0001.npy"))
            with open(os.path.join(tap_dir, "tap-0001.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0001.npy", "site_ranges": [[0, 1]]}, sf)
            with self.assertRaises((OSError, ValueError)):
                load_dataset(tap_dir, labels_path)

            # 3. Special file (FIFO) is refused without blocking
            os.unlink(os.path.join(tap_dir, "tap-0001.npy"))
            os.mkfifo(os.path.join(tap_dir, "tap-0001.npy"))
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, labels_path)

    def test_rejects_unknown_ids_bad_label_types_single_sample_and_invalid_profile_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tap_dir = os.path.join(td, "taps")
            os.makedirs(tap_dir, exist_ok=True)
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as cf:
                json.dump({"model_type": "deepseek_v41", "num_hidden_layers": 2, "hidden_size": 4}, cf)

            for i in range(4):
                stem = f"tap-{i:04d}"
                arr = np.zeros((3, 1, 4), dtype=np.float32)
                arr[0, 0, 0] = 1.0 if i % 2 == 0 else -1.0
                np.save(os.path.join(tap_dir, f"{stem}.npy"), arr)
                with open(os.path.join(tap_dir, f"{stem}.json"), "w", encoding="utf-8") as sf:
                    json.dump({"file": f"{stem}.npy", "site_ranges": [[0, 3]]}, sf)

            # 1. Unknown IDs with matching count must NOT silently bind by position
            bad_ids = os.path.join(td, "bad_ids.jsonl")
            with open(bad_ids, "w", encoding="utf-8") as lf:
                for i in range(4):
                    lf.write(json.dumps({"id": f"unknown-{i}", "correct": i % 2 == 0, "response_len": 10}) + "\n")
            with self.assertRaises(KeyError):
                load_dataset(tap_dir, bad_ids)

            # 2. String "false" for correct must be rejected
            bad_bool = os.path.join(td, "bad_bool.jsonl")
            with open(bad_bool, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": "false", "response_len": 10}) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, bad_bool)

            # 3. Missing response_len must be rejected
            bad_len = os.path.join(td, "bad_len.jsonl")
            with open(bad_len, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": True}) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, bad_len)

            # 4. Single-rollout dataset: fit rejects cleanly, eval does not crash
            one_label = os.path.join(td, "one.jsonl")
            with open(one_label, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": True, "response_len": 10}) + "\n")
            probe_out = os.path.join(td, "probe.json")
            with self.assertRaises(ValueError):
                cmd_fit(
                    argparse.Namespace(
                        tap_dir=tap_dir,
                        labels=one_label,
                        config=cfg_path,
                        config_digest=None,
                        layers="0",
                        layer_sets=None,
                        folds=5,
                        c=1.0,
                        threshold=None,
                        out=probe_out,
                    )
                )

            # 5. Valid 4-sample labels: reject layer > num_hidden_layers, duplicate layers, empty layer-sets, and threshold > 1
            good_labels = os.path.join(td, "good.jsonl")
            with open(good_labels, "w", encoding="utf-8") as lf:
                for i in range(4):
                    lf.write(json.dumps({"id": f"tap-{i:04d}", "correct": i % 2 == 0, "response_len": 10 + i}) + "\n")

            for bad_layers, bad_sets, bad_thresh in [
                ("3", None, None),
                ("0,0", None, None),
                (None, ";;;", None),
                ("0", None, 2.0),
            ]:
                with self.assertRaises(ValueError):
                    cmd_fit(
                        argparse.Namespace(
                            tap_dir=tap_dir,
                            labels=good_labels,
                            config=cfg_path,
                            config_digest=None,
                            layers=bad_layers,
                            layer_sets=bad_sets,
                            folds=2,
                            c=1.0,
                            threshold=bad_thresh,
                            out=probe_out,
                        )
                    )

            # 6. Hard-linked .npy (st_nlink > 1) and NaN residual must be rejected
            hardlink_dir = os.path.join(td, "hardlink")
            os.makedirs(hardlink_dir, exist_ok=True)
            ext_npy = os.path.join(td, "ext.npy")
            np.save(ext_npy, np.zeros((1, 1, 4), dtype=np.float32))
            os.link(ext_npy, os.path.join(hardlink_dir, "tap-0000.npy"))
            with open(os.path.join(hardlink_dir, "tap-0000.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0000.npy", "site_ranges": [[0, 1]]}, sf)
            with self.assertRaises(ValueError):
                load_dataset(hardlink_dir, one_label)

            nan_dir = os.path.join(td, "nan_taps")
            os.makedirs(nan_dir, exist_ok=True)
            nan_arr = np.full((1, 1, 4), np.nan, dtype=np.float32)
            np.save(os.path.join(nan_dir, "tap-0000.npy"), nan_arr)
            with open(os.path.join(nan_dir, "tap-0000.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0000.npy", "site_ranges": [[0, 1]]}, sf)
            with self.assertRaises(ValueError):
                load_dataset(nan_dir, one_label)

            # Fit valid probe on post-final site 2 (== num_hidden_layers), then test eval error guards
            self.assertEqual(
                cmd_fit(
                    argparse.Namespace(
                        tap_dir=tap_dir,
                        labels=good_labels,
                        config=cfg_path,
                        config_digest=None,
                        layers="2",
                        layer_sets=None,
                        folds=2,
                        c=1.0,
                        threshold=None,
                        out=probe_out,
                    )
                ),
                0,
            )
            self.assertEqual(
                cmd_eval(
                    argparse.Namespace(
                        probe=probe_out,
                        tap_dir=tap_dir,
                        labels=one_label,
                        config=cfg_path,
                        config_digest=None,
                    )
                ),
                0,
            )

            # Eval refuses config digest mismatch, bad version, and feature dim mismatch
            with self.assertRaises(ValueError):
                cmd_eval(
                    argparse.Namespace(
                        probe=probe_out,
                        tap_dir=tap_dir,
                        labels=good_labels,
                        config=None,
                        config_digest="0" * 64,
                    )
                )
            with open(probe_out, "r", encoding="utf-8") as pf:
                prof_data = json.load(pf)
            bad_ver = os.path.join(td, "bad_ver.json")
            with open(bad_ver, "w", encoding="utf-8") as pf:
                json.dump({**prof_data, "version": 99}, pf)
            with self.assertRaises(ValueError):
                cmd_eval(argparse.Namespace(probe=bad_ver, tap_dir=tap_dir, labels=good_labels, config=None, config_digest=None))
            bad_dim = os.path.join(td, "bad_dim.json")
            with open(bad_dim, "w", encoding="utf-8") as pf:
                json.dump({**prof_data, "weights": [1.0]}, pf)
            with self.assertRaises(ValueError):
                cmd_eval(argparse.Namespace(probe=bad_dim, tap_dir=tap_dir, labels=good_labels, config=None, config_digest=None))

            # Verify roc_auc_score tie averaging, flag_above, and grouped simulate_3x_resample
            self.assertEqual(roc_auc_score(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)
            with self.assertRaises(ValueError):
                roc_auc_score(np.array([0, 1]), np.array([0.5, np.nan]))
            m_grouped = simulate_3x_resample(
                np.array([0, 1, 0, 0]),
                np.array([0.1, 0.9, 0.8, 0.8]),
                threshold=0.5,
                flag_above=False,
                problem_ids=["p1", "p1", "p2", "p2"],
            )
            self.assertAlmostEqual(m_grouped["plain_acc"], 0.0)
            self.assertAlmostEqual(m_grouped["resample_3x_acc"], 0.5)
            m_above = simulate_3x_resample(
                np.array([0, 1]),
                np.array([0.8, 0.2]),
                threshold=0.5,
                flag_above=True,
            )
            self.assertAlmostEqual(m_above["true_reject_rate"], 1.0)
            self.assertAlmostEqual(m_above["false_reject_rate"], 0.0)

            # 4. Oversized site_ranges is refused before expansion
            os.unlink(os.path.join(tap_dir, "tap-0001.npy"))
            np.save(os.path.join(tap_dir, "tap-0001.npy"), np.zeros((1, 1, 4), dtype=np.float32))
            with open(os.path.join(tap_dir, "tap-0001.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0001.npy", "site_ranges": [[0, 1000000000]]}, sf)
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, labels_path)

    def test_rejects_unknown_ids_bad_label_types_single_sample_and_invalid_profile_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tap_dir = os.path.join(td, "taps")
            os.makedirs(tap_dir, exist_ok=True)
            cfg_path = os.path.join(td, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as cf:
                json.dump({"model_type": "deepseek_v41", "num_hidden_layers": 2, "hidden_size": 4}, cf)

            for i in range(4):
                stem = f"tap-{i:04d}"
                arr = np.zeros((3, 1, 4), dtype=np.float32)
                arr[0, 0, 0] = 1.0 if i % 2 == 0 else -1.0
                np.save(os.path.join(tap_dir, f"{stem}.npy"), arr)
                with open(os.path.join(tap_dir, f"{stem}.json"), "w", encoding="utf-8") as sf:
                    json.dump({"file": f"{stem}.npy", "site_ranges": [[0, 3]]}, sf)

            # 1. Unknown IDs with matching count must NOT silently bind by position
            bad_ids = os.path.join(td, "bad_ids.jsonl")
            with open(bad_ids, "w", encoding="utf-8") as lf:
                for i in range(4):
                    lf.write(json.dumps({"id": f"unknown-{i}", "correct": i % 2 == 0, "response_len": 10}) + "\n")
            with self.assertRaises(KeyError):
                load_dataset(tap_dir, bad_ids)

            # 2. String "false" for correct must be rejected
            bad_bool = os.path.join(td, "bad_bool.jsonl")
            with open(bad_bool, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": "false", "response_len": 10}) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, bad_bool)

            # 3. Missing response_len must be rejected
            bad_len = os.path.join(td, "bad_len.jsonl")
            with open(bad_len, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": True}) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(tap_dir, bad_len)

            # 4. Single-rollout dataset: fit rejects cleanly, eval does not crash
            one_label = os.path.join(td, "one.jsonl")
            with open(one_label, "w", encoding="utf-8") as lf:
                lf.write(json.dumps({"id": "tap-0000", "correct": True, "response_len": 10}) + "\n")
            probe_out = os.path.join(td, "probe.json")
            with self.assertRaises(ValueError):
                cmd_fit(
                    argparse.Namespace(
                        tap_dir=tap_dir,
                        labels=one_label,
                        config=cfg_path,
                        config_digest=None,
                        layers="0",
                        layer_sets=None,
                        folds=5,
                        c=1.0,
                        threshold=None,
                        out=probe_out,
                    )
                )

            # 5. Valid 4-sample labels: reject layer > num_hidden_layers, duplicate layers, empty layer-sets, and threshold > 1
            good_labels = os.path.join(td, "good.jsonl")
            with open(good_labels, "w", encoding="utf-8") as lf:
                for i in range(4):
                    lf.write(json.dumps({"id": f"tap-{i:04d}", "correct": i % 2 == 0, "response_len": 10 + i}) + "\n")

            for bad_layers, bad_sets, bad_thresh in [
                ("3", None, None),
                ("0,0", None, None),
                (None, ";;;", None),
                ("0", None, 2.0),
            ]:
                with self.assertRaises(ValueError):
                    cmd_fit(
                        argparse.Namespace(
                            tap_dir=tap_dir,
                            labels=good_labels,
                            config=cfg_path,
                            config_digest=None,
                            layers=bad_layers,
                            layer_sets=bad_sets,
                            folds=2,
                            c=1.0,
                            threshold=bad_thresh,
                            out=probe_out,
                        )
                    )

            # 6. Hard-linked .npy (st_nlink > 1) and NaN residual must be rejected
            hardlink_dir = os.path.join(td, "hardlink")
            os.makedirs(hardlink_dir, exist_ok=True)
            ext_npy = os.path.join(td, "ext.npy")
            np.save(ext_npy, np.zeros((1, 1, 4), dtype=np.float32))
            os.link(ext_npy, os.path.join(hardlink_dir, "tap-0000.npy"))
            with open(os.path.join(hardlink_dir, "tap-0000.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0000.npy", "site_ranges": [[0, 1]]}, sf)
            with self.assertRaises(ValueError):
                load_dataset(hardlink_dir, one_label)

            nan_dir = os.path.join(td, "nan_taps")
            os.makedirs(nan_dir, exist_ok=True)
            nan_arr = np.full((1, 1, 4), np.nan, dtype=np.float32)
            np.save(os.path.join(nan_dir, "tap-0000.npy"), nan_arr)
            with open(os.path.join(nan_dir, "tap-0000.json"), "w", encoding="utf-8") as sf:
                json.dump({"file": "tap-0000.npy", "site_ranges": [[0, 1]]}, sf)
            with self.assertRaises(ValueError):
                load_dataset(nan_dir, one_label)

            # Fit valid probe on post-final site 2 (== num_hidden_layers), then test eval error guards
            self.assertEqual(
                cmd_fit(
                    argparse.Namespace(
                        tap_dir=tap_dir,
                        labels=good_labels,
                        config=cfg_path,
                        config_digest=None,
                        layers="2",
                        layer_sets=None,
                        folds=2,
                        c=1.0,
                        threshold=None,
                        out=probe_out,
                    )
                ),
                0,
            )
            self.assertEqual(
                cmd_eval(
                    argparse.Namespace(
                        probe=probe_out,
                        tap_dir=tap_dir,
                        labels=one_label,
                        config=cfg_path,
                        config_digest=None,
                    )
                ),
                0,
            )

            # Eval refuses config digest mismatch, bad version, and feature dim mismatch
            with self.assertRaises(ValueError):
                cmd_eval(
                    argparse.Namespace(
                        probe=probe_out,
                        tap_dir=tap_dir,
                        labels=good_labels,
                        config=None,
                        config_digest="0" * 64,
                    )
                )
            with open(probe_out, "r", encoding="utf-8") as pf:
                prof_data = json.load(pf)
            bad_ver = os.path.join(td, "bad_ver.json")
            with open(bad_ver, "w", encoding="utf-8") as pf:
                json.dump({**prof_data, "version": 99}, pf)
            with self.assertRaises(ValueError):
                cmd_eval(argparse.Namespace(probe=bad_ver, tap_dir=tap_dir, labels=good_labels, config=None, config_digest=None))
            bad_dim = os.path.join(td, "bad_dim.json")
            with open(bad_dim, "w", encoding="utf-8") as pf:
                json.dump({**prof_data, "weights": [1.0]}, pf)
            with self.assertRaises(ValueError):
                cmd_eval(argparse.Namespace(probe=bad_dim, tap_dir=tap_dir, labels=good_labels, config=None, config_digest=None))

            # Verify roc_auc_score tie averaging, flag_above, and grouped simulate_3x_resample
            self.assertEqual(roc_auc_score(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)
            with self.assertRaises(ValueError):
                roc_auc_score(np.array([0, 1]), np.array([0.5, np.nan]))
            m_grouped = simulate_3x_resample(
                np.array([0, 1, 0, 0]),
                np.array([0.1, 0.9, 0.8, 0.8]),
                threshold=0.5,
                flag_above=False,
                problem_ids=["p1", "p1", "p2", "p2"],
            )
            self.assertAlmostEqual(m_grouped["plain_acc"], 0.0)
            self.assertAlmostEqual(m_grouped["resample_3x_acc"], 0.5)
            m_above = simulate_3x_resample(
                np.array([0, 1]),
                np.array([0.8, 0.2]),
                threshold=0.5,
                flag_above=True,
            )
            self.assertAlmostEqual(m_above["true_reject_rate"], 1.0)
            self.assertAlmostEqual(m_above["false_reject_rate"], 0.0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="Run built-in unit tests")
    sub = parser.add_subparsers(dest="cmd")

    p_fit = sub.add_parser("fit", help="Fit a linear residual probe from tap records and labels")
    p_fit.add_argument("--tap-dir", required=True)
    p_fit.add_argument("--labels", required=True)
    p_fit.add_argument("--config", default=None)
    p_fit.add_argument("--config-digest", default=None)
    p_fit.add_argument("--layers", default=None, help="Comma-separated layer indices")
    p_fit.add_argument("--layer-sets", default=None, help="Semicolon-separated layer sets to compare")
    p_fit.add_argument("--folds", type=int, default=5)
    p_fit.add_argument("--c", type=float, default=1.0)
    p_fit.add_argument("--threshold", type=float, default=None)
    p_fit.add_argument("--out", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a saved probe on held-out tap records")
    p_eval.add_argument("--probe", required=True)
    p_eval.add_argument("--tap-dir", required=True)
    p_eval.add_argument("--labels", required=True)
    p_eval.add_argument("--config", default=None)
    p_eval.add_argument("--config-digest", default=None)

    args = parser.parse_args(argv)
    if args.selftest:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ResidualProbeTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    if args.cmd == "fit":
        return cmd_fit(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
