"""Evaluation utilities; weighted results describe only the eligible frame."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve


def metrics(y, score, threshold, weights=None, minimum_precision=.8, minimum_recall=.8):
    y, score = np.asarray(y), np.asarray(score)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if len(y) != len(score) or len(y) != len(w) or len(np.unique(y)) != 2 or not np.isfinite(score).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Metrics require finite scores, positive weights and both classes')
    precision, recall, _ = precision_recall_curve(y, score, sample_weight=w)
    pred = score >= threshold
    return {'roc_auc': float(roc_auc_score(y, score, sample_weight=w)),
            'average_precision': float(average_precision_score(y, score, sample_weight=w)),
            'brier': float(brier_score_loss(y, score, sample_weight=w)),
            'recall_at_fixed_precision': float(np.max(recall[precision >= minimum_precision])) if (precision >= minimum_precision).any() else None,
            'precision_at_fixed_recall': float(np.max(precision[recall >= minimum_recall])) if (recall >= minimum_recall).any() else None,
            'alert_weight': float(w[pred].sum()), 'total_weight': float(w.sum()),
            'alert_fraction': float(w[pred].sum()/w.sum())}


def block_bootstrap(y, score, threshold, blocks, weights=None, iterations=200, seed=42):
    y, score, blocks = np.asarray(y), np.asarray(score), np.asarray(blocks)
    weights = np.ones(len(y)) if weights is None else np.asarray(weights)
    unique = np.unique(blocks)
    if len(unique) < 2:
        raise ValueError('At least two independent blocks are required')
    # Pre-index blocks once so resampling 200 times does not re-scan 500k rows
    block_indices = [np.flatnonzero(blocks == block) for block in unique]
    rng = np.random.default_rng(seed)
    distributions = {}
    for _ in range(iterations):
        sampled_pos = rng.integers(0, len(block_indices), size=len(block_indices))
        idx = np.concatenate([block_indices[p] for p in sampled_pos])
        if len(np.unique(y[idx])) < 2:
            continue
        for key, value in metrics(y[idx], score[idx], threshold, weights[idx]).items():
            if value is not None:
                distributions.setdefault(key, []).append(value)
    return {key: {'low': float(np.percentile(v, 2.5)), 'high': float(np.percentile(v, 97.5)), 'valid_replicates': len(v), 'requested_replicates': iterations} for key, v in distributions.items()}


def _fast_roc_auc(y, score):
    from scipy.stats import rankdata
    pos = y == 1
    n1 = float(np.sum(pos))
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        raise ValueError('Both classes required')
    ranks = rankdata(score, method='average')
    return (float(np.sum(ranks[pos])) - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)


def paired_auc_bootstrap(y, first, second, blocks, iterations=200, seed=42):
    y, first, second, blocks = map(np.asarray, (y, first, second, blocks))
    unique = np.unique(blocks)
    if len(unique) < 2:
        raise ValueError('At least two blocks required')
    block_indices = [np.flatnonzero(blocks == block) for block in unique]
    rng, deltas = np.random.default_rng(seed), []
    for _ in range(iterations):
        sampled_pos = rng.integers(0, len(block_indices), size=len(block_indices))
        idx = np.concatenate([block_indices[p] for p in sampled_pos])
        if len(np.unique(y[idx])) == 2:
            deltas.append(_fast_roc_auc(y[idx], first[idx]) - _fast_roc_auc(y[idx], second[idx]))
    if not deltas:
        raise ValueError('No valid bootstrap replicates')
    return {'difference': float(_fast_roc_auc(y, first) - _fast_roc_auc(y, second)), 'ci': [float(x) for x in np.percentile(deltas, [2.5, 97.5])], 'valid_replicates': len(deltas)}
