"""Score a supplied spatial split with the paper's primary graph-context witness."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _walk_matrix(edge_index: np.ndarray, n: int) -> sparse.csr_matrix:
    edges = np.asarray(edge_index)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("edge_index must be a (2, E) integer array")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("edge endpoints must index rows of X, starting at zero")
    graph = sparse.csr_matrix((np.ones(edges.shape[1]), edges), shape=(n, n))
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data.fill(1)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    return sparse.diags(inverse) @ graph


def _rbf_map(increments: np.ndarray) -> np.ndarray:
    values = StandardScaler().fit_transform(increments)
    rng = np.random.default_rng(27173)
    sample = values
    if len(values) > 1024:
        sample = values[rng.choice(len(values), 1024, replace=False)]
    distances = pdist(sample, metric="sqeuclidean")
    positive = distances[distances > 0]
    bandwidth = np.sqrt(max(float(np.median(positive)), 1e-12)) if positive.size else 1.0
    weights = rng.normal(scale=1 / bandwidth, size=(values.shape[1], 256))
    phase = rng.uniform(0, 2 * np.pi, size=256)
    return np.sqrt(2 / 256) * np.cos(values @ weights + phase)


def score_split(X: np.ndarray, edge_index: np.ndarray, fold_ids: np.ndarray,
                *, seed: int = 0) -> dict[int, float]:
    """Return one squared train–test discrepancy per fold. Their sum is D_ctx.

    X holds node covariates in the same order as fold_ids and edge endpoints.
    Edges define a simple undirected graph. The seed controls PCA only.
    """
    X = np.asarray(X)
    if X.ndim != 2 or min(X.shape) < 1 or X.dtype.kind not in "fiu" or not np.isfinite(X).all():
        raise ValueError("X must be a nonempty finite real-valued matrix")
    labels = np.asarray(fold_ids)
    if labels.shape != (len(X),) or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("fold_ids must contain one nonnegative integer per node")
    folds = np.unique(labels)
    if len(folds) < 2:
        raise ValueError("at least two nonempty folds are required")

    walk = _walk_matrix(edge_index, len(X))
    features = StandardScaler().fit_transform(X.astype(np.float64, copy=False))
    principal = PCA(n_components=min(4, *features.shape), random_state=seed).fit_transform(features)
    start = StandardScaler().fit_transform(principal)
    first = 0.5 * start + 0.5 * (walk @ start)
    second = 0.5 * first + 0.5 * (walk @ first)
    increments = np.concatenate((first - start, second - first), axis=1)
    # The benchmark standardizes its descriptors before fitting the RFF map.
    embedding = _rbf_map(StandardScaler().fit_transform(increments))

    scores = {}
    for fold in folds:
        held_out = labels == fold
        gap = embedding[held_out].mean(axis=0) - embedding[~held_out].mean(axis=0)
        scores[int(fold)] = float(gap @ gap)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="NPZ with X, edge_index and fold_ids")
    parser.add_argument("--seed", type=int, default=0, help="PCA seed (default: 0)")
    args = parser.parse_args()
    try:
        archive = np.load(args.graph, allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise ValueError("expected an NPZ archive")
        with archive:
            scores = score_split(archive["X"], archive["edge_index"], archive["fold_ids"], seed=args.seed)
    except (OSError, KeyError, ValueError, BadZipFile) as error:
        parser.error(str(error))
    for fold, score in scores.items():
        print(f"Fold {fold}: {score:.12g}")
    print(f"D_ctx = {sum(scores.values()):.12g}")


if __name__ == "__main__":
    main()
