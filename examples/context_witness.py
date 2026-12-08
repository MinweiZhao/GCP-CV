"""Proposition 2: compare raw and one-step graph-context linear MMD on four nodes.

The proof uses an exact scalar linear kernel. The paper's benchmark uses two
propagation steps and a random Fourier approximation to a Gaussian kernel.
This example uses only node covariates, the graph, and a fixed split.
"""

from fractions import Fraction
from statistics import mean


def four_node_example(alpha: Fraction = Fraction(1, 2)) -> tuple[Fraction, Fraction]:
    """Return the raw and one-step context MMD (unsquared) using exact arithmetic."""
    alpha = Fraction(alpha)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    # Nodes 1 and 2 in the paper form the training set; nodes 3 and 4 are held out.
    values = (0, 2, 0, 2)
    # In zero-based indexing the undirected edges are (0, 2), (1, 2), (2, 3).
    neighbors = ((2,), (2,), (0, 1, 3), (2,))
    increments = []
    for value, adjacent in zip(values, neighbors):
        neighbor_mean = Fraction(sum(values[j] for j in adjacent), len(adjacent))
        increments.append(alpha * (neighbor_mean - value))

    # For a scalar linear kernel, MMD is the absolute gap between sample means.
    raw_mmd = Fraction(abs(mean(values[:2]) - mean(values[2:])))
    context_mmd = abs(mean(increments[:2]) - mean(increments[2:]))
    return raw_mmd, context_mmd


if __name__ == "__main__":
    raw, context = four_node_example()
    print("Four-node split (Proposition 2), alpha = 1/2")
    print(f"Raw linear MMD:              {raw}")
    print(f"One-step context linear MMD: {context}")
    print(f"Squared context linear MMD:  {context**2}")
