"""Numerically verify that the RBF kernel is a dot product in an
infinite-dimensional feature space.

For 1-D inputs and kernel K(x, y) = exp(-gamma * (x - y)^2), expanding
the square and Taylor-expanding exp(2*gamma*x*y) gives the explicit
feature map

    phi_m(x) = exp(-gamma * x^2) * sqrt((2*gamma)^m / m!) * x^m,   m = 0, 1, 2, ...

so that K(x, y) = sum_m phi_m(x) * phi_m(y) = <phi(x), phi(y)>.

The map has infinitely many coordinates, which is exactly why we never
compute it in practice (the kernel trick). Here we truncate it at M
terms and watch the truncated dot product converge to the true kernel
as M grows. We also cross-check against sklearn's rbf_kernel.

Run:
    python verify_expansion.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel


def truncated_feature_map(x, gamma, m_terms):
    """phi(x) truncated to m_terms coordinates. x: (n,) -> (n, m_terms)."""
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    phi = np.empty((n, m_terms))
    envelope = np.exp(-gamma * x**2)
    # Build sqrt((2g)^m / m!) * x^m iteratively to stay numerically stable.
    term = np.ones(n)  # m = 0 -> sqrt(1) * x^0
    phi[:, 0] = envelope * term
    for m in range(1, m_terms):
        term = term * x * np.sqrt(2.0 * gamma / m)
        phi[:, m] = envelope * term
    return phi


def main():
    gamma = 0.5
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=60)

    # Ground truth kernel matrix, two ways (ours + sklearn's).
    diff = x[:, None] - x[None, :]
    k_true = np.exp(-gamma * diff**2)
    k_sklearn = rbf_kernel(x.reshape(-1, 1), gamma=gamma)
    assert np.allclose(k_true, k_sklearn), "definition mismatch vs sklearn"

    print(f"gamma = {gamma}, {len(x)} random points in [-2, 2]")
    print(f"{'M (terms kept)':>14s} {'max |K_true - phi.phi^T|':>26s}")
    ms = [1, 2, 4, 6, 8, 12, 16, 20, 25, 30]
    errors = []
    for m in ms:
        phi = truncated_feature_map(x, gamma, m)
        err = np.max(np.abs(k_true - phi @ phi.T))
        errors.append(err)
        print(f"{m:14d} {err:26.3e}")

    print("\nThe truncated explicit feature map converges to the RBF kernel:")
    print("the kernel really is a dot product in an infinite-dimensional")
    print("space -- we just never have to build that space.")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(ms, errors, marker="o")
    ax.set_xlabel("number of feature-map coordinates M")
    ax.set_ylabel("max abs error vs true RBF kernel")
    ax.set_title("Truncated feature map converging to the RBF kernel")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("expansion_convergence.png", dpi=130)
    print("\nwrote expansion_convergence.png")


if __name__ == "__main__":
    main()
