"""Why the infinite-dimensional view matters in practice.

A linear SVM cannot separate two interleaved half-moons; an SVM with the
RBF kernel (sklearn's default) draws a smooth nonlinear boundary --
because it is effectively linear in the infinite-dimensional feature
space verified in verify_expansion.py.

Run:
    python svm_boundary_demo.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def plot_boundary(ax, clf, X, y, title):
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 300),
        np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 300),
    )
    zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.25, levels=1, cmap="coolwarm")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=12, edgecolors="k",
               linewidths=0.2)
    ax.set_title(title)


def main():
    X, y = make_moons(n_samples=500, noise=0.25, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3,
                                              random_state=0)

    linear = SVC(kernel="linear").fit(X_tr, y_tr)
    rbf = SVC(kernel="rbf", gamma="scale").fit(X_tr, y_tr)

    acc_lin = linear.score(X_te, y_te)
    acc_rbf = rbf.score(X_te, y_te)
    print(f"linear kernel test accuracy: {acc_lin:.3f}")
    print(f"RBF kernel test accuracy   : {acc_rbf:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_boundary(axes[0], linear, X_te, y_te,
                  f"linear kernel (acc {acc_lin:.2f})")
    plot_boundary(axes[1], rbf, X_te, y_te,
                  f"RBF kernel (acc {acc_rbf:.2f})")
    fig.tight_layout()
    fig.savefig("svm_boundaries.png", dpi=130)
    print("wrote svm_boundaries.png")


if __name__ == "__main__":
    main()
