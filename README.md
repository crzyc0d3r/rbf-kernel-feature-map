# rbf-kernel-feature-map

The RBF (Gaussian) kernel — the default kernel in scikit-learn's SVM — is
often described as "computing a dot product in an infinite-dimensional
space without ever visiting that space." This repo makes that claim
**concrete and checkable with numbers**, then shows why it matters for a
classifier.

## The math, briefly

For 1-D inputs, the kernel is

```
K(x, y) = exp(-γ (x − y)²)
```

Expand the square: `K(x, y) = exp(-γx²) · exp(-γy²) · exp(2γxy)`.
Taylor-expanding the last factor, `exp(2γxy) = Σ_m (2γ)^m x^m y^m / m!`,
lets the whole thing be regrouped as an inner product `⟨φ(x), φ(y)⟩` with
the explicit feature map

```
φ_m(x) = exp(-γx²) · sqrt((2γ)^m / m!) · x^m ,   m = 0, 1, 2, …
```

Infinitely many coordinates — yet evaluating `K(x, y)` costs one
exponential. That is the **kernel trick**: operate in a huge feature space
while only ever computing the closed-form kernel.

## What the code verifies

1. **`verify_expansion.py`** builds the *truncated* feature map with `M`
   coordinates and measures `max |K_true − Φ Φᵀ|` over random points. The
   error drops geometrically as `M` grows (machine precision by `M ≈ 30`
   for γ=0.5 on [−2, 2]), and the true kernel matrix is cross-checked
   against `sklearn.metrics.pairwise.rbf_kernel`. Saves
   `expansion_convergence.png`.
2. **`svm_boundary_demo.py`** trains `SVC(kernel="linear")` vs
   `SVC(kernel="rbf")` on interleaved half-moons: a straight line fails, the
   RBF boundary bends — because it is a *linear* separator in the
   infinite-dimensional space above. Saves `svm_boundaries.png`.

## Code map

| File | Purpose |
|---|---|
| `verify_expansion.py` | Explicit truncated feature map, convergence table + plot, sklearn cross-check |
| `svm_boundary_demo.py` | Linear vs RBF SVM decision boundaries on `make_moons` |
| `requirements.txt` | numpy, scikit-learn, matplotlib |

```mermaid
flowchart LR
    X[random points x] --> K[closed-form kernel exp of -gamma dx2]
    X --> PHI[truncated feature map, M coords]
    PHI --> DOT[phi x dot phi y]
    K --> CMP{max abs error vs M}
    DOT --> CMP
    CMP --> PLOT[expansion_convergence.png]
```

## Run it

```bash
pip install -r requirements.txt
python verify_expansion.py     # the convergence check
python svm_boundary_demo.py    # why it matters for SVMs
```

## Takeaways

- The RBF kernel *is* an inner product — of vectors you can write down,
  just infinitely many coordinates of them.
- Truncating the map shows the equivalence numerically; the kernel avoids
  the truncation question entirely.
- The main pain of kernel methods: you pay for the trick with an `n × n`
  kernel matrix, so training scales poorly with dataset size.
