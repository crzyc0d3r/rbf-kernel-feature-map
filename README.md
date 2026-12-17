# The feature map behind the RBF kernel

Expand the Gaussian radial basis function (RBF) kernel into explicit
features and measure the approximation error as you keep more terms.
A second experiment compares linear and RBF classifiers on the same data.

## The math, briefly

For scalar inputs, expanding the square separates the kernel into three factors.

```math
K(x,y)=e^{-\gamma(x-y)^2}
=e^{-\gamma x^2}e^{-\gamma y^2}e^{2\gamma xy}
```

Apply the Taylor series to the final factor.

```math
e^{2\gamma xy}=\sum_{m=0}^{\infty}\frac{(2\gamma)^m x^m y^m}{m!}
```

Grouping powers of $`x`$ and $`y`$ gives the inner product
$`K(x,y)=\langle\phi(x),\phi(y)\rangle`$ with feature coordinates

```math
\phi_m(x)=e^{-\gamma x^2}\sqrt{\frac{(2\gamma)^m}{m!}}\,x^m,\qquad m=0,1,2,\ldots
```

The **kernel trick** evaluates the inner product with a single exponential
even though the feature map has infinitely many coordinates.

## What the code verifies

1. **`verify_expansion.py`** builds a truncated map with $`M`$ coordinates
   and measures the largest absolute entry of $`K-\Phi\Phi^{\mathsf T}`$.
   It samples points in $`[-2,2]`$ with $`\gamma=0.5`$, cross-checks the kernel
   against `sklearn.metrics.pairwise.rbf_kernel` and saves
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

![The feature map behind the RBF kernel workflow from random points x to expansion_convergence.png](docs/architecture.svg)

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
- The main pain of kernel methods: you pay for the trick with an $`n\times n`$
  kernel matrix, so training scales poorly with dataset size.
