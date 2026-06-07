# Chapter 8: Determinants

The determinant is a single number that tells you everything about whether a matrix is invertible, how it scales volumes, and what happens when you apply it as a transformation. While you won't compute them by hand in modern ML, understanding them is key to understanding eigenvalues, geometric transformations, and optimization theory.

---

## 8.1 What Is a Determinant?

The **determinant** of a square matrix $A$, written $\det(A)$ or $|A|$, is a scalar that captures how the matrix scales volumes.

### Analogy: The Volume Scaling Factor

Imagine matrix $A$ as a machine that takes a unit cube (volume = 1) and transforms it into some other shape. The determinant is exactly the volume of that new shape.

- $\det(A) = 3$: the transformation tripled the volume
- $\det(A) = -1$: reflected the space (flipped orientation) but kept volume 1
- $\det(A) = 0$: the cube got squished flat to zero volume. The matrix is **singular** (not invertible)!

---

## 8.2 Computing Determinants

### 2x2 Matrix

$$\det\left(\begin{bmatrix} a & b \\ c & d \end{bmatrix}\right) = ad - bc$$

**Numerical Example:**

$$\det\left(\begin{bmatrix} 3 & 2 \\ 1 & 4 \end{bmatrix}\right) = (3)(4) - (2)(1) = 12 - 2 = 10$$

The geometric interpretation: if $\mathbf{a} = [3, 1]^T$ and $\mathbf{b} = [2, 4]^T$ are the columns, the area of the parallelogram they form is $|10| = 10$.

```python
import numpy as np

A = np.array([[3, 2], [1, 4]])
print(np.linalg.det(A))   # 10.0
```

### 3x3 Matrix (Cofactor Expansion)

$$\det\left(\begin{bmatrix} a & b & c \\ d & e & f \\ g & h & i \end{bmatrix}\right) = a(ei - fh) - b(di - fg) + c(dh - eg)$$

**Numerical Example:**

$$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 10 \end{bmatrix}$$

$$\det(A) = 1(5 \cdot 10 - 6 \cdot 8) - 2(4 \cdot 10 - 6 \cdot 7) + 3(4 \cdot 8 - 5 \cdot 7)$$
$$= 1(50 - 48) - 2(40 - 42) + 3(32 - 35)$$
$$= 1(2) - 2(-2) + 3(-3)$$
$$= 2 + 4 - 9 = -3$$

```python
A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
print(np.linalg.det(A))   # -3.0
```

---

## 8.3 Properties of Determinants

These properties make determinants easier to compute and reason about:

| Property | Rule |
|----------|------|
| Identity | $\det(I) = 1$ |
| Transpose | $\det(A^T) = \det(A)$ |
| Product | $\det(AB) = \det(A) \cdot \det(B)$ |
| Scalar multiple | $\det(cA) = c^n \det(A)$ for $n \times n$ matrix |
| Inverse | $\det(A^{-1}) = 1/\det(A)$ |
| Row swap | Swapping two rows negates the determinant |
| Row scale | Multiplying one row by $c$ multiplies $\det$ by $c$ |
| Row addition | Adding a multiple of one row to another: no change to $\det$ |
| Triangular matrix | $\det$ = product of diagonal entries |
| Singular matrix | $\det(A) = 0$ if and only if $A$ is not invertible |

### Numerical Examples

**Triangular matrix:** Super easy!

$$\det\left(\begin{bmatrix} 2 & 3 & 5 \\ 0 & 4 & 1 \\ 0 & 0 & 7 \end{bmatrix}\right) = 2 \cdot 4 \cdot 7 = 56$$

**Product rule:**

$$\det(AB) = \det(A) \cdot \det(B) = 10 \cdot (-3) = -30$$

```python
A = np.array([[3, 2], [1, 4]], dtype=float)    # det = 10
B = np.array([[1, 0], [2, -1]], dtype=float)   # det = -1

print(np.linalg.det(A @ B))          # -10.0
print(np.linalg.det(A) * np.linalg.det(B))    # -10.0
```

---

## 8.4 Determinant as Volume Scaling

The absolute value $|\det(A)|$ gives the factor by which $A$ scales volumes in $n$-dimensional space.

### 2D Example

$$A = \begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}$$

This matrix stretches the x-axis by 2 and y-axis by 3. A unit square (area = 1) becomes a 2x3 rectangle (area = 6).

$$\det(A) = 2 \times 3 = 6$$

$$A = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$$

This is a **shear** transformation. A unit square becomes a parallelogram. The area stays 1.

$$\det(A) = 1 \times 1 - 2 \times 0 = 1$$

### Sign of the Determinant

- **Positive:** Orientation is preserved (no flip)
- **Negative:** Orientation is reversed (like a mirror reflection)
- **Zero:** The space collapses to a lower dimension

```python
# Rotation matrix (no volume change, no flip)
theta = np.pi / 4
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
print(np.linalg.det(R))   # 1.0 (pure rotation)

# Reflection matrix (flip = negative det)
Reflect = np.array([[1, 0], [0, -1]])
print(np.linalg.det(Reflect))   # -1.0

# Singular matrix (squishes to a line)
Singular = np.array([[1, 2], [2, 4]])
print(np.linalg.det(Singular))  # 0.0
```

---

## 8.5 Determinant and Invertibility

A matrix $A$ is invertible if and only if $\det(A) \neq 0$.

This is the most important practical fact about determinants.

### Why Zero Determinant Means Not Invertible

If $\det(A) = 0$, the transformation $A$ squishes space to a lower dimension. Information is lost. You can't undo that -- hence no inverse.

Geometrically: if two column vectors of $A$ are parallel (or any column is a linear combination of others), the "volume" they span is zero.

### Numerical Example

$$A = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$$

$\det(A) = 1 \cdot 4 - 2 \cdot 2 = 0$. Column 2 = 2 * Column 1. They're parallel! The image of $A$ is just a line in $\mathbb{R}^2$.

```python
A = np.array([[1, 2], [2, 4]], dtype=float)
print(np.linalg.det(A))               # 0.0 (or very close to it)
print(np.linalg.matrix_rank(A))       # 1 (rank deficient)

try:
    A_inv = np.linalg.inv(A)
except np.linalg.LinAlgError as e:
    print(f"Error: {e}")              # Singular matrix!
```

**In ML:** When fitting linear regression via normal equations, if $X^T X$ has $\det = 0$, you have multicollinear features (redundant). Ridge regression avoids this by adding $\lambda I$ to make $\det(X^T X + \lambda I) > 0$.

---

## 8.6 Cramer's Rule

For $A\mathbf{x} = \mathbf{b}$ with invertible $A$, **Cramer's Rule** gives:

$$x_i = \frac{\det(A_i)}{\det(A)}$$

Where $A_i$ is the matrix $A$ with column $i$ replaced by $\mathbf{b}$.

### Numerical Example

$$\begin{bmatrix} 2 & 1 \\ 5 & 3 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 4 \\ 7 \end{bmatrix}$$

$\det(A) = 2 \cdot 3 - 1 \cdot 5 = 1$

$$x_1 = \frac{\det\left(\begin{bmatrix} 4 & 1 \\ 7 & 3 \end{bmatrix}\right)}{1} = \frac{12 - 7}{1} = 5$$

$$x_2 = \frac{\det\left(\begin{bmatrix} 2 & 4 \\ 5 & 7 \end{bmatrix}\right)}{1} = \frac{14 - 20}{1} = -6$$

**Note:** Cramer's Rule is elegant but $O(n!)$ complexity. Never use it in practice for large systems. Use `np.linalg.solve` instead.

---

## 8.7 The Characteristic Polynomial

The **characteristic polynomial** of matrix $A$ is:

$$p(\lambda) = \det(A - \lambda I)$$

The roots of this polynomial are the **eigenvalues** of $A$ (Chapter 9)!

**Example for 2x2:**

$$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$

$$\det(A - \lambda I) = \det\left(\begin{bmatrix} 4-\lambda & 1 \\ 2 & 3-\lambda \end{bmatrix}\right) = (4-\lambda)(3-\lambda) - 2$$

$$= \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)$$

Roots: $\lambda_1 = 5, \lambda_2 = 2$. These are the eigenvalues!

**In ML:** Eigenvalues are crucial for PCA, understanding gradient flow, and stability analysis. The determinant is just the product of eigenvalues: $\det(A) = \prod_i \lambda_i$.

```python
A = np.array([[4, 1], [2, 3]], dtype=float)
eigenvalues = np.linalg.eigvals(A)
print(eigenvalues)           # [5., 2.]

print(np.prod(eigenvalues))  # 10.0
print(np.linalg.det(A))      # 10.0 -- same!
```

---

## 8.8 Log-Determinant

In practice, determinants of large matrices can be astronomically large or tiny (underflow). We often work with the **log-determinant**:

$$\log \det(A) = \sum_i \log \sigma_i = \sum_i \log |\lambda_i|$$

Where $\sigma_i$ are singular values.

**In ML/Statistics:**
- **Gaussian log-likelihood:** The multivariate Gaussian density involves $\log \det(\Sigma)$ where $\Sigma$ is the covariance matrix.
- **Gaussian processes (GP):** GP marginal likelihood computation requires log-det of kernel matrices.
- **Variational inference (VAE):** The ELBO involves log-det terms.
- **Normalizing flows:** Each transformation's contribution to the log-likelihood is $\log |\det(J)|$ where $J$ is the Jacobian.

```python
# Stable log-determinant computation using Cholesky
def log_det_cholesky(A):
    """Compute log|det(A)| for positive definite A using Cholesky."""
    L = np.linalg.cholesky(A)
    return 2 * np.sum(np.log(np.diag(L)))

# Using numpy directly (uses LU under the hood)
sign, logdet = np.linalg.slogdet(A)
print(sign, logdet)   # sign=1.0, log_det=2.302 (=log(10))

# Gaussian log-likelihood
def gaussian_log_likelihood(x, mu, Sigma):
    n = len(x)
    diff = x - mu
    sign, log_det = np.linalg.slogdet(Sigma)
    inv_Sigma = np.linalg.inv(Sigma)
    log_prob = -0.5 * (n * np.log(2 * np.pi) + log_det + diff @ inv_Sigma @ diff)
    return log_prob
```

---

## 8.9 Jacobian Determinant

When you apply a non-linear function $f: \mathbb{R}^n \to \mathbb{R}^n$, the **Jacobian** is the matrix of all partial derivatives. Its determinant tells you how much the transformation locally scales volume.

$$J_{ij} = \frac{\partial f_i}{\partial x_j}, \quad |\det(J)| = \text{local volume scaling}$$

**In Normalizing Flows (Generative Models):**

The change-of-variables formula for probability densities:

$$p_X(\mathbf{x}) = p_Z(f(\mathbf{x})) \cdot |\det(J_f(\mathbf{x}))|$$

Every step of a normalizing flow (RealNVP, Glow, NICE) must have a tractable Jacobian determinant. Designing flow layers with easy-to-compute Jacobians is the main engineering challenge in flow-based generative models.

---

## 8.10 Summary

| Concept | Formula/Meaning | ML Connection |
|---------|----------------|--------------|
| Determinant | Scalar, volume scaling | Invertibility check |
| $\det = 0$ | Singular matrix | Multicollinearity in regression |
| $\det(AB) = \det(A)\det(B)$ | Multiplicative property | Chain rule in flows |
| Characteristic polynomial | $\det(A - \lambda I)$ | Finding eigenvalues |
| $\det(A) = \prod \lambda_i$ | Product of eigenvalues | PCA, stability |
| Log-det | $\log \det(\Sigma)$ | Gaussian likelihoods, GPs |
| Jacobian determinant | Local volume scaling | Normalizing flows, VAE |

---

## Key Takeaways

- The determinant is a volume scaling factor. Zero determinant means the matrix squishes space to a lower dimension and is not invertible.
- $\det(AB) = \det(A)\det(B)$ is a powerful property: the volume scaling of a composition is the product of individual scalings.
- The determinant equals the product of all eigenvalues. This connects it deeply to PCA and spectral methods.
- In practice, use `np.linalg.slogdet` for log-determinants to avoid numerical overflow.
- Normalizing flows in generative modeling are designed specifically so that Jacobian determinants are cheap to compute -- this is where determinant theory meets modern deep learning.
