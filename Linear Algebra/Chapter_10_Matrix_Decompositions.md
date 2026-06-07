# Chapter 10: Matrix Decompositions

Matrix decompositions (factorizations) break a matrix into simpler, more useful pieces. They are the workhorses of numerical linear algebra and appear everywhere in ML: from solving linear systems to training neural networks. This chapter covers the four big decompositions every ML engineer must know.

---

## 10.1 Why Decompose Matrices?

Decomposing a matrix reveals:
1. **Structure:** Hidden low-rank structure, principal directions, conditioning
2. **Efficiency:** Solving systems, computing inverses and determinants becomes much cheaper
3. **Stability:** Avoid numerical issues from direct computation
4. **Insight:** Understand what a transformation really does

---

## 10.2 LU Decomposition

Every square matrix $A$ (with some pivoting) can be written as:

$$PA = LU$$

Where:
- $P$ = permutation matrix (row swaps for numerical stability)
- $L$ = lower triangular matrix with 1s on the diagonal
- $U$ = upper triangular matrix

### Numerical Example

$$A = \begin{bmatrix} 2 & 1 & -1 \\ -3 & -1 & 2 \\ -2 & 1 & 2 \end{bmatrix}$$

After Gaussian elimination (Chapter 4), we get:

$$L = \begin{bmatrix} 1 & 0 & 0 \\ -1.5 & 1 & 0 \\ -1 & 4 & 1 \end{bmatrix}, \quad U = \begin{bmatrix} 2 & 1 & -1 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & -1 \end{bmatrix}$$

### Why LU Is Useful

To solve $A\mathbf{x} = \mathbf{b}$, solve two triangular systems:
1. $L\mathbf{y} = P\mathbf{b}$ (forward substitution, $O(n^2)$)
2. $U\mathbf{x} = \mathbf{y}$ (back substitution, $O(n^2)$)

The factorization cost is $O(n^3)$ once, but each solve is only $O(n^2)$. Huge win when solving with many right-hand sides!

**In ML:**
- Solving normal equations $(X^T X)\mathbf{w} = X^T \mathbf{y}$ in linear regression
- Bayesian linear regression with multiple posterior computations
- Gaussian process inference (computing $K^{-1}\mathbf{y}$)

```python
import numpy as np
from scipy.linalg import lu_factor, lu_solve

A = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], dtype=float)

# Factorize once
lu, piv = lu_factor(A)

# Solve for multiple right-hand sides cheaply
b1 = np.array([8, -11, -3], dtype=float)
b2 = np.array([1, 2, 3], dtype=float)

x1 = lu_solve((lu, piv), b1)   # O(n^2) each
x2 = lu_solve((lu, piv), b2)

print("Solution 1:", x1)   # [2, 3, -1]
print("Solution 2:", x2)
```

---

## 10.3 Cholesky Decomposition

For **symmetric positive definite** matrices (like covariance matrices!), the Cholesky decomposition gives:

$$A = LL^T$$

Where $L$ is a lower triangular matrix with **positive** diagonal entries.

This is twice as efficient as LU for PD matrices!

### Numerical Example

$$A = \begin{bmatrix} 4 & 2 \\ 2 & 3 \end{bmatrix}$$

$$L = \begin{bmatrix} 2 & 0 \\ 1 & \sqrt{2} \end{bmatrix}$$

Verify: $LL^T = \begin{bmatrix} 2 & 0 \\ 1 & \sqrt{2} \end{bmatrix} \begin{bmatrix} 2 & 1 \\ 0 & \sqrt{2} \end{bmatrix} = \begin{bmatrix} 4 & 2 \\ 2 & 3 \end{bmatrix}$. Correct!

```python
A = np.array([[4, 2], [2, 3]], dtype=float)
L = np.linalg.cholesky(A)

print(L)
# [[2.    0.   ]
#  [1.    1.414]]

print(np.allclose(L @ L.T, A))   # True

# Test for PD-ness
def is_positive_definite(A):
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False

print(is_positive_definite(A))                        # True
print(is_positive_definite(np.array([[1, 2], [2, 1]])))  # False (not PD)
```

### Cholesky for Log-Determinant

$$\log\det(A) = 2 \sum_i \log L_{ii}$$

This is the numerically stable way to compute log-determinants.

```python
def log_det_pd(A):
    """Numerically stable log-determinant for PD matrices."""
    L = np.linalg.cholesky(A)
    return 2 * np.sum(np.log(np.diag(L)))

Sigma = np.array([[4, 2], [2, 3]], dtype=float)
print(log_det_pd(Sigma))         # ~2.079
print(np.log(np.linalg.det(Sigma)))   # same
```

**In ML:**
- **Gaussian processes:** Every GP computation involves Cholesky of the kernel matrix
- **Multivariate Gaussian sampling:** Sample $\mathbf{x} \sim \mathcal{N}(\mu, \Sigma)$ as $\mathbf{x} = \mu + L\mathbf{z}$ where $L$ is Cholesky factor and $\mathbf{z} \sim \mathcal{N}(0, I)$
- **Kalman filters:** Numerical stability in state covariance updates
- **Bayesian neural networks:** Posterior covariance computations

```python
def sample_multivariate_gaussian(mu, Sigma, n_samples=1000):
    """Sample from N(mu, Sigma) using Cholesky."""
    L = np.linalg.cholesky(Sigma)
    n = len(mu)
    z = np.random.randn(n, n_samples)   # standard normal
    samples = mu[:, None] + L @ z       # shape (n, n_samples)
    return samples.T

mu = np.array([1.0, 2.0])
Sigma = np.array([[4.0, 2.0], [2.0, 3.0]])
samples = sample_multivariate_gaussian(mu, Sigma, n_samples=5000)
print("Sample mean:", samples.mean(axis=0))   # ~[1, 2]
print("Sample cov:", np.cov(samples.T))       # ~[[4, 2], [2, 3]]
```

---

## 10.4 QR Decomposition

Any matrix $A$ (m x n, m >= n) can be decomposed as:

$$A = QR$$

Where:
- $Q$ = orthogonal matrix (m x m), columns are orthonormal
- $R$ = upper triangular matrix (m x n)

### Numerical Example

$$A = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}$$

```python
A = np.array([[1, 1], [1, 2], [1, 3]], dtype=float)
Q, R = np.linalg.qr(A)

print("Q shape:", Q.shape)   # (3, 2) -- thin QR
print("R shape:", R.shape)   # (2, 2) -- upper triangular
print(np.allclose(A, Q @ R)) # True

# Q has orthonormal columns
print(np.allclose(Q.T @ Q, np.eye(2)))   # True
```

### Why QR Is Useful

- **Solving least squares:** $A\mathbf{x} = \mathbf{b}$ minimizer: from $QR\mathbf{x} = \mathbf{b}$, get $R\mathbf{x} = Q^T\mathbf{b}$ (triangular system, easy!)
- **Gram-Schmidt orthogonalization:** QR is the matrix form of Gram-Schmidt
- **Eigenvalue algorithms:** The QR algorithm (iterative) is how eigenvalues are computed in practice

**In ML:**
- **Linear regression:** More numerically stable than normal equations
- **Gram-Schmidt in attention:** Orthogonal query/key projections in some attention variants
- **Training stability:** Orthogonal weight initialization uses QR decomposition

```python
# Stable least squares via QR
def lstsq_qr(A, b):
    """Solve least squares using QR decomposition."""
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T @ b)

X = np.array([[1, 1], [1, 2], [1, 3], [1, 4]], dtype=float)
y = np.array([2, 3.5, 4.8, 6.2])
w = lstsq_qr(X, y)
print("Weights:", w)   # [bias, slope]
```

---

## 10.5 Singular Value Decomposition (SVD)

SVD is the **most powerful** matrix decomposition in ML. Every matrix (even rectangular!) can be decomposed as:

$$A = U \Sigma V^T$$

Where:
- $U$ = left singular vectors (m x m orthogonal)
- $\Sigma$ = diagonal matrix of **singular values** $\sigma_1 \geq \sigma_2 \geq \ldots \geq 0$
- $V^T$ = right singular vectors (n x n orthogonal)

For matrix $A$ of shape (m x n):
- $U$ has shape (m x m), columns are left singular vectors
- $\Sigma$ has shape (m x n), diagonal entries are singular values
- $V$ has shape (n x n), columns are right singular vectors

### Analogy: Any Linear Transformation = Rotate, Scale, Rotate

Every matrix transformation can be broken into three steps:
1. **Rotate input** using $V^T$
2. **Scale** each dimension using $\Sigma$ (stretching)
3. **Rotate output** using $U$

This is the fundamental structure of any linear map!

### Numerical Example

$$A = \begin{bmatrix} 3 & 2 \\ 2 & 3 \end{bmatrix}$$

```python
A = np.array([[3, 2], [2, 3]], dtype=float)
U, s, Vt = np.linalg.svd(A)

print("U:\n", U)
print("Singular values:", s)   # [5, 1]
print("Vt:\n", Vt)

# Reconstruct
Sigma = np.diag(s)
A_reconstructed = U @ Sigma @ Vt
print(np.allclose(A, A_reconstructed))   # True
```

Singular values: $\sigma_1 = 5, \sigma_2 = 1$. The matrix stretches by 5 in one direction and 1 in the other.

### Relation to Eigendecomposition

- Singular values of $A$ = square roots of eigenvalues of $A^T A$
- Right singular vectors of $A$ = eigenvectors of $A^T A$
- Left singular vectors of $A$ = eigenvectors of $A A^T$

```python
# Verify: singular values = sqrt of eigenvalues of A^T A
ATA = A.T @ A
eig_vals = np.linalg.eigvalsh(ATA)
print(np.sqrt(sorted(eig_vals, reverse=True)))   # [5, 1] -- same as SVD!
```

---

## 10.6 Truncated SVD and Low-Rank Approximation

The **best rank-$k$ approximation** of $A$ (in Frobenius norm) is given by keeping only the top $k$ singular values/vectors:

$$A_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^T$$

This is the **Eckart-Young theorem**: no other rank-$k$ matrix is closer to $A$.

### Numerical Example: Image Compression

```python
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Simulate a grayscale image
np.random.seed(42)
img = np.zeros((100, 100))
# Add some structure
for i in range(5):
    center = np.random.randint(20, 80, 2)
    for x in range(100):
        for y in range(100):
            d = np.sqrt((x-center[0])**2 + (y-center[1])**2)
            img[x, y] += np.exp(-d**2/100)

# SVD
U, s, Vt = np.linalg.svd(img)
print(f"Full rank: {len(s)}, Image shape: {img.shape}")

# Reconstruct with k singular values
for k in [1, 5, 20, 50]:
    img_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
    error = np.linalg.norm(img - img_k, 'fro') / np.linalg.norm(img, 'fro')
    compression = k * (100 + 100 + 1) / (100 * 100)
    print(f"k={k}: error={error:.3f}, compression={compression:.2f}")
```

### In ML Applications

**1. Dimensionality Reduction (LSA in NLP)**

Latent Semantic Analysis truncates the SVD of a term-document matrix to find latent topics.

```python
from sklearn.decomposition import TruncatedSVD

# Term-document matrix: rows=documents, cols=words
tfidf_matrix = np.random.rand(1000, 5000)   # 1000 docs, 5000 words

# LSA: truncated SVD
svd = TruncatedSVD(n_components=100, random_state=42)
doc_embeddings = svd.fit_transform(tfidf_matrix)   # shape (1000, 100)
print("Explained variance ratio:", svd.explained_variance_ratio_[:5])
```

**2. Recommender Systems (Collaborative Filtering)**

```python
# Ratings matrix: users x items (many missing values)
# SVD finds latent user preferences and item attributes

# Use SVD for matrix completion
R = np.array([
    [5, 3, 0, 1],
    [4, 0, 4, 1],
    [1, 1, 0, 5],
    [0, 1, 5, 4],
], dtype=float)

U, s, Vt = np.linalg.svd(R, full_matrices=False)
k = 2  # Keep top 2 latent factors

R_approx = (U[:, :k] * s[:k]) @ Vt[:k, :]
print("Approximated ratings:")
print(np.round(R_approx, 1))
# Fill in missing entries (zeros) with predicted values
```

**3. Pseudoinverse (Moore-Penrose)**

The pseudoinverse $A^+$ is the generalization of the inverse to non-square/singular matrices:

$$A^+ = V \Sigma^+ U^T$$

Where $\Sigma^+$ inverts non-zero singular values and leaves zeros as zeros.

```python
A = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
A_pinv = np.linalg.pinv(A)    # Moore-Penrose pseudoinverse

# Least squares solution (even for overdetermined systems)
b = np.array([1, 2, 3], dtype=float)
x = A_pinv @ b   # minimum-norm least squares solution
print("Least squares solution:", x)
```

**4. PCA via SVD (More Numerically Stable)**

```python
# PCA via SVD (preferred over eigendecomposition)
X = np.random.randn(100, 10)
X_centered = X - X.mean(axis=0)

U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)

# Principal components (rows of Vt)
# Variance explained by each component
variance_explained = s**2 / np.sum(s**2)
print("Variance explained:", variance_explained[:3])

# Project to 2D
X_2d = X_centered @ Vt[:2].T   # or equivalently: U[:, :2] * s[:2]
print("Projected shape:", X_2d.shape)   # (100, 2)
```

**5. In Computer Vision: Image Segmentation**

SVD of pixel feature matrices helps identify coherent regions. It's also used in:
- Background subtraction (Robust PCA)
- Texture analysis
- Optical flow estimation

**6. In NLP: Analyzing Weight Matrices**

```python
# Analyze a trained weight matrix
W = np.random.randn(768, 768)   # typical transformer hidden dim

U, s, Vt = np.linalg.svd(W)
print("Effective rank (singular values > 0.1):", np.sum(s > 0.1 * s[0]))
print("Condition number:", s[0] / s[-1])

# LoRA: represent weight update as low-rank
rank = 8
A_lora = np.random.randn(768, rank) * 0.01
B_lora = np.zeros((rank, 768))
delta_W = A_lora @ B_lora   # rank-8 update to W
```

---

## 10.7 Comparing the Decompositions

| Decomposition | Form | Requirement | Main Use |
|--------------|------|-------------|---------|
| LU | $PA = LU$ | Square matrix | Solving $A\mathbf{x} = \mathbf{b}$ |
| Cholesky | $A = LL^T$ | Symmetric PD | GP, Gaussian sampling |
| QR | $A = QR$ | Any $m \times n$ | Least squares, eigenvalue alg. |
| SVD | $A = U\Sigma V^T$ | Any matrix | PCA, compression, pseudoinverse |
| Eigendecomposition | $A = Q\Lambda Q^{-1}$ | Square (diagonalizable) | PCA, stability, dynamics |

---

## 10.8 Computational Complexity

| Operation | Complexity |
|-----------|-----------|
| LU factorization | $O(n^3)$ |
| Cholesky | $O(n^3/3)$ (2x faster than LU) |
| QR (Householder) | $O(2mn^2 - 2n^3/3)$ |
| Full SVD | $O(\min(m,n)^2 \max(m,n))$ |
| Truncated SVD (rank k) | $O(mnk)$ -- much cheaper! |
| Back substitution | $O(n^2)$ |

```python
import time

n = 500
A = np.random.randn(n, n)
A_psd = A @ A.T + n * np.eye(n)   # make PSD

start = time.time()
np.linalg.cholesky(A_psd)
print(f"Cholesky: {time.time()-start:.4f}s")

start = time.time()
np.linalg.lu(A)
print(f"LU: {time.time()-start:.4f}s")

start = time.time()
np.linalg.svd(A)
print(f"Full SVD: {time.time()-start:.4f}s")

# Truncated SVD is much faster!
from sklearn.utils.extmath import randomized_svd
start = time.time()
U, s, Vt = randomized_svd(A, n_components=10, random_state=42)
print(f"Truncated SVD (k=10): {time.time()-start:.4f}s")
```

---

## 10.9 Choosing the Right Decomposition

```
Is A square?
  NO --> Use SVD or QR
  YES:
    Is A symmetric PD?
      YES --> Use Cholesky (fastest!)
      NO:
        Do I need eigenvalues?
          YES --> Eigendecomposition
          NO:
            Solving Ax=b?
              YES --> LU
              NO --> QR or SVD
```

---

## Key Takeaways

- **LU** is for solving square linear systems efficiently when you have multiple right-hand sides.
- **Cholesky** is LU specialized for symmetric positive definite matrices. Use it for covariance matrices, GP kernels, and Gaussian sampling. It's twice as fast as LU.
- **QR** gives an orthogonal basis for the column space. Use it for numerically stable least squares.
- **SVD** is the universal tool. It works on any matrix, reveals rank and conditioning, enables low-rank approximation, and underpins PCA, LSA, matrix completion, and pseudoinverse computation.
- **Truncated SVD** is the efficient version for when you only need the top $k$ components. This is what powers PCA in scikit-learn and word embeddings from PMI matrices.
