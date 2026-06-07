# Chapter 9: Eigenvalues and Eigenvectors

Eigenvalues and eigenvectors are arguably the most important concepts in all of linear algebra for ML. They reveal the fundamental structure of a matrix: what it stretches, what it rotates, what it compresses. They are the mathematical backbone of PCA, Google's PageRank, stability analysis, and the understanding of neural network training dynamics.

---

## 9.1 The Core Idea

For a square matrix $A$, an **eigenvector** $\mathbf{v}$ is a special non-zero vector that, when multiplied by $A$, only gets **scaled** (not rotated):

$$A\mathbf{v} = \lambda \mathbf{v}$$

The scalar $\lambda$ is the corresponding **eigenvalue**.

### Analogy: Stretching a Rubber Band

Imagine a matrix $A$ as a machine that deforms space (like stretching a rubber sheet). Most vectors get both stretched and rotated. Eigenvectors are special: they only get stretched (or compressed), never rotated. The eigenvalue is the stretch factor.

- $\lambda > 1$: stretched
- $0 < \lambda < 1$: compressed
- $\lambda < 0$: flipped direction
- $\lambda = 0$: squished to zero (the matrix is singular!)
- $\lambda = 1$: unchanged (the matrix is the identity in this direction)

---

## 9.2 Finding Eigenvalues and Eigenvectors

### Step 1: Find Eigenvalues

Rewrite $A\mathbf{v} = \lambda\mathbf{v}$ as $(A - \lambda I)\mathbf{v} = \mathbf{0}$.

For a non-zero $\mathbf{v}$ to exist, $(A - \lambda I)$ must be singular:

$$\det(A - \lambda I) = 0$$

Solve this **characteristic equation** for $\lambda$.

### Step 2: Find Eigenvectors

For each eigenvalue $\lambda$, solve $(A - \lambda I)\mathbf{v} = \mathbf{0}$ to find $\mathbf{v}$.

### Numerical Example (2x2)

$$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$

**Characteristic polynomial:**

$$\det(A - \lambda I) = \det\begin{bmatrix} 4-\lambda & 1 \\ 2 & 3-\lambda \end{bmatrix} = (4-\lambda)(3-\lambda) - 2 = \lambda^2 - 7\lambda + 10 = 0$$

$$(\lambda - 5)(\lambda - 2) = 0 \quad \Rightarrow \quad \lambda_1 = 5, \quad \lambda_2 = 2$$

**Eigenvector for $\lambda_1 = 5$:**

$$(A - 5I)\mathbf{v} = \begin{bmatrix} -1 & 1 \\ 2 & -2 \end{bmatrix} \mathbf{v} = \mathbf{0}$$

From row 1: $-v_1 + v_2 = 0 \Rightarrow v_1 = v_2$. So $\mathbf{v}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$ (or any multiple).

**Eigenvector for $\lambda_2 = 2$:**

$$(A - 2I)\mathbf{v} = \begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix} \mathbf{v} = \mathbf{0}$$

From row 1: $2v_1 + v_2 = 0 \Rightarrow v_2 = -2v_1$. So $\mathbf{v}_2 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$.

**Verify:**

$$A\mathbf{v}_1 = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 5 \\ 5 \end{bmatrix} = 5 \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \lambda_1 \mathbf{v}_1$$

Confirmed!

```python
import numpy as np

A = np.array([[4, 1], [2, 3]], dtype=float)
eigenvalues, eigenvectors = np.linalg.eig(A)

print("Eigenvalues:", eigenvalues)       # [5., 2.]
print("Eigenvectors (columns):")
print(eigenvectors)                      # columns are eigenvectors

# Verify: A @ v = lambda * v
v1 = eigenvectors[:, 0]
lam1 = eigenvalues[0]
print(np.allclose(A @ v1, lam1 * v1))   # True
```

---

## 9.3 Eigendecomposition

If a square matrix $A$ has $n$ linearly independent eigenvectors (most "nice" matrices do), it can be decomposed as:

$$A = Q \Lambda Q^{-1}$$

Where:
- $Q$ = matrix whose **columns are eigenvectors**
- $\Lambda$ = diagonal matrix of **eigenvalues**
- $Q^{-1}$ = inverse of $Q$

For **symmetric matrices**: $Q$ is orthogonal ($Q^{-1} = Q^T$), so:

$$A = Q \Lambda Q^T \quad \text{(Spectral Decomposition)}$$

### Numerical Example

From our matrix $A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$:

$$Q = \begin{bmatrix} 1 & 1 \\ 1 & -2 \end{bmatrix}, \quad \Lambda = \begin{bmatrix} 5 & 0 \\ 0 & 2 \end{bmatrix}$$

$$A = Q\Lambda Q^{-1}$$

```python
Q = eigenvectors
Lambda = np.diag(eigenvalues)
Q_inv = np.linalg.inv(Q)

A_reconstructed = Q @ Lambda @ Q_inv
print(np.allclose(A, A_reconstructed))   # True

# For symmetric matrices (cleaner form)
A_sym = np.array([[3, 1], [1, 3]], dtype=float)
eigenvalues_s, Q_s = np.linalg.eigh(A_sym)   # 'eigh' for symmetric

Lambda_s = np.diag(eigenvalues_s)
A_check = Q_s @ Lambda_s @ Q_s.T
print(np.allclose(A_sym, A_check))    # True
```

---

## 9.4 Properties of Eigenvalues

| Property | Statement |
|---------|-----------|
| Trace = sum of eigenvalues | $\text{tr}(A) = \sum_i \lambda_i$ |
| Determinant = product | $\det(A) = \prod_i \lambda_i$ |
| Symmetric matrix | All $\lambda_i$ are **real** |
| Symmetric matrix | Eigenvectors are **orthogonal** |
| PD matrix | All $\lambda_i > 0$ |
| PSD matrix | All $\lambda_i \geq 0$ |
| Orthogonal matrix | All $|\lambda_i| = 1$ |
| Powers: $A^k$ | Eigenvalues are $\lambda_i^k$ |
| Inverse: $A^{-1}$ | Eigenvalues are $1/\lambda_i$ |

### Numerical Example: Trace and Determinant

$$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}, \quad \lambda_1 = 5, \lambda_2 = 2$$

- Trace: $4 + 3 = 7 = 5 + 2$. Confirmed!
- Determinant: $4 \cdot 3 - 1 \cdot 2 = 10 = 5 \times 2$. Confirmed!

```python
A = np.array([[4, 1], [2, 3]], dtype=float)
eigenvalues = np.linalg.eigvals(A)

print(np.trace(A), np.sum(eigenvalues))        # 7.0  7.0
print(np.linalg.det(A), np.prod(eigenvalues))  # 10.0 10.0
```

---

## 9.5 Geometric Interpretation

The eigenvectors define the **principal axes** of the transformation $A$. Along these axes, $A$ is a pure stretch (or compression or flip), not a rotation.

Imagine rotating your coordinate system to align with the eigenvectors. In this new system, $A$ is just a diagonal matrix ($\Lambda$)! That's the whole point of eigendecomposition: find the coordinate system where the matrix is simple.

---

## 9.6 In Machine Learning: PCA

**Principal Component Analysis (PCA)** is the most direct application. Here's exactly how eigenvalues appear:

1. Compute covariance matrix: $\Sigma = \frac{1}{n} X^T X$ (where $X$ is centered)
2. Find eigenvalues and eigenvectors of $\Sigma$: $\Sigma \mathbf{v}_i = \lambda_i \mathbf{v}_i$
3. Eigenvectors = principal components (directions of most variance)
4. Eigenvalues = amount of variance explained in each direction
5. Project data: $Z = X V_k$ (keep top $k$ eigenvectors)

```python
# PCA from scratch using eigendecomposition
np.random.seed(42)
X = np.random.randn(100, 4)   # 100 samples, 4 features
X = X - X.mean(axis=0)        # center the data

# Covariance matrix
Sigma = (X.T @ X) / (len(X) - 1)

# Eigendecomposition of covariance matrix
eigenvalues, eigenvectors = np.linalg.eigh(Sigma)  # 'eigh' for symmetric

# Sort by descending eigenvalue
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Variance explained
total_var = np.sum(eigenvalues)
explained_ratio = eigenvalues / total_var
print("Variance explained:", explained_ratio)

# Project to 2D
V2 = eigenvectors[:, :2]   # top 2 eigenvectors
X_projected = X @ V2        # shape (100, 2)
print("Projected shape:", X_projected.shape)   # (100, 2)
```

---

## 9.7 In Deep Learning: Understanding Training Dynamics

### Hessian and Curvature

The **Hessian** matrix $H$ of the loss function contains second-order partial derivatives. Its eigenvalues tell you the curvature of the loss surface:

- **Large positive eigenvalue:** steep curvature (loss changes rapidly)
- **Small positive eigenvalue:** flat direction (loss changes slowly)
- **Negative eigenvalue:** saddle point!

The ratio of largest to smallest eigenvalue is the **condition number**. Large condition number = ill-conditioned optimization (gradient descent struggles to navigate).

**Why Batch Norm Helps:** Batch normalization reduces the condition number of the Hessian, making the loss landscape easier to optimize.

### Exploding/Vanishing Gradients in RNNs

In an RNN with weight matrix $W$, the gradient at time step $t$ involves $W^t$. Using eigendecomposition $W = Q\Lambda Q^{-1}$:

$$W^t = Q \Lambda^t Q^{-1}$$

So the eigenvalues get raised to the $t$-th power:
- If $|\lambda| > 1$: gradients **explode** exponentially
- If $|\lambda| < 1$: gradients **vanish** exponentially
- If $|\lambda| = 1$: gradients are stable

This is exactly why vanilla RNNs struggle with long sequences. LSTMs and GRUs are designed to maintain eigenvalues near 1 through gating mechanisms.

```python
# Simulate gradient explosion/vanishing
W_bad = np.array([[2, 0], [0, 0.5]])   # eigenvalues 2 and 0.5

W_power = np.eye(2)
for t in range(20):
    W_power = W_power @ W_bad
    norms = np.linalg.norm(W_power, axis=1)

print("After 20 steps:", norms)   # [2^20, 0.5^20] = huge discrepancy!
```

### Neural Collapse and Eigenstructure

In trained classification networks, the class mean vectors and classifier weights align with the eigenvectors of the feature covariance matrix. This phenomenon, called **neural collapse**, was discovered in 2020 and explains why deep networks generalize well.

---

## 9.8 In Computer Vision: Eigenfaces

**Eigenfaces** (1991) is a classic face recognition method that uses eigenvectors of the face covariance matrix.

```python
from sklearn.decomposition import PCA

# Assume face_images: shape (n_faces, height * width)
# Compute PCA (= eigendecomposition of covariance)
pca = PCA(n_components=50)
pca.fit(face_images)

# Each component is an "eigenface" (eigenvector of covariance)
eigenfaces = pca.components_   # shape (50, height*width)

# Project a new face into the eigenface space
face_vec = face_images[0]
projected = pca.transform([face_vec])   # shape (1, 50)

# Compare with training faces in eigenface space
distances = np.linalg.norm(pca.transform(face_images) - projected, axis=1)
closest_match = np.argmin(distances)
```

---

## 9.9 In NLP: Word2Vec and Embeddings

Word embedding methods like Word2Vec implicitly factorize a Pointwise Mutual Information (PMI) matrix. The eigendecomposition of this matrix gives word vectors where similar words have similar eigenspace projections.

GloVe explicitly constructs a matrix whose factorization corresponds to an eigendecomposition.

---

## 9.10 In Reinforcement Learning: Policy Gradient Stability

The eigenvalues of the **Fisher information matrix** determine how fast policy gradient methods should update. Natural policy gradient (NPG) preconditions gradients by the inverse Fisher matrix, effectively normalizing by eigenvalues to get uniform learning speed in all directions.

---

## 9.11 Power Iteration (Finding Dominant Eigenvector)

The **power method** finds the largest eigenvalue and eigenvector iteratively:

1. Start with a random vector $\mathbf{v}_0$
2. Repeatedly multiply: $\mathbf{v}_{k+1} = A\mathbf{v}_k$
3. Normalize at each step: $\mathbf{v}_{k+1} \leftarrow \mathbf{v}_{k+1} / \|\mathbf{v}_{k+1}\|$

The vector converges to the eigenvector with the largest eigenvalue!

```python
def power_iteration(A, n_iter=100, tol=1e-10):
    """Find the dominant eigenvector and eigenvalue."""
    n = A.shape[0]
    v = np.random.randn(n)
    v = v / np.linalg.norm(v)

    for _ in range(n_iter):
        v_new = A @ v
        eigenvalue = np.dot(v, v_new)   # Rayleigh quotient
        v_new = v_new / np.linalg.norm(v_new)

        if np.linalg.norm(v_new - v) < tol:
            break
        v = v_new

    return eigenvalue, v

A = np.array([[3.0, 1.0], [1.0, 3.0]])
lam, v = power_iteration(A)
print(f"Dominant eigenvalue: {lam:.4f}")   # 4.0
print(f"Eigenvector: {v}")                 # [0.707, 0.707]
```

**In ML:** Google's **PageRank** is power iteration on the web link graph! The dominant eigenvector gives the rank (importance) of each webpage. Power iteration is also used in federated learning and distributed computation.

---

## 9.12 Rayleigh Quotient

The **Rayleigh quotient** connects vectors to eigenvalues:

$$R(\mathbf{x}) = \frac{\mathbf{x}^T A \mathbf{x}}{\mathbf{x}^T \mathbf{x}}$$

For symmetric $A$ with eigenvalues $\lambda_1 \geq \lambda_2 \geq \ldots \geq \lambda_n$:

$$\lambda_n \leq R(\mathbf{x}) \leq \lambda_1$$

The maximum is achieved when $\mathbf{x}$ is the first eigenvector, the minimum when $\mathbf{x}$ is the last.

**In ML:** PCA maximizes variance in each projected direction. Finding the direction of maximum variance is a Rayleigh quotient maximization!

---

## 9.13 Eigenvalues of Common Matrices

```python
# Covariance matrix: all positive eigenvalues (PSD)
np.random.seed(0)
X = np.random.randn(50, 4)
Cov = np.cov(X.T)
print(np.linalg.eigvalsh(Cov))   # all >= 0

# Rotation matrix: complex eigenvalues (|lambda| = 1)
theta = np.pi / 4
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
print(np.linalg.eigvals(R))   # complex! [0.707+0.707j, 0.707-0.707j]

# Projection matrix: eigenvalues are 0 or 1
P = np.array([[1, 0], [0, 0]])   # project onto x-axis
print(np.linalg.eigvals(P))   # [1, 0]
```

---

## 9.14 Summary

| Concept | Formula | ML Application |
|---------|--------|---------------|
| Eigenvalue equation | $A\mathbf{v} = \lambda\mathbf{v}$ | PCA, stability |
| Characteristic polynomial | $\det(A - \lambda I) = 0$ | Finding eigenvalues |
| Eigendecomposition | $A = Q\Lambda Q^{-1}$ | Matrix powers, analysis |
| Spectral theorem | $A = Q\Lambda Q^T$ (symmetric) | PCA, covariance |
| Trace = sum of $\lambda$ | $\text{tr}(A) = \sum \lambda_i$ | Loss landscape analysis |
| Det = product of $\lambda$ | $\det(A) = \prod \lambda_i$ | Invertibility |
| Rayleigh quotient | $\mathbf{x}^T A \mathbf{x} / \|\mathbf{x}\|^2$ | PCA direction finding |
| Power iteration | Repeated $A\mathbf{v}$ | PageRank, dominant mode |

---

## Key Takeaways

- Eigenvectors are the "natural axes" of a matrix transformation. They don't rotate, they only scale.
- The eigenvalue is the scaling factor along the eigenvector direction.
- For symmetric matrices (covariance matrices!), eigenvectors are orthogonal and eigenvalues are real.
- PCA is literally eigendecomposition of the covariance matrix. The principal components are eigenvectors.
- Exploding/vanishing gradients in RNNs are caused by eigenvalues of the weight matrix being far from 1.
- Google's PageRank, Eigenfaces, Word2Vec, and GAN training all involve eigenvalue computations under the hood.
