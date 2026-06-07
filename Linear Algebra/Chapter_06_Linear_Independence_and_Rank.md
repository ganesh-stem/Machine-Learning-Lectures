# Chapter 6: Linear Independence and Rank

Linear independence and rank are about detecting redundancy. In ML, redundant features hurt models; redundant neurons waste compute; low-rank data structures can be compressed. This chapter gives you the tools to reason about redundancy precisely.

---

## 6.1 Linear Dependence and Independence

A set of vectors $\{\mathbf{v}_1, \mathbf{v}_2, \ldots, \mathbf{v}_k\}$ is **linearly dependent** if there exist scalars $c_1, c_2, \ldots, c_k$ (not all zero) such that:

$$c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \ldots + c_k \mathbf{v}_k = \mathbf{0}$$

If the **only** solution is $c_1 = c_2 = \ldots = c_k = 0$, the vectors are **linearly independent**.

### Analogy: Directions on a Map

Imagine you're navigating with GPS directions. If I tell you "go 3 blocks north, 2 blocks east, and also go northeast at 45 degrees by 2.83 blocks," that third direction is **redundant** -- it gives you no new directional ability because northeast is just a combination of north and east.

Linearly dependent vectors are like redundant directions. One can be expressed as a combination of others.

### Numerical Example

Are $\mathbf{v}_1 = [1, 2, 3]^T$, $\mathbf{v}_2 = [2, 4, 6]^T$ linearly independent?

$$c_1 \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} + c_2 \begin{bmatrix} 2 \\ 4 \\ 6 \end{bmatrix} = \mathbf{0}$$

$\mathbf{v}_2 = 2\mathbf{v}_1$, so taking $c_1 = 2, c_2 = -1$ (or any multiple): $2\mathbf{v}_1 - \mathbf{v}_2 = \mathbf{0}$.

So these vectors are **linearly dependent** (one is just a scalar multiple of the other).

### Another Example

Are $\mathbf{v}_1 = [1, 0, 0]^T$, $\mathbf{v}_2 = [0, 1, 0]^T$, $\mathbf{v}_3 = [0, 0, 1]^T$ independent?

$$c_1 \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix} + c_2 \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix} + c_3 \begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} c_1 \\ c_2 \\ c_3 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix}$$

Forces $c_1 = c_2 = c_3 = 0$. So they are **linearly independent**. (They are the standard basis of $\mathbb{R}^3$.)

```python
import numpy as np

# Check linear independence by checking if determinant is 0
# (for square matrices)
V = np.array([[1, 2], [3, 6]])    # rows are vectors
print(np.linalg.det(V))           # 0 -> linearly dependent!

V2 = np.array([[1, 0], [0, 1]])
print(np.linalg.det(V2))          # 1 -> linearly independent

# For non-square: check rank
V3 = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]])
print(np.linalg.matrix_rank(V3))  # 2 (not 3) -> rows are dependent
```

---

## 6.2 Rank

The **rank** of a matrix $A$ is the maximum number of linearly independent columns (or rows -- they give the same number!).

$$\text{rank}(A) = \dim(\text{Col}(A)) = \dim(\text{Row}(A))$$

### How to Find Rank

Perform row reduction and count the number of non-zero rows (pivots).

### Numerical Example

$$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix}$$

Row reduce:
- $R_2 \leftarrow R_2 - 4R_1$: $[0, -3, -6]$
- $R_3 \leftarrow R_3 - 7R_1$: $[0, -6, -12]$
- $R_3 \leftarrow R_3 - 2R_2$: $[0, 0, 0]$

Two pivots, so $\text{rank}(A) = 2$.

```python
A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(np.linalg.matrix_rank(A))   # 2
```

### Full Rank vs. Rank-Deficient

| Term | Meaning |
|------|---------|
| **Full column rank** | rank = number of columns; all columns are independent |
| **Full row rank** | rank = number of rows; all rows are independent |
| **Full rank** | rank = min(rows, columns); as large as possible |
| **Rank-deficient** | rank < min(rows, columns); some redundancy |

---

## 6.3 Rank in Machine Learning

### Feature Selection and Redundancy

If your feature matrix $X$ is rank-deficient, it means some features are linear combinations of others. Those features add no new information!

```python
# Simulate correlated features
np.random.seed(42)
X = np.random.randn(100, 3)
X[:, 2] = 2 * X[:, 0] + X[:, 1]  # Feature 3 is a linear combo

print(np.linalg.matrix_rank(X))   # 2 (not 3!)
# Feature 3 is redundant -- the rank is only 2
```

**In Linear Regression:** If $X$ is rank-deficient, $X^T X$ is singular (not invertible), and the normal equations have no unique solution. Regularization (Ridge regression) fixes this by adding $\lambda I$, which makes $X^T X + \lambda I$ always invertible.

```python
from sklearn.linear_model import Ridge

# Ridge regression is robust even when X is rank-deficient
model = Ridge(alpha=1.0)
model.fit(X, y)
```

### In Deep Learning

**In Weights:** If a weight matrix $W$ has low rank, it means many neurons are doing essentially the same thing. This is the insight behind **LoRA (Low-Rank Adaptation)** for fine-tuning large language models!

LoRA decomposes a weight update as:

$$\Delta W = AB \quad \text{where } A \in \mathbb{R}^{d \times r}, B \in \mathbb{R}^{r \times k}, \; r \ll \min(d, k)$$

Instead of updating all $d \times k$ parameters, you only update $r(d + k)$ parameters -- much more efficient when $r$ is small!

```python
# LoRA-style low-rank parameterization
d, k, r = 768, 768, 8   # typical LLM dimensions

A = np.random.randn(d, r) * 0.01
B = np.zeros((r, k))

delta_W = A @ B   # shape (d, k), but only 2*768*8 = 12,288 parameters!
print(delta_W.shape)   # (768, 768) -- 589,824 parameters in full rank
print(d*r + r*k)       # 12,288 -- much fewer in low rank
```

### In Computer Vision

**In Convolutional Filters:** Convolutional layers can be factorized using low-rank decompositions for model compression. A 3x3 convolution filter can be approximated by two smaller 1x3 and 3x1 filters (rank-1 approximation of the filter), saving memory and compute.

### In Recommender Systems

**Matrix Factorization:** User-item rating matrices are huge but low rank (users tend to have similar preferences in groups). Factorize as $R \approx UV^T$ where $U$ and $V$ have $r$ columns. Netflix Prize was solved this way!

```python
# Low-rank matrix factorization for recommendations
n_users, n_items, r = 1000, 500, 10

# Instead of 1000x500 = 500,000 parameters:
U = np.random.randn(n_users, r)  # 10,000 parameters
V = np.random.randn(n_items, r)  # 5,000 parameters
R_approx = U @ V.T               # shape (1000, 500) -- 10x compression!
```

---

## 6.4 Rank Inequalities

These bounds on rank are useful to know:

$$\text{rank}(A) \leq \min(m, n) \quad \text{for } A \in \mathbb{R}^{m \times n}$$

$$\text{rank}(AB) \leq \min(\text{rank}(A), \text{rank}(B))$$

$$\text{rank}(A + B) \leq \text{rank}(A) + \text{rank}(B)$$

$$\text{rank}(A^T A) = \text{rank}(A A^T) = \text{rank}(A)$$

The last one is very useful! It means $X^T X$ has the same rank as $X$.

---

## 6.5 Numerical Rank and Condition Number

In practice, matrices are almost never exactly rank-deficient due to floating-point noise. Instead, we check **numerical rank** by counting singular values above a threshold.

The **condition number** of a matrix measures how close it is to being singular:

$$\kappa(A) = \frac{\sigma_{max}}{\sigma_{min}}$$

Where $\sigma$ are the singular values (Chapter 10).

- $\kappa(A) = 1$: perfectly conditioned (orthogonal matrix)
- $\kappa(A)$ very large: ill-conditioned (nearly singular, numerically unstable)
- $\kappa(A) = \infty$: singular

```python
A = np.array([[1, 2], [2, 4.0000001]])   # Nearly singular

print(np.linalg.matrix_rank(A))    # 2 (floating point noise)
print(np.linalg.cond(A))           # Very large! ill-conditioned

# Better rank estimate using threshold
sv = np.linalg.svd(A, compute_uv=False)
rank_numerical = np.sum(sv > 1e-10)
print(rank_numerical)   # 1 (essentially rank 1)
```

**In Deep Learning:** Ill-conditioned weight matrices cause **vanishing/exploding gradients** during backpropagation. Techniques like batch normalization, gradient clipping, and weight initialization strategies (Xavier/He init) are designed to keep the condition number of weight matrices manageable.

---

## 6.6 Rank and Information Content

Here's the deep insight: **rank measures the number of independent dimensions of information** in a matrix.

| Rank | Meaning |
|------|---------|
| High rank | Many independent directions; rich information |
| Low rank | Few independent directions; redundant/compressed |
| Rank 1 | All columns are multiples of one vector |

### Example: Rank-1 Outer Product

$$\mathbf{u} = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}, \quad \mathbf{v} = \begin{bmatrix} 4 \\ 5 \end{bmatrix}$$

$$\mathbf{u} \mathbf{v}^T = \begin{bmatrix} 4 & 5 \\ 8 & 10 \\ 12 & 15 \end{bmatrix}$$

This is a rank-1 matrix. Every row is a multiple of $[4, 5]$.

**In Transformers:** The output of a single attention head is a rank-1 update when you multiply keys and values. Multiple heads together give higher rank representations -- this is why multiple attention heads work better!

---

## 6.7 Checking Linear Independence in Practice

```python
def is_linearly_independent(vectors, tol=1e-10):
    """Check if a list of vectors are linearly independent."""
    M = np.column_stack(vectors)  # Make matrix with vectors as columns
    rank = np.linalg.matrix_rank(M, tol=tol)
    return rank == M.shape[1]

v1 = np.array([1, 0, 0])
v2 = np.array([0, 1, 0])
v3 = np.array([0, 0, 1])
v4 = np.array([1, 1, 0])  # v1 + v2, so dependent if we include all 4

print(is_linearly_independent([v1, v2, v3]))       # True
print(is_linearly_independent([v1, v2, v3, v4]))   # False

# Find rank of feature matrix
def count_independent_features(X, tol=1e-10):
    """Count the number of truly independent features in a dataset."""
    return np.linalg.matrix_rank(X, tol=tol)
```

---

## 6.8 Summary

| Concept | Definition | ML Implication |
|---------|-----------|----------------|
| Linearly dependent | One vector is a combo of others | Redundant features |
| Linearly independent | No vector is redundant | Useful diverse features |
| Rank | Max independent rows/cols | Effective dimensionality |
| Full rank | rank = min(m, n) | System has unique solution |
| Rank-deficient | rank < min(m, n) | Redundancy; unstable inverse |
| Condition number | $\sigma_{max}/\sigma_{min}$ | Numerical stability |
| Low-rank structure | Rank << dimensions | Compression opportunity (LoRA, SVD) |

---

## Key Takeaways

- Rank is the real dimensionality of information in a matrix.
- Rank-deficient feature matrices mean some features are redundant. Use PCA or check VIF scores.
- Low-rank structure in neural network weights is the key insight behind LoRA, knowledge distillation, and model compression.
- The condition number tells you how numerically stable a system is. Large condition number = trouble.
- In ML, we often intentionally impose low-rank structure (matrix factorization, LoRA) to reduce parameters while preserving model quality.
