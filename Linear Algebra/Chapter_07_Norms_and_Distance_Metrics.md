# Chapter 7: Norms and Distance Metrics

Norms measure the "size" or "length" of a vector or matrix. Distance metrics measure how far apart two points are. These concepts power loss functions, regularization, similarity search, and much more in ML.

---

## 7.1 What Is a Norm?

A **norm** $\|\cdot\|$ maps a vector to a non-negative scalar and satisfies:

1. **Non-negativity:** $\|\mathbf{v}\| \geq 0$, with $\|\mathbf{v}\| = 0$ if and only if $\mathbf{v} = \mathbf{0}$
2. **Scaling:** $\|c\mathbf{v}\| = |c| \|\mathbf{v}\|$
3. **Triangle inequality:** $\|\mathbf{u} + \mathbf{v}\| \leq \|\mathbf{u}\| + \|\mathbf{v}\|$

### Analogy: Measuring Distance in Different Ways

Imagine you are in a city and want to measure the distance from point A to point B:
- **L2 norm:** straight-line (Euclidean) distance as the crow flies
- **L1 norm:** distance if you must walk along city blocks (Manhattan distance)
- **L-infinity norm:** the furthest you have to travel in any single direction

All three are valid "distances" with different properties.

---

## 7.2 The Lp Family of Norms

The family of $L_p$ norms for a vector $\mathbf{x} = [x_1, x_2, \ldots, x_n]^T$:

$$\|\mathbf{x}\|_p = \left(\sum_{i=1}^n |x_i|^p \right)^{1/p}$$

### L1 Norm (Manhattan Norm)

$$\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i| = |x_1| + |x_2| + \ldots + |x_n|$$

**Numerical Example:**

$$\mathbf{x} = \begin{bmatrix} 3 \\ -4 \\ 1 \end{bmatrix} \quad \Rightarrow \quad \|\mathbf{x}\|_1 = |3| + |-4| + |1| = 8$$

**In ML:**
- **L1 regularization (Lasso):** $\text{Loss} + \lambda \|\mathbf{w}\|_1$. Promotes **sparsity** -- many weights become exactly zero. This is automatic feature selection!
- **Sparse autoencoders:** Encourage sparse activations using L1 penalty.
- **Image processing:** Total variation (TV) regularization uses L1 for edge-preserving denoising.
- **Robust regression (MAE):** L1 loss is less sensitive to outliers than L2.

```python
import numpy as np

x = np.array([3, -4, 1])

l1 = np.linalg.norm(x, ord=1)
print(l1)   # 8.0

# Lasso regularization loss
def lasso_loss(y_pred, y_true, weights, lam=0.01):
    mse = np.mean((y_pred - y_true)**2)
    l1_reg = lam * np.sum(np.abs(weights))
    return mse + l1_reg
```

### L2 Norm (Euclidean Norm)

$$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2} = \sqrt{\mathbf{x}^T \mathbf{x}}$$

**Numerical Example:**

$$\mathbf{x} = \begin{bmatrix} 3 \\ -4 \end{bmatrix} \quad \Rightarrow \quad \|\mathbf{x}\|_2 = \sqrt{3^2 + (-4)^2} = \sqrt{9 + 16} = \sqrt{25} = 5$$

**In ML:**
- **L2 regularization (Ridge / Weight Decay):** $\text{Loss} + \lambda \|\mathbf{w}\|_2^2$. Keeps weights small, shrinks but rarely zeros. Default regularization in most optimizers (AdamW uses L2!).
- **Mean Squared Error (MSE):** $\text{MSE} = \frac{1}{n}\|y - \hat{y}\|_2^2$. The most common regression loss.
- **Gradient norm:** Used in gradient clipping to prevent exploding gradients.
- **Cosine similarity:** Based on the ratio of dot product to L2 norms.

```python
x = np.array([3, -4])

l2 = np.linalg.norm(x)           # default is L2
l2_sq = np.dot(x, x)             # L2 squared (faster, no sqrt)

print(l2)      # 5.0
print(l2_sq)   # 25

# Gradient clipping (PyTorch-style)
def clip_gradients(grads, max_norm=1.0):
    total_norm = np.sqrt(sum(np.sum(g**2) for g in grads))
    clip_coef = max_norm / max(total_norm, max_norm)
    return [g * clip_coef for g in grads]
```

### L-Infinity Norm (Chebyshev Norm)

$$\|\mathbf{x}\|_\infty = \max_i |x_i|$$

Just the largest absolute value.

**Numerical Example:**

$$\mathbf{x} = \begin{bmatrix} 3 \\ -4 \\ 1 \end{bmatrix} \quad \Rightarrow \quad \|\mathbf{x}\|_\infty = \max(3, 4, 1) = 4$$

```python
l_inf = np.linalg.norm(x, ord=np.inf)
print(l_inf)   # 4.0
```

**In ML:** Used in adversarial attacks. An adversarial perturbation bounded by $\|\delta\|_\infty \leq \epsilon$ means every pixel changes by at most $\epsilon$. (FGSM attack uses L-infinity bound.)

### Comparison at a Glance

For $\mathbf{x} = [3, 4]^T$:

| Norm | Formula | Value |
|------|---------|-------|
| $\|\mathbf{x}\|_1$ | $3 + 4$ | 7 |
| $\|\mathbf{x}\|_2$ | $\sqrt{9 + 16}$ | 5 |
| $\|\mathbf{x}\|_\infty$ | $\max(3, 4)$ | 4 |

Always: $\|\mathbf{x}\|_\infty \leq \|\mathbf{x}\|_2 \leq \|\mathbf{x}\|_1$

---

## 7.3 Unit Vectors and Normalization

A **unit vector** has L2 norm equal to 1. To normalize a vector:

$$\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$

### Numerical Example

$$\mathbf{v} = \begin{bmatrix} 3 \\ 4 \end{bmatrix}, \quad \|\mathbf{v}\|_2 = 5, \quad \hat{\mathbf{v}} = \begin{bmatrix} 0.6 \\ 0.8 \end{bmatrix}$$

**In Deep Learning and Computer Vision:**
- **Feature normalization:** Normalizing input features to unit norm.
- **Layer Normalization, Batch Normalization:** Normalize activations so they don't grow uncontrollably.
- **Embedding normalization:** Word embeddings and image embeddings are often L2-normalized before computing cosine similarity.
- **Face recognition (ArcFace, CosFace):** Normalize both feature vectors and weight vectors before computing classification scores.

```python
def normalize(v):
    return v / np.linalg.norm(v)

v = np.array([3.0, 4.0])
v_norm = normalize(v)
print(v_norm)                     # [0.6, 0.8]
print(np.linalg.norm(v_norm))     # 1.0

# Normalize rows of a matrix (batch normalization idea)
X = np.random.randn(100, 32)   # 100 samples, 32 features
X_normalized = X / np.linalg.norm(X, axis=1, keepdims=True)
print(np.linalg.norm(X_normalized, axis=1)[:5])   # all ~1.0
```

---

## 7.4 Cosine Similarity

Cosine similarity measures the **angle** between two vectors (ignores magnitude, cares only about direction):

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$$

- Value of 1: vectors point in the same direction (identical direction)
- Value of 0: vectors are perpendicular (orthogonal, unrelated)
- Value of -1: vectors point in opposite directions

### Numerical Example

$$\mathbf{a} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

$$\cos\theta = \frac{1 \cdot 1 + 0 \cdot 1}{\sqrt{1} \cdot \sqrt{2}} = \frac{1}{\sqrt{2}} \approx 0.707 \quad (\theta = 45°)$$

**In ML/NLP:**
- **Word embeddings:** Words with similar meaning have high cosine similarity. "king" and "queen" are close; "king" and "broccoli" are not.
- **Sentence transformers:** Compare sentence embeddings using cosine similarity.
- **Image retrieval:** Find similar images by comparing CNN feature vectors.
- **Recommendation systems:** Cosine similarity between user/item vectors.
- **Transformer attention:** Scaled dot-product attention computes cosine similarity (scaled by $\sqrt{d_k}$).

```python
from sklearn.metrics.pairwise import cosine_similarity

a = np.array([[1, 0, 1, 0]])
b = np.array([[1, 1, 0, 0]])

sim = cosine_similarity(a, b)
print(sim)   # [[0.5]]

# From scratch
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(cosine_sim(a[0], b[0]))   # 0.5
```

---

## 7.5 Matrix Norms

Norms for matrices instead of vectors.

### Frobenius Norm

The most common matrix norm. Like L2 norm but for matrices:

$$\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\text{tr}(A^T A)}$$

**Numerical Example:**

$$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \quad \Rightarrow \quad \|A\|_F = \sqrt{1 + 4 + 9 + 16} = \sqrt{30} \approx 5.48$$

**In ML:**
- **Weight regularization:** Penalizing $\|W\|_F^2$ is equivalent to L2 regularization on all weights.
- **Matrix factorization loss:** $\|R - UV^T\|_F^2$ in recommender systems.
- **Low-rank approximation error:** SVD gives the best approximation in Frobenius norm (Chapter 10).
- **Gradient norms:** Monitor $\|G\|_F$ to track training stability.

```python
A = np.array([[1, 2], [3, 4]], dtype=float)
frob = np.linalg.norm(A, 'fro')    # Frobenius norm
print(frob)   # 5.477

# Weight regularization
def weight_decay_loss(W, lam=1e-4):
    return lam * np.linalg.norm(W, 'fro')**2
```

### Spectral Norm (L2 Matrix Norm)

$$\|A\|_2 = \sigma_{\max}(A)$$

The largest singular value of $A$. Measures how much $A$ can stretch a vector.

**In Deep Learning:**
- **Spectral Normalization:** Divide each layer's weight matrix by its spectral norm to ensure the Lipschitz constant is bounded. Used in GANs (SNGAN) to stabilize discriminator training.
- **Stability analysis:** Neural networks with small spectral norms in each layer are more stable.

```python
def spectral_norm(W):
    sv = np.linalg.svd(W, compute_uv=False)
    return sv[0]   # Largest singular value

W = np.random.randn(64, 64)
print(spectral_norm(W))   # ~8-12 for random matrix

# Normalize: W_normalized has spectral norm = 1
W_sn = W / spectral_norm(W)
print(spectral_norm(W_sn))   # 1.0
```

### Nuclear Norm (Trace Norm)

$$\|A\|_* = \sum_i \sigma_i(A)$$

Sum of all singular values.

**In ML:** Nuclear norm minimization promotes low-rank solutions. Used in matrix completion problems (like collaborative filtering). It's the convex relaxation of the rank function.

---

## 7.6 Distance Metrics

Distances are built from norms: $d(\mathbf{x}, \mathbf{y}) = \|\mathbf{x} - \mathbf{y}\|$.

| Metric | Formula | Properties |
|--------|---------|-----------|
| Euclidean (L2) | $\sqrt{\sum_i (x_i - y_i)^2}$ | Straight-line distance |
| Manhattan (L1) | $\sum_i |x_i - y_i|$ | Grid distance |
| Chebyshev (L-inf) | $\max_i |x_i - y_i|$ | Chess king moves |
| Cosine distance | $1 - \cos\theta$ | Ignores magnitude |
| Mahalanobis | $\sqrt{(\mathbf{x}-\mathbf{y})^T \Sigma^{-1} (\mathbf{x}-\mathbf{y})}$ | Accounts for correlations |

### Mahalanobis Distance

The **Mahalanobis distance** accounts for the covariance structure of the data. Points that are "statistically close" are close in Mahalanobis distance, even if they're far in Euclidean distance.

**In ML:**
- **Anomaly detection:** Mahalanobis distance from the mean detects outliers.
- **Few-shot learning:** Prototypical networks use Mahalanobis distance to compare feature vectors.

```python
from scipy.spatial.distance import mahalanobis

# Example: 2D data with correlations
data = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [10, 1]])  # last is outlier
mean = data.mean(axis=0)
cov = np.cov(data.T)
inv_cov = np.linalg.inv(cov)

distances = [mahalanobis(x, mean, inv_cov) for x in data]
print(distances)   # Last point has much larger distance (outlier!)
```

---

## 7.7 Applications Summary

| Use Case | Norm/Distance | Where |
|----------|--------------|-------|
| Regression loss (MSE) | L2 squared | All regression |
| Robust regression loss (MAE) | L1 | Outlier-resistant regression |
| Weight regularization L2 | L2 (Ridge) | All neural nets (AdamW) |
| Weight regularization L1 | L1 (Lasso) | Feature selection |
| Gradient clipping | L2 | RNNs, transformers |
| Embedding similarity | Cosine | NLP, vision retrieval |
| GAN stability | Spectral norm | SNGAN, StyleGAN |
| Matrix factorization | Frobenius | Recommender systems |
| Low-rank enforcement | Nuclear norm | Matrix completion |
| Adversarial robustness | L-infinity | Adversarial attacks/defenses |
| Outlier detection | Mahalanobis | Anomaly detection |
| Nearest neighbor search | L2 or cosine | kNN, FAISS, retrieval |

---

## Key Takeaways

- L1 norm promotes sparsity (Lasso), L2 norm promotes small smooth weights (Ridge).
- Cosine similarity measures direction, ignoring magnitude. It's the gold standard for embedding comparisons in NLP and vision.
- The Frobenius norm is the L2 norm for matrices. Regularizing $\|W\|_F^2$ is weight decay.
- Spectral norm bounds how much a matrix can stretch vectors. Crucial for GAN and deep net stability.
- The right norm/metric depends on your problem. L2 is default; switch to L1 when you suspect outliers or want sparsity.
