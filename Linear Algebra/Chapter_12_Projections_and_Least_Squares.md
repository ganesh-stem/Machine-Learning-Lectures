# Chapter 12: Projections and Least Squares

Projections are about finding the "closest" point in a subspace to a given point. Least squares is about finding the best approximate solution when a system has no exact solution. These two ideas are deeply connected and are fundamental to regression, attention mechanisms, and optimization in ML.

---

## 12.1 Orthogonal Projection onto a Line

The **projection** of vector $\mathbf{b}$ onto vector $\mathbf{a}$ is the component of $\mathbf{b}$ in the direction of $\mathbf{a}$:

$$\text{proj}_{\mathbf{a}} \mathbf{b} = \frac{\mathbf{a}^T \mathbf{b}}{\mathbf{a}^T \mathbf{a}} \mathbf{a} = \frac{\mathbf{a} \mathbf{a}^T}{\mathbf{a}^T \mathbf{a}} \mathbf{b}$$

The scalar $\frac{\mathbf{a}^T \mathbf{b}}{\|\mathbf{a}\|}$ is the **signed length** of the projection.

### Analogy: Casting a Shadow

Imagine a vector $\mathbf{b}$ as a pole sticking up. The projection onto $\mathbf{a}$ is the shadow of the pole cast by light coming straight down perpendicular to $\mathbf{a}$. The shadow lies along $\mathbf{a}$.

### Numerical Example

$$\mathbf{a} = \begin{bmatrix} 4 \\ 2 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 2 \\ 3 \end{bmatrix}$$

$$\text{proj}_{\mathbf{a}} \mathbf{b} = \frac{\mathbf{a}^T \mathbf{b}}{\mathbf{a}^T \mathbf{a}} \mathbf{a} = \frac{(4)(2) + (2)(3)}{(4)^2 + (2)^2} \begin{bmatrix} 4 \\ 2 \end{bmatrix} = \frac{14}{20} \begin{bmatrix} 4 \\ 2 \end{bmatrix} = \begin{bmatrix} 2.8 \\ 1.4 \end{bmatrix}$$

The **error** (residual) vector is:

$$\mathbf{e} = \mathbf{b} - \text{proj}_{\mathbf{a}} \mathbf{b} = \begin{bmatrix} 2 - 2.8 \\ 3 - 1.4 \end{bmatrix} = \begin{bmatrix} -0.8 \\ 1.6 \end{bmatrix}$$

Verify $\mathbf{e} \perp \mathbf{a}$: $\mathbf{a}^T \mathbf{e} = (4)(-0.8) + (2)(1.6) = -3.2 + 3.2 = 0$. Confirmed!

```python
import numpy as np

a = np.array([4.0, 2.0])
b = np.array([2.0, 3.0])

proj = (np.dot(a, b) / np.dot(a, a)) * a
e = b - proj

print("Projection:", proj)      # [2.8, 1.4]
print("Error:", e)              # [-0.8, 1.6]
print("Orthogonal?", np.isclose(np.dot(a, e), 0))   # True
```

---

## 12.2 Projection Matrix

The projection operation $\mathbf{b} \mapsto \text{proj}_{\mathbf{a}} \mathbf{b}$ can be written as a matrix:

$$P = \frac{\mathbf{a} \mathbf{a}^T}{\mathbf{a}^T \mathbf{a}}$$

Then $\text{proj}_{\mathbf{a}} \mathbf{b} = P\mathbf{b}$.

### Properties

- $P^2 = P$ (projecting twice = projecting once)
- $P = P^T$ (symmetric)
- Eigenvalues are 0 or 1

### Numerical Example

$$\mathbf{a} = \begin{bmatrix} 4 \\ 2 \end{bmatrix}$$

$$P = \frac{1}{20} \begin{bmatrix} 4 \\ 2 \end{bmatrix} \begin{bmatrix} 4 & 2 \end{bmatrix} = \frac{1}{20} \begin{bmatrix} 16 & 8 \\ 8 & 4 \end{bmatrix} = \begin{bmatrix} 0.8 & 0.4 \\ 0.4 & 0.2 \end{bmatrix}$$

```python
a = np.array([[4.0], [2.0]])   # column vector
P = (a @ a.T) / (a.T @ a)

print("P:\n", P)
print("P is symmetric:", np.allclose(P, P.T))
print("P^2 = P:", np.allclose(P @ P, P))

b = np.array([2.0, 3.0])
print("Projection:", P @ b)    # [2.8, 1.4]
```

---

## 12.3 Projection onto a Subspace

More generally, project $\mathbf{b}$ onto the **column space** of matrix $A$ (a subspace spanned by columns of $A$):

$$P = A(A^T A)^{-1} A^T$$

The projected vector is $\hat{\mathbf{b}} = P\mathbf{b}$, and the residual is $\mathbf{e} = \mathbf{b} - \hat{\mathbf{b}}$.

The residual is always orthogonal to the column space of $A$: $A^T \mathbf{e} = \mathbf{0}$.

### Numerical Example

Project $\mathbf{b} = [1, 2, 3]^T$ onto the plane spanned by $\mathbf{a}_1 = [1, 0, 0]^T$ and $\mathbf{a}_2 = [0, 1, 0]^T$:

$$A = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 0 & 0 \end{bmatrix}$$

$$A^T A = I, \quad P = A I A^T = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{bmatrix}$$

$$\hat{\mathbf{b}} = P\mathbf{b} = \begin{bmatrix} 1 \\ 2 \\ 0 \end{bmatrix}$$

This is just dropping the $z$-component -- projecting onto the $xy$-plane. Makes sense!

```python
A = np.array([[1, 0], [0, 1], [0, 0]], dtype=float)
b = np.array([1, 2, 3], dtype=float)

# Projection matrix
P = A @ np.linalg.inv(A.T @ A) @ A.T

b_hat = P @ b
residual = b - b_hat

print("Projection:", b_hat)    # [1, 2, 0]
print("Residual:", residual)   # [0, 0, 3]
print("Orthogonal?", np.allclose(A.T @ residual, 0))   # True
```

---

## 12.4 Least Squares: The Connection

When $A\mathbf{x} = \mathbf{b}$ has no solution (overdetermined system), we want the **closest** approximation. The error is:

$$\mathbf{e} = \mathbf{b} - A\hat{\mathbf{x}}$$

We want to minimize $\|\mathbf{e}\|^2 = \|\mathbf{b} - A\hat{\mathbf{x}}\|^2$.

The minimum error occurs when $A\hat{\mathbf{x}}$ is the **projection** of $\mathbf{b}$ onto the column space of $A$.

Setting the residual perpendicular to the column space: $A^T \mathbf{e} = 0$:

$$A^T (\mathbf{b} - A\hat{\mathbf{x}}) = 0$$

$$\boxed{A^T A \hat{\mathbf{x}} = A^T \mathbf{b}}$$

These are the **Normal Equations**! The solution is:

$$\hat{\mathbf{x}} = (A^T A)^{-1} A^T \mathbf{b} = A^+ \mathbf{b}$$

### Numerical Example: Fitting a Line

Points: $(1, 2), (2, 3), (3, 5)$. Fit the line $y = mx + b$.

$$A = \begin{bmatrix} 1 & 1 \\ 2 & 1 \\ 3 & 1 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 2 \\ 3 \\ 5 \end{bmatrix}$$

Normal equations:

$$A^T A = \begin{bmatrix} 14 & 6 \\ 6 & 3 \end{bmatrix}, \quad A^T \mathbf{b} = \begin{bmatrix} 23 \\ 10 \end{bmatrix}$$

Solving: $\hat{\mathbf{x}} = [1.5, 0.333]^T$. Best fit line: $y = 1.5x + 0.333$.

```python
# Three points
A = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)  # [x, 1]
b = np.array([2, 3, 5], dtype=float)

# Normal equations (explicit)
ATA = A.T @ A
ATb = A.T @ b
x_hat = np.linalg.solve(ATA, ATb)
print("Slope:", x_hat[0], "Intercept:", x_hat[1])   # 1.5, 0.333

# Using lstsq (more numerically stable)
x_hat2, residuals, rank, sv = np.linalg.lstsq(A, b, rcond=None)
print("lstsq solution:", x_hat2)    # same result

# Prediction
x_pred = np.array([4.0, 1.0])   # x=4
y_pred = x_hat @ x_pred
print("Prediction at x=4:", y_pred)   # 1.5*4 + 0.333 = 6.333
```

---

## 12.5 Linear Regression is Least Squares

The standard formulation of **ordinary least squares** regression:

$$\hat{\mathbf{w}} = \arg\min_{\mathbf{w}} \|X\mathbf{w} - \mathbf{y}\|^2 = (X^T X)^{-1} X^T \mathbf{y}$$

```python
from sklearn.linear_model import LinearRegression
import numpy as np

# Generate data
np.random.seed(42)
n = 100
X_data = np.random.randn(n, 3)
true_w = np.array([1.5, -0.8, 2.1])
y_data = X_data @ true_w + 0.1 * np.random.randn(n)

# Method 1: Direct normal equations
X_aug = np.column_stack([X_data, np.ones(n)])   # add bias
w_hat = np.linalg.solve(X_aug.T @ X_aug, X_aug.T @ y_data)
print("Normal equations:", w_hat[:3])

# Method 2: lstsq (preferred)
w_hat2, _, _, _ = np.linalg.lstsq(X_aug, y_data, rcond=None)
print("lstsq:", w_hat2[:3])

# Method 3: sklearn
reg = LinearRegression()
reg.fit(X_data, y_data)
print("sklearn:", reg.coef_)
```

---

## 12.6 Ridge Regression: Regularized Least Squares

When $X^T X$ is singular or ill-conditioned, add regularization:

$$\hat{\mathbf{w}} = \arg\min_{\mathbf{w}} \|X\mathbf{w} - \mathbf{y}\|^2 + \lambda\|\mathbf{w}\|^2$$

Solution: $\hat{\mathbf{w}} = (X^T X + \lambda I)^{-1} X^T \mathbf{y}$

Adding $\lambda I$ makes the matrix invertible and better-conditioned!

```python
def ridge_regression(X, y, lam=1.0):
    """Ridge regression via normal equations."""
    n, d = X.shape
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)

# Compare Ridge for different lambda values
lambdas = [0.001, 0.1, 1.0, 10.0]
for lam in lambdas:
    w = ridge_regression(X_data, y_data, lam)
    y_pred = X_data @ w
    mse = np.mean((y_pred - y_data)**2)
    print(f"lambda={lam}: MSE={mse:.4f}, ||w||={np.linalg.norm(w):.4f}")
```

---

## 12.7 QR Decomposition for Stable Least Squares

The normal equations approach suffers from squaring the condition number of $X$. Using QR is twice as stable:

Given $A = QR$ (thin QR):

$$A^T A \hat{\mathbf{x}} = A^T \mathbf{b}$$
$$(QR)^T QR \hat{\mathbf{x}} = (QR)^T \mathbf{b}$$
$$R^T Q^T Q R \hat{\mathbf{x}} = R^T Q^T \mathbf{b}$$
$$R^T R \hat{\mathbf{x}} = R^T Q^T \mathbf{b}$$
$$R \hat{\mathbf{x}} = Q^T \mathbf{b}$$

Just solve the triangular system $R\hat{\mathbf{x}} = Q^T \mathbf{b}$!

```python
def lstsq_qr(A, b):
    """Numerically stable least squares via QR."""
    Q, R = np.linalg.qr(A)        # thin QR
    Qtb = Q.T @ b                  # Q^T b
    x = np.linalg.solve(R, Qtb)   # triangular solve
    return x

A_test = np.column_stack([X_data, np.ones(100)])
w_qr = lstsq_qr(A_test, y_data)
print("QR least squares:", w_qr[:3])   # same as normal equations
```

---

## 12.8 Projection in Attention Mechanisms

The scaled dot-product attention in Transformers is fundamentally a projection operation!

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

Each row of $QK^T$ computes a weighted combination (a "soft projection") of the keys. The softmax distributes weight across keys, and the output is a weighted combination of values.

```python
def scaled_dot_product_attention(Q, K, V):
    """
    Q, K, V: shape (seq_len, d_k)
    Returns: shape (seq_len, d_v)
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)           # (seq_len, seq_len)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = weights / weights.sum(axis=-1, keepdims=True)   # softmax
    output = weights @ V                        # (seq_len, d_v)
    return output, weights

# Example: 5 tokens, 8-dim keys/queries, 16-dim values
seq_len, d_k, d_v = 5, 8, 16
Q = np.random.randn(seq_len, d_k)
K = np.random.randn(seq_len, d_k)
V = np.random.randn(seq_len, d_v)

output, attn_weights = scaled_dot_product_attention(Q, K, V)
print("Output shape:", output.shape)       # (5, 16)
print("Attention weights shape:", attn_weights.shape)   # (5, 5)
```

---

## 12.9 Gram-Schmidt Orthogonalization

Gram-Schmidt converts any set of linearly independent vectors into an **orthonormal** set spanning the same space. This is the algorithm behind QR decomposition!

Given $\{\mathbf{a}_1, \mathbf{a}_2, \ldots, \mathbf{a}_k\}$:

1. $\mathbf{u}_1 = \mathbf{a}_1 / \|\mathbf{a}_1\|$
2. $\mathbf{u}_2 = \mathbf{a}_2 - (\mathbf{a}_2^T \mathbf{u}_1)\mathbf{u}_1$, then normalize
3. $\mathbf{u}_3 = \mathbf{a}_3 - (\mathbf{a}_3^T \mathbf{u}_1)\mathbf{u}_1 - (\mathbf{a}_3^T \mathbf{u}_2)\mathbf{u}_2$, then normalize
4. ...etc

### Numerical Example

$$\mathbf{a}_1 = \begin{bmatrix} 1 \\ 1 \\ 0 \end{bmatrix}, \quad \mathbf{a}_2 = \begin{bmatrix} 1 \\ 0 \\ 1 \end{bmatrix}$$

**Step 1:** $\mathbf{u}_1 = \mathbf{a}_1 / \|\mathbf{a}_1\| = [1/\sqrt{2}, 1/\sqrt{2}, 0]^T$

**Step 2:** Remove component along $\mathbf{u}_1$:

$\mathbf{v}_2 = \mathbf{a}_2 - (\mathbf{a}_2^T \mathbf{u}_1)\mathbf{u}_1 = [1,0,1]^T - \frac{1}{\sqrt{2}} \cdot \frac{1}{\sqrt{2}}[1,1,0]^T = [1,0,1]^T - [0.5, 0.5, 0]^T = [0.5, -0.5, 1]^T$

$\mathbf{u}_2 = \mathbf{v}_2 / \|\mathbf{v}_2\| = [0.5, -0.5, 1] / \sqrt{1.5} = [0.408, -0.408, 0.816]^T$

```python
def gram_schmidt(A):
    """QR via Gram-Schmidt orthogonalization."""
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))

    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ A[:, j]
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]

    return Q, R

A = np.array([[1, 1], [1, 0], [0, 1]], dtype=float)
Q, R = gram_schmidt(A)

print("Q (orthonormal columns):\n", Q)
print("R (upper triangular):\n", R)
print("Q^T Q = I:", np.allclose(Q.T @ Q, np.eye(2)))
print("A = QR:", np.allclose(A, Q @ R))
```

---

## 12.10 Summary

| Concept | Formula | ML Use |
|---------|---------|--------|
| Projection onto line | $\frac{\mathbf{a}\mathbf{a}^T}{\mathbf{a}^T\mathbf{a}}\mathbf{b}$ | Attention scores, feature projection |
| Projection matrix | $P = A(A^TA)^{-1}A^T$ | Regression, Gram-Schmidt |
| Normal equations | $A^TA\hat{x} = A^Tb$ | Linear regression |
| Ridge regression | $(A^TA + \lambda I)\hat{x} = A^Tb$ | Regularized regression |
| QR least squares | $R\hat{x} = Q^Tb$ | Numerically stable fitting |
| Gram-Schmidt | Build orthonormal basis | QR decomposition |
| Attention | Softmax$(QK^T/\sqrt{d_k})V$ | Transformer self-attention |

---

## Key Takeaways

- Projection finds the "shadow" of a vector onto a subspace -- the closest point in the subspace to the original vector.
- The residual (error) is always perpendicular to the subspace you project onto. This geometric fact IS the normal equations.
- Least squares regression is projection of the target vector $\mathbf{y}$ onto the column space of the feature matrix $X$.
- QR decomposition gives a numerically stable way to solve least squares -- prefer it over explicit normal equations.
- Transformer attention is a soft projection: each output token is a weighted projection of value vectors, with weights computed from query-key dot products.
