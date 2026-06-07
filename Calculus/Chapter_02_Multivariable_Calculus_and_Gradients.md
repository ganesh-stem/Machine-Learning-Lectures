# Chapter 2: Multivariable Calculus and Gradients

ML models have millions of parameters. We need calculus that handles functions of many variables simultaneously. This chapter covers partial derivatives, gradients, and the Jacobian -- the tools that make training possible.

---

## 2.1 Partial Derivatives

For $f(x_1, x_2, \ldots, x_n)$, the **partial derivative** with respect to $x_i$ treats all other variables as constants:

$$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i+h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

### Numerical Example

$f(x, y) = x^2 y + 3xy^2$

$$\frac{\partial f}{\partial x} = 2xy + 3y^2$$

$$\frac{\partial f}{\partial y} = x^2 + 6xy$$

At $(x,y) = (2, 3)$:

$\frac{\partial f}{\partial x} = 2(2)(3) + 3(9) = 12 + 27 = 39$

$\frac{\partial f}{\partial y} = 4 + 6(2)(3) = 4 + 36 = 40$

```python
import numpy as np

def f(x, y):
    return x**2 * y + 3*x*y**2

def df_dx_numerical(x, y, h=1e-7):
    return (f(x+h, y) - f(x-h, y)) / (2*h)

def df_dy_numerical(x, y, h=1e-7):
    return (f(x, y+h) - f(x, y-h)) / (2*h)

x0, y0 = 2.0, 3.0
print(f"df/dx at (2,3): {df_dx_numerical(x0, y0):.4f}")   # 39
print(f"df/dy at (2,3): {df_dy_numerical(x0, y0):.4f}")   # 40
```

---

## 2.2 The Gradient

The **gradient** is the vector of all partial derivatives:

$$\nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

The gradient points in the direction of **steepest ascent**.

Going **negative gradient** = **steepest descent** -- this is gradient descent!

### Analogy: Hiking on a Mountain

Standing on a hillside, the gradient tells you which direction is straight uphill. To get down to the valley (loss minimum), walk in the opposite direction: negative gradient.

**In ML:** The gradient of the loss $\nabla_\theta \mathcal{L}(\theta)$ tells us how to adjust all parameters simultaneously to reduce the loss.

```python
# Gradient of a neural network loss
# Example: linear regression loss L = ||Xw - y||^2

np.random.seed(42)
n, d = 100, 5
X = np.random.randn(n, d)
y = np.random.randn(n)
w = np.random.randn(d)

# Forward pass
y_pred = X @ w
loss = np.mean((y_pred - y)**2)

# Gradient: dL/dw = (2/n) * X^T (Xw - y)
gradient = (2/n) * X.T @ (y_pred - y)

print(f"Loss: {loss:.6f}")
print(f"Gradient shape: {gradient.shape}")   # (5,)
print(f"Gradient norm: {np.linalg.norm(gradient):.6f}")
```

---

## 2.3 Gradient Descent

The most fundamental optimization algorithm:

$$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \nabla_\mathbf{w} \mathcal{L}(\mathbf{w}_t)$$

Where $\eta$ is the learning rate.

### Numerical Example

Minimize $f(x, y) = x^2 + 2y^2$ starting at $(3, 2)$.

$\nabla f = [2x, 4y]$. At $(3, 2)$: gradient = $[6, 8]$.

With $\eta = 0.1$: $(3, 2) - 0.1(6, 8) = (2.4, 1.2)$.

```python
def gradient_descent(f, grad_f, init, lr=0.1, n_steps=100):
    """Generic gradient descent."""
    x = np.array(init, dtype=float)
    history = [x.copy()]

    for step in range(n_steps):
        g = grad_f(x)
        x = x - lr * g
        history.append(x.copy())

        if step % 10 == 0:
            print(f"Step {step:3d}: f(x) = {f(x):.6f}, x = {x}")

    return x, np.array(history)

# Minimize f(x, y) = x^2 + 2y^2
f = lambda x: x[0]**2 + 2*x[1]**2
grad_f = lambda x: np.array([2*x[0], 4*x[1]])

x_opt, hist = gradient_descent(f, grad_f, init=[3.0, 2.0], lr=0.1, n_steps=30)
print(f"\nFinal: x = {x_opt}, f(x) = {f(x_opt):.10f}")   # should be ~[0, 0]
```

---

## 2.4 Directional Derivative

The rate of change of $f$ in direction $\mathbf{u}$ (unit vector):

$$D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x}) \cdot \mathbf{u} = \|\nabla f\|\cos\theta$$

Maximum when $\mathbf{u}$ is in the direction of $\nabla f$ ($\cos\theta = 1$).

**In ML:** The directional derivative tells you how fast the loss changes in any given direction in parameter space.

---

## 2.5 The Jacobian Matrix

For a vector-valued function $f: \mathbb{R}^n \to \mathbb{R}^m$, the **Jacobian** is the matrix of all partial derivatives:

$$J = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_n} \end{bmatrix}$$

Shape: $(m, n)$. The gradient is a special case (m=1): a row Jacobian.

### Numerical Example

$f: \mathbb{R}^2 \to \mathbb{R}^2$: $f(x,y) = [x^2 + y, \sin(x) + y^2]$

$$J = \begin{bmatrix} 2x & 1 \\ \cos(x) & 2y \end{bmatrix}$$

At $(1, 2)$:

$$J = \begin{bmatrix} 2 & 1 \\ \cos(1) & 4 \end{bmatrix} = \begin{bmatrix} 2 & 1 \\ 0.540 & 4 \end{bmatrix}$$

```python
def jacobian_numerical(f, x, h=1e-6):
    """Compute Jacobian numerically."""
    n = len(x)
    f0 = f(x)
    m = len(f0)
    J = np.zeros((m, n))

    for j in range(n):
        dx = np.zeros(n)
        dx[j] = h
        J[:, j] = (f(x + dx) - f(x - dx)) / (2*h)

    return J

f_vec = lambda x: np.array([x[0]**2 + x[1], np.sin(x[0]) + x[1]**2])
x0 = np.array([1.0, 2.0])

J = jacobian_numerical(f_vec, x0)
print("Jacobian at (1,2):")
print(J.round(4))

# Analytical
J_analytical = np.array([
    [2*x0[0], 1],
    [np.cos(x0[0]), 2*x0[1]]
])
print("\nAnalytical:")
print(J_analytical.round(4))
```

**In Deep Learning:** The Jacobian of each layer is multiplied together during backpropagation (chain rule = Jacobian product). For a neural network layer $f(x) = \sigma(Wx + b)$:

$$J = \text{diag}(\sigma'(z)) \cdot W$$

---

## 2.6 The Hessian Matrix

The **Hessian** $H$ is the matrix of second-order partial derivatives for $f: \mathbb{R}^n \to \mathbb{R}$:

$$H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$

The Hessian is always **symmetric** (Schwarz's theorem: mixed partials are equal).

### What the Hessian Tells You

At a critical point $\nabla f = 0$:
- $H$ positive definite (all eigenvalues > 0): **local minimum**
- $H$ negative definite (all eigenvalues < 0): **local maximum**
- $H$ indefinite (mixed eigenvalues): **saddle point**

```python
def hessian_numerical(f, x, h=1e-5):
    """Compute Hessian numerically."""
    n = len(x)
    H = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            xi_plus_xj = x.copy(); xi_plus_xj[i] += h; xi_plus_xj[j] += h
            xi_plus_xj_neg = x.copy(); xi_plus_xj_neg[i] += h; xi_plus_xj_neg[j] -= h
            xi_neg_xj = x.copy(); xi_neg_xj[i] -= h; xi_neg_xj[j] += h
            xi_neg_neg = x.copy(); xi_neg_neg[i] -= h; xi_neg_neg[j] -= h

            H[i,j] = (f(xi_plus_xj) - f(xi_plus_xj_neg) -
                      f(xi_neg_xj) + f(xi_neg_neg)) / (4*h**2)

    return H

# Loss landscape analysis
f_bowl = lambda x: x[0]**2 + 2*x[1]**2   # convex
f_saddle = lambda x: x[0]**2 - x[1]**2   # saddle

H_bowl = hessian_numerical(f_bowl, np.array([0.0, 0.0]))
H_saddle = hessian_numerical(f_saddle, np.array([0.0, 0.0]))

print("Hessian at bowl minimum:")
print(H_bowl.round(4))   # [[2, 0], [0, 4]] (all positive eigenvalues)
eigs_bowl = np.linalg.eigvalsh(H_bowl)
print(f"Eigenvalues: {eigs_bowl}")   # [2, 4] - positive definite = min!

print("\nHessian at saddle point:")
print(H_saddle.round(4))   # [[2, 0], [0, -2]] (mixed eigenvalues)
eigs_saddle = np.linalg.eigvalsh(H_saddle)
print(f"Eigenvalues: {eigs_saddle}")   # [-2, 2] - indefinite = saddle!
```

**In ML:**
- Deep networks have **many saddle points** in their loss landscape, not local minima. SGD with noise escapes saddle points!
- The condition number of the Hessian determines how hard the optimization problem is.
- **Newton's method** uses the Hessian: $\theta \leftarrow \theta - H^{-1}\nabla\mathcal{L}$

---

## 2.7 Gradient of Matrix/Vector Operations (Useful Identities)

These appear constantly in deriving gradients for ML:

| Expression | Gradient w.r.t. $\mathbf{x}$ |
|------------|------------------------------|
| $f = \mathbf{a}^T\mathbf{x}$ | $\mathbf{a}$ |
| $f = \mathbf{x}^T A \mathbf{x}$ | $(A + A^T)\mathbf{x}$, or $2A\mathbf{x}$ if $A$ symmetric |
| $f = \|\mathbf{x}\|^2 = \mathbf{x}^T\mathbf{x}$ | $2\mathbf{x}$ |
| $f = \|A\mathbf{x} - \mathbf{b}\|^2$ | $2A^T(A\mathbf{x} - \mathbf{b})$ |

```python
# Verify: gradient of ||Ax - b||^2 is 2A^T(Ax - b)
np.random.seed(42)
A = np.random.randn(5, 3)
b = np.random.randn(5)
x = np.random.randn(3)

# Analytical gradient
grad_analytical = 2 * A.T @ (A @ x - b)

# Numerical gradient
def loss(x):
    return np.sum((A @ x - b)**2)

grad_numerical = np.array([
    (loss(x + np.eye(3)[i]*1e-7) - loss(x - np.eye(3)[i]*1e-7)) / (2e-7)
    for i in range(3)
])

print("Analytical:", grad_analytical.round(6))
print("Numerical:", grad_numerical.round(6))
print("Match:", np.allclose(grad_analytical, grad_numerical, atol=1e-4))
```

---

## 2.8 Gradient w.r.t. Matrix Weights

For a linear layer $z = Wx$, the gradient of a scalar loss $\mathcal{L}$ w.r.t. $W$:

$$\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial z} \cdot x^T$$

```python
# Gradient of linear layer
batch_size = 32
d_in, d_out = 10, 5

X = np.random.randn(batch_size, d_in)
W = np.random.randn(d_out, d_in)

# Forward: Z = X @ W.T, shape (batch, d_out)
Z = X @ W.T

# Backward: dL/dW = dL/dZ^T @ X (summed over batch)
dL_dZ = np.random.randn(batch_size, d_out)   # gradient from upstream
dL_dW = dL_dZ.T @ X   # shape (d_out, d_in) = same as W

print(f"dL/dW shape: {dL_dW.shape}")   # (5, 10) = same as W
print(f"dL/dX shape: {(dL_dZ @ W).shape}")  # (32, 10) = same as X
```

---

## Key Takeaways

- Partial derivatives measure how a function changes in one variable while holding others fixed.
- The gradient is the vector of all partial derivatives -- it points in the direction of steepest ascent.
- Gradient descent moves parameters in the negative gradient direction to minimize the loss.
- The Jacobian is the matrix of all partial derivatives for vector-valued functions. Backpropagation chains Jacobians.
- The Hessian is the matrix of second derivatives. It captures curvature. Saddle points (common in deep learning) have indefinite Hessians.
- Deep learning gradients w.r.t. weight matrices have the form: gradient-from-above times input-to-below.
