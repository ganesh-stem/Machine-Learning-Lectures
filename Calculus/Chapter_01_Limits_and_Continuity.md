# Chapter 1: Limits, Continuity, and Derivatives

Calculus gives us the tools to understand how functions change. In ML, this is everything -- training is about finding where the loss function changes most rapidly and following that direction downhill.

---

## 1.1 Limits

The **limit** of $f(x)$ as $x \to a$ is the value $f(x)$ approaches (not necessarily equals):

$$\lim_{x \to a} f(x) = L$$

**Numerical Example:**

$f(x) = \frac{x^2 - 1}{x - 1}$. At $x=1$, this is $0/0$ (undefined). But the limit exists!

$$\lim_{x \to 1} \frac{x^2 - 1}{x - 1} = \lim_{x \to 1} \frac{(x+1)(x-1)}{x-1} = \lim_{x \to 1} (x+1) = 2$$

```python
import numpy as np

# Numerically verify the limit
f = lambda x: (x**2 - 1) / (x - 1)

for x in [0.9, 0.99, 0.999, 1.001, 1.01, 1.1]:
    print(f"f({x}) = {f(x):.6f}")   # all approach 2
```

**In ML:** Limits define derivatives (next section) and are used in analyzing convergence of optimization algorithms.

---

## 1.2 Continuity

$f$ is **continuous** at $a$ if:
1. $f(a)$ exists
2. $\lim_{x\to a} f(x)$ exists
3. $\lim_{x\to a} f(x) = f(a)$

**In ML:** Activation functions must be:
- Continuous (for gradient to be well-defined almost everywhere)
- Non-constant (to allow learning)
- Non-saturating if possible (to avoid vanishing gradients)

### Activation Functions and Continuity

```python
import numpy as np

# Sigmoid: smooth, continuous, saturates
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# ReLU: continuous but not differentiable at x=0
def relu(x):
    return np.maximum(0, x)

# Leaky ReLU: continuous, differentiable almost everywhere
def leaky_relu(x, alpha=0.01):
    return np.where(x >= 0, x, alpha * x)

# GELU (used in BERT, GPT): smooth approximation to ReLU
def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

x = np.linspace(-3, 3, 100)
print("Sigmoid range:", sigmoid(x).min().round(4), "to", sigmoid(x).max().round(4))
print("ReLU is non-negative:", np.all(relu(x) >= 0))
print("GELU at 0:", gelu(np.array([0.0]))[0])   # ~0 (ReLU gives exactly 0)
```

---

## 1.3 The Derivative

The **derivative** of $f$ at $x$:

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

This is the **instantaneous rate of change** -- the slope of the tangent line at $x$.

### Geometric Interpretation

The derivative is the slope of the curve at that point. If the slope is:
- Positive: function is increasing
- Negative: function is decreasing
- Zero: function has a local extremum (minimum or maximum)

### Numerical Example

$f(x) = x^3 - 2x + 1$. Compute $f'(2)$.

$$f'(x) = 3x^2 - 2 \quad \Rightarrow \quad f'(2) = 3(4) - 2 = 10$$

```python
# Numerical differentiation (finite differences)
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)

f = lambda x: x**3 - 2*x + 1
x0 = 2.0

numerical = numerical_derivative(f, x0)
analytical = 3*x0**2 - 2

print(f"Numerical derivative: {numerical:.8f}")
print(f"Analytical derivative: {analytical:.8f}")
print(f"Error: {abs(numerical - analytical):.2e}")
```

---

## 1.4 Differentiation Rules

### Basic Rules

| Rule | Formula |
|------|---------|
| Constant | $(c)' = 0$ |
| Power | $(x^n)' = nx^{n-1}$ |
| Constant multiple | $(cf)' = cf'$ |
| Sum | $(f+g)' = f' + g'$ |
| Product | $(fg)' = f'g + fg'$ |
| Quotient | $(f/g)' = (f'g - fg')/g^2$ |
| Chain | $(f(g(x)))' = f'(g(x)) \cdot g'(x)$ |

### Common Function Derivatives

| Function | Derivative |
|----------|-----------|
| $e^x$ | $e^x$ |
| $\ln(x)$ | $1/x$ |
| $\sin(x)$ | $\cos(x)$ |
| $\cos(x)$ | $-\sin(x)$ |
| $\sigma(x)$ (sigmoid) | $\sigma(x)(1-\sigma(x))$ |

**Numerical Example: Sigmoid Derivative**

$\sigma(x) = \frac{1}{1+e^{-x}}$

$$\sigma'(x) = \frac{e^{-x}}{(1+e^{-x})^2} = \sigma(x)(1-\sigma(x))$$

At $x=0$: $\sigma(0) = 0.5$, so $\sigma'(0) = 0.5 \times 0.5 = 0.25$ (maximum gradient!)

At $x=5$: $\sigma(5) \approx 0.993$, $\sigma'(5) \approx 0.993 \times 0.007 = 0.007$ (vanishing gradient!)

```python
def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

# Demonstrates vanishing gradient
x_vals = np.array([-10, -5, -2, 0, 2, 5, 10])
print("x | sigma | sigma'")
for x in x_vals:
    s = sigmoid(x)
    sd = sigmoid_derivative(x)
    print(f"{x:4d} | {s:.6f} | {sd:.8f}")
```

---

## 1.5 The Chain Rule (Backbone of Backpropagation!)

If $y = f(g(x))$, then:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx} \quad \text{where } u = g(x)$$

**This is the most important rule in deep learning!** Backpropagation is literally the chain rule applied repeatedly through layers.

### Numerical Example: Two-Layer Network

Forward pass: $x \to z_1 = Wx \to a_1 = \sigma(z_1) \to z_2 = Va_1 \to \hat{y} = z_2$

Loss: $\mathcal{L} = (\hat{y} - y)^2$

Backward pass using chain rule:

$$\frac{\partial \mathcal{L}}{\partial V} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z_2} \cdot \frac{\partial z_2}{\partial V} = 2(\hat{y}-y) \cdot 1 \cdot a_1^T$$

$$\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial a_1} \cdot \frac{\partial a_1}{\partial z_1} \cdot \frac{\partial z_1}{\partial W}$$

```python
import numpy as np

def manual_backprop(x, y_true, W, V, lr=0.01):
    """Manual backpropagation for 2-layer network."""
    # Forward pass
    z1 = W @ x
    a1 = sigmoid(z1)
    z2 = V @ a1
    y_hat = z2
    loss = np.mean((y_hat - y_true)**2)

    # Backward pass (chain rule)
    dL_dy_hat = 2 * (y_hat - y_true) / len(y_true)

    # Gradients for V
    dL_dz2 = dL_dy_hat
    dL_dV = np.outer(dL_dz2, a1)

    # Gradients for W
    dL_da1 = V.T @ dL_dz2
    dL_dz1 = dL_da1 * sigmoid_derivative(z1)
    dL_dW = np.outer(dL_dz1, x)

    return loss, dL_dW, dL_dV

# Test
np.random.seed(42)
d_in, d_hidden, d_out = 4, 8, 2
W = np.random.randn(d_hidden, d_in) * 0.1
V = np.random.randn(d_out, d_hidden) * 0.1
x = np.random.randn(d_in)
y = np.array([1.0, 0.0])

loss, dW, dV = manual_backprop(x, y, W, V)
print(f"Loss: {loss:.6f}")
print(f"Gradient norm dW: {np.linalg.norm(dW):.6f}")
print(f"Gradient norm dV: {np.linalg.norm(dV):.6f}")
```

---

## 1.6 Higher-Order Derivatives

The **second derivative** $f''(x)$ measures the rate of change of the slope (curvature):
- $f''(x) > 0$: concave up (bowl shape, local minimum possible)
- $f''(x) < 0$: concave down (hill shape, local maximum possible)
- $f''(x) = 0$: inflection point

**In ML:**
- Newton's method uses the second derivative (Hessian) for curvature-aware optimization
- Hessian eigenvalues determine if a critical point is a min, max, or saddle point

```python
# Second derivative for curvature analysis
f = lambda x: x**4 - 4*x**2 + 2   # has local min and max

f_prime = lambda x: 4*x**3 - 8*x
f_double_prime = lambda x: 12*x**2 - 8

# Critical points: f'(x) = 0 -> x = 0, ±sqrt(2)
crit_points = [0, np.sqrt(2), -np.sqrt(2)]

for x in crit_points:
    fp = f_prime(x)
    fpp = f_double_prime(x)
    nature = "minimum" if fpp > 0 else "maximum" if fpp < 0 else "inflection"
    print(f"x={x:7.4f}: f'={fp:.6f}, f''={fpp:.4f} -> {nature}")
```

---

## 1.7 L'Hopital's Rule

For $0/0$ or $\infty/\infty$ forms:

$$\lim_{x\to a} \frac{f(x)}{g(x)} = \lim_{x\to a} \frac{f'(x)}{g'(x)}$$

**In ML:** Used to analyze the behavior of activation functions and loss functions near boundaries.

Example: The gradient of softmax at the boundaries uses L'Hopital to verify it remains bounded.

---

## 1.8 Numerical Differentiation vs Automatic Differentiation

| Method | How | Pros | Cons |
|--------|-----|------|------|
| **Analytical** | By hand | Exact | Labor intensive |
| **Numerical** | Finite differences $\frac{f(x+h)-f(x)}{h}$ | Easy to implement | Slow, rounding errors |
| **Automatic diff (AD)** | Chain rule through computation graph | Exact, fast | Needs special framework |

PyTorch and TensorFlow use **automatic differentiation**:

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x**3 - 2*x + 1

# Automatically compute dy/dx using AD
y.backward()
print(f"dy/dx at x=2: {x.grad}")   # 3*4 - 2 = 10

# Neural network forward + backward
x_tensor = torch.randn(4, requires_grad=False)
W_tensor = torch.randn(3, 4, requires_grad=True)
b_tensor = torch.zeros(3, requires_grad=True)

z = W_tensor @ x_tensor + b_tensor
loss = z.sum()
loss.backward()

print(f"W gradient shape: {W_tensor.grad.shape}")   # (3, 4)
print(f"b gradient shape: {b_tensor.grad.shape}")   # (3,)
```

---

## Key Takeaways

- The derivative is the instantaneous rate of change -- the slope of the function at a point.
- The chain rule computes gradients through composed functions. Backpropagation IS the chain rule.
- The sigmoid derivative $\sigma'(x) = \sigma(x)(1-\sigma(x))$ vanishes for large $|x|$ -- this is the vanishing gradient problem.
- Higher derivatives give curvature information, used in Newton's method and saddle point detection.
- Use automatic differentiation (PyTorch, TensorFlow) in practice -- it applies the chain rule exactly through arbitrary computation graphs.
