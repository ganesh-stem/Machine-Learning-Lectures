# Chapter 4: Integration, Taylor Series, and Approximations

Integration computes areas, probabilities, and expectations. Taylor series approximate complex functions with polynomials. Both are used throughout ML theory -- from computing partition functions to approximating activation functions.

---

## 4.1 The Integral

The **definite integral** is the area under the curve:

$$\int_a^b f(x) dx = \lim_{n\to\infty} \sum_{i=1}^n f(x_i) \Delta x$$

The **Fundamental Theorem of Calculus:**

$$\int_a^b f'(x) dx = f(b) - f(a), \quad \text{and} \quad \frac{d}{dx}\int_a^x f(t)dt = f(x)$$

### In ML: Probabilities Are Integrals

For a continuous random variable with PDF $f(x)$:

$$P(a \leq X \leq b) = \int_a^b f(x) dx$$

The normalization constraint $\int_{-\infty}^\infty f(x) dx = 1$ is an integral.

Expected values are integrals: $E[g(X)] = \int g(x) f(x) dx$

```python
import numpy as np
from scipy import integrate
from scipy.stats import norm

# Probability as integral
mu, sigma = 0, 1
p_within_1sigma, _ = integrate.quad(lambda x: norm.pdf(x, mu, sigma), -1, 1)
print(f"P(-1 < X < 1) = {p_within_1sigma:.6f}")   # 0.6827

# Expected value as integral
E_X2, _ = integrate.quad(lambda x: x**2 * norm.pdf(x, mu, sigma), -np.inf, np.inf)
print(f"E[X^2] = {E_X2:.6f}")   # 1.0 (for standard normal)

# Entropy as integral
entropy, _ = integrate.quad(
    lambda x: -norm.pdf(x, mu, sigma) * np.log(norm.pdf(x, mu, sigma) + 1e-300),
    -np.inf, np.inf
)
print(f"Entropy of N(0,1) = {entropy:.6f}")   # 0.5*ln(2*pi*e) ≈ 1.4189
```

---

## 4.2 Numerical Integration

When integrals can't be solved analytically, use numerical methods.

### Riemann Sum (Rectangle Rule)

$$\int_a^b f(x) dx \approx \sum_{i=0}^{n-1} f(a + i\Delta x) \cdot \Delta x$$

### Trapezoidal Rule (Better)

$$\int_a^b f(x) dx \approx \sum_{i=0}^{n-1} \frac{f(x_i)+f(x_{i+1})}{2} \cdot \Delta x$$

### Simpson's Rule (Even Better)

Uses quadratic interpolation within each interval.

```python
def riemann_sum(f, a, b, n=1000):
    x = np.linspace(a, b, n, endpoint=False)
    dx = (b - a) / n
    return np.sum(f(x)) * dx

def trapezoidal(f, a, b, n=1000):
    x = np.linspace(a, b, n)
    y = f(x)
    return np.trapz(y, x)

def simpsons(f, a, b, n=1000):
    if n % 2:
        n += 1  # n must be even
    return integrate.simpson(f(np.linspace(a, b, n+1)), np.linspace(a, b, n+1))

f = lambda x: np.sin(x)
true_value = 2.0   # integral of sin from 0 to pi

for method_name, method in [("Riemann", riemann_sum), ("Trapezoidal", trapezoidal)]:
    result = method(f, 0, np.pi, 100)
    print(f"{method_name} (n=100): {result:.8f}, error={abs(result-true_value):.2e}")
```

---

## 4.3 Integration in ML

### Normalizing Constants (Partition Functions)

In probabilistic models, we often need to normalize:

$$p(x|\theta) = \frac{\tilde{p}(x|\theta)}{Z(\theta)}, \quad Z(\theta) = \int \tilde{p}(x|\theta) dx$$

Computing $Z$ is often intractable -- this is WHY variational inference and MCMC exist!

### Expectation in RL

The expected return in RL is an integral over trajectories:

$$J(\pi) = E_\tau[\sum_t r_t] = \int \pi(\tau) \sum_t r_t d\tau$$

Policy gradient methods estimate this integral via Monte Carlo.

### Gaussian Integral (Key Result)

$$\int_{-\infty}^{\infty} e^{-ax^2} dx = \sqrt{\frac{\pi}{a}}$$

This result is used everywhere -- in computing Gaussian normalization constants, in Bayesian linear regression, and in the analysis of neural network weight initialization.

```python
# Verify Gaussian integral numerically
a = 2.0
true_value = np.sqrt(np.pi / a)

result, error = integrate.quad(lambda x: np.exp(-a * x**2), -np.inf, np.inf)
print(f"Gaussian integral: {result:.8f}")
print(f"Analytical: {true_value:.8f}")
print(f"Relative error: {abs(result - true_value) / true_value:.2e}")
```

---

## 4.4 Taylor Series

A function can be approximated near point $a$ by a polynomial (the Taylor series):

$$f(x) = f(a) + f'(a)(x-a) + \frac{f''(a)}{2!}(x-a)^2 + \frac{f'''(a)}{3!}(x-a)^3 + \ldots$$

$$f(x) = \sum_{n=0}^{\infty} \frac{f^{(n)}(a)}{n!}(x-a)^n$$

Around $a=0$ (Maclaurin series):

| Function | Taylor Series |
|----------|--------------|
| $e^x$ | $1 + x + x^2/2! + x^3/3! + \ldots$ |
| $\sin(x)$ | $x - x^3/3! + x^5/5! - \ldots$ |
| $\cos(x)$ | $1 - x^2/2! + x^4/4! - \ldots$ |
| $\ln(1+x)$ | $x - x^2/2 + x^3/3 - \ldots$ for $|x|<1$ |
| $\frac{1}{1-x}$ | $1 + x + x^2 + x^3 + \ldots$ for $|x|<1$ |

### Numerical Example

Approximate $e^{0.5}$ using first 4 terms:

$e^{0.5} \approx 1 + 0.5 + \frac{0.5^2}{2} + \frac{0.5^3}{6} = 1 + 0.5 + 0.125 + 0.0208 = 1.6458$

True value: $e^{0.5} = 1.6487$. Error ≈ 0.002!

```python
def taylor_exp(x, n_terms=10):
    """Taylor series for e^x around 0."""
    result = 0
    for k in range(n_terms):
        result += x**k / np.math.factorial(k)
    return result

x = 0.5
for n in [1, 2, 3, 5, 10]:
    approx = taylor_exp(x, n)
    error = abs(approx - np.exp(x))
    print(f"n={n:2d} terms: approx={approx:.8f}, error={error:.2e}")

print(f"True e^0.5 = {np.exp(x):.8f}")
```

---

## 4.5 Linear Approximation (First-Order Taylor)

Near $\mathbf{x}_0$:

$$f(\mathbf{x}) \approx f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^T (\mathbf{x} - \mathbf{x}_0)$$

**This is the foundation of gradient descent!** Gradient descent takes a step along this linear approximation.

### In ML: FGSM Adversarial Attack

The Fast Gradient Sign Method (FGSM) uses a first-order approximation of the loss:

$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(x, y))$$

Adding a tiny perturbation in the gradient direction maximizes the linearized loss.

```python
import torch
import torch.nn.functional as F

def fgsm_attack(model, x, y_true, epsilon=0.1):
    """Fast Gradient Sign Method adversarial attack."""
    x_adv = x.clone().requires_grad_(True)

    # Forward pass
    logits = model(x_adv)
    loss = F.cross_entropy(logits, y_true)

    # Compute gradient w.r.t. input
    loss.backward()

    # Perturbation: sign of gradient (first-order approximation)
    perturbation = epsilon * x_adv.grad.sign()
    x_adversarial = x + perturbation

    return x_adversarial.detach()
```

---

## 4.6 Second-Order Taylor Approximation

$$f(\mathbf{x}) \approx f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^T (\mathbf{x}-\mathbf{x}_0) + \frac{1}{2}(\mathbf{x}-\mathbf{x}_0)^T H(\mathbf{x}_0)(\mathbf{x}-\mathbf{x}_0)$$

This is the basis for **Newton's method** and **trust region methods** in optimization.

Minimizing the quadratic approximation:

$$\mathbf{x}^* = \mathbf{x}_0 - H^{-1} \nabla f(\mathbf{x}_0)$$

This is Newton's step!

```python
def newton_step(f, grad_f, hessian_f, x0):
    """One Newton's method step."""
    g = grad_f(x0)
    H = hessian_f(x0)
    step = np.linalg.solve(H, g)   # H^{-1} g
    return x0 - step

# Example: minimize f(x) = x^4 - 2x^2 + x + 3
f = lambda x: x**4 - 2*x**2 + x + 3
grad_f = lambda x: 4*x**3 - 4*x + 1
hessian_f = lambda x: np.array([[12*x**2 - 4]])  # must be a matrix

x = np.array([2.0])
for i in range(10):
    x = newton_step(f, lambda x: np.array([grad_f(x[0])]), hessian_f, x)
    print(f"Step {i+1}: x={x[0]:.8f}, f={f(x[0]):.8f}, grad={grad_f(x[0]):.2e}")
```

---

## 4.7 Softmax and Log-Sum-Exp Trick

The softmax involves exponentials that can overflow for large inputs. The **log-sum-exp trick** uses Taylor-inspired numerical tricks:

$$\log\sum_i e^{x_i} = c + \log\sum_i e^{x_i - c}, \quad c = \max_i x_i$$

```python
def stable_softmax(x):
    c = x.max()
    exp_x = np.exp(x - c)   # shift by max for numerical stability
    return exp_x / exp_x.sum()

def stable_log_sum_exp(x):
    c = x.max()
    return c + np.log(np.sum(np.exp(x - c)))

# Without stability trick: can overflow!
large_x = np.array([1000.0, 1001.0, 999.0])

# Naive (will overflow)
try:
    naive = np.exp(large_x) / np.sum(np.exp(large_x))
    print("Naive:", naive)
except:
    print("Naive OVERFLOWED!")

# Stable
stable = stable_softmax(large_x)
print("Stable:", stable)   # [0.269, 0.731, 0.099]
```

---

## 4.8 Taylor Series Applications in ML

### GELU Activation

GELU is approximated using Taylor series ideas:

$$\text{GELU}(x) = x\Phi(x) \approx 0.5x\left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)\right)\right)$$

Where the cubic term comes from a Taylor approximation of $\Phi(x)$ (Gaussian CDF).

### Exponential Softplus

$$\text{Softplus}(x) = \log(1 + e^x) \approx \begin{cases} x & x \gg 0 \\ e^x & x \ll 0 \end{cases}$$

These approximations come directly from the Taylor series of $\log(1+e^x)$.

---

## Key Takeaways

- Integration computes areas and probabilities. Most ML expectations are integrals estimated by Monte Carlo.
- Partition functions (normalization constants) are intractable integrals -- motivating variational inference and MCMC.
- Taylor series approximates a function locally as a polynomial. The first-order approximation is a linear function of the gradient.
- Gradient descent follows the first-order Taylor approximation of the loss. Newton's method uses the second-order approximation (Hessian).
- The log-sum-exp trick uses Taylor-inspired rearrangements for numerically stable softmax computation.
- Many activation functions (GELU, Softplus) are defined or approximated using Taylor series.
