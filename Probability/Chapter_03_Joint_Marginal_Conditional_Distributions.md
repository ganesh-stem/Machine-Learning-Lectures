# Chapter 3: Joint, Marginal, and Conditional Distributions

Real ML problems involve multiple random variables simultaneously. This chapter covers how to reason about multiple variables together -- the foundation of generative modeling, dependency modeling, and causal inference.

---

## 3.1 Joint Distributions

The **joint distribution** of $(X, Y)$ specifies probabilities for all combinations.

**Discrete:** $p(x, y) = P(X=x, Y=y)$

**Continuous:** $f(x, y)$ where $P(a \leq X \leq b, c \leq Y \leq d) = \int_a^b \int_c^d f(x,y) dy\, dx$

### Numerical Example (Discrete)

Joint distribution of (Weather, Commute):

| | Sunny | Cloudy | Rainy |
|-|-------|--------|-------|
| **Short** | 0.20 | 0.12 | 0.08 |
| **Long** | 0.10 | 0.18 | 0.32 |

All entries sum to 1.

```python
import numpy as np

# Joint PMF as 2D array
joint_pmf = np.array([
    [0.20, 0.12, 0.08],   # Short commute
    [0.10, 0.18, 0.32]    # Long commute
])

print("Sum of all probabilities:", joint_pmf.sum())   # 1.0

# P(Short commute AND Rainy) = 0.08
print("P(Short, Rainy):", joint_pmf[0, 2])
```

---

## 3.2 Marginal Distributions

Sum (or integrate) over the other variable to "marginalize it out."

**Discrete:**

$$p_X(x) = \sum_y p(x, y), \quad p_Y(y) = \sum_x p(x, y)$$

**Continuous:**

$$f_X(x) = \int_{-\infty}^{\infty} f(x, y) dy$$

**Numerical Example:**

From the joint table above:

$P(\text{Short}) = 0.20 + 0.12 + 0.08 = 0.40$

$P(\text{Sunny}) = 0.20 + 0.10 = 0.30$

```python
# Marginal distributions
P_commute = joint_pmf.sum(axis=1)    # sum over weather (axis=1)
P_weather = joint_pmf.sum(axis=0)    # sum over commute (axis=0)

print("P(Short, Long):", P_commute)   # [0.4, 0.6]
print("P(Sunny, Cloudy, Rainy):", P_weather)   # [0.3, 0.3, 0.4]
```

**In ML:** Marginalizing is everywhere:
- Computing $P(Y=y) = \sum_z P(Y=y|Z=z)P(Z=z)$ in latent variable models
- Variational inference computes approximate marginals
- Bayesian prediction marginalizes over parameter uncertainty

---

## 3.3 Conditional Distributions

$$p(y|x) = \frac{p(x,y)}{p_X(x)}$$

**Numerical Example:**

$P(\text{commute} | \text{Rainy}) = ?$

$P(\text{Short}|\text{Rainy}) = \frac{0.08}{0.40} = 0.2$

$P(\text{Long}|\text{Rainy}) = \frac{0.32}{0.40} = 0.8$

Given it's rainy, 80% chance of long commute!

```python
# Conditional distributions
def conditional_given_weather(weather_idx, joint_pmf, P_weather):
    """P(commute | weather)"""
    return joint_pmf[:, weather_idx] / P_weather[weather_idx]

weather_names = ['Sunny', 'Cloudy', 'Rainy']
for i, weather in enumerate(weather_names):
    cond = conditional_given_weather(i, joint_pmf, P_weather)
    print(f"P(commute | {weather}): Short={cond[0]:.3f}, Long={cond[1]:.3f}")
```

**In ML:** Conditional distributions are the core of:
- **Discriminative models:** $P(Y|X)$ directly (logistic regression, neural nets)
- **Generative models:** $P(X|Z)$ -- decoder in VAE, generator in GAN
- **Language models:** $P(w_t | w_1, \ldots, w_{t-1})$ -- next token given context

---

## 3.4 Independence and Conditional Independence

**Independence:** $X \perp Y$ if $p(x,y) = p_X(x) p_Y(y)$ for all $x,y$.

**Conditional Independence:** $X \perp Y | Z$ if $p(x,y|z) = p(x|z)p(y|z)$.

**Example:** 

$X$ = height, $Y$ = shoe size. They're correlated. But $X \perp Y | Z$ where $Z$ = body size. Given body size, height and shoe size are independent.

**In ML:**
- **Naive Bayes:** Assumes features are conditionally independent given class label
- **Markov models:** Future state $\perp$ past $|$ present
- **Graphical models (BN/MRF):** Structure encodes conditional independence

```python
# Test independence
# If P(X,Y) = P(X) * P(Y), they're independent
joint_indep = np.outer(P_commute, P_weather)   # would be joint if independent
print("Actual joint:\n", joint_pmf)
print("\nProduct of marginals (independence):\n", joint_indep.round(4))
print("\nAre they independent?", np.allclose(joint_pmf, joint_indep))  # False
```

---

## 3.5 Covariance and Correlation

$$\text{Cov}(X, Y) = E[(X - \mu_X)(Y - \mu_Y)] = E[XY] - E[X]E[Y]$$

$$\text{Corr}(X, Y) = \frac{\text{Cov}(X,Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

If $X$ and $Y$ are independent: $\text{Cov}(X,Y) = 0$. But the converse is NOT always true!

**Numerical Example:**

$X \sim \mathcal{N}(0,1)$, $Y = X^2$. They're dependent (Y is a function of X), but $\text{Cov}(X,Y) = E[X^3] - E[X]E[X^2] = 0 - 0 = 0$!

Zero covariance does not imply independence for non-Gaussian distributions.

```python
np.random.seed(42)
X = np.random.randn(10000)
Y = X**2   # Y depends on X!

print("Corr(X, Y²):", np.corrcoef(X, Y)[0,1])   # ~0 but NOT independent

# Scatter reveals the dependence visually
print("They are clearly dependent: Y = X^2")
print("E[Y|X>0]:", Y[X>0].mean())   # ~1.0 (same as unconditional - looks independent!)
print("E[Y|X^2>1]:", Y[X**2>1].mean())  # shows dependence when looking right
```

---

## 3.6 Multivariate Gaussian Distribution

The most important joint distribution in ML:

$$f(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x}-\mu)^T\Sigma^{-1}(\mathbf{x}-\mu)\right)$$

Where $\Sigma$ is the covariance matrix.

### Conditional of Multivariate Gaussian

If $\begin{pmatrix} X_1 \\ X_2 \end{pmatrix} \sim \mathcal{N}\left(\begin{pmatrix}\mu_1\\\mu_2\end{pmatrix}, \begin{pmatrix}\Sigma_{11}&\Sigma_{12}\\\Sigma_{21}&\Sigma_{22}\end{pmatrix}\right)$

Then:

$$X_1|X_2=x_2 \sim \mathcal{N}(\mu_{1|2}, \Sigma_{1|2})$$

$$\mu_{1|2} = \mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2)$$
$$\Sigma_{1|2} = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$$

**In ML:** This is used in:
- **Gaussian Processes:** Posterior predictive distribution
- **Kalman filters:** State estimation given observations
- **Linear Gaussian models:** Exact inference is tractable

```python
from scipy.stats import multivariate_normal

mu = np.array([1.0, 2.0])
Sigma = np.array([[2.0, 1.0], [1.0, 2.0]])

mvn = multivariate_normal(mean=mu, cov=Sigma)

samples = mvn.rvs(size=5000)
print("Sample mean:", samples.mean(axis=0))    # ~[1, 2]
print("Sample cov:\n", np.cov(samples.T))      # ~[[2,1],[1,2]]

# Conditional distribution X1 | X2 = 3
x2_given = 3.0
mu_cond = mu[0] + Sigma[0,1]/Sigma[1,1] * (x2_given - mu[1])
sigma_cond = Sigma[0,0] - Sigma[0,1]**2/Sigma[1,1]
print(f"\nX1 | X2=3: mean={mu_cond:.4f}, var={sigma_cond:.4f}")
```

---

## 3.7 Sum of Random Variables

For independent $X$ and $Y$: the distribution of $Z = X + Y$ is the **convolution** of their distributions.

$$f_Z(z) = \int f_X(x) f_Y(z-x) dx$$

### Key Results

| $X \sim$ | $Y \sim$ | $X + Y \sim$ |
|---------|---------|------------|
| $\mathcal{N}(\mu_1, \sigma_1^2)$ | $\mathcal{N}(\mu_2, \sigma_2^2)$ | $\mathcal{N}(\mu_1+\mu_2, \sigma_1^2+\sigma_2^2)$ |
| $\text{Binomial}(n_1, p)$ | $\text{Binomial}(n_2, p)$ | $\text{Binomial}(n_1+n_2, p)$ |
| $\text{Poisson}(\lambda_1)$ | $\text{Poisson}(\lambda_2)$ | $\text{Poisson}(\lambda_1+\lambda_2)$ |

**In ML:** The output of a linear layer $\mathbf{y} = W\mathbf{x}$ is a sum of random variables. By CLT, for wide layers, activations become approximately Gaussian -- this is the motivation behind Gaussian initialization and Batch Norm.

---

## 3.8 Change of Variables

If $Y = g(X)$ and $g$ is invertible:

$$f_Y(y) = f_X(g^{-1}(y)) \cdot \left|\frac{dg^{-1}}{dy}\right|$$

In multiple dimensions (the Jacobian appears!):

$$f_Y(\mathbf{y}) = f_X(g^{-1}(\mathbf{y})) \cdot |\det J_{g^{-1}}(\mathbf{y})|$$

**In ML:** This is the foundational equation for **normalizing flows**! A flow learns an invertible transformation $g$ from a simple distribution (e.g., Gaussian) to a complex one. The Jacobian determinant tracks how probability density changes under the transformation.

```python
# Simple 1D example: X ~ Uniform[0,1], Y = -log(X) ~ Exponential(1)
np.random.seed(42)
X_uniform = np.random.uniform(0, 1, 100000)
Y = -np.log(X_uniform)

print("Y should be Exponential(1):")
print(f"E[Y] = {Y.mean():.4f} (expected: 1.0)")
print(f"Var[Y] = {Y.var():.4f} (expected: 1.0)")
print(f"P(Y > 1) = {(Y > 1).mean():.4f} (expected: {np.exp(-1):.4f})")
```

---

## Key Takeaways

- Joint distributions specify probabilities for all combinations of variables.
- Marginals are obtained by summing/integrating out the other variables.
- Conditional distributions are joint distributions normalized by the conditioning variable.
- Independence means the joint = product of marginals. Conditional independence is crucial in Bayesian networks and naive Bayes.
- The multivariate Gaussian has closed-form conditionals -- this makes GPs and Kalman filters tractable.
- The change-of-variables formula with the Jacobian determinant is the foundation of normalizing flows.
