# Chapter 2: Random Variables and Distributions

Random variables formalize the idea of uncertain numerical quantities. They are the bridge between abstract probability theory and concrete computations in ML.

---

## 2.1 What Is a Random Variable?

A **random variable** $X$ is a function that assigns a number to each outcome in the sample space:

$$X: \Omega \to \mathbb{R}$$

### Discrete vs Continuous

| | Discrete RV | Continuous RV |
|-|------------|--------------|
| **Values** | Countable set $\{0,1,2,\ldots\}$ | Any value in an interval |
| **Probabilities** | PMF: $P(X=x)$ | PDF: $f(x)$, but $P(X=x) = 0$ |
| **Examples** | Coin flips, counts, class labels | Height, weight, probabilities |
| **Sums to 1** | $\sum_x P(X=x) = 1$ | $\int f(x)dx = 1$ |

**Analogy:** A random variable is like a random number generator with a specific "personality" (distribution). A fair die generator gives $\{1,\ldots,6\}$ with equal probability. A Gaussian generator gives numbers clustered near the mean.

---

## 2.2 PMF (Probability Mass Function)

For a discrete RV:

$$p(x) = P(X = x)$$

**Numerical Example: Loaded Die**

| $x$ | 1 | 2 | 3 | 4 | 5 | 6 |
|-----|---|---|---|---|---|---|
| $p(x)$ | 1/10 | 1/10 | 1/10 | 1/10 | 1/10 | 1/2 |

Sum = $5 \times 1/10 + 1/2 = 1/2 + 1/2 = 1$.

```python
import numpy as np
from scipy.stats import rv_discrete

# Custom discrete distribution (loaded die)
xk = np.arange(1, 7)
pk = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.5])

loaded_die = rv_discrete(name='loaded_die', values=(xk, pk))

print("P(X=6):", loaded_die.pmf(6))          # 0.5
print("P(X<=3):", loaded_die.cdf(3))          # 0.3
print("Mean:", loaded_die.mean())             # 4.5
print("Variance:", loaded_die.var())          # 3.05

# Sample
samples = loaded_die.rvs(size=10000)
print("Sample mean:", samples.mean())         # ~4.5
```

---

## 2.3 PDF (Probability Density Function)

For a continuous RV:

$$P(a \leq X \leq b) = \int_a^b f(x) dx$$

$f(x) \geq 0$ and $\int_{-\infty}^{\infty} f(x)dx = 1$.

**Important:** $P(X = x) = 0$ for any specific value $x$. Probabilities are only defined for intervals!

**Numerical Example: Gaussian PDF**

$X \sim \mathcal{N}(0, 1)$, $f(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}$

$P(-1 \leq X \leq 1) = \int_{-1}^{1} f(x)dx \approx 0.6827$

```python
from scipy import stats
import numpy as np

norm = stats.norm(0, 1)

# PDF value at x=0
print("f(0):", norm.pdf(0))      # 0.3989 (not a probability!)

# Probability for an interval
P = norm.cdf(1) - norm.cdf(-1)
print("P(-1 <= X <= 1):", P)     # 0.6827

# P(X > 2): tail probability
print("P(X > 2):", 1 - norm.cdf(2))   # 0.0228
```

---

## 2.4 CDF (Cumulative Distribution Function)

$$F(x) = P(X \leq x)$$

Works for both discrete and continuous RVs.

Properties:
- Non-decreasing: $F(x_1) \leq F(x_2)$ if $x_1 \leq x_2$
- $\lim_{x \to -\infty} F(x) = 0$
- $\lim_{x \to \infty} F(x) = 1$

**In ML:** CDF of the standard normal appears in probit regression. CDFs are used to compute p-values.

```python
norm = stats.norm(0, 1)

x_vals = np.linspace(-3, 3, 100)
cdf_vals = norm.cdf(x_vals)

# Quantile (inverse CDF)
print("Median (50th percentile):", norm.ppf(0.5))   # 0 (for standard normal)
print("95th percentile:", norm.ppf(0.95))           # 1.645
print("99th percentile:", norm.ppf(0.99))           # 2.326
```

---

## 2.5 Expected Value (Mean)

The **expected value** (mean) of a random variable:

$$E[X] = \begin{cases} \sum_x x \cdot P(X=x) & \text{discrete} \\ \int_{-\infty}^{\infty} x f(x) dx & \text{continuous} \end{cases}$$

### Properties

- **Linearity:** $E[aX + bY] = aE[X] + bE[Y]$ (always, even if X,Y dependent)
- **For independent X,Y:** $E[XY] = E[X]E[Y]$

**Numerical Example:**

Loaded die: $E[X] = 1(0.1) + 2(0.1) + 3(0.1) + 4(0.1) + 5(0.1) + 6(0.5)$
$= 0.1(1+2+3+4+5) + 3.0 = 1.5 + 3.0 = 4.5$

```python
# Expected value of a function of a random variable
# E[g(X)] = sum g(x) * P(X=x)

xk = np.arange(1, 7)
pk = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.5])

E_X = np.sum(xk * pk)
E_X2 = np.sum(xk**2 * pk)       # E[X^2]
print(f"E[X] = {E_X}")           # 4.5
print(f"E[X²] = {E_X2}")         # 22.5

# Via simulation
samples = np.random.choice(xk, size=100000, p=pk)
print(f"Simulated E[X] = {samples.mean():.4f}")
```

### Expected Value in ML

**Loss function = Expected loss** over the data distribution:

$$\mathcal{L}(\theta) = E_{(x,y) \sim P}[\ell(f_\theta(x), y)]$$

Empirical risk minimization (ERM) approximates this with the sample mean over training data.

---

## 2.6 Variance and Standard Deviation

$$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$

$$\text{Std}(X) = \sqrt{\text{Var}(X)}$$

### Properties

- $\text{Var}(aX + b) = a^2 \text{Var}(X)$
- For **independent** $X, Y$: $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y)$
- Note: $E[(X+Y)^2] = E[X^2] + 2E[XY] + E[Y^2]$

**Numerical Example:**

Loaded die: $E[X] = 4.5$, $E[X^2] = 22.5$

$\text{Var}(X) = 22.5 - 4.5^2 = 22.5 - 20.25 = 2.25$... wait let's recompute:

$E[X^2] = 1^2(0.1) + 2^2(0.1) + 3^2(0.1) + 4^2(0.1) + 5^2(0.1) + 6^2(0.5)$
$= 0.1(1+4+9+16+25) + 0.5(36) = 5.5 + 18 = 23.5$

$\text{Var}(X) = 23.5 - 20.25 = 3.25$

```python
E_X = np.sum(xk * pk)
E_X2 = np.sum(xk**2 * pk)
Var_X = E_X2 - E_X**2
print(f"Var(X) = {Var_X:.4f}")   # 3.25
print(f"Std(X) = {np.sqrt(Var_X):.4f}")

# Via scipy
loaded_die = rv_discrete(name='loaded', values=(xk, pk))
print(f"scipy Var = {loaded_die.var():.4f}")
```

---

## 2.7 Moments

The **$k$-th moment** of $X$: $E[X^k]$

The **$k$-th central moment**: $E[(X - \mu)^k]$

| Moment | Formula | Meaning |
|--------|---------|---------|
| 1st moment | $E[X] = \mu$ | Mean |
| 2nd central | $E[(X-\mu)^2] = \sigma^2$ | Variance |
| 3rd central (standardized) | $E[(X-\mu)^3/\sigma^3]$ | Skewness |
| 4th central (standardized) | $E[(X-\mu)^4/\sigma^4]$ | Kurtosis |

**In ML:** Batch normalization removes the first and second moments (mean=0, var=1). The AdaGrad, RMSprop, and Adam optimizers use estimated moments of gradients.

---

## 2.8 Moment Generating Functions (MGF)

$$M_X(t) = E[e^{tX}]$$

- Uniquely determines the distribution
- $k$-th derivative at $t=0$ gives $k$-th moment: $M_X^{(k)}(0) = E[X^k]$
- For sum of independent RVs: $M_{X+Y}(t) = M_X(t) \cdot M_Y(t)$

**In ML:** The log-MGF is the **cumulant generating function**, and its derivatives give cumulants. Free energy in variational inference is related to log-partition functions (which are log-MGFs).

---

## 2.9 Indicator Random Variables

$$\mathbf{1}_A = \begin{cases} 1 & \text{if event } A \text{ occurs} \\ 0 & \text{otherwise} \end{cases}$$

$E[\mathbf{1}_A] = P(A)$. This is surprisingly useful!

**In ML:**
- Accuracy = $E[\mathbf{1}_{f(x) = y}]$
- Binary cross-entropy involves indicator functions
- Dropout uses Bernoulli indicator random variables

```python
# Expected accuracy = P(correct prediction)
predictions = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1])
true_labels = np.array([1, 0, 1, 0, 0, 1, 1, 0, 1, 0])

accuracy = np.mean(predictions == true_labels)
print(f"Accuracy = E[1_correct] = {accuracy:.4f}")   # 0.7
```

---

## 2.10 Functions of Random Variables

If $Y = g(X)$, then:

$$E[Y] = E[g(X)] = \int g(x) f_X(x) dx$$

If $g$ is monotone, the PDF of $Y$ is:

$$f_Y(y) = f_X(g^{-1}(y)) \cdot \left|\frac{d}{dy}g^{-1}(y)\right|$$

**Numerical Example: Log-Normal**

If $X \sim \mathcal{N}(\mu, \sigma^2)$ and $Y = e^X$, then $Y$ is log-normal.

$E[Y] = e^{\mu + \sigma^2/2}$

```python
from scipy.stats import lognorm

# If X ~ N(0, 1), then Y = e^X ~ log-normal(0, 1)
mu, sigma = 0, 1
Y = lognorm(s=sigma, scale=np.exp(mu))

print("E[Y] = exp(mu + sigma^2/2):", np.exp(mu + sigma**2/2))
print("Scipy mean:", Y.mean())   # same!

# This appears in wealth/income distributions, stock returns
samples_X = np.random.randn(100000)
samples_Y = np.exp(samples_X)
print("Simulated E[Y]:", samples_Y.mean())   # ~1.65
```

**In ML:** Log-normal distributions model:
- Training loss values (start large, decrease, often log-normally)
- Token frequencies in NLP (Zipf's law is related to log-normal)
- Neuron activation magnitudes in deep networks

---

## Key Takeaways

- Random variables map outcomes to numbers. Discrete RVs have PMFs; continuous RVs have PDFs.
- Expected value is the probability-weighted average. It's linear regardless of dependence.
- Variance measures spread: $\text{Var}(X) = E[X^2] - (E[X])^2$.
- The empirical loss in ML approximates the expected loss over the data distribution.
- Adam optimizer maintains moment estimates of gradients (first moment = mean, second moment = uncentered variance).
