# Chapter 5: Expectation, Variance, and Concentration Inequalities

This chapter deepens your understanding of expected values, variance, and the key inequalities that bound probabilities -- used in generalization theory, PAC learning, and analysis of ML algorithms.

---

## 5.1 Advanced Expectation

### Law of Iterated Expectations (Tower Property)

$$E[X] = E[E[X|Y]]$$

"The expectation of the conditional expectation is the unconditional expectation."

**Numerical Example:**

Expected grade, given that students either study (70%) or don't (30%).

$E[\text{grade}|\text{study}] = 85$, $E[\text{grade}|\text{no study}] = 60$

$E[\text{grade}] = 0.7 \times 85 + 0.3 \times 60 = 59.5 + 18 = 77.5$

```python
import numpy as np

# Simulation
study = np.random.binomial(1, 0.7, 10000)   # 70% study
grade = np.where(study == 1,
                 np.random.normal(85, 10, 10000),
                 np.random.normal(60, 15, 10000))

print(f"E[grade] = {grade.mean():.2f}")                    # ~77.5
print(f"E[grade|study] = {grade[study==1].mean():.2f}")    # ~85
print(f"E[grade|no study] = {grade[study==0].mean():.2f}") # ~60
print(f"Tower: {0.7*grade[study==1].mean() + 0.3*grade[study==0].mean():.2f}")
```

**In ML:** The expected loss over training equals the expected loss over the marginal of inputs and labels:

$$E_{(x,y)\sim P}[\mathcal{L}] = E_x[E_{y|x}[\mathcal{L}|x]]$$

### Law of Total Variance

$$\text{Var}(X) = E[\text{Var}(X|Y)] + \text{Var}(E[X|Y])$$

"Total variance = average within-group variance + between-group variance."

This decomposes variance into **explainable** (between-group) and **irreducible** (within-group) components -- a key concept in ANOVA and feature importance.

---

## 5.2 Jensen's Inequality

If $f$ is **convex**: $f(E[X]) \leq E[f(X)]$

If $f$ is **concave**: $f(E[X]) \geq E[f(X)]$

### Analogy: Convexity Pulls the Average Up

For a convex function (like $f(x) = x^2$), the average of the function values is at least the function of the average. Imagine two points on a bowl-shaped curve -- the average of the two function values is higher than the value at their midpoint.

### Numerical Example

$X = 1$ with prob 0.5, $X = 3$ with prob 0.5. $f(x) = x^2$ (convex).

$f(E[X]) = f(2) = 4$

$E[f(X)] = 0.5 \times 1 + 0.5 \times 9 = 5 > 4$. Jensen's holds!

```python
# Jensen's inequality
probs = np.array([0.5, 0.5])
values = np.array([1.0, 3.0])

E_X = np.sum(probs * values)
f_E_X = E_X**2              # f(E[X])
E_f_X = np.sum(probs * values**2)  # E[f(X)]

print(f"f(E[X]) = {f_E_X}")  # 4
print(f"E[f(X)] = {E_f_X}")  # 5
print(f"Jensen's holds (convex): {f_E_X <= E_f_X}")  # True
```

**In ML:**
- **ELBO in variational inference:** $\log E[p(x|z)] \geq E[\log p(x|z)]$ (Jensen on $\log$, which is concave)
- **Jensen-Shannon Divergence:** Symmetric version of KL, used in GAN theory
- **Self-supervised learning:** Contrastive objectives use Jensen's inequality bounds

---

## 5.3 Markov's Inequality

For a non-negative random variable $X$ and $a > 0$:

$$P(X \geq a) \leq \frac{E[X]}{a}$$

Very weak but works for ANY non-negative distribution.

**Numerical Example:**

Average income = $50,000. What fraction of people earn $250,000+?

$P(X \geq 250000) \leq \frac{50000}{250000} = 0.2 = 20\%$

The actual fraction is likely much smaller (Markov gives a loose upper bound).

```python
# Markov's inequality
np.random.seed(42)
X = np.random.exponential(scale=50000, size=100000)  # income distribution

E_X = X.mean()
a = 250000

markov_bound = E_X / a
actual_prob = (X >= a).mean()

print(f"E[X] = {E_X:.0f}")
print(f"Markov bound: P(X >= {a}) <= {markov_bound:.4f}")
print(f"Actual: P(X >= {a}) = {actual_prob:.4f}")   # much less
```

---

## 5.4 Chebyshev's Inequality

For any distribution with mean $\mu$ and variance $\sigma^2$:

$$P(|X - \mu| \geq k\sigma) \leq \frac{1}{k^2}$$

Stronger than Markov but still distribution-free.

**Numerical Example:**

$P(|X - \mu| \geq 3\sigma) \leq 1/9 \approx 11\%$

For a normal distribution, the actual bound is $0.26\%$ -- Chebyshev is very loose for Gaussians but works universally.

```python
mu, sigma = 100, 15   # e.g., IQ scores
k = 2   # 2 standard deviations

chebyshev_bound = 1 / k**2
print(f"Chebyshev: P(|X - {mu}| >= {k*sigma}) <= {chebyshev_bound:.4f}")  # 0.25

# For normal distribution, actual probability is much smaller
from scipy.stats import norm
actual = 1 - (norm.cdf(mu + k*sigma, mu, sigma) - norm.cdf(mu - k*sigma, mu, sigma))
print(f"Actual (normal): {actual:.4f}")   # 0.0455
```

---

## 5.5 Hoeffding's Inequality

For independent bounded random variables $X_1, \ldots, X_n$ with $a_i \leq X_i \leq b_i$:

$$P\left(\bar{X} - E[\bar{X}] \geq t\right) \leq \exp\left(-\frac{2n^2t^2}{\sum(b_i - a_i)^2}\right)$$

For i.i.d. $X_i \in [0, 1]$:

$$P(|\bar{X} - \mu| \geq t) \leq 2\exp(-2nt^2)$$

This is much tighter than Chebyshev for bounded variables!

**In ML (PAC Learning Theory):**

The generalization bound: with $n$ training samples and hypothesis class of VC dimension $d$, with probability $\geq 1-\delta$:

$$|R_{test} - R_{train}| \leq \sqrt{\frac{d\log(2n/d) + \log(2/\delta)}{n}}$$

This tells us how many samples we need to generalize well.

```python
def hoeffding_bound(n, t, a=0, b=1):
    """Hoeffding upper bound on P(|X_bar - mu| >= t)."""
    return 2 * np.exp(-2 * n * t**2 / (b - a)**2)

# How many samples to be 95% sure estimate is within 0.05 of true mean?
delta = 0.05   # failure probability
t = 0.05       # tolerance

# Solve: 2*exp(-2*n*t^2) <= delta
n_required = np.log(2/delta) / (2 * t**2)
print(f"Samples needed: {int(np.ceil(n_required))}")   # 738

# Verify
print(f"Hoeffding bound with n=738: {hoeffding_bound(738, 0.05):.4f}")   # ~0.05

# For model evaluation: bound on true accuracy given observed accuracy
n_test = 1000
observed_acc = 0.85
epsilon = 0.02   # how close to true accuracy

# P(|acc_true - acc_observed| <= epsilon)
failure_prob = hoeffding_bound(n_test, epsilon)
print(f"\nWith n={n_test} test samples and acc={observed_acc}:")
print(f"P(|acc_true - {observed_acc}| > {epsilon}) <= {failure_prob:.4f}")
```

---

## 5.6 Central Limit Theorem (CLT)

As $n \to \infty$, the sum (or average) of $n$ i.i.d. random variables converges to a Gaussian:

$$\frac{\sqrt{n}(\bar{X}_n - \mu)}{\sigma} \xrightarrow{d} \mathcal{N}(0, 1)$$

This works regardless of the original distribution's shape!

```python
from scipy.stats import norm

# CLT demonstration with exponential distribution (skewed!)
np.random.seed(42)
lam = 1.0   # Exponential(1)
true_mean = 1/lam

n_values = [1, 5, 30, 100]
for n in n_values:
    sample_means = [np.random.exponential(1/lam, n).mean() for _ in range(10000)]
    sm = np.array(sample_means)
    skew_of_means = ((sm - sm.mean())**3).mean() / sm.std()**3
    print(f"n={n:4d}: E[X_bar]={sm.mean():.3f}, Std={sm.std():.4f}, Skew={skew_of_means:.4f}")
# Skew approaches 0 (normal has skew=0) as n grows

# Standard error: sigma / sqrt(n)
sigma_pop = 1/lam   # for Exp(1)
n = 100
se = sigma_pop / np.sqrt(n)
print(f"\nSE for n=100: {se:.4f}")
print(f"95% CI: mean ± {1.96*se:.4f}")
```

**In ML:**
- SGD mini-batch gradients are averages -> CLT says they're approximately Gaussian
- This justifies using normal distributions to model gradient noise
- Explains why larger batch size -> lower variance gradient estimates

---

## 5.7 Law of Large Numbers (LLN)

**Weak LLN:** $\bar{X}_n \xrightarrow{p} \mu$ (converges in probability)

**Strong LLN:** $\bar{X}_n \to \mu$ almost surely

```python
# LLN: empirical average converges to true mean
true_mean = 3.0
n_max = 10000

X = np.random.normal(true_mean, 2.0, n_max)
running_mean = np.cumsum(X) / np.arange(1, n_max + 1)

print(f"After 100 samples: {running_mean[99]:.4f}")
print(f"After 1000 samples: {running_mean[999]:.4f}")
print(f"After 10000 samples: {running_mean[-1]:.4f}")
print(f"True mean: {true_mean}")
```

---

## 5.8 Monte Carlo Estimation

Use random sampling to estimate expectations:

$$E[g(X)] \approx \frac{1}{N} \sum_{i=1}^N g(x_i), \quad x_i \sim P(X)$$

Error decreases as $O(1/\sqrt{N})$ -- independent of dimension!

```python
# Monte Carlo integration: estimate pi
def estimate_pi(n):
    x, y = np.random.uniform(-1, 1, n), np.random.uniform(-1, 1, n)
    inside = (x**2 + y**2 <= 1)
    return 4 * inside.mean()

for n in [100, 1000, 10000, 100000]:
    pi_est = estimate_pi(n)
    print(f"n={n:7d}: pi estimate = {pi_est:.6f}")

# Monte Carlo for gradient estimation (used in RL, VAE)
# E_z[f(z)]: sample z, compute f, average
def mc_expectation(f, distribution, n_samples=1000):
    samples = distribution.rvs(n_samples)
    return np.mean([f(s) for s in samples])

from scipy.stats import norm
dist = norm(0, 1)
E_x4 = mc_expectation(lambda x: x**4, dist)   # E[X^4] = 3 for N(0,1)
print(f"\nE[X^4] = {E_x4:.4f} (true: 3.0)")
```

---

## Key Takeaways

- Jensen's inequality: convexity implies $f(E[X]) \leq E[f(X)]$. This gives the ELBO in variational inference.
- Markov and Chebyshev give distribution-free bounds on tail probabilities but are loose.
- Hoeffding's inequality gives exponentially tight bounds for bounded variables. It underpins PAC learning theory.
- The CLT says sample means become Gaussian as $n$ grows. This validates using Gaussian assumptions in SGD analysis.
- Monte Carlo estimation approximates any expectation by sampling. Error decays as $1/\sqrt{N}$ regardless of dimension.
