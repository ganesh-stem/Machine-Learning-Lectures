# Chapter 2: Probability Distributions in Statistics

Distributions model how random data is generated. Knowing which distribution fits your data helps you choose the right model, loss function, and evaluation metric.

---

## 2.1 Normal (Gaussian) Distribution

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

Parameters: mean $\mu$, standard deviation $\sigma$.

Symmetric, bell-shaped. Completely determined by $\mu$ and $\sigma$.

### The 68-95-99.7 Rule

- 68% of data within $\mu \pm \sigma$
- 95% within $\mu \pm 2\sigma$
- 99.7% within $\mu \pm 3\sigma$

**In ML:**
- Model residuals (errors) in regression are assumed Gaussian (justifies MSE loss!)
- Weight initialization: He/Xavier use Gaussian distributions
- Noise in diffusion models is Gaussian
- Gaussian processes use Gaussian distributions over functions
- LAE/VAE latent spaces often model Gaussian posteriors

```python
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')

mu, sigma = 0, 1
norm = stats.norm(mu, sigma)

x = np.linspace(-4, 4, 100)
pdf = norm.pdf(x)
cdf = norm.cdf(x)

# Probability within 2 sigma
p = norm.cdf(2) - norm.cdf(-2)
print(f"P(|X| < 2σ) = {p:.4f}")   # 0.9545

# Sample
samples = norm.rvs(size=1000)
print("Sample mean:", samples.mean())   # ~0
print("Sample std:", samples.std())     # ~1
```

### Standard Normal and Z-scores

The standard normal $\mathcal{N}(0,1)$ is used in hypothesis testing. Any normal can be standardized: $Z = (X - \mu)/\sigma$.

---

## 2.2 Bernoulli and Binomial Distributions

### Bernoulli

Single trial with probability $p$ of success. Used for binary classification labels.

$$P(X=1) = p, \quad P(X=0) = 1-p$$
$$\text{Mean} = p, \quad \text{Var} = p(1-p)$$

**In ML:** Binary cross-entropy loss is derived from Bernoulli likelihood!

### Binomial

$n$ independent Bernoulli trials. "How many successes in $n$ trials?"

$$P(X=k) = \binom{n}{k} p^k (1-p)^{n-k}$$
$$\text{Mean} = np, \quad \text{Var} = np(1-p)$$

**Numerical Example:**

If a model has accuracy 0.8 and we test 10 samples: $P(\text{all correct}) = 0.8^{10} = 0.107$.

```python
from scipy.stats import bernoulli, binom

p = 0.3
n = 10

bern = bernoulli(p)
print("Bernoulli mean:", bern.mean())    # 0.3
print("Bernoulli var:", bern.var())      # 0.21

binom_dist = binom(n, p)
print("P(X=3):", binom_dist.pmf(3))     # P(3 successes in 10 trials)
print("P(X<=5):", binom_dist.cdf(5))    # CDF
print("Mean:", binom_dist.mean())       # 3.0
```

---

## 2.3 Categorical and Multinomial

Generalization of Bernoulli to $k$ classes. Used in multi-class classification.

$$P(X=c_i) = p_i, \quad \sum_i p_i = 1$$

**In ML:** The softmax output of a neural network is a categorical distribution! Cross-entropy loss is the negative log-likelihood of the categorical distribution.

```python
# Softmax as categorical distribution
def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()

logits = np.array([2.0, 1.0, 0.5])
probs = softmax(logits)
print("Probabilities:", probs)          # sum to 1
print("Predicted class:", np.argmax(probs))

# Cross-entropy loss
y_true = np.array([1, 0, 0])   # one-hot
loss = -np.sum(y_true * np.log(probs + 1e-9))
print("Cross-entropy loss:", loss)
```

---

## 2.4 Poisson Distribution

Models "count of events in a fixed interval" when events occur independently at constant rate $\lambda$.

$$P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}$$
$$\text{Mean} = \text{Var} = \lambda$$

**In ML:**
- Count data (word frequencies, event counts) often follows Poisson
- Poisson regression for predicting counts
- Attention can model co-occurrence frequencies

```python
from scipy.stats import poisson

lam = 3   # average 3 events per interval
dist = poisson(lam)

print("P(X=0):", dist.pmf(0))   # no events
print("P(X=3):", dist.pmf(3))   # exactly 3
print("Mean:", dist.mean())     # 3.0
print("Var:", dist.var())       # 3.0 (same as mean!)

samples = dist.rvs(size=1000)
print("Empirical mean:", samples.mean())
```

---

## 2.5 Exponential Distribution

Time between events in a Poisson process. Memoryless.

$$f(x) = \lambda e^{-\lambda x}, \quad x \geq 0$$
$$\text{Mean} = 1/\lambda, \quad \text{Var} = 1/\lambda^2$$

**In ML:** Survival analysis, time-to-event modeling. Regularization in Bayesian models (Laplace prior is a double exponential = L1 regularization!).

---

## 2.6 Uniform Distribution

All values in $[a, b]$ equally likely.

$$f(x) = \frac{1}{b-a}, \quad a \leq x \leq b$$

**In ML:** Random weight initialization (uniform), learning rate search, dropout mask generation.

```python
from scipy.stats import uniform

dist = uniform(loc=0, scale=1)   # U[0, 1]
samples = dist.rvs(size=1000)
print("Min:", samples.min(), "Max:", samples.max())

# He initialization (uniform variant)
fan_in = 512
limit = np.sqrt(6 / fan_in)
W = np.random.uniform(-limit, limit, size=(256, fan_in))
```

---

## 2.7 Beta Distribution

Models probabilities (values in $[0,1]$). Conjugate prior for Bernoulli.

$$f(x; \alpha, \beta) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}$$

- $\alpha = \beta = 1$: uniform on [0,1]
- $\alpha = \beta > 1$: peaked around 0.5
- $\alpha > \beta$: skewed toward 1

**In ML:**
- Bayesian A/B testing uses Beta distributions
- MixUp data augmentation samples mixing coefficients from Beta

```python
from scipy.stats import beta

# MixUp augmentation
alpha = 0.4   # MixUp hyperparameter
beta_dist = beta(alpha, alpha)

lam = beta_dist.rvs()   # mix coefficient
print(f"MixUp lambda: {lam:.3f}")   # between 0 and 1

# Mix two samples
x1 = np.array([1.0, 2.0, 3.0])
x2 = np.array([4.0, 5.0, 6.0])
x_mixed = lam * x1 + (1 - lam) * x2
```

---

## 2.8 Laplace Distribution

Heavy tails compared to Gaussian. Also called the double exponential.

$$f(x) = \frac{1}{2b} e^{-|x-\mu|/b}$$

**In ML:** Laplace prior on weights corresponds to L1 regularization (Lasso). MAE (L1 loss) is the MLE for Laplace-distributed errors. Robust to outliers.

---

## 2.9 Chi-Squared and t-Distributions

### Chi-Squared $\chi^2_k$

Sum of squares of $k$ standard normal variables. Used in hypothesis testing.

$$X = Z_1^2 + Z_2^2 + \ldots + Z_k^2 \sim \chi^2_k$$

**In ML:** Chi-squared test for feature selection (categorical features vs target). Goodness-of-fit tests.

### Student's t-Distribution

Like Gaussian but with heavier tails. Used for small samples.

$$\text{Mean} = 0, \quad \text{Var} = \frac{k}{k-2} \text{ for } k > 2$$

As $k \to \infty$, approaches $\mathcal{N}(0,1)$.

```python
from scipy.stats import chi2, t

# chi-squared test for feature selection
from scipy.stats import chi2_contingency

# Contingency table: feature vs target
table = np.array([[50, 10], [15, 45]])
chi2_stat, p_val, dof, expected = chi2_contingency(table)
print(f"Chi2={chi2_stat:.2f}, p={p_val:.4f}")
if p_val < 0.05:
    print("Feature is statistically significant!")
```

---

## 2.10 Summary Table

| Distribution | Parameters | Mean | Variance | ML Use |
|-------------|-----------|------|---------|--------|
| Normal $\mathcal{N}(\mu, \sigma^2)$ | $\mu, \sigma$ | $\mu$ | $\sigma^2$ | Residuals, weight init, diffusion |
| Bernoulli $B(p)$ | $p$ | $p$ | $p(1-p)$ | Binary classification |
| Binomial $B(n,p)$ | $n, p$ | $np$ | $np(1-p)$ | Accuracy counts |
| Categorical | $p_1,\ldots,p_k$ | -- | -- | Multi-class softmax |
| Poisson $\text{Pois}(\lambda)$ | $\lambda$ | $\lambda$ | $\lambda$ | Count data |
| Exponential $\text{Exp}(\lambda)$ | $\lambda$ | $1/\lambda$ | $1/\lambda^2$ | Survival, Laplace prior |
| Uniform $U(a,b)$ | $a, b$ | $(a+b)/2$ | $(b-a)^2/12$ | Weight init, sampling |
| Beta $B(\alpha,\beta)$ | $\alpha, \beta$ | $\alpha/(\alpha+\beta)$ | -- | MixUp, A/B testing |
| Laplace | $\mu, b$ | $\mu$ | $2b^2$ | L1 regularization, MAE |
| Chi-squared | $k$ | $k$ | $2k$ | Hypothesis testing |
| t-distribution | $k$ | $0$ | $k/(k-2)$ | Small sample tests |

---

## Key Takeaways

- Loss functions have statistical interpretations: MSE = Gaussian likelihood, MAE = Laplace, cross-entropy = categorical/Bernoulli.
- The normal distribution is everywhere due to the Central Limit Theorem.
- Knowing the right distribution for your data guides your choice of model (Poisson for counts, Beta for proportions, etc.).
- Many regularization methods have Bayesian interpretations as priors: L2 = Gaussian prior, L1 = Laplace prior.
