# Chapter 4: Common Distributions in Machine Learning

This chapter is your reference guide for the probability distributions you'll encounter most often in ML -- with an emphasis on WHY each one appears and HOW it connects to algorithms.

---

## 4.1 Bernoulli Distribution

$$X \sim \text{Bernoulli}(p): \quad P(X=1)=p, \quad P(X=0)=1-p$$

**Mean:** $p$, **Variance:** $p(1-p)$

**In ML:**
- Binary classification labels: $y \in \{0, 1\}$
- Binary cross-entropy loss: $\mathcal{L} = -[y\log\hat{p} + (1-y)\log(1-\hat{p})]$
- Dropout: each neuron is kept/dropped with Bernoulli(1-dropout_rate)

```python
import numpy as np
from scipy.stats import bernoulli

p = 0.7
b = bernoulli(p)
print(f"P(X=1) = {b.pmf(1)}, Mean = {b.mean()}, Var = {b.var()}")

# Dropout implementation
def dropout(activations, p_drop=0.5):
    mask = bernoulli.rvs(1 - p_drop, size=activations.shape)  # 1=keep, 0=drop
    return activations * mask / (1 - p_drop)   # scale for inference equivalence

activations = np.random.randn(8, 256)
dropped = dropout(activations, p_drop=0.5)
print(f"Fraction kept: {(dropped != 0).mean():.3f}")   # ~0.5
```

---

## 4.2 Binomial Distribution

$$X \sim \text{Binomial}(n, p): \quad P(X=k) = \binom{n}{k}p^k(1-p)^{n-k}$$

**Mean:** $np$, **Variance:** $np(1-p)$

**In ML:** Number of correct predictions in $n$ trials. Used to compute exact confidence intervals for accuracy.

```python
from scipy.stats import binom

# 95% CI for accuracy: observed 84 correct out of 100 tests
n, k = 100, 84
ci = binom.interval(0.95, n, k/n)   # Binomial exact CI
print(f"Observed accuracy: {k/n:.2f}")
print(f"95% CI (Clopper-Pearson): {ci}")

# More standard: Wilson interval
from statsmodels.stats.proportion import proportion_confint
ci_wilson = proportion_confint(k, n, alpha=0.05, method='wilson')
print(f"95% Wilson CI: {ci_wilson}")
```

---

## 4.3 Categorical and Multinomial

$$X \sim \text{Categorical}(p_1, \ldots, p_k): \quad P(X=i) = p_i, \quad \sum p_i = 1$$

**In ML:**
- Softmax output represents a categorical distribution
- Cross-entropy loss = negative log-likelihood of categorical
- Sampling from language models: sample next token from categorical

```python
def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()

logits = np.array([2.0, 1.0, 0.5, -0.5, 0.1])
probs = softmax(logits)
print("Softmax probs:", probs.round(4))
print("Sum:", probs.sum())   # 1.0

# Sampling from categorical (for language model generation)
n_vocab = 50000
token_logits = np.random.randn(n_vocab)
token_probs = softmax(token_logits)

# Temperature sampling
def temperature_sample(logits, temperature=1.0):
    scaled = logits / temperature
    probs = softmax(scaled)
    return np.random.choice(len(probs), p=probs)

token = temperature_sample(token_logits, temperature=0.7)
print(f"Sampled token index: {token}")
```

---

## 4.4 Gaussian (Normal) Distribution

$$X \sim \mathcal{N}(\mu, \sigma^2): \quad f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

**Mean:** $\mu$, **Variance:** $\sigma^2$

**In ML:**
- Weight initialization (Xavier/He are Gaussian)
- Noise in diffusion models ($\epsilon \sim \mathcal{N}(0, I)$)
- VAE latent prior $p(z) = \mathcal{N}(0, I)$
- Gaussian Process priors
- Model residuals (justifies MSE loss)
- Batch normalization normalizes toward Gaussian

```python
from scipy.stats import norm

mu, sigma = 0, 1
X = norm(mu, sigma)

# Xavier initialization (Glorot)
def xavier_init(fan_in, fan_out):
    std = np.sqrt(2 / (fan_in + fan_out))
    return np.random.normal(0, std, (fan_in, fan_out))

# He initialization (for ReLU)
def he_init(fan_in, fan_out):
    std = np.sqrt(2 / fan_in)
    return np.random.normal(0, std, (fan_in, fan_out))

W = he_init(512, 256)
print(f"He init: mean={W.mean():.6f}, std={W.std():.4f}")

# Reparameterization trick in VAE
mu_enc = np.array([0.5, -0.2, 1.0])
log_var_enc = np.array([-0.3, 0.1, -0.5])
epsilon = np.random.randn(3)
z = mu_enc + np.exp(0.5 * log_var_enc) * epsilon   # sample from N(mu, sigma^2)
print(f"Sampled z: {z}")
```

---

## 4.5 Poisson Distribution

$$X \sim \text{Poisson}(\lambda): \quad P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}$$

**Mean:** $\lambda$, **Variance:** $\lambda$

**In ML/NLP:**
- Word count distributions
- Number of events in a time window
- Poisson regression for count data

```python
from scipy.stats import poisson

# Model for number of occurrences of a rare word per document
lam = 2.5   # average 2.5 occurrences per document
dist = poisson(lam)

# P(word appears exactly 3 times)
print(f"P(X=3) = {dist.pmf(3):.4f}")
print(f"P(X=0) = {dist.pmf(0):.4f}")   # probability of not appearing

# Negative binomial: overdispersed version of Poisson (variance > mean)
# Used for overdispersed count data (more common in NLP)
from scipy.stats import nbinom
nb = nbinom(n=2, p=0.5)   # NegBin(r=2, p=0.5)
print(f"NegBin mean: {nb.mean()}, var: {nb.var()}")   # var > mean
```

---

## 4.6 Exponential Distribution

$$X \sim \text{Exp}(\lambda): \quad f(x) = \lambda e^{-\lambda x}, \quad x \geq 0$$

**Mean:** $1/\lambda$, **Variance:** $1/\lambda^2$

Memoryless property: $P(X > s+t | X > s) = P(X > t)$.

**In ML:**
- Survival analysis / time-to-event modeling
- Inter-arrival times between events
- Laplace distribution = difference of two exponentials (L1 regularization prior!)

```python
from scipy.stats import expon, laplace

# Laplace = double exponential = L1 regularization prior
lam_reg = 1.0   # regularization strength
lap = laplace(0, 1/lam_reg)

# L1 regularization as MAP with Laplace prior
weights = np.array([1.5, -0.8, 2.1, 0.0, -0.3])
log_prior = lap.logpdf(weights).sum()
print(f"Log Laplace prior: {log_prior:.4f}")
print(f"L1 penalty: {-np.sum(np.abs(weights)) * lam_reg:.4f}")   # proportional!
```

---

## 4.7 Beta Distribution

$$X \sim \text{Beta}(\alpha, \beta): \quad f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}, \quad x \in [0,1]$$

**Mean:** $\frac{\alpha}{\alpha+\beta}$, **Variance:** $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$

**In ML:**
- Prior for Bernoulli probability (conjugate prior)
- MixUp data augmentation: $\lambda \sim \text{Beta}(\alpha, \alpha)$
- A/B testing: posterior over click-through rates

```python
from scipy.stats import beta

# MixUp augmentation
def mixup_batch(X, y, alpha=0.4):
    """MixUp: mix pairs of training examples."""
    lam = beta(alpha, alpha).rvs(len(X))   # one lambda per sample
    lam = np.maximum(lam, 1 - lam)         # ensure lambda >= 0.5

    indices = np.random.permutation(len(X))
    X_mixed = lam[:, None] * X + (1 - lam[:, None]) * X[indices]
    y_mixed = lam * y + (1 - lam) * y[indices]
    return X_mixed, y_mixed

X_batch = np.random.randn(32, 100)
y_batch = np.random.randint(0, 5, 32).astype(float)
X_m, y_m = mixup_batch(X_batch, y_batch, alpha=0.4)
print(f"MixUp lambda range: [{beta(0.4, 0.4).ppf(0.05):.3f}, {beta(0.4, 0.4).ppf(0.95):.3f}]")
```

---

## 4.8 Dirichlet Distribution

Generalization of Beta to $K$ categories. Conjugate prior for Categorical/Multinomial.

$$(\theta_1, \ldots, \theta_K) \sim \text{Dir}(\alpha_1, \ldots, \alpha_K)$$

**Mean:** $\frac{\alpha_k}{\sum_j \alpha_j}$

**In ML/NLP:**
- Topic models (LDA uses Dirichlet for document-topic and topic-word distributions)
- Bayesian classification with multiple classes
- Modeling probability vectors

```python
from scipy.stats import dirichlet

# LDA-style: topic distribution for a document
alpha = np.array([0.5, 0.5, 0.5])   # symmetric Dirichlet
dist = dirichlet(alpha)

# Sample document-topic distributions
doc_topic_distributions = dist.rvs(size=5)
print("Document-topic distributions (sum to 1 per doc):")
print(doc_topic_distributions.round(4))
print("Sums:", doc_topic_distributions.sum(axis=1))
```

---

## 4.9 Uniform Distribution

$$X \sim U(a, b): \quad f(x) = \frac{1}{b-a}, \quad x \in [a,b]$$

**Mean:** $(a+b)/2$, **Variance:** $(b-a)^2/12$

**In ML:**
- Random hyperparameter search (log-uniform for learning rates)
- Uniform weight initialization
- Base distribution in normalizing flows (via probability integral transform)

```python
from scipy.stats import uniform, loguniform

# Log-uniform search for learning rate (10^-5 to 10^-1)
lr_dist = loguniform(1e-5, 1e-1)
lrs = lr_dist.rvs(size=10)
print("Random learning rates:", sorted(lrs))

# Uniform -> any distribution via inverse CDF
from scipy.stats import expon
u = uniform.rvs(size=10000)
x_exp = expon.ppf(u)   # transform uniform to exponential
print(f"Exponential from uniform: mean={x_exp.mean():.4f}")
```

---

## 4.10 Cauchy Distribution

$$f(x) = \frac{1}{\pi\gamma[1 + ((x-x_0)/\gamma)^2]}$$

Heavy tails! Mean and variance don't exist.

**In ML:** Used as an example of "bad" initialization -- if weights are Cauchy-distributed, the network can't train because gradients are undefined in expectation. Important for understanding why initialization matters.

---

## 4.11 Summary Table

| Distribution | Parameters | Mean | Variance | Key ML Use |
|-------------|-----------|------|---------|-----------|
| Bernoulli$(p)$ | $p \in [0,1]$ | $p$ | $p(1-p)$ | Binary labels, dropout |
| Binomial$(n,p)$ | $n, p$ | $np$ | $np(1-p)$ | Accuracy CI |
| Categorical$(p)$ | $\mathbf{p}$, $\sum p_i=1$ | -- | -- | Softmax, token sampling |
| Gaussian$(\mu,\sigma^2)$ | $\mu, \sigma$ | $\mu$ | $\sigma^2$ | Weight init, diffusion, VAE |
| Poisson$(\lambda)$ | $\lambda > 0$ | $\lambda$ | $\lambda$ | Count data, NLP |
| Exponential$(\lambda)$ | $\lambda > 0$ | $1/\lambda$ | $1/\lambda^2$ | L1 prior |
| Beta$(\alpha,\beta)$ | $\alpha,\beta>0$ | $\alpha/(\alpha+\beta)$ | -- | MixUp, A/B test |
| Dirichlet$(\alpha)$ | $\alpha>0$ vector | normalized | -- | LDA, Bayesian multi-class |
| Uniform$(a,b)$ | $a < b$ | $(a+b)/2$ | $(b-a)^2/12$ | HP search, init |

---

## Key Takeaways

- Every loss function has an implicit distribution assumption: MSE = Gaussian, BCE = Bernoulli, cross-entropy = Categorical.
- The Gaussian is central due to CLT, mathematical convenience, and its role in diffusion models and VAEs.
- Beta is the natural distribution for probabilities (values in [0,1]); Dirichlet generalizes this to probability vectors.
- MixUp augmentation samples mixing coefficients from Beta. LDA uses Dirichlet for topic distributions.
- Understanding distributions helps you choose the right likelihood, loss function, and regularization.
