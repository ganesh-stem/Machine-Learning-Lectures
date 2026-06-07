# Chapter 4: Bayesian Statistics

Bayesian statistics provides a coherent framework for updating beliefs with data. It is the mathematical foundation of probabilistic ML, Bayesian neural networks, Gaussian processes, and the reasoning behind regularization.

---

## 4.1 Bayes' Theorem

$$P(\theta | \text{data}) = \frac{P(\text{data} | \theta) \cdot P(\theta)}{P(\text{data})}$$

In words:
$$\text{Posterior} = \frac{\text{Likelihood} \times \text{Prior}}{\text{Evidence}}$$

- **Prior** $P(\theta)$: Your belief about $\theta$ before seeing data
- **Likelihood** $P(\text{data}|\theta)$: How probable is the data, given parameters $\theta$?
- **Posterior** $P(\theta|\text{data})$: Your updated belief after seeing data
- **Evidence** $P(\text{data})$: Normalizing constant (hard to compute in high dimensions)

### Analogy: Disease Testing

You take a COVID test. Suppose:
- Prior: $P(\text{COVID}) = 0.01$ (1% of population has it)
- Sensitivity (true positive rate): $P(\text{positive}|\text{COVID}) = 0.95$
- Specificity (true negative rate): $P(\text{negative}|\text{no COVID}) = 0.99$

You test positive. What's $P(\text{COVID}|\text{positive})$?

$$P(\text{pos}) = P(\text{pos}|\text{COVID})P(\text{COVID}) + P(\text{pos}|\text{no COVID})P(\text{no COVID})$$
$$= 0.95 \times 0.01 + 0.01 \times 0.99 = 0.0095 + 0.0099 = 0.0194$$

$$P(\text{COVID}|\text{pos}) = \frac{0.95 \times 0.01}{0.0194} \approx 0.49$$

Only 49%! The low prior (1%) pulls the posterior down despite a good test. This is the base rate fallacy!

```python
import numpy as np

# Bayesian update for disease testing
prior_disease = 0.01
sensitivity = 0.95          # P(+ | disease)
false_positive_rate = 0.01  # P(+ | no disease)

# Bayes theorem
p_pos_given_disease = sensitivity
p_pos_given_no_disease = false_positive_rate
p_pos = p_pos_given_disease * prior_disease + p_pos_given_no_disease * (1 - prior_disease)

posterior = (p_pos_given_disease * prior_disease) / p_pos
print(f"P(disease | positive test) = {posterior:.4f}")  # ~0.49

# After a second positive test (update prior = posterior)
posterior2 = (p_pos_given_disease * posterior) / \
             (p_pos_given_disease * posterior + p_pos_given_no_disease * (1 - posterior))
print(f"After second positive test: {posterior2:.4f}")  # ~0.989
```

---

## 4.2 Prior, Likelihood, Posterior in ML

### Maximum Likelihood Estimation (MLE)

Ignore the prior, maximize the likelihood:

$$\hat{\theta}_{MLE} = \arg\max_\theta P(\text{data}|\theta) = \arg\max_\theta \log P(\text{data}|\theta)$$

**In ML:** Training neural networks with cross-entropy loss is exactly MLE for categorical distributions.

### Maximum A Posteriori (MAP)

Include the prior:

$$\hat{\theta}_{MAP} = \arg\max_\theta P(\theta|\text{data}) = \arg\max_\theta [\log P(\text{data}|\theta) + \log P(\theta)]$$

**In ML:** MAP with a Gaussian prior on weights = L2 regularization (Ridge)! MAP with a Laplace prior = L1 regularization (Lasso)!

```python
# MLE for a coin flip
# Observed: 7 heads, 3 tails
# Likelihood: P(data|p) = p^7 * (1-p)^3
heads, tails = 7, 3

# MLE solution: p = heads / (heads + tails)
p_mle = heads / (heads + tails)
print(f"MLE: p = {p_mle}")   # 0.7

# MAP with Beta(2,2) prior (slight preference for p=0.5)
alpha_prior, beta_prior = 2, 2
p_map = (heads + alpha_prior - 1) / (heads + tails + alpha_prior + beta_prior - 2)
print(f"MAP: p = {p_map}")   # 0.667 (pulled toward 0.5)

# Full Bayesian: posterior is Beta(9, 5)
from scipy.stats import beta
alpha_post = heads + alpha_prior   # 9
beta_post = tails + beta_prior     # 5
posterior = beta(alpha_post, beta_post)
print(f"Posterior mean: {posterior.mean():.4f}")    # 0.643
print(f"95% credible interval: {posterior.interval(0.95)}")
```

---

## 4.3 Conjugate Priors

A **conjugate prior** is one where the posterior is in the same family as the prior. This makes updating analytically tractable.

| Likelihood | Conjugate Prior | Posterior |
|-----------|----------------|---------|
| Bernoulli $p$ | Beta$(\alpha, \beta)$ | Beta$(\alpha + \text{heads}, \beta + \text{tails})$ |
| Gaussian (known $\sigma$) | Gaussian | Gaussian |
| Poisson $\lambda$ | Gamma$(\alpha, \beta)$ | Gamma |
| Categorical | Dirichlet | Dirichlet |
| Gaussian $\mu, \sigma$ | Normal-Inverse-Gamma | Normal-Inverse-Gamma |

### Sequential Bayesian Updating

```python
from scipy.stats import beta
import numpy as np

# Start with uniform prior
alpha, beta_param = 1, 1

# Coin flip data arrives one at a time
flips = [1, 1, 0, 1, 0, 1, 1, 1, 0, 1]   # 1=heads, 0=tails

for i, flip in enumerate(flips):
    if flip == 1:
        alpha += 1   # heads: update alpha
    else:
        beta_param += 1   # tails: update beta

    dist = beta(alpha, beta_param)
    print(f"After flip {i+1}: mean={dist.mean():.3f}, 95% CI={dist.interval(0.95)}")
```

---

## 4.4 Bayesian Inference for Linear Regression

**Bayesian linear regression** puts a prior over weights and gives a posterior distribution (not just a point estimate).

$$\mathbf{w} \sim \mathcal{N}(0, \tau^2 I) \quad \text{(prior)}$$
$$\mathbf{y} | X, \mathbf{w} \sim \mathcal{N}(X\mathbf{w}, \sigma^2 I) \quad \text{(likelihood)}$$

The posterior is also Gaussian! And MAP estimate = Ridge regression solution.

```python
from sklearn.linear_model import BayesianRidge

# Bayesian Ridge Regression
np.random.seed(42)
n = 100
X = np.random.randn(n, 5)
true_w = np.array([1.5, -0.8, 2.1, 0.0, -1.3])
y = X @ true_w + 0.3 * np.random.randn(n)

X_train, X_test = X[:80], X[80:]
y_train, y_test = y[:80], y[80:]

model = BayesianRidge()
model.fit(X_train, y_train)

# Predictions with uncertainty!
y_pred, y_std = model.predict(X_test, return_std=True)

print("Coefficients:", model.coef_)
print("95% CI example:", y_pred[0], "±", 1.96 * y_std[0])
```

---

## 4.5 Bayesian Neural Networks

Standard neural nets give point estimates of weights. **Bayesian NNs** give distributions over weights.

Posterior: $P(W | \text{data}) \propto P(\text{data} | W) P(W)$

**Variational Inference (VI):** Approximate the posterior with a simpler distribution $q(W)$ by minimizing KL divergence:

$$\text{ELBO} = \mathbb{E}_{q(W)}[\log P(\text{data}|W)] - KL(q(W) \| P(W))$$

**Dropout as Bayesian Approximation:** Gal & Ghahramani (2016) showed that dropout during inference approximates Bayesian inference! Each forward pass with dropout is a sample from the approximate posterior.

```python
import torch
import torch.nn as nn

class BayesianMLP(nn.Module):
    def __init__(self, input_dim, dropout_rate=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),   # keeps dropout ON at test time
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

# MC Dropout: run multiple forward passes with dropout ON
def mc_dropout_predict(model, X, n_samples=100):
    model.train()   # keep dropout active
    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            pred = model(X)
            predictions.append(pred)
    predictions = torch.stack(predictions)
    return predictions.mean(dim=0), predictions.std(dim=0)

# Usage:
# mean_pred, uncertainty = mc_dropout_predict(model, X_test_tensor)
```

---

## 4.6 Bayesian Optimization

Use a probabilistic surrogate model (usually a Gaussian Process) to intelligently choose the next hyperparameters to evaluate.

**In ML:** Hyperparameter tuning without exhaustive grid search.

```python
from scipy.stats import norm

def expected_improvement(X, X_observed, y_observed, gp_model, xi=0.01):
    """Acquisition function for Bayesian optimization."""
    mu, sigma = gp_model.predict(X, return_std=True)
    mu_opt = y_observed.max()

    Z = (mu - mu_opt - xi) / (sigma + 1e-8)
    EI = (mu - mu_opt - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)
    EI[sigma <= 0] = 0
    return EI

# In practice, use optuna or scikit-optimize:
# import optuna
# def objective(trial):
#     lr = trial.suggest_float('lr', 1e-5, 1e-1, log=True)
#     return train_and_evaluate(lr)
# study = optuna.create_study(direction='maximize')
# study.optimize(objective, n_trials=100)
```

---

## 4.7 Markov Chain Monte Carlo (MCMC)

When the posterior is intractable, MCMC samples from it.

```python
# Metropolis-Hastings for simple Gaussian posterior
def metropolis_hastings(n_samples, target_log_prob, init, step_size=0.1):
    """Simple MCMC sampler."""
    samples = [init]
    current = init
    n_accepted = 0

    for _ in range(n_samples):
        proposal = current + np.random.randn() * step_size
        log_ratio = target_log_prob(proposal) - target_log_prob(current)

        if np.log(np.random.rand()) < log_ratio:
            current = proposal
            n_accepted += 1
        samples.append(current)

    print(f"Acceptance rate: {n_accepted/n_samples:.3f}")
    return np.array(samples)

# Target: N(3, 1)
log_target = lambda x: -0.5 * (x - 3)**2

samples = metropolis_hastings(10000, log_target, init=0.0)
print("Estimated mean:", samples[1000:].mean())   # ~3.0
print("Estimated std:", samples[1000:].std())     # ~1.0
```

---

## 4.8 Credible Intervals vs Confidence Intervals

| | Frequentist CI | Bayesian Credible Interval |
|-|---------------|--------------------------|
| **Interpretation** | 95% of such intervals contain true $\theta$ | 95% probability that $\theta$ is in this interval |
| **Fixed or random** | $\theta$ is fixed, CI is random | $\theta$ is random, interval is fixed |
| **Depends on** | Sampling distribution | Posterior distribution |
| **Intuition** | "Method works 95% of the time" | "I'm 95% sure $\theta$ is in here" |

Bayesian credible intervals are what most people *think* frequentist confidence intervals mean!

```python
from scipy.stats import beta

# After seeing 7 heads in 10 flips, Beta(8, 4) posterior
posterior = beta(8, 4)

# 95% credible interval
ci_low, ci_high = posterior.interval(0.95)
print(f"95% Credible interval: [{ci_low:.3f}, {ci_high:.3f}]")
# We can say: "There's 95% probability the coin's bias is in this range"
```

---

## Key Takeaways

- Bayes' theorem updates beliefs: Prior + Data -> Posterior.
- MLE ignores the prior; MAP includes it. MAP with Gaussian prior = Ridge regression. MAP with Laplace prior = Lasso.
- Conjugate priors make posterior computation analytical (Beta-Bernoulli, Gaussian-Gaussian).
- Bayesian NNs give uncertainty estimates -- critical for safety-critical ML applications.
- MC Dropout is a practical approximation to Bayesian inference that works with standard training.
- Bayesian optimization uses a GP to intelligently search hyperparameter space.
