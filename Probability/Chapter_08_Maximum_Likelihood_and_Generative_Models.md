# Chapter 8: Maximum Likelihood, Generative Models, and Probabilistic Learning

This chapter connects probability theory to learning algorithms -- showing exactly how loss functions, regularization, and generative models arise from probabilistic principles.

---

## 8.1 The Probabilistic View of Learning

Every supervised learning algorithm can be viewed as fitting a probabilistic model to data.

Given dataset $\mathcal{D} = \{(x_1,y_1), \ldots, (x_n,y_n)\}$, we assume:

$$y_i = f_\theta(x_i) + \epsilon_i, \quad \epsilon_i \sim \text{some distribution}$$

The **likelihood** of the data given parameters $\theta$:

$$L(\theta) = \prod_{i=1}^n p(y_i | x_i, \theta)$$

**MLE:** Maximize $L(\theta)$ (or equivalently minimize $-\log L(\theta)$).

---

## 8.2 MLE and Common Loss Functions

| Noise Distribution | MLE Loss | ML Name |
|-------------------|---------|---------|
| Gaussian $\mathcal{N}(0, \sigma^2)$ | $\sum(y_i - \hat{y}_i)^2$ | MSE (regression) |
| Laplace $\text{Lap}(0, b)$ | $\sum|y_i - \hat{y}_i|$ | MAE (robust regression) |
| Bernoulli | $-\sum[y_i\log\hat{p}_i + (1-y_i)\log(1-\hat{p}_i)]$ | Binary cross-entropy |
| Categorical | $-\sum_c y_{ic}\log\hat{p}_{ic}$ | Cross-entropy |

```python
import numpy as np

# MSE from Gaussian MLE
def gaussian_nll(y_true, y_pred, sigma=1.0):
    """Negative log-likelihood under Gaussian noise."""
    n = len(y_true)
    nll = (n/2) * np.log(2*np.pi*sigma**2) + (1/(2*sigma**2)) * np.sum((y_true-y_pred)**2)
    return nll

# Minimizing NLL is equivalent to minimizing MSE (sigma is absorbed)
y_true = np.array([1.0, 2.0, 3.0, 4.0])
y_pred = np.array([1.1, 1.9, 3.2, 3.8])

print("MSE:", np.mean((y_true - y_pred)**2))
print("NLL (proportional):", np.sum((y_true - y_pred)**2))   # same ranking

# Cross-entropy from Categorical MLE
def cross_entropy(y_true_onehot, y_pred_probs):
    """Negative log-likelihood under Categorical model."""
    return -np.sum(y_true_onehot * np.log(y_pred_probs + 1e-9)) / len(y_true_onehot)

y_true_oh = np.array([[1,0,0], [0,1,0], [0,0,1]])
y_pred_p = np.array([[0.8,0.1,0.1], [0.1,0.7,0.2], [0.05,0.05,0.9]])
print("Cross-entropy:", cross_entropy(y_true_oh, y_pred_p))
```

---

## 8.3 MAP = MLE + Regularization

$$\text{MAP: } \hat{\theta}_{MAP} = \arg\max_\theta [L(\theta) + \log P(\theta)]$$
$$= \arg\min_\theta [-\log L(\theta) - \log P(\theta)]$$

| Prior | $-\log P(\theta)$ | Regularization |
|-------|-----------------|---------------|
| Gaussian $\mathcal{N}(0, \tau^2)$ | $\frac{\lambda}{2}\|\theta\|_2^2$ | L2 / Ridge |
| Laplace $(0, b)$ | $\lambda\|\theta\|_1$ | L1 / Lasso |
| Cauchy | $\lambda \sum\log(1+\theta_i^2)$ | Cauchy shrinkage |

```python
# Ridge regression = MAP with Gaussian prior
from sklearn.linear_model import Ridge, Lasso
import numpy as np

np.random.seed(42)
n, d = 100, 20
X = np.random.randn(n, d)
true_w = np.zeros(d)
true_w[:5] = [2, -1.5, 1, -0.8, 1.2]
y = X @ true_w + 0.5 * np.random.randn(n)

# L2 prior precision = alpha/sigma^2 where alpha = regularization strength
# Ridge: lambda = 1/(2*tau^2)
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1)

ridge.fit(X, y)
lasso.fit(X, y)

print("Ridge nonzero:", np.sum(np.abs(ridge.coef_) > 0.1))   # all ~20
print("Lasso nonzero:", np.sum(np.abs(lasso.coef_) > 0.1))   # sparse: ~5
print("True nonzero:", np.sum(np.abs(true_w) > 0))            # 5
```

---

## 8.4 Generative vs Discriminative Models

| Aspect | Generative | Discriminative |
|--------|-----------|----------------|
| **Models** | $P(X, Y)$ or $P(X|Y)P(Y)$ | $P(Y|X)$ directly |
| **Examples** | Naive Bayes, GMM, VAE, GAN | Logistic regression, SVM, Neural net |
| **Pros** | Can generate new samples, handle missing data, density estimation | Higher classification accuracy with enough data |
| **Cons** | Harder to train, models more than needed | Can't generate, needs all features |

```python
from sklearn.naive_bayes import GaussianNB   # generative
from sklearn.linear_model import LogisticRegression   # discriminative
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score

X, y = make_classification(n_samples=500, n_features=10, random_state=42)

gnb_scores = cross_val_score(GaussianNB(), X, y, cv=5)
lr_scores = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=5)

print(f"Generative (Naive Bayes): {gnb_scores.mean():.4f} ± {gnb_scores.std():.4f}")
print(f"Discriminative (Logistic): {lr_scores.mean():.4f} ± {lr_scores.std():.4f}")
# With enough data, discriminative often wins
# With little data, generative can win (stronger prior)
```

---

## 8.5 Gaussian Mixture Models (GMM)

A GMM is a superposition of $K$ Gaussians:

$$p(x) = \sum_{k=1}^K \pi_k \mathcal{N}(x; \mu_k, \Sigma_k)$$

Trained with **Expectation-Maximization (EM)**:
- **E-step:** Compute soft cluster assignments (responsibilities)
- **M-step:** Update parameters using weighted data

```python
from sklearn.mixture import GaussianMixture
import numpy as np

# Generate data from 3 Gaussians
np.random.seed(42)
X1 = np.random.multivariate_normal([0, 0], np.eye(2), 100)
X2 = np.random.multivariate_normal([5, 0], np.eye(2), 100)
X3 = np.random.multivariate_normal([2.5, 4], np.eye(2), 100)
X_gmm = np.vstack([X1, X2, X3])

# Fit GMM
gmm = GaussianMixture(n_components=3, random_state=42, n_init=5)
gmm.fit(X_gmm)

print("Means:", gmm.means_.round(2))
print("Mixing coefficients:", gmm.weights_.round(4))

# Generate new samples
X_gen, labels = gmm.sample(50)
print(f"Generated {len(X_gen)} samples")

# Density estimation
log_probs = gmm.score_samples(X_gmm)
print(f"Average log-likelihood: {log_probs.mean():.4f}")

# AIC/BIC for model selection (number of components)
for k in [2, 3, 4, 5]:
    g = GaussianMixture(n_components=k, random_state=42)
    g.fit(X_gmm)
    print(f"K={k}: BIC={g.bic(X_gmm):.2f}, AIC={g.aic(X_gmm):.2f}")
```

---

## 8.6 Expectation-Maximization (EM) Algorithm

EM is the general algorithm for fitting latent variable models:

**E-step:** Compute $Q(\theta | \theta^{old}) = E_{Z|X,\theta^{old}}[\log p(X,Z|\theta)]$

**M-step:** $\theta^{new} = \arg\max_\theta Q(\theta | \theta^{old})$

**In ML:** EM is used for:
- GMM fitting (clustering)
- HMM training (Baum-Welch algorithm)
- LDA topic models
- Missing data imputation

```python
def em_gmm_1d(X, K=2, n_iter=100, seed=42):
    """Simple 1D GMM via EM."""
    np.random.seed(seed)
    n = len(X)

    # Initialize
    mu = np.percentile(X, np.linspace(0, 100, K+2)[1:-1])
    sigma = np.ones(K) * X.std()
    pi = np.ones(K) / K

    from scipy.stats import norm

    for iteration in range(n_iter):
        # E-step: compute responsibilities
        r = np.zeros((n, K))
        for k in range(K):
            r[:, k] = pi[k] * norm.pdf(X, mu[k], sigma[k])
        r /= r.sum(axis=1, keepdims=True)

        # M-step: update parameters
        Nk = r.sum(axis=0)
        pi = Nk / n
        mu = (r * X[:, None]).sum(axis=0) / Nk
        sigma = np.sqrt((r * (X[:, None] - mu)**2).sum(axis=0) / Nk)

    return pi, mu, sigma

# Test
X_test = np.concatenate([np.random.normal(-2, 0.5, 200), np.random.normal(3, 1.0, 300)])
pi, mu, sigma = em_gmm_1d(X_test, K=2)
print(f"Mixture weights: {pi.round(4)}")
print(f"Means: {mu.round(4)}")
print(f"Stds: {sigma.round(4)}")
```

---

## 8.7 Generative Adversarial Networks (GANs): Probabilistic View

GANs train a generator $G$ and discriminator $D$:

$$\min_G \max_D E_{x\sim p_{data}}[\log D(x)] + E_{z\sim p_z}[\log(1 - D(G(z)))]$$

This is equivalent to minimizing the **Jensen-Shannon divergence** between $p_{data}$ and $p_G$:

$$JS(p_{data} \| p_G) = \frac{1}{2}KL(p_{data}\|M) + \frac{1}{2}KL(p_G\|M)$$

Where $M = (p_{data} + p_G)/2$.

Wasserstein GAN replaces JS divergence with Wasserstein distance (Earth Mover's distance):

$$W(p,q) = \inf_{\gamma \in \Pi(p,q)} E_{(x,y)\sim\gamma}[\|x-y\|]$$

This has better gradients and training stability.

---

## 8.8 Summary: Probabilistic Framework for ML

| Task | Distribution | Loss | Algorithm |
|------|------------|------|-----------|
| Binary classification | Bernoulli | BCE | Logistic regression, sigmoid NN |
| Multi-class | Categorical | Cross-entropy | Softmax NN |
| Regression | Gaussian | MSE | Linear regression, regression NN |
| Robust regression | Laplace | MAE | Robust regression |
| Density estimation | GMM | NLL | EM algorithm |
| Latent variable | Gaussian latent | ELBO | VAE |
| Image generation | Implicit | GAN loss | GAN |
| Sequence modeling | Categorical | Perplexity | Language model |
| Bayesian inference | Posterior | -- | MCMC, VI |

---

## Key Takeaways

- Every standard loss function is the negative log-likelihood of some probability distribution.
- MAP = MLE + regularization. The prior determines which regularization.
- Generative models learn $P(X,Y)$ and can generate new samples. Discriminative models learn $P(Y|X)$ and are often more accurate for classification.
- GMMs are trained with EM, which alternates between computing soft assignments (E-step) and updating parameters (M-step).
- GANs optimize the JS divergence between data and model distributions (or Wasserstein for WGAN).
- Understanding the probabilistic view helps you design better loss functions, regularization, and generative models.
