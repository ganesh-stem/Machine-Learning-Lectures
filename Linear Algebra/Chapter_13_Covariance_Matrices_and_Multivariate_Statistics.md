# Chapter 13: Covariance Matrices and Multivariate Statistics

Covariance matrices are the bridge between linear algebra and statistics. They encode the relationships between features in your data, and they show up everywhere: PCA, Gaussian distributions, Kalman filters, Gaussian processes, and Bayesian ML. This chapter ties the statistical interpretation to the linear algebra you've learned.

---

## 13.1 Variance and Standard Deviation (Recap)

For a single random variable $X$ with $n$ observations $\{x_1, \ldots, x_n\}$:

$$\mu = \frac{1}{n} \sum_{i=1}^n x_i \quad \text{(mean)}$$

$$\sigma^2 = \frac{1}{n-1} \sum_{i=1}^n (x_i - \mu)^2 \quad \text{(variance)}$$

Variance measures spread. Standard deviation $\sigma = \sqrt{\sigma^2}$ is in the same units as $X$.

```python
import numpy as np

x = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
print("Mean:", np.mean(x))           # 5.0
print("Variance:", np.var(x, ddof=1))       # 4.571
print("Std dev:", np.std(x, ddof=1))  # 2.138
```

---

## 13.2 Covariance Between Two Variables

The **covariance** between two variables $X$ and $Y$ measures how they vary together:

$$\text{Cov}(X, Y) = \frac{1}{n-1} \sum_{i=1}^n (x_i - \mu_X)(y_i - \mu_Y)$$

- Positive covariance: $X$ and $Y$ tend to increase together
- Negative covariance: when $X$ increases, $Y$ tends to decrease
- Zero covariance: no linear relationship

### Numerical Example

Height (cm) and weight (kg) for 4 people:

| Person | Height ($x$) | Weight ($y$) |
|--------|-------------|-------------|
| 1 | 160 | 55 |
| 2 | 170 | 65 |
| 3 | 180 | 75 |
| 4 | 190 | 85 |

$\mu_x = 175, \mu_y = 70$

$$\text{Cov}(X,Y) = \frac{1}{3}[(160-175)(55-70) + (170-175)(65-70) + (180-175)(75-70) + (190-175)(85-70)]$$

$$= \frac{1}{3}[(-15)(-15) + (-5)(-5) + (5)(5) + (15)(15)] = \frac{1}{3}[225 + 25 + 25 + 225] = 166.67$$

Positive covariance -- taller people tend to weigh more!

```python
heights = np.array([160, 170, 180, 190], dtype=float)
weights = np.array([55, 65, 75, 85], dtype=float)

cov = np.cov(heights, weights)
print("Covariance matrix:\n", cov)
# [[200.     166.67]
#  [166.67   200.  ]]

print("Cov(height, weight):", cov[0, 1])   # 166.67
```

---

## 13.3 Correlation: Normalized Covariance

Covariance depends on the scale of the variables. Correlation normalizes it to [-1, 1]:

$$\rho(X, Y) = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$$

- $\rho = 1$: perfect positive linear relationship
- $\rho = -1$: perfect negative linear relationship
- $\rho = 0$: no linear relationship

```python
corr = np.corrcoef(heights, weights)
print("Correlation matrix:\n", corr)
# [[1.  1.]
#  [1.  1.]]
# Perfect correlation -- because we made it linear!
```

**In ML:** Correlation analysis is used for feature selection. Highly correlated features are redundant. If $\rho(X_1, X_2) \approx 1$, keeping both in a model causes multicollinearity.

---

## 13.4 The Covariance Matrix

For a dataset with $d$ features, the **covariance matrix** $\Sigma$ is a $d \times d$ symmetric matrix where:

$$\Sigma_{ij} = \text{Cov}(X_i, X_j)$$

The diagonal entries are variances ($\Sigma_{ii} = \text{Var}(X_i)$), and the off-diagonals are covariances.

$$\Sigma = \begin{bmatrix} \sigma_1^2 & \sigma_{12} & \sigma_{13} \\ \sigma_{12} & \sigma_2^2 & \sigma_{23} \\ \sigma_{13} & \sigma_{23} & \sigma_3^2 \end{bmatrix}$$

### Matrix Formula

$$\Sigma = \frac{1}{n-1} X_c^T X_c$$

Where $X_c$ is the centered data matrix ($X_c = X - \bar{X}$).

### Properties of Covariance Matrices

- **Symmetric:** $\Sigma = \Sigma^T$ (covariance is symmetric)
- **Positive semi-definite:** All eigenvalues $\geq 0$
- **Diagonal = variances:** $\Sigma_{ii} = \text{Var}(X_i)$
- **Invertible when features are linearly independent**

```python
np.random.seed(42)
n_samples = 1000
d = 4   # 4 features

# Generate correlated data
true_cov = np.array([
    [4, 2, -1, 0],
    [2, 3, 0, 1],
    [-1, 0, 2, -1],
    [0, 1, -1, 5]
], dtype=float)

X = np.random.multivariate_normal(np.zeros(d), true_cov, size=n_samples)

# Compute empirical covariance
X_c = X - X.mean(axis=0)
Sigma = X_c.T @ X_c / (n_samples - 1)

print("Empirical covariance matrix:\n", np.round(Sigma, 2))
print("Symmetric?", np.allclose(Sigma, Sigma.T))
print("PSD (all eigenvalues >= 0)?", np.all(np.linalg.eigvalsh(Sigma) >= 0))
```

---

## 13.5 The Multivariate Gaussian Distribution

The most important distribution in ML! A $d$-dimensional Gaussian $\mathcal{N}(\boldsymbol{\mu}, \Sigma)$ has density:

$$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2} |\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)$$

Where:
- $\boldsymbol{\mu}$: mean vector (center of the distribution)
- $\Sigma$: covariance matrix (shape and orientation)
- $|\Sigma| = \det(\Sigma)$: volume scaling

The exponent $(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})$ is the **Mahalanobis distance** squared from $\mathbf{x}$ to $\boldsymbol{\mu}$.

### Analogy: Oriented Ellipses

The contours of a 2D Gaussian are **ellipses** centered at $\boldsymbol{\mu}$. The eigenvectors of $\Sigma$ define the orientation of these ellipses, and the eigenvalues define the radii. A diagonal $\Sigma$ gives axis-aligned ellipses; off-diagonal entries tilt them.

```python
from scipy.stats import multivariate_normal

mu = np.array([1.0, 2.0])
Sigma = np.array([[2.0, 1.0], [1.0, 2.0]])

# Evaluate density
x_test = np.array([1.5, 2.5])
density = multivariate_normal.pdf(x_test, mean=mu, cov=Sigma)
print("Density at x_test:", density)

# Sample from it
samples = multivariate_normal.rvs(mean=mu, cov=Sigma, size=1000)
print("Sample mean:", samples.mean(axis=0))    # ~[1, 2]
print("Sample cov:\n", np.cov(samples.T))      # ~[[2, 1], [1, 2]]
```

### Manually Computing Log-Likelihood

```python
def multivariate_gaussian_log_prob(x, mu, Sigma):
    """Log probability under multivariate Gaussian."""
    d = len(mu)
    diff = x - mu
    sign, log_det = np.linalg.slogdet(Sigma)
    inv_Sigma = np.linalg.inv(Sigma)

    log_prob = -0.5 * (d * np.log(2 * np.pi)
                       + log_det
                       + diff @ inv_Sigma @ diff)
    return log_prob
```

---

## 13.6 Covariance in Neural Networks

### Batch Normalization

BatchNorm normalizes the covariance of activations within a mini-batch. For a mini-batch $\{x_1, \ldots, x_m\}$:

$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$

This makes the effective covariance of activations approximately $I$ (identity), which greatly stabilizes training.

```python
def batch_norm_forward(X, gamma, beta, eps=1e-8):
    """
    X: (batch_size, features)
    gamma, beta: learnable scale and shift
    """
    mu = X.mean(axis=0)           # (features,)
    sigma2 = X.var(axis=0)        # (features,)
    X_hat = (X - mu) / np.sqrt(sigma2 + eps)
    out = gamma * X_hat + beta
    return out

batch_size, features = 32, 64
X = np.random.randn(batch_size, features) * 3 + 5   # not normalized
gamma = np.ones(features)
beta = np.zeros(features)

X_normed = batch_norm_forward(X, gamma, beta)
print("Before BN - mean:", X.mean(axis=0)[:3])
print("After BN - mean:", X_normed.mean(axis=0)[:3])   # ~0
print("After BN - std:", X_normed.std(axis=0)[:3])     # ~1
```

### Vanishing Gradient and Covariance

The covariance structure of gradients matters for training. If the gradient covariance matrix has high condition number, some parameters update fast while others barely move. This is why optimizers like **Adam** maintain per-parameter adaptive learning rates (implicitly estimating the diagonal of the covariance of gradients).

---

## 13.7 Gaussian Processes

A **Gaussian Process** (GP) is a distribution over functions, fully specified by a mean function and a **kernel (covariance) function**:

$$f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$$

The kernel $k$ defines the covariance between function values: $k(\mathbf{x}, \mathbf{x}') = \text{Cov}(f(\mathbf{x}), f(\mathbf{x}'))$.

**In ML:**
- **Bayesian optimization:** GP models the objective function to intelligently choose next hyperparameters to evaluate
- **Uncertainty quantification:** GPs give calibrated uncertainty estimates
- **GPyTorch:** A popular GP library built on PyTorch

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

# Training data
X_train = np.array([[1], [3], [5], [7], [9]], dtype=float)
y_train = np.sin(X_train).ravel() + 0.1 * np.random.randn(5)

# GP with RBF kernel + noise
kernel = RBF(length_scale=2.0) + WhiteKernel(noise_level=0.1)
gp = GaussianProcessRegressor(kernel=kernel, random_state=42)
gp.fit(X_train, y_train)

# Predictions with uncertainty
X_test = np.linspace(0, 10, 100).reshape(-1, 1)
y_pred, y_std = gp.predict(X_test, return_std=True)

print("Predictions shape:", y_pred.shape)
print("Std dev shape:", y_std.shape)

# The GP internally does: K = kernel(X_train, X_train); solve K * alpha = y
# And predicts via: y_pred = k_star^T * alpha
```

---

## 13.8 Mahalanobis Distance in Practice

The **Mahalanobis distance** accounts for feature correlations when measuring distances:

$$d_M(\mathbf{x}, \boldsymbol{\mu}) = \sqrt{(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})}$$

This is the number of "standard deviations" from the mean, accounting for correlations.

**In ML:**
- **Anomaly detection:** Points with large Mahalanobis distance from the training data mean are anomalies
- **Discriminant analysis (LDA):** Classification using Mahalanobis distance
- **Few-shot learning:** Prototypical networks can use Mahalanobis distance

```python
from scipy.spatial.distance import mahalanobis

np.random.seed(42)
n = 200
# Generate normal data with correlations
Sigma = np.array([[3, 1.5], [1.5, 2]])
mu = np.array([0, 0])
data = np.random.multivariate_normal(mu, Sigma, n)

# Add a few outliers
outliers = np.array([[5, 5], [-4, 4], [0, 6]])
all_data = np.vstack([data, outliers])

# Compute Mahalanobis distance for all points
inv_cov = np.linalg.inv(Sigma)
m_distances = np.array([mahalanobis(x, mu, inv_cov) for x in all_data])

# Euclidean distance for comparison
e_distances = np.linalg.norm(all_data - mu, axis=1)

print("Mahalanobis distances of outliers:", m_distances[-3:])
print("Euclidean distances of outliers:", e_distances[-3:])
# Mahalanobis gives better outlier scores (accounts for data shape)

# Anomaly detection threshold (chi-squared 95th percentile for d=2 is 5.99)
threshold = np.sqrt(5.99)
anomalies = np.where(m_distances > threshold)[0]
print(f"Detected {len(anomalies)} anomalies (expected ~{0.05 * n:.0f} false positives)")
```

---

## 13.9 Whitening (Decorrelation)

**Whitening** transforms data so that its covariance matrix becomes the identity. This removes all correlations between features.

$$X_{white} = \Sigma^{-1/2} X_c = Q \Lambda^{-1/2} Q^T X_c$$

Where $\Sigma = Q\Lambda Q^T$ is the eigendecomposition.

**Why whiten?** Optimization algorithms (like gradient descent) work better when features are uncorrelated and have equal scale. It's also used in ICA (Independent Component Analysis).

```python
def zca_whiten(X):
    """ZCA (Zero-phase Component Analysis) whitening."""
    X_c = X - X.mean(axis=0)
    Sigma = np.cov(X_c.T)

    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
    # Whitening matrix: Sigma^{-1/2}
    W = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues + 1e-8)) @ eigenvectors.T

    return X_c @ W.T

X_sample = np.random.randn(500, 4)
X_sample[:, 1] = 2 * X_sample[:, 0] + X_sample[:, 1]   # Add correlation

X_white = zca_whiten(X_sample)
print("Original covariance:\n", np.round(np.cov(X_sample.T), 2))
print("Whitened covariance:\n", np.round(np.cov(X_white.T), 2))   # ~identity
```

**In Computer Vision:** ZCA whitening is used in preprocessing for CIFAR-10 training (common in older pipelines). It helps CNNs by reducing color correlations in natural images.

---

## 13.10 Covariance in VAEs and Generative Models

In a **Variational Autoencoder (VAE)**, the encoder outputs parameters of a Gaussian distribution:

$$q(\mathbf{z} | \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}), \text{diag}(\boldsymbol{\sigma}_\phi^2(\mathbf{x})))$$

The covariance is diagonal (for efficiency). The ELBO loss contains a KL divergence term:

$$KL(\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2)) \| \mathcal{N}(0, I)) = \frac{1}{2} \sum_j (\sigma_j^2 + \mu_j^2 - 1 - \log \sigma_j^2)$$

```python
def vae_kl_loss(mu, log_var):
    """KL divergence from q(z|x) to standard Gaussian."""
    kl = -0.5 * np.sum(1 + log_var - mu**2 - np.exp(log_var))
    return kl

# Example: mu and log_var from encoder network output
mu = np.array([0.5, -0.2, 0.8])
log_var = np.array([-0.3, 0.1, -0.5])

kl = vae_kl_loss(mu, log_var)
print("KL divergence:", kl)

# Reparameterization trick: z = mu + sigma * epsilon
epsilon = np.random.randn(3)
sigma = np.exp(0.5 * log_var)
z = mu + sigma * epsilon
print("Sampled z:", z)
```

---

## 13.11 The Correlation Matrix vs Covariance Matrix

| Property | Covariance $\Sigma$ | Correlation $R$ |
|---------|-------------------|----------------|
| Diagonal | Variances $\sigma_i^2$ | Always 1s |
| Off-diagonal | Covariances $\sigma_{ij}$ | Correlations $\rho_{ij} \in [-1, 1]$ |
| Units | Squared units of features | Unitless |
| Scale-dependent | Yes | No |
| Use for PCA | On scaled data | On unscaled data |

```python
# Convert between covariance and correlation
def cov_to_corr(Sigma):
    """Convert covariance matrix to correlation matrix."""
    D = np.diag(1.0 / np.sqrt(np.diag(Sigma)))
    return D @ Sigma @ D

Sigma = np.cov(X_sample.T)
R = cov_to_corr(Sigma)

print("Covariance (diag):", np.diag(Sigma)[:3])  # varies
print("Correlation (diag):", np.diag(R)[:3])       # always [1, 1, 1]
```

---

## 13.12 Complete Summary

| Concept | Formula | ML Use |
|---------|---------|--------|
| Variance | $\frac{1}{n-1}\sum(x-\mu)^2$ | Feature importance, normalization |
| Covariance | $\frac{1}{n-1}\sum(x-\mu_x)(y-\mu_y)$ | Feature correlation |
| Correlation | $\text{Cov}(X,Y)/(\sigma_X\sigma_Y)$ | Feature selection, EDA |
| Covariance matrix | $\Sigma = X_c^T X_c/(n-1)$ | PCA, Gaussian distributions |
| Multivariate Gaussian | $\mathcal{N}(\mu, \Sigma)$ | Generative models, GPs, Bayes |
| Mahalanobis distance | $\sqrt{(\mathbf{x}-\mu)^T\Sigma^{-1}(\mathbf{x}-\mu)}$ | Anomaly detection, LDA |
| Whitening | $\Sigma^{-1/2} X_c$ | Preprocessing, ICA |
| Batch normalization | Normalize within mini-batch | Training stability |
| GP kernel | $k(\mathbf{x}, \mathbf{x}')$ | Bayesian optimization, UQ |
| VAE KL loss | $KL(q\|p)$ | Variational inference |

---

## Key Takeaways

- The covariance matrix encodes all pairwise linear relationships between features. It is always symmetric and positive semi-definite.
- Eigenvalues of the covariance matrix = variances along principal directions = the foundation of PCA.
- The multivariate Gaussian is defined by its mean vector and covariance matrix. The covariance matrix shapes the distribution's contours into ellipses.
- Mahalanobis distance normalizes Euclidean distance by the covariance -- it's the "statistically correct" way to measure how far a point is from a distribution.
- Whitening removes all correlations from your data by multiplying by $\Sigma^{-1/2}$. This is what batch normalization approximates for mini-batches.
- Covariance matrices are the core mathematical object in Gaussian processes, Kalman filters, VAEs, and Bayesian ML. Understanding them deeply is essential for these applications.
