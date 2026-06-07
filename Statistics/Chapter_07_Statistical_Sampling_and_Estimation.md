# Chapter 7: Statistical Sampling and Estimation

Sampling is how we get data. Estimation is how we learn population parameters from samples. These concepts underpin cross-validation, bootstrap confidence intervals, batch training, and Monte Carlo methods.

---

## 7.1 Population vs Sample

| | Population | Sample |
|--|-----------|--------|
| **Definition** | All possible observations | Subset we actually observe |
| **Size** | $N$ (often infinite) | $n$ |
| **Mean** | $\mu$ (fixed, unknown) | $\bar{x}$ (computed, varies) |
| **Variance** | $\sigma^2$ | $s^2$ |

**In ML:** Your dataset is a sample from the population of all possible examples. Training error approximates sample error; generalization error is the population error.

---

## 7.2 Sampling Methods

### Simple Random Sampling

Every element has equal probability of being selected. The gold standard.

```python
import numpy as np

population = np.arange(10000)

# Simple random sample (without replacement)
sample = np.random.choice(population, size=100, replace=False)

# With replacement (for bootstrap)
bootstrap_sample = np.random.choice(population, size=100, replace=True)
```

### Stratified Sampling

Divide population into strata (subgroups), sample proportionally from each.

**In ML:** When classes are imbalanced, use stratified splitting to maintain class proportions in train/test splits.

```python
from sklearn.model_selection import train_test_split, StratifiedKFold

# Stratified train-test split
X, y = np.random.randn(1000, 10), np.array([0]*900 + [1]*100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Check class proportions preserved
print("Train positives:", y_train.mean())    # ~0.1
print("Test positives:", y_test.mean())      # ~0.1

# Stratified k-fold cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"Fold {fold}: train positives = {y[train_idx].mean():.3f}")
```

### Systematic Sampling

Select every $k$-th element. Efficient but can miss periodic patterns.

### Cluster Sampling

Divide into clusters, randomly select entire clusters.

---

## 7.3 Point Estimation

A **point estimator** is a function of the sample data that gives a single value as an estimate of a population parameter.

### Properties of Good Estimators

| Property | Definition | Example |
|---------|-----------|---------|
| **Unbiased** | $E[\hat{\theta}] = \theta$ | $\bar{x}$ for $\mu$ |
| **Consistent** | $\hat{\theta} \to \theta$ as $n \to \infty$ | $\bar{x}$ is consistent for $\mu$ |
| **Efficient** | Minimum variance among unbiased estimators | $\bar{x}$ is UMVUE for Gaussian $\mu$ |

### Bias-Variance Tradeoff

$$\text{MSE}(\hat{\theta}) = \text{Bias}^2(\hat{\theta}) + \text{Var}(\hat{\theta})$$

This is THE fundamental tradeoff in ML!

```python
# Illustrating bias-variance tradeoff with k-NN
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score

np.random.seed(42)
X_bv = np.sort(np.random.rand(200, 1) * 10, axis=0)
y_bv = np.sin(X_bv).ravel() + np.random.randn(200) * 0.3

train_errors, val_errors = [], []
ks = [1, 3, 5, 10, 20, 50, 100]

for k in ks:
    knn = KNeighborsRegressor(n_neighbors=k)
    train_score = cross_val_score(knn, X_bv, y_bv, cv=5, scoring='neg_mse')
    knn.fit(X_bv, y_bv)
    train_mse = np.mean((knn.predict(X_bv) - y_bv)**2)
    val_mse = -train_score.mean()
    print(f"k={k:3d}: Train MSE={train_mse:.4f}, Val MSE={val_mse:.4f}")
# k=1: low bias, high variance (overfitting)
# k=100: high bias, low variance (underfitting)
```

---

## 7.4 Confidence Intervals

A **95% confidence interval** is a procedure that, if repeated many times, would contain the true parameter 95% of the time.

### For the Mean (Known $\sigma$)

$$\bar{x} \pm z_{\alpha/2} \frac{\sigma}{\sqrt{n}}$$

### For the Mean (Unknown $\sigma$, use t-distribution)

$$\bar{x} \pm t_{\alpha/2, n-1} \frac{s}{\sqrt{n}}$$

**Numerical Example:**

10 test accuracy measurements: mean = 0.845, std = 0.023.

$$CI_{95\%} = 0.845 \pm t_{0.025, 9} \times \frac{0.023}{\sqrt{10}} = 0.845 \pm 2.262 \times 0.0073 = [0.829, 0.861]$$

```python
from scipy import stats

# Sample accuracy measurements
accuracies = np.array([0.82, 0.86, 0.84, 0.87, 0.83, 0.85, 0.84, 0.86, 0.83, 0.85])

n = len(accuracies)
mean = accuracies.mean()
se = accuracies.std(ddof=1) / np.sqrt(n)

# 95% CI using t-distribution
t_crit = stats.t.ppf(0.975, df=n-1)
ci_low = mean - t_crit * se
ci_high = mean + t_crit * se

print(f"Mean: {mean:.4f}")
print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")

# Easier way
ci = stats.t.interval(0.95, df=n-1, loc=mean, scale=se)
print(f"95% CI (scipy): {ci}")
```

---

## 7.5 Bootstrap

**Bootstrap** resampling is a general method for estimating the sampling distribution of any statistic.

1. Draw $B$ bootstrap samples of size $n$ **with replacement** from your data
2. Compute the statistic on each bootstrap sample
3. Use the distribution of bootstrap statistics to estimate variance or CIs

**In ML:**
- **Random Forest** uses bootstrap sampling for each tree!
- Estimating uncertainty in model performance
- Computing confidence intervals for any metric

```python
def bootstrap_ci(data, statistic_fn, n_bootstrap=1000, ci=0.95):
    """Compute bootstrap confidence interval for any statistic."""
    n = len(data)
    bootstrap_stats = []

    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        bootstrap_stats.append(statistic_fn(sample))

    bootstrap_stats = np.array(bootstrap_stats)
    alpha = 1 - ci
    lower = np.percentile(bootstrap_stats, 100 * alpha/2)
    upper = np.percentile(bootstrap_stats, 100 * (1 - alpha/2))

    return np.mean(bootstrap_stats), lower, upper

# Example: Bootstrap CI for model accuracy
accuracy_data = np.array([1,1,0,1,1,1,0,1,1,0,1,1,0,1,1,1,0,1,1,1])  # 1=correct

mean_acc, ci_low, ci_high = bootstrap_ci(accuracy_data, np.mean)
print(f"Accuracy: {mean_acc:.4f}")
print(f"95% Bootstrap CI: [{ci_low:.4f}, {ci_high:.4f}]")

# Bootstrap CI for median (hard to compute analytically!)
mean_med, ci_low_med, ci_high_med = bootstrap_ci(
    np.random.randn(100), np.median
)
print(f"Median: {mean_med:.4f}")
print(f"95% Bootstrap CI for median: [{ci_low_med:.4f}, {ci_high_med:.4f}]")
```

---

## 7.6 Maximum Likelihood Estimation (MLE)

MLE finds the parameters $\theta$ that maximize the likelihood of observing the data:

$$\hat{\theta}_{MLE} = \arg\max_\theta L(\theta) = \arg\max_\theta \prod_{i=1}^n P(x_i | \theta)$$

In practice, maximize the **log-likelihood** (sum instead of product):

$$\hat{\theta}_{MLE} = \arg\max_\theta \ell(\theta) = \arg\max_\theta \sum_{i=1}^n \log P(x_i | \theta)$$

**Numerical Example: Estimating Gaussian Parameters**

If $X \sim \mathcal{N}(\mu, \sigma^2)$:

$$\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum(x_i - \mu)^2$$

Taking derivatives and setting to zero:

$$\hat{\mu}_{MLE} = \bar{x}, \quad \hat{\sigma}^2_{MLE} = \frac{1}{n}\sum(x_i - \bar{x})^2$$

Note: MLE uses $n$ not $n-1$ (biased but consistent).

```python
from scipy.optimize import minimize

np.random.seed(42)
data = np.random.normal(loc=3.0, scale=2.0, size=200)

# Analytical MLE
mu_hat = data.mean()
sigma_hat = data.std(ddof=0)   # ddof=0 is MLE
print(f"MLE: mu={mu_hat:.4f}, sigma={sigma_hat:.4f}")

# Numerical MLE using optimization
def neg_log_likelihood(params):
    mu, log_sigma = params
    sigma = np.exp(log_sigma)   # ensure positive
    return -np.sum(stats.norm.logpdf(data, mu, sigma))

result = minimize(neg_log_likelihood, x0=[0, 0], method='Nelder-Mead')
mu_opt, sigma_opt = result.x[0], np.exp(result.x[1])
print(f"Numerical MLE: mu={mu_opt:.4f}, sigma={sigma_opt:.4f}")
```

---

## 7.7 The Central Limit Theorem

The **CLT** states: the sampling distribution of the sample mean converges to a normal distribution as $n \to \infty$, regardless of the population distribution.

$$\bar{X} \sim \mathcal{N}\left(\mu, \frac{\sigma^2}{n}\right) \text{ as } n \to \infty$$

This is why the normal distribution appears everywhere in statistics!

```python
# Demonstrate CLT with exponential distribution
pop = np.random.exponential(scale=2.0, size=100000)   # skewed!
print(f"Population: mean={pop.mean():.2f}, skew={stats.skew(pop):.2f}")

# Sample means converge to normal
for n in [5, 30, 100]:
    sample_means = [np.random.choice(pop, n).mean() for _ in range(5000)]
    skewness = stats.skew(sample_means)
    print(f"n={n}: skewness of sample means = {skewness:.4f}")
# Skewness -> 0 as n increases (approaches normal!)
```

**In ML:** SGD (Stochastic Gradient Descent) uses mini-batches. The CLT guarantees that the batch gradient is a good approximation of the full gradient when batch size is large enough. This also justifies why increasing batch size reduces gradient variance as $1/n$.

---

## 7.8 Law of Large Numbers

As $n \to \infty$, the sample mean converges to the true mean:

$$\bar{X}_n \xrightarrow{p} \mu$$

This is why we trust empirical estimates from large datasets and why training for more epochs on larger datasets generally works better!

---

## Key Takeaways

- Samples are used to estimate population parameters. Good estimators are unbiased, consistent, and efficient.
- The bias-variance tradeoff ($\text{MSE} = \text{Bias}^2 + \text{Var}$) is the core tension in ML model selection.
- Confidence intervals quantify estimation uncertainty. Bootstrap gives CIs for any statistic.
- MLE finds parameters that make the observed data most likely. It's the foundation of loss function design.
- The CLT explains why normal distributions dominate statistics and why SGD gradient estimates are reliable.
