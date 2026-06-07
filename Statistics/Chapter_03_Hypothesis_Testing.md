# Chapter 3: Hypothesis Testing

Hypothesis testing gives you a rigorous framework for making decisions from data. In ML, you use it to compare model performances, validate feature importance, and run A/B tests.

---

## 3.1 The Framework

Every hypothesis test follows the same structure:

1. **Null hypothesis $H_0$:** The "boring" default claim (e.g., "no difference")
2. **Alternative hypothesis $H_1$:** What you want to prove (e.g., "model A is better")
3. **Test statistic:** A number computed from data that measures evidence against $H_0$
4. **p-value:** Probability of seeing results at least as extreme as yours, if $H_0$ were true
5. **Decision:** If $p < \alpha$ (usually 0.05), reject $H_0$

### Analogy: Innocent Until Proven Guilty

$H_0$ is "innocent" (no effect). We collect evidence (data) and compute how unlikely that evidence is if $H_0$ is true. If it's very unlikely (p < 0.05), we reject $H_0$ and conclude there's a real effect.

### Type I and Type II Errors

| | $H_0$ True | $H_0$ False |
|--|-----------|------------|
| **Reject $H_0$** | Type I error (False Positive) $\alpha$ | Correct (Power = $1-\beta$) |
| **Fail to reject** | Correct ($1-\alpha$) | Type II error (False Negative) $\beta$ |

- **$\alpha$** (significance level): probability of false positive (usually 0.05)
- **Power** ($1-\beta$): probability of detecting a real effect

---

## 3.2 One-Sample z-Test

Test whether a sample mean differs from a known population mean.

$$Z = \frac{\bar{x} - \mu_0}{\sigma / \sqrt{n}}$$

**Numerical Example:**

A model claims its accuracy is $\mu_0 = 0.80$. We measure 100 test samples and get $\bar{x} = 0.84$, known $\sigma = 0.1$.

$$Z = \frac{0.84 - 0.80}{0.1/\sqrt{100}} = \frac{0.04}{0.01} = 4.0$$

$p = 2 \cdot P(Z > 4.0) \approx 0.000063 < 0.05$. Reject $H_0$. The accuracy is significantly different from 0.80.

```python
import numpy as np
from scipy import stats

# One-sample z-test (large n)
sample_mean = 0.84
mu_0 = 0.80
sigma = 0.10
n = 100

z_stat = (sample_mean - mu_0) / (sigma / np.sqrt(n))
p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print(f"Z-statistic: {z_stat:.4f}")
print(f"p-value: {p_value:.6f}")
print("Reject H0?" , p_value < 0.05)
```

---

## 3.3 One-Sample t-Test

When $\sigma$ is unknown, use the t-distribution (estimated from sample).

$$t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \quad \text{df} = n-1$$

```python
from scipy.stats import ttest_1samp

# Is model accuracy significantly different from 0.75?
accuracies = np.array([0.82, 0.79, 0.81, 0.85, 0.78, 0.83, 0.80])
mu_0 = 0.75

t_stat, p_value = ttest_1samp(accuracies, mu_0)
print(f"t-statistic: {t_stat:.4f}")
print(f"p-value: {p_value:.4f}")
print("Significantly different from 0.75?", p_value < 0.05)
```

---

## 3.4 Two-Sample t-Test: Comparing Two Models

**In ML:** The most common use case -- comparing accuracy of model A vs model B.

$$t = \frac{\bar{x}_A - \bar{x}_B}{\sqrt{s_A^2/n_A + s_B^2/n_B}}$$

**Numerical Example:**

Model A accuracies on 8 runs: $[0.82, 0.85, 0.83, 0.87, 0.84, 0.86, 0.83, 0.85]$

Model B accuracies on 8 runs: $[0.79, 0.81, 0.80, 0.82, 0.78, 0.80, 0.81, 0.79]$

```python
model_a = np.array([0.82, 0.85, 0.83, 0.87, 0.84, 0.86, 0.83, 0.85])
model_b = np.array([0.79, 0.81, 0.80, 0.82, 0.78, 0.80, 0.81, 0.79])

# Welch's t-test (doesn't assume equal variances)
t_stat, p_value = stats.ttest_ind(model_a, model_b, equal_var=False)

print(f"Model A mean: {model_a.mean():.4f}")
print(f"Model B mean: {model_b.mean():.4f}")
print(f"t-statistic: {t_stat:.4f}")
print(f"p-value: {p_value:.4f}")
print("Model A significantly better?", p_value < 0.05 and model_a.mean() > model_b.mean())
```

---

## 3.5 Paired t-Test

When measurements are paired (same test set, two models). More powerful than two-sample.

```python
# Same 10 test examples, evaluated by model A and B
model_a_scores = np.array([0.9, 0.7, 0.8, 0.85, 0.75, 0.9, 0.65, 0.8, 0.88, 0.72])
model_b_scores = np.array([0.85, 0.68, 0.77, 0.82, 0.72, 0.87, 0.62, 0.78, 0.85, 0.70])

t_stat, p_value = stats.ttest_rel(model_a_scores, model_b_scores)
print(f"Paired t-test: t={t_stat:.4f}, p={p_value:.4f}")

# McNemar's test for classification (better for paired binary outcomes)
from statsmodels.stats.contingency_tables import mcnemar
```

---

## 3.6 Chi-Square Test

### Chi-Square Goodness-of-Fit

Does the observed distribution match an expected one?

```python
# Observed class counts vs expected (uniform)
observed = np.array([30, 25, 45])   # predicted class distribution
expected = np.array([33.3, 33.3, 33.4])   # expected if balanced

chi2_stat, p_value = stats.chisquare(observed, expected)
print(f"Chi2={chi2_stat:.4f}, p={p_value:.4f}")
```

### Chi-Square Test of Independence

Are two categorical variables related?

**In ML:** Feature selection for categorical features. Is a feature independent of the target class?

```python
from scipy.stats import chi2_contingency

# Contingency table: feature vs target
# e.g., "Is email spam?" vs "Contains word 'free'?"
table = np.array([[40, 60],   # Not spam: 40 have 'free', 60 don't
                  [80, 20]])  # Spam: 80 have 'free', 20 don't

chi2, p, dof, expected = chi2_contingency(table)
print(f"Chi2={chi2:.4f}, p={p:.6f}")
print("Feature is informative?", p < 0.05)
```

---

## 3.7 ANOVA (Analysis of Variance)

Tests if means of 3+ groups are significantly different.

$$F = \frac{\text{Variance between groups}}{\text{Variance within groups}}$$

**In ML:** Comparing multiple models across multiple datasets. Feature selection for continuous features with categorical targets.

```python
# Comparing 3 models
model_x = np.array([0.82, 0.84, 0.83, 0.85, 0.81])
model_y = np.array([0.78, 0.80, 0.79, 0.77, 0.81])
model_z = np.array([0.85, 0.87, 0.86, 0.88, 0.84])

f_stat, p_value = stats.f_oneway(model_x, model_y, model_z)
print(f"F-statistic: {f_stat:.4f}, p={p_value:.4f}")

# Post-hoc: which pairs are different?
from scipy.stats import tukey_hsd
result = tukey_hsd(model_x, model_y, model_z)
print(result)
```

---

## 3.8 Wilcoxon Signed-Rank Test (Non-Parametric)

When you can't assume normality (small sample or non-normal data). Non-parametric alternative to paired t-test.

```python
from scipy.stats import wilcoxon

model_a = np.array([0.82, 0.85, 0.79, 0.87, 0.81])
model_b = np.array([0.80, 0.82, 0.78, 0.84, 0.79])

stat, p_value = wilcoxon(model_a, model_b)
print(f"Wilcoxon: stat={stat}, p={p_value:.4f}")
```

---

## 3.9 Multiple Testing Problem

When you run many tests simultaneously, false positives accumulate. If you run 100 tests at $\alpha=0.05$, you expect 5 false positives by chance!

### Bonferroni Correction

$$\alpha_{adjusted} = \frac{\alpha}{m}$$

Where $m$ is the number of tests. Conservative.

### Benjamini-Hochberg (FDR Control)

Controls the **False Discovery Rate** (proportion of false positives among all positives). Less conservative.

**In ML:** Hyperparameter sweeps, feature importance testing, and A/B testing with multiple variants all need multiple testing correction.

```python
from statsmodels.stats.multitest import multipletests

# 20 p-values from different feature tests
p_values = np.random.uniform(0, 1, 20)
p_values[0] = 0.001   # one truly significant feature

# Bonferroni correction
reject_bonf, p_bonf, _, _ = multipletests(p_values, alpha=0.05, method='bonferroni')

# Benjamini-Hochberg (FDR)
reject_bh, p_bh, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')

print("Bonferroni rejects:", reject_bonf.sum())
print("BH FDR rejects:", reject_bh.sum())
```

---

## 3.10 A/B Testing in ML Systems

A/B testing compares two versions of a model in production.

```python
def ab_test(n_a, conversions_a, n_b, conversions_b, alpha=0.05):
    """Two-proportion z-test for A/B testing."""
    p_a = conversions_a / n_a
    p_b = conversions_b / n_b
    p_pool = (conversions_a + conversions_b) / (n_a + n_b)

    se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
    z = (p_b - p_a) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    print(f"Control (A): {p_a:.4f} ({n_a} samples)")
    print(f"Treatment (B): {p_b:.4f} ({n_b} samples)")
    print(f"Relative lift: {(p_b - p_a)/p_a * 100:.1f}%")
    print(f"Z-stat: {z:.4f}, p-value: {p_value:.4f}")
    print(f"Significant? {p_value < alpha}")

ab_test(n_a=5000, conversions_a=250, n_b=5000, conversions_b=280)
```

---

## 3.11 Power Analysis (Sample Size Calculation)

How many samples do you need to detect a real effect?

```python
from statsmodels.stats.power import ttest_power, TTestIndPower

# How many samples to detect effect_size=0.5 with 80% power at alpha=0.05?
analysis = TTestIndPower()
n = analysis.solve_power(effect_size=0.5, power=0.8, alpha=0.05)
print(f"Required samples per group: {int(np.ceil(n))}")   # ~64

# Compute power given sample size
power = analysis.solve_power(effect_size=0.3, nobs1=100, alpha=0.05)
print(f"Power with n=100: {power:.4f}")
```

---

## Key Takeaways

- The p-value is the probability of seeing results as extreme as yours if $H_0$ is true. Small p = strong evidence against $H_0$.
- Use t-tests for comparing model performance, chi-square for categorical features, ANOVA for 3+ groups.
- Use paired tests when comparing models on the same test set -- more powerful and appropriate.
- Run power analysis before experiments to ensure you have enough samples to detect the effect you care about.
- Correct for multiple testing when running many comparisons to avoid false discoveries.
