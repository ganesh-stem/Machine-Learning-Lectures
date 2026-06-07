# Chapter 6: Regression Analysis

Regression is the backbone of supervised learning. Understanding the statistical foundations -- assumptions, diagnostics, and extensions -- will make you a much better ML practitioner.

---

## 6.1 Simple Linear Regression

Model: $y = \beta_0 + \beta_1 x + \epsilon$, where $\epsilon \sim \mathcal{N}(0, \sigma^2)$.

**OLS (Ordinary Least Squares) Estimators:**

$$\hat{\beta}_1 = \frac{\sum(x_i - \bar{x})(y_i - \bar{y})}{\sum(x_i - \bar{x})^2} = \frac{\text{Cov}(X,Y)}{\text{Var}(X)}$$

$$\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$

**Numerical Example:**

| $x$ (hours studied) | $y$ (score) |
|--------------------|------------|
| 2 | 50 |
| 4 | 65 |
| 6 | 75 |
| 8 | 85 |
| 10 | 90 |

$\bar{x} = 6, \bar{y} = 73$

$\hat{\beta}_1 = \frac{(2-6)(50-73)+(4-6)(65-73)+(6-6)(75-73)+(8-6)(85-73)+(10-6)(90-73)}{(2-6)^2+(4-6)^2+0+(8-6)^2+(10-6)^2}$

$= \frac{(-4)(-23)+(-2)(-8)+(0)(2)+(2)(12)+(4)(17)}{16+4+0+4+16} = \frac{92+16+0+24+68}{40} = \frac{200}{40} = 5.0$

$\hat{\beta}_0 = 73 - 5.0 \times 6 = 43$

Model: $\hat{y} = 43 + 5x$

```python
import numpy as np
from scipy import stats

x = np.array([2, 4, 6, 8, 10])
y = np.array([50, 65, 75, 85, 90])

slope, intercept, r, p, se = stats.linregress(x, y)
print(f"Intercept: {intercept:.2f}")  # 43
print(f"Slope: {slope:.2f}")          # 5.0
print(f"R²: {r**2:.4f}")             # coefficient of determination
print(f"p-value: {p:.4f}")           # significance of slope
```

---

## 6.2 Multiple Linear Regression

$$\mathbf{y} = X\mathbf{\beta} + \mathbf{\epsilon}, \quad \mathbf{\epsilon} \sim \mathcal{N}(0, \sigma^2 I)$$

OLS solution: $\hat{\mathbf{\beta}} = (X^TX)^{-1}X^T\mathbf{y}$

```python
from sklearn.linear_model import LinearRegression
import pandas as pd

np.random.seed(42)
n = 100
X = np.column_stack([
    np.random.randn(n),             # feature 1
    np.random.randn(n),             # feature 2
    np.random.randn(n) * 2         # feature 3
])
true_betas = [2.0, -1.5, 0.8]
y = X @ true_betas + 0.5 * np.random.randn(n)

model = LinearRegression()
model.fit(X, y)
print("Coefficients:", model.coef_)    # ~[2, -1.5, 0.8]
print("Intercept:", model.intercept_)   # ~0
print("R² score:", model.score(X, y))
```

---

## 6.3 Assumptions of Linear Regression (GAUSS-MARKOV)

The OLS estimator is BLUE (Best Linear Unbiased Estimator) when:

1. **Linearity:** $E[y|X] = X\beta$ (relationship is linear)
2. **No multicollinearity:** Columns of $X$ are linearly independent
3. **Exogeneity:** $E[\epsilon|X] = 0$ (errors uncorrelated with features)
4. **Homoscedasticity:** $Var(\epsilon|X) = \sigma^2$ (constant error variance)
5. **No autocorrelation:** $Cov(\epsilon_i, \epsilon_j) = 0$ for $i \neq j$
6. **Normality** (for inference): $\epsilon \sim \mathcal{N}(0, \sigma^2)$

### Diagnosing Violations

```python
from sklearn.linear_model import LinearRegression
from scipy.stats import shapiro, bartlett

model = LinearRegression().fit(X, y)
y_pred = model.predict(X)
residuals = y - y_pred

# 1. Check normality of residuals (Shapiro-Wilk test)
stat, p = shapiro(residuals)
print(f"Shapiro-Wilk: p={p:.4f} ({'normal' if p > 0.05 else 'NOT normal'})")

# 2. Check homoscedasticity
# Plot residuals vs fitted - should have no pattern
# If fan-shaped: heteroscedasticity

# 3. Check multicollinearity (VIF)
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd

vif_data = pd.DataFrame()
vif_data["Feature"] = [f"X{i}" for i in range(X.shape[1])]
vif_data["VIF"] = [variance_inflation_factor(X, i) for i in range(X.shape[1])]
print(vif_data)
# VIF > 10 indicates problematic multicollinearity
```

---

## 6.4 Coefficient of Determination ($R^2$)

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

- $R^2 = 1$: perfect fit
- $R^2 = 0$: model no better than predicting the mean
- $R^2$ can be negative for very bad models

**Adjusted $R^2$** penalizes for adding irrelevant features:

$$\bar{R}^2 = 1 - (1-R^2)\frac{n-1}{n-p-1}$$

```python
from sklearn.metrics import r2_score

y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
print(f"R² = {r2:.4f}")

# Adjusted R²
n, p = len(y), X.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print(f"Adjusted R² = {adj_r2:.4f}")
```

---

## 6.5 Regularized Regression

### Ridge Regression (L2)

$$\hat{\beta}_{ridge} = \arg\min_\beta \|y - X\beta\|^2 + \lambda\|\beta\|^2 = (X^TX + \lambda I)^{-1}X^Ty$$

- Shrinks coefficients toward zero
- All features kept (no sparsity)
- Good when many features are relevant

### Lasso Regression (L1)

$$\hat{\beta}_{lasso} = \arg\min_\beta \|y - X\beta\|^2 + \lambda\|\beta\|_1$$

- Shrinks some coefficients to **exactly** zero (feature selection!)
- Good when only a few features are truly relevant

### Elastic Net

$$\hat{\beta} = \arg\min_\beta \|y - X\beta\|^2 + \lambda_1\|\beta\|_1 + \lambda_2\|\beta\|^2$$

Combines Lasso and Ridge. Best of both worlds.

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import cross_val_score

X_multi = np.random.randn(200, 50)  # 200 samples, 50 features (many irrelevant)
true_betas = np.zeros(50)
true_betas[:5] = [3, -2, 1.5, -1, 2]  # only 5 relevant features
y_sparse = X_multi @ true_betas + np.random.randn(200)

# Compare models
for Model, name, alpha in [(Ridge, 'Ridge', 1.0), (Lasso, 'Lasso', 0.1), (ElasticNet, 'ElasticNet', 0.1)]:
    m = Model(alpha=alpha)
    scores = cross_val_score(m, X_multi, y_sparse, cv=5, scoring='r2')
    m.fit(X_multi, y_sparse)
    n_nonzero = np.sum(np.abs(m.coef_) > 0.01)
    print(f"{name}: R²={scores.mean():.3f}, non-zero coefs={n_nonzero}")

# Choosing lambda via cross-validation
from sklearn.linear_model import RidgeCV, LassoCV
ridge_cv = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0], cv=5)
ridge_cv.fit(X_multi, y_sparse)
print(f"Best Ridge alpha: {ridge_cv.alpha_}")
```

---

## 6.6 Logistic Regression

For binary classification. Models $P(y=1|x)$ using the sigmoid function:

$$P(y=1|x) = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$

The log-odds (logit) is linear: $\log\frac{P(y=1|x)}{P(y=0|x)} = \mathbf{w}^T\mathbf{x} + b$

Trained with binary cross-entropy (= negative log-likelihood):

$$\mathcal{L} = -\sum_i [y_i \log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)]$$

```python
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(C=1.0, max_iter=1000)   # C = 1/lambda (inverse regularization)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred))
print(f"AUC-ROC: {roc_auc_score(y_test, y_proba):.4f}")

# Coefficients interpretation: odds ratio = exp(coef)
print("Odds ratios:", np.exp(model.coef_[0]))
```

---

## 6.7 Polynomial Regression

Extend linear regression with polynomial features:

$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \ldots + \beta_d x^d$$

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

# Non-linear data
x = np.linspace(0, 5, 100)
y_true = x**2 - 3*x + 2 + np.random.randn(100) * 0.5

pipe = Pipeline([
    ('poly', PolynomialFeatures(degree=2)),
    ('linear', LinearRegression())
])

x_reshaped = x.reshape(-1, 1)
pipe.fit(x_reshaped, y_true)
print("R² (degree 2):", pipe.score(x_reshaped, y_true))

# High degree = overfitting!
for degree in [1, 2, 5, 10]:
    p = Pipeline([('poly', PolynomialFeatures(degree)), ('lr', LinearRegression())])
    scores = cross_val_score(p, x_reshaped, y_true, cv=5)
    print(f"Degree {degree}: CV R² = {scores.mean():.3f} ± {scores.std():.3f}")
```

---

## 6.8 Regression Metrics

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

y_true = np.array([3.0, -0.5, 2.0, 7.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0])

mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")    # same units as y
print(f"MAE: {mae:.4f}")      # robust to outliers
print(f"R²: {r2:.4f}")
print(f"MAPE: {mape:.1f}%")   # percentage error
```

| Metric | Formula | Robust to Outliers | Units |
|--------|---------|-------------------|-------|
| MSE | $\frac{1}{n}\sum(y-\hat{y})^2$ | No | Squared |
| RMSE | $\sqrt{MSE}$ | No | Same as y |
| MAE | $\frac{1}{n}\sum|y-\hat{y}|$ | Yes | Same as y |
| MAPE | $\frac{1}{n}\sum|\frac{y-\hat{y}}{y}|\times 100$ | No | Percentage |
| R² | $1 - SS_{res}/SS_{tot}$ | No | Unitless |

---

## Key Takeaways

- OLS minimizes the sum of squared residuals. The normal equations give the closed-form solution.
- Ridge (L2) shrinks coefficients; Lasso (L1) also zeroes out irrelevant ones.
- Always check regression assumptions: normality of residuals, homoscedasticity, no multicollinearity.
- Logistic regression is linear regression adapted for classification via the sigmoid function.
- Choose metrics carefully: use MAE when outliers are present; use RMSE when large errors are especially bad.
