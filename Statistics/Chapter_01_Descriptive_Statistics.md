# Chapter 1: Descriptive Statistics

Descriptive statistics summarize and describe data. Before you train any model, you need to understand your data. This chapter covers the essential tools for that understanding.

---

## 1.1 Types of Data

| Type | Description | Examples |
|------|-------------|---------|
| **Nominal** | Categories with no order | Gender, color, country |
| **Ordinal** | Categories with order | Rating (1-5), education level |
| **Interval** | Ordered, equal spacing, no true zero | Temperature (Celsius), year |
| **Ratio** | Ordered, equal spacing, true zero | Height, salary, age |

**In ML:** Knowing your data type determines how to encode it (one-hot for nominal, label encoding for ordinal) and what statistics are meaningful.

---

## 1.2 Measures of Central Tendency

### Mean (Average)

$$\bar{x} = \frac{1}{n} \sum_{i=1}^n x_i$$

Sensitive to outliers. The "balance point" of the data.

### Median

The middle value when sorted. For even $n$, average the two middle values. Robust to outliers.

### Mode

The most frequently occurring value. Can have multiple modes. Useful for categorical data.

### Numerical Example

Data: $[2, 4, 4, 4, 5, 5, 7, 9]$

- Mean: $(2+4+4+4+5+5+7+9)/8 = 40/8 = 5.0$
- Median: $(4+5)/2 = 4.5$ (middle two values)
- Mode: $4$ (appears 3 times)

```python
import numpy as np
from scipy import stats

data = np.array([2, 4, 4, 4, 5, 5, 7, 9])

print("Mean:", np.mean(data))           # 5.0
print("Median:", np.median(data))       # 4.5
print("Mode:", stats.mode(data).mode[0]) # 4

# Trimmed mean (robust to outliers)
print("Trimmed mean (10%):", stats.trim_mean(data, 0.1))
```

### When to Use Which

- **Mean:** Normal data, no extreme outliers. Used in MSE loss.
- **Median:** Skewed data, outliers present. Used in MAE loss.
- **Mode:** Categorical data, finding most common class.

---

## 1.3 Measures of Spread (Dispersion)

### Range

$$\text{range} = x_{max} - x_{min}$$

Simple but very sensitive to outliers.

### Variance

$$s^2 = \frac{1}{n-1} \sum_{i=1}^n (x_i - \bar{x})^2$$

We use $n-1$ (Bessel's correction) to get an unbiased estimate from a sample. For the full population use $n$.

### Standard Deviation

$$s = \sqrt{s^2}$$

Same units as the data. Measures typical distance from the mean.

### Numerical Example

Data: $[2, 4, 4, 4, 5, 5, 7, 9]$, Mean = 5.0

$$s^2 = \frac{(2-5)^2+(4-5)^2+(4-5)^2+(4-5)^2+(5-5)^2+(5-5)^2+(7-5)^2+(9-5)^2}{7}$$
$$= \frac{9+1+1+1+0+0+4+16}{7} = \frac{32}{7} \approx 4.57$$

$$s = \sqrt{4.57} \approx 2.14$$

```python
data = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)

print("Variance (sample):", np.var(data, ddof=1))       # 4.571
print("Std dev (sample):", np.std(data, ddof=1))        # 2.138
print("Variance (population):", np.var(data, ddof=0))   # 4.0
print("Range:", np.ptp(data))                            # 7
```

### Interquartile Range (IQR)

$$\text{IQR} = Q_3 - Q_1$$

Robust to outliers. Used in box plots and outlier detection.

```python
Q1 = np.percentile(data, 25)
Q3 = np.percentile(data, 75)
IQR = Q3 - Q1

# Outlier detection (Tukey's fences)
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = data[(data < lower) | (data > upper)]
print(f"Q1={Q1}, Q3={Q3}, IQR={IQR}")
print("Outliers:", outliers)
```

---

## 1.4 Shape of Distribution

### Skewness

Measures asymmetry.

$$\text{skewness} = \frac{1}{n} \sum \left(\frac{x_i - \bar{x}}{s}\right)^3$$

- Positive skew: long right tail (mean > median). Income distributions.
- Negative skew: long left tail (mean < median).
- Zero skew: symmetric (e.g., normal distribution).

### Kurtosis

Measures heaviness of tails relative to a normal distribution.

- High kurtosis: heavy tails, more extreme values (leptokurtic)
- Low kurtosis: light tails (platykurtic)
- Normal: kurtosis = 3 (excess kurtosis = 0)

```python
data_skewed = np.concatenate([np.random.exponential(2, 1000)])

print("Skewness:", stats.skew(data_skewed))        # positive
print("Kurtosis:", stats.kurtosis(data_skewed))    # excess kurtosis
```

**In ML:** Highly skewed features may hurt linear models. Log-transform ($\log(x+1)$) often helps normalize skewed data before training.

---

## 1.5 Five-Number Summary and Box Plots

The **five-number summary**: Min, Q1, Median, Q3, Max.

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)
data = np.random.randn(100) * 10 + 50   # Normal around 50

print("Min:", np.min(data))
print("Q1:", np.percentile(data, 25))
print("Median:", np.median(data))
print("Q3:", np.percentile(data, 75))
print("Max:", np.max(data))

# Describe in one call
print(stats.describe(data))
```

---

## 1.6 Covariance and Correlation (Preview)

For two variables $X$ and $Y$:

$$\text{Cov}(X,Y) = \frac{1}{n-1}\sum(x_i - \bar{x})(y_i - \bar{y})$$

$$\text{Corr}(X,Y) = r = \frac{\text{Cov}(X,Y)}{s_X s_Y} \in [-1, 1]$$

**In ML:** Correlation guides feature selection. Correlated features are redundant (multicollinearity in regression). Heatmaps of correlation matrices are one of the first EDA steps.

```python
np.random.seed(42)
X = np.random.randn(100)
Y = 0.8 * X + 0.6 * np.random.randn(100)   # correlated

corr_matrix = np.corrcoef(X, Y)
print("Correlation:", corr_matrix[0, 1])   # ~0.8

# Full correlation matrix for a dataset
import pandas as pd
df = pd.DataFrame({'X': X, 'Y': Y, 'Z': np.random.randn(100)})
print(df.corr())
```

---

## 1.7 Standardization and Normalization

### Z-score Standardization

$$z_i = \frac{x_i - \bar{x}}{s}$$

Mean = 0, Std = 1. Required by many ML algorithms (SVM, PCA, KNN, neural networks).

### Min-Max Normalization

$$x_i' = \frac{x_i - x_{min}}{x_{max} - x_{min}} \in [0, 1]$$

Scales to a fixed range. Sensitive to outliers.

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

X = np.array([[1, 100], [2, 200], [3, 300], [4, 400]], dtype=float)

# Z-score
scaler = StandardScaler()
X_std = scaler.fit_transform(X)
print("Z-scored:\n", X_std)
print("Mean:", X_std.mean(axis=0))   # ~[0, 0]
print("Std:", X_std.std(axis=0))     # ~[1, 1]

# Min-Max
mm_scaler = MinMaxScaler()
X_mm = mm_scaler.fit_transform(X)
print("Min-Max scaled:\n", X_mm)    # all in [0,1]
```

**In ML:**
- Always standardize before PCA, SVM, KNN, neural networks
- Tree-based models (RF, XGBoost) don't need scaling
- Standardize on training set, apply same params to test set

---

## 1.8 Exploratory Data Analysis (EDA)

```python
import pandas as pd
import seaborn as sns

# Load data
df = pd.read_csv('data.csv')

# Quick summary
print(df.shape)              # rows, columns
print(df.dtypes)             # data types
print(df.describe())         # count, mean, std, min, percentiles, max
print(df.isnull().sum())     # missing values per column

# Distribution of a feature
print(df['age'].value_counts())
print(df['salary'].skew())
print(df['salary'].kurtosis())

# Correlation heatmap
corr = df.corr()
# sns.heatmap(corr, annot=True, cmap='coolwarm')

# Outlier detection via IQR
def detect_outliers_iqr(series):
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    return ((series < Q1 - 1.5*IQR) | (series > Q3 + 1.5*IQR)).sum()

print("Outliers:", df.apply(detect_outliers_iqr))
```

---

## Key Takeaways

- Mean is sensitive to outliers; median is robust.
- Variance/std dev measure spread. IQR is the robust alternative.
- Skewness and kurtosis describe the shape of distributions.
- Always run EDA before training: check distributions, outliers, missing values, and correlations.
- Standardize features before algorithms that use distances or gradients (neural nets, SVM, KNN, PCA).
