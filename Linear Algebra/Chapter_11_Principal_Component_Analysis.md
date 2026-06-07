# Chapter 11: Principal Component Analysis (PCA)

PCA is the most widely used dimensionality reduction technique in ML. It brings together everything we've learned: covariance matrices, eigendecomposition, SVD, and projections. This chapter gives you a complete, deep understanding of how it works and where to use it.

---

## 11.1 The Problem: High-Dimensional Data

Real ML datasets are often very high-dimensional:
- A 256x256 RGB image has 196,608 dimensions
- A 512-dimensional word embedding
- A dataset with 1000 features and only 500 samples

High dimensions cause problems:
- **Curse of dimensionality:** Distances become meaningless in high dimensions
- **Redundancy:** Many features are correlated (and thus redundant)
- **Computational cost:** Training is slow with many features
- **Visualization:** Can't plot beyond 3D

PCA finds the **low-dimensional structure** in high-dimensional data.

### Analogy: Photographing a 3D Object

Imagine a 3D structure (say, a flat pancake tilted in space). You can capture most of its structure with a 2D photo taken from the right angle. PCA finds that "right angle" -- the perspective that preserves the most information.

---

## 11.2 The Core Idea

PCA finds new coordinates (principal components) such that:
1. The first component captures the **most variance**
2. The second component captures the **next most variance**, perpendicular to the first
3. And so on...

These components are ordered by how much they "explain" the data.

### Variance = Information

Variance in a direction tells you how spread out the data is there. High variance = lots of information. Low variance = data is essentially constant in that direction (not informative).

---

## 11.3 Step-by-Step Algorithm

### Step 1: Center the Data

$$X_{centered} = X - \bar{\mathbf{x}}$$

Where $\bar{\mathbf{x}} = \frac{1}{n} \sum_{i=1}^n \mathbf{x}_i$ is the column-wise mean.

### Step 2: Compute Covariance Matrix

$$\Sigma = \frac{1}{n-1} X_{centered}^T X_{centered}$$

Shape of $\Sigma$: $(d, d)$ where $d$ is number of features.

### Step 3: Eigendecompose the Covariance Matrix

$$\Sigma = Q \Lambda Q^T$$

Sort eigenvalues in descending order: $\lambda_1 \geq \lambda_2 \geq \ldots \geq \lambda_d$.

The eigenvectors (columns of $Q$) are the **principal components**.

### Step 4: Project the Data

Keep top $k$ eigenvectors $Q_k$ (shape $d \times k$):

$$Z = X_{centered} \cdot Q_k$$

$Z$ has shape $(n, k)$. You've reduced from $d$ to $k$ dimensions!

---

## 11.4 Complete Numerical Example

Suppose we have 5 data points with 2 features (so we can visualize it):

$$X = \begin{bmatrix} 2.5 & 2.4 \\ 0.5 & 0.7 \\ 2.2 & 2.9 \\ 1.9 & 2.2 \\ 3.1 & 3.0 \end{bmatrix}$$

**Step 1: Center**

$$\bar{\mathbf{x}} = [2.04, 2.24]$$

$$X_c = X - \bar{\mathbf{x}} = \begin{bmatrix} 0.46 & 0.16 \\ -1.54 & -1.54 \\ 0.16 & 0.66 \\ -0.14 & -0.04 \\ 1.06 & 0.76 \end{bmatrix}$$

**Step 2: Covariance Matrix**

$$\Sigma = \frac{1}{4} X_c^T X_c = \begin{bmatrix} 0.616 & 0.615 \\ 0.615 & 0.716 \end{bmatrix}$$

**Step 3: Eigendecompose**

Eigenvalues: $\lambda_1 = 1.284, \lambda_2 = 0.049$

Eigenvectors: $\mathbf{q}_1 = [0.677, 0.735], \mathbf{q}_2 = [-0.735, 0.677]$

**Step 4: Project to 1D**

$$Z = X_c \cdot \mathbf{q}_1 = \begin{bmatrix} 0.828 \\ -2.178 \\ 1.770 \\ -0.125 \\ 1.278 \end{bmatrix}$$

We reduced from 2D to 1D while preserving most variance!

```python
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Data
X = np.array([[2.5, 2.4], [0.5, 0.7], [2.2, 2.9],
              [1.9, 2.2], [3.1, 3.0]])

# Step 1: Center
X_c = X - X.mean(axis=0)

# Step 2: Covariance matrix
Sigma = X_c.T @ X_c / (len(X) - 1)
print("Covariance matrix:\n", Sigma)

# Step 3: Eigendecompose
eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
# Sort descending
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print("Eigenvalues:", eigenvalues)
print("Eigenvectors:\n", eigenvectors)

# Step 4: Project to 1D
k = 1
Q_k = eigenvectors[:, :k]
Z = X_c @ Q_k
print("Projected data:", Z.flatten())
```

---

## 11.5 Variance Explained

The fraction of total variance explained by the $i$-th component:

$$\text{explained ratio}_i = \frac{\lambda_i}{\sum_j \lambda_j}$$

The cumulative explained variance tells you how many components you need:

```python
np.random.seed(42)
X = np.random.randn(200, 20)

# Add some structure (make first few dims important)
X[:, :3] *= 5
X[:, 3:6] *= 2

X_c = X - X.mean(axis=0)
Sigma = X_c.T @ X_c / (len(X) - 1)
eigenvalues, _ = np.linalg.eigh(Sigma)
eigenvalues = eigenvalues[::-1]   # descending

explained_ratio = eigenvalues / eigenvalues.sum()
cumulative = np.cumsum(explained_ratio)

print("Variance explained by top 3:", cumulative[2])   # ~0.85
print("Variance explained by top 6:", cumulative[5])   # ~0.95

# How many components for 95% variance?
n_components_95 = np.argmax(cumulative >= 0.95) + 1
print(f"Need {n_components_95} components for 95% variance")
```

---

## 11.6 PCA via SVD (Preferred Method)

Instead of computing $\Sigma = X_c^T X_c$ explicitly, use SVD on $X_c$ directly. This is more numerically stable:

$$X_c = U S V^T$$

- The right singular vectors $V$ are the principal components (same as eigenvectors of $\Sigma$)
- The singular values: $\sigma_i = \sqrt{(n-1)\lambda_i}$

```python
X_c = X - X.mean(axis=0)

# SVD approach (more numerically stable)
U, s, Vt = np.linalg.svd(X_c, full_matrices=False)

# Principal components
components = Vt   # rows are PCs

# Variance explained
variance = s**2 / (len(X) - 1)
explained_ratio = variance / variance.sum()

# Project data
k = 5
Z = X_c @ Vt[:k].T   # shape (n_samples, k)
print("Projected data shape:", Z.shape)
```

---

## 11.7 PCA with scikit-learn

```python
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

# Full PCA
pca = PCA(n_components=10, random_state=42)
X_transformed = pca.fit_transform(X)

print("Components shape:", pca.components_.shape)     # (10, 20)
print("Explained variance:", pca.explained_variance_ratio_[:5])
print("Singular values:", pca.singular_values_[:5])

# Reconstruct (inverse transform)
X_reconstructed = pca.inverse_transform(X_transformed)
reconstruction_error = np.linalg.norm(X - X_reconstructed, 'fro')
print("Reconstruction error:", reconstruction_error)

# For very large data: Truncated SVD (randomized, no centering)
# Used in sparse data (text TF-IDF matrices)
svd = TruncatedSVD(n_components=10, random_state=42)
X_svd = svd.fit_transform(X)
```

---

## 11.8 PCA in Machine Learning Applications

### 1. Visualization (t-SNE prep)

High-dimensional embeddings (e.g., 768-dim BERT embeddings) are often first reduced to 50 dims with PCA, then to 2D with t-SNE:

```python
from sklearn.manifold import TSNE

# BERT embeddings: shape (n_docs, 768)
# Step 1: Reduce to 50 dims with PCA (fast)
pca_50 = PCA(n_components=50, random_state=42)
embeddings_50 = pca_50.fit_transform(bert_embeddings)

# Step 2: t-SNE to 2D (slow but better for visualization)
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
embeddings_2d = tsne.fit_transform(embeddings_50)
```

### 2. Noise Reduction / Preprocessing

```python
# Denoise by keeping only top components
pca = PCA(n_components=0.95)   # keep 95% of variance
X_denoised = pca.inverse_transform(pca.fit_transform(X_noisy))
```

### 3. Feature Engineering

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# PCA as a preprocessing step
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=50)),
    ('classifier', LogisticRegression())
])
pipeline.fit(X_train, y_train)
```

### 4. Eigenfaces (Computer Vision)

```python
from sklearn.datasets import fetch_olivetti_faces

faces = fetch_olivetti_faces()
X_faces = faces.data   # shape (400, 4096) -- 400 faces, 64x64 pixels

pca = PCA(n_components=150, whiten=True)
X_faces_pca = pca.fit_transform(X_faces)

# Eigenfaces -- the principal component images
eigenfaces = pca.components_.reshape((150, 64, 64))
print("Eigenface shape:", eigenfaces[0].shape)   # (64, 64)

# Reconstruct a face
face_reconstructed = pca.inverse_transform(X_faces_pca[[0]])
print("Reconstruction shape:", face_reconstructed.shape)   # (1, 4096)
```

### 5. Whitening

**PCA whitening** transforms data so that components have unit variance and zero covariance -- like making each feature equally important:

$$Z_{whitened} = \Lambda^{-1/2} Q^T X_{centered}$$

```python
pca = PCA(whiten=True)   # sklearn supports whitening directly
X_whitened = pca.fit_transform(X)
print("Covariance of whitened data:", np.cov(X_whitened.T)[:3, :3])
# Approximately identity matrix!
```

**In Computer Vision:** Whitening is used in preprocessing for image recognition. ZCA whitening is used in augmentation pipelines (e.g., CIFAR-10 training).

**In GANs:** Spectral normalization and whitening help stabilize discriminator training.

---

## 11.9 Limitations of PCA

| Limitation | Issue | Alternative |
|-----------|-------|-------------|
| Linear only | Can't capture non-linear structure | Kernel PCA, t-SNE, UMAP |
| Sensitive to scale | Large-value features dominate | Always StandardScale first! |
| Assumes Gaussian | Works best with Gaussian-like data | ICA for non-Gaussian sources |
| Outlier-sensitive | Outliers can skew components | Robust PCA |
| Unsupervised | Ignores class labels | LDA (Linear Discriminant Analysis) |

```python
# Always scale before PCA!
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)   # mean=0, std=1 per feature

pca = PCA(n_components=10)
X_pca = pca.fit_transform(X_scaled)
```

---

## 11.10 Incremental PCA (For Large Datasets)

When data doesn't fit in memory, use Incremental PCA:

```python
from sklearn.decomposition import IncrementalPCA

ipca = IncrementalPCA(n_components=50, batch_size=200)

for batch in np.array_split(X_large, 50):   # Process 50 batches
    ipca.partial_fit(batch)

X_reduced = ipca.transform(X_large)
```

---

## 11.11 Kernel PCA (Non-Linear Extension)

When data has non-linear structure (e.g., a spiral), regular PCA fails. Kernel PCA implicitly maps data to a high-dimensional space where it IS linearly separable, then applies PCA there:

```python
from sklearn.decomposition import KernelPCA

kpca = KernelPCA(n_components=2, kernel='rbf', gamma=0.1)
X_kpca = kpca.fit_transform(X_nonlinear)
```

---

## 11.12 Summary: When to Use PCA

Use PCA when:
- You have correlated features and want to remove redundancy
- Training is too slow and you want to reduce input size
- You want to visualize high-dimensional data
- You want to denoise data by discarding low-variance components
- You need uncorrelated features as input to another algorithm

Don't use PCA when:
- Your features are already uncorrelated
- The relationship between features and target is non-linear (consider kernel methods)
- Interpretability matters (PCA components are linear combos, hard to interpret)

---

## Key Takeaways

- PCA finds the directions of maximum variance in your data.
- These directions are the eigenvectors of the covariance matrix (or equivalently, the right singular vectors of the centered data matrix).
- Eigenvalues tell you how much variance each component captures.
- Always center (and usually scale) your data before applying PCA.
- SVD is the numerically preferred way to compute PCA.
- PCA is used everywhere: image compression, text analysis, preprocessing, visualization, and feature extraction.
