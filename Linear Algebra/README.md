# Linear Algebra for Machine Learning and AI Engineers

A complete, friendly guide to linear algebra with a focus on practical ML and AI applications. Every concept includes numerical examples, intuitive analogies, Python code, and explicit connections to machine learning, deep learning, computer vision, and AI.

---

## Who Is This For?

This guide is for anyone learning or reviewing linear algebra in the context of machine learning and AI -- from beginners encountering these ideas for the first time, to practitioners who want to deepen their mathematical intuition.

---

## Chapters

| # | Chapter | Key Topics | ML Connections |
|---|---------|-----------|---------------|
| 1 | [Scalars, Vectors, Matrices, Tensors](Chapter_01_Scalars_Vectors_Matrices_Tensors.md) | Data types, shapes, notation | Datasets, neural net inputs, image tensors |
| 2 | [Matrix Operations](Chapter_02_Matrix_Operations.md) | Addition, matmul, transpose, broadcast, inverse | Forward pass, linear layers, gradient computation |
| 3 | [Special Matrices](Chapter_03_Special_Matrices.md) | Identity, diagonal, symmetric, orthogonal, PD | Covariance, QR, PCA, GAN stability |
| 4 | [Systems of Linear Equations](Chapter_04_Systems_of_Linear_Equations.md) | Gaussian elimination, RREF, normal equations | Linear regression, Bayesian inference |
| 5 | [Vector Spaces and Subspaces](Chapter_05_Vector_Spaces_and_Subspaces.md) | Column space, null space, span, basis, dimension | Latent spaces, feature spaces |
| 6 | [Linear Independence and Rank](Chapter_06_Linear_Independence_and_Rank.md) | Rank, independence, condition number, low-rank | LoRA, SVD, feature redundancy |
| 7 | [Norms and Distance Metrics](Chapter_07_Norms_and_Distance_Metrics.md) | L1, L2, Frobenius, spectral, cosine, Mahalanobis | Loss functions, regularization, embeddings |
| 8 | [Determinants](Chapter_08_Determinants.md) | Determinant, volume scaling, log-det, Jacobian | Invertibility, normalizing flows, GPs |
| 9 | [Eigenvalues and Eigenvectors](Chapter_09_Eigenvalues_and_Eigenvectors.md) | Eigendecomposition, power iteration, spectral theorem | PCA, PageRank, RNN gradients, eigenfaces |
| 10 | [Matrix Decompositions](Chapter_10_Matrix_Decompositions.md) | LU, Cholesky, QR, SVD, truncated SVD | Regression, GP inference, compression, LoRA |
| 11 | [Principal Component Analysis](Chapter_11_Principal_Component_Analysis.md) | PCA algorithm, variance explained, whitening | Dimensionality reduction, visualization, eigenfaces |
| 12 | [Projections and Least Squares](Chapter_12_Projections_and_Least_Squares.md) | Projection matrices, normal equations, Gram-Schmidt | Regression, attention mechanisms, QR |
| 13 | [Covariance Matrices and Multivariate Statistics](Chapter_13_Covariance_Matrices_and_Multivariate_Statistics.md) | Covariance, Gaussian distributions, Mahalanobis | Batch norm, GPs, VAEs, anomaly detection |
| 14 | [Linear Transformations](Chapter_14_Linear_Transformations.md) | Geometry of transforms, Jacobians, affine maps | CNN layers, data augmentation, backprop |

---

## Quick Reference: Linear Algebra in ML/AI

### Deep Learning

| LA Concept | Where It's Used |
|-----------|----------------|
| Matrix multiplication | Every forward pass through a linear/dense layer |
| Transpose | Computing $W^T$ in backpropagation |
| Eigenvalues | Understanding vanishing/exploding gradients in RNNs |
| SVD / Low-rank | LoRA fine-tuning, model compression |
| Spectral norm | GAN training stability (SNGAN) |
| Frobenius norm | L2 weight regularization / weight decay |
| Covariance matrix | Batch normalization, layer normalization |
| Jacobian | Backpropagation (chain rule for Jacobians) |
| Orthogonal matrices | Weight initialization (orthogonal init) |
| L1/L2 norms | Lasso/Ridge regularization |

### Computer Vision

| LA Concept | Where It's Used |
|-----------|----------------|
| Tensor (4D) | Batch of images: (N, C, H, W) |
| Convolution as matmul | CNN layers are Toeplitz matrix multiplications |
| SVD | Image compression, background subtraction (RPCA) |
| Affine/homogeneous transforms | Data augmentation (rotation, flip, crop) |
| PCA / Eigenfaces | Face recognition, feature compression |
| Covariance matrix | Feature statistics in style transfer (Gram matrix) |
| Spectral norm | StyleGAN, discriminator regularization |

### Natural Language Processing

| LA Concept | Where It's Used |
|-----------|----------------|
| Matrix multiplication | Token embedding lookup, linear projections |
| SVD | Latent Semantic Analysis (LSA), GloVe embeddings |
| Dot product / cosine similarity | Attention scores, semantic similarity |
| Low-rank decomposition | LoRA for LLM fine-tuning |
| Eigenvalues | Word2Vec PMI matrix factorization |

### Reinforcement Learning

| LA Concept | Where It's Used |
|-----------|----------------|
| Matrix operations | Value function approximation |
| Eigenvalues (Fisher matrix) | Natural policy gradient |
| Covariance matrix | Exploration strategies, trust region methods |
| SVD | State representation learning |

---

## Recommended Study Order

**For beginners:**
Chapters 1 -> 2 -> 3 -> 7 -> 9 -> 11

**For practitioners:**
Chapters 6 -> 9 -> 10 -> 11 -> 12 -> 13

**For deep learning:**
Chapters 2 -> 6 -> 7 -> 9 -> 10 -> 14

---

## Python Libraries Used

```python
import numpy as np                  # Core array operations
import scipy.linalg as la           # Advanced linear algebra
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
import torch                        # Deep learning tensors
import matplotlib.pyplot as plt     # Visualization
```

---

## Key Formulas Quick Reference

| Operation | Formula | Code |
|-----------|---------|------|
| Dot product | $\mathbf{a}^T\mathbf{b}$ | `a @ b` |
| Matrix multiply | $AB$ | `A @ B` |
| Transpose | $A^T$ | `A.T` |
| Inverse | $A^{-1}$ | `np.linalg.inv(A)` |
| Solve $Ax=b$ | $x = A^{-1}b$ | `np.linalg.solve(A, b)` |
| Eigendecomp | $A = Q\Lambda Q^{-1}$ | `np.linalg.eig(A)` |
| SVD | $A = U\Sigma V^T$ | `np.linalg.svd(A)` |
| Cholesky | $A = LL^T$ | `np.linalg.cholesky(A)` |
| QR | $A = QR$ | `np.linalg.qr(A)` |
| Rank | $\text{rank}(A)$ | `np.linalg.matrix_rank(A)` |
| Norm (L2) | $\|A\|$ | `np.linalg.norm(A)` |
| Determinant | $\det(A)$ | `np.linalg.det(A)` |
| Trace | $\text{tr}(A)$ | `np.trace(A)` |
| Log-det | $\log\det(A)$ | `np.linalg.slogdet(A)` |
| PCA | Top eigenvectors of $\Sigma$ | `sklearn.decomposition.PCA` |

---

Happy learning! Linear algebra is the foundation -- once you truly understand it, the math behind every ML paper becomes much more accessible.
