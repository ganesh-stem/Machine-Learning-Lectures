# Chapter 1: Scalars, Vectors, Matrices, and Tensors

Welcome to linear algebra! This is the language of machine learning. Almost everything in ML, from neural networks to dimensionality reduction, is built on the concepts in this chapter. Let's start from the very beginning.

---

## 1.1 Scalars

A **scalar** is just a single number. That's it.

- Temperature: 36.6
- Learning rate: 0.001
- Loss value: 2.47

We usually write scalars in italics: $x$, $\alpha$, $\lambda$.

**In ML:** Scalars show up as hyperparameters (learning rate, regularization strength), loss values, and individual pixel intensities.

```python
x = 5.0          # a scalar
alpha = 0.01     # learning rate scalar
```

---

## 1.2 Vectors

A **vector** is an ordered list of numbers. Think of it as a point in space, or a direction with magnitude.

$$\mathbf{v} = \begin{bmatrix} 3 \\ 1 \\ 4 \end{bmatrix}$$

This is a **column vector** with 3 elements (lives in 3D space).

A **row vector** is written horizontally:
$$\mathbf{v}^T = \begin{bmatrix} 3 & 1 & 4 \end{bmatrix}$$

### Analogy: Vectors as Directions

Imagine you are giving someone directions: "Walk 3 blocks east, 1 block north, go up 4 floors." That instruction is a vector [3, 1, 4]. Each number tells you how far to move in one particular direction.

### Numerical Example

A house described by features:
$$\text{house} = \begin{bmatrix} 1500 \\ 3 \\ 2 \\ 10 \end{bmatrix}$$

Where the features are: [square footage, bedrooms, bathrooms, years old].

Each data point in your dataset is a vector!

```python
import numpy as np

house = np.array([1500, 3, 2, 10])   # shape: (4,)
print(house.shape)                    # (4,)

# Column vector explicitly
house_col = house.reshape(-1, 1)      # shape: (4, 1)
```

### Vector Indexing

We index vectors starting from 1 in math notation: $v_1, v_2, \ldots, v_n$. In Python we start from 0.

$$\mathbf{v} = \begin{bmatrix} v_1 \\ v_2 \\ v_3 \end{bmatrix}$$

---

## 1.3 Matrices

A **matrix** is a 2D array of numbers arranged in rows and columns.

$$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix}$$

This is a **3x3 matrix** (3 rows, 3 columns). We say it has shape (3, 3).

We write matrices with capital bold letters: $\mathbf{A}$, $\mathbf{W}$, $\mathbf{X}$.

### Element Notation

$A_{ij}$ refers to the element in row $i$, column $j$.

For the matrix above:
- $A_{11} = 1$ (row 1, col 1)
- $A_{23} = 6$ (row 2, col 3)
- $A_{32} = 8$ (row 3, col 2)

### Analogy: Matrix as a Spreadsheet

A matrix is like a spreadsheet. Each row is a record (a data point), each column is a feature. Your entire training dataset is a matrix!

### Numerical Example: Dataset as a Matrix

Suppose you have 4 houses with 3 features each (size, rooms, price):

$$X = \begin{bmatrix} 1200 & 3 & 250000 \\ 1500 & 4 & 310000 \\ 900 & 2 & 180000 \\ 2100 & 5 & 450000 \end{bmatrix}$$

Shape: (4, 3) meaning 4 samples, 3 features. This is the standard convention in ML!

```python
import numpy as np

X = np.array([
    [1200, 3, 250000],
    [1500, 4, 310000],
    [900,  2, 180000],
    [2100, 5, 450000]
])

print(X.shape)    # (4, 3)
print(X[0])       # First row: [1200, 3, 250000]
print(X[:, 1])    # Second column: [3, 4, 2, 5]
```

### Matrix Shapes in ML

| Object | Shape | Meaning |
|--------|-------|---------|
| Dataset X | (n_samples, n_features) | n data points, each with m features |
| Weight matrix W | (n_features, n_outputs) | Connects layer inputs to outputs |
| Gradient | same as W | Tells us how to update W |
| Image | (height, width, channels) | Pixel values |

---

## 1.4 Tensors

A **tensor** is a generalization of scalars, vectors, and matrices to any number of dimensions.

| Object | Dimensions | Also called |
|--------|-----------|-------------|
| Scalar | 0D | Rank-0 tensor |
| Vector | 1D | Rank-1 tensor |
| Matrix | 2D | Rank-2 tensor |
| 3D array | 3D | Rank-3 tensor |
| n-D array | nD | Rank-n tensor |

### Analogy: Tensors are Nested Containers

- A **scalar** is a single box.
- A **vector** is a row of boxes.
- A **matrix** is a grid of boxes.
- A **3D tensor** is a stack of grids (like pages in a book).
- A **4D tensor** is a batch of stacks (like a box of books).

### Numerical Example: Image Tensor

A single color image has shape **(height, width, 3)** because there are 3 color channels (RGB).

A **batch** of 32 color images (256x256 pixels) has shape **(32, 256, 256, 3)**.

```python
import numpy as np

# Single grayscale image
grayscale_image = np.zeros((28, 28))          # shape (28, 28)

# Single RGB image
rgb_image = np.zeros((256, 256, 3))           # shape (256, 256, 3)

# Batch of 32 RGB images
batch_of_images = np.zeros((32, 256, 256, 3)) # shape (32, 256, 256, 3)

# Video: 10 frames, each 256x256 RGB
video = np.zeros((10, 256, 256, 3))
```

### In PyTorch / TensorFlow

```python
import torch

# Neural net input: batch of 64 samples, each with 128 features
x = torch.zeros(64, 128)     # 2D tensor

# Conv layer input: batch, channels, height, width
x_conv = torch.zeros(32, 3, 224, 224)    # 4D tensor
```

---

## 1.5 Why This Hierarchy Matters in ML

Here is the full picture of how these building blocks map to real ML concepts:

| Concept | Math Object | Example |
|---------|------------|---------|
| Single prediction | Scalar | $\hat{y} = 0.87$ |
| One data sample | Vector | $\mathbf{x} = [0.5, 1.2, -0.3]$ |
| Weight vector | Vector | $\mathbf{w} = [0.1, -0.5, 0.8]$ |
| Dataset | Matrix | $X \in \mathbb{R}^{n \times d}$ |
| Weight matrix in a layer | Matrix | $W \in \mathbb{R}^{d \times k}$ |
| Image | 3D Tensor | $(H, W, C)$ |
| Batch of images | 4D Tensor | $(N, H, W, C)$ |
| Word embeddings | 2D Tensor | $(vocab\_size, embed\_dim)$ |
| Attention in transformers | 3D Tensor | $(batch, seq\_len, d\_model)$ |

---

## 1.6 Notation Summary

| Symbol | Meaning |
|--------|---------|
| $x$ (lowercase italic) | Scalar |
| $\mathbf{x}$ (lowercase bold) | Vector |
| $\mathbf{A}$ (uppercase bold) | Matrix |
| $\mathcal{T}$ or $\mathbf{A}^{(k)}$ | Tensor |
| $\mathbb{R}^n$ | Set of all real-valued vectors of length n |
| $\mathbb{R}^{m \times n}$ | Set of all real-valued m x n matrices |
| $A_{ij}$ or $A[i,j]$ | Element at row i, column j |
| $\mathbf{a}_j$ | j-th column of matrix A |
| $\mathbf{a}_i^T$ | i-th row of matrix A (as row vector) |

---

## 1.7 Quick Practice

**Q1:** What is the shape of a dataset with 1000 images, each 32x32 pixels in RGB?
> Answer: (1000, 32, 32, 3)

**Q2:** If $A$ is a (5, 3) matrix, what is $A_{24}$?
> Answer: It does not exist! Column 4 is out of bounds. A has only 3 columns.

**Q3:** A neural network layer takes a batch of 64 samples with 512 features and outputs 256 features. What shape is the weight matrix?
> Answer: (512, 256) so that matrix multiplication gives (64, 512) x (512, 256) = (64, 256).

---

## Key Takeaways

- Scalars are single numbers.
- Vectors are ordered lists of numbers, representing a point or direction in space.
- Matrices are 2D arrays, perfect for representing datasets and transformations.
- Tensors generalize all of the above to any number of dimensions.
- In ML, your entire workflow is tensor operations under the hood.
