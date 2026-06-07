# Chapter 14: Linear Transformations

Everything a neural network layer does is a linear transformation followed by a non-linearity. Understanding the geometry of linear transformations -- what they can and cannot do -- gives you deep intuition about why architectures work the way they do.

---

## 14.1 What Is a Linear Transformation?

A function $T: \mathbb{R}^n \to \mathbb{R}^m$ is **linear** if:

1. **Additivity:** $T(\mathbf{u} + \mathbf{v}) = T(\mathbf{u}) + T(\mathbf{v})$
2. **Homogeneity:** $T(c\mathbf{v}) = c \cdot T(\mathbf{v})$

Combined: $T(c\mathbf{u} + d\mathbf{v}) = cT(\mathbf{u}) + dT(\mathbf{v})$

### Analogy: Stretchy Rubber Sheets

A linear transformation is like stretching, squishing, rotating, and reflecting a rubber sheet. Crucially:
- Grid lines remain straight
- Grid lines remain parallel
- The origin stays at the origin

You cannot curve the grid, shift it, or create bumps -- that would be non-linear.

---

## 14.2 Every Linear Map Is a Matrix Multiplication

The key theorem: **every linear transformation $T: \mathbb{R}^n \to \mathbb{R}^m$ can be written as $T(\mathbf{x}) = A\mathbf{x}$** for some matrix $A$.

To find $A$: the columns of $A$ are the images of the standard basis vectors!

$$A = \begin{bmatrix} T(\mathbf{e}_1) & T(\mathbf{e}_2) & \cdots & T(\mathbf{e}_n) \end{bmatrix}$$

### Numerical Example

Let $T: \mathbb{R}^2 \to \mathbb{R}^2$ rotate vectors by 90 degrees counterclockwise.

- $T(\mathbf{e}_1) = T([1,0]^T) = [0, 1]^T$ (right becomes up)
- $T(\mathbf{e}_2) = T([0,1]^T) = [-1, 0]^T$ (up becomes left)

$$A = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$$

Let's verify: $T([3, 2]^T) = A[3,2]^T = [-2, 3]^T$. A 90-degree rotation of [3,2] should indeed give [-2, 3].

```python
import numpy as np

# 90-degree rotation matrix
A = np.array([[0, -1], [1, 0]])

x = np.array([3, 2])
print(A @ x)   # [-2,  3]

# 45-degree rotation
theta = np.pi / 4
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
print(R @ x)   # [0.707, 3.536]
```

---

## 14.3 Geometric Operations as Matrices

### Scaling

$$S = \begin{bmatrix} s_x & 0 \\ 0 & s_y \end{bmatrix}$$

Scales x by $s_x$ and y by $s_y$.

### Reflection

Reflect across x-axis:
$$F_x = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$$

Reflect across y-axis:
$$F_y = \begin{bmatrix} -1 & 0 \\ 0 & 1 \end{bmatrix}$$

### Shear

Horizontal shear:
$$H = \begin{bmatrix} 1 & k \\ 0 & 1 \end{bmatrix}$$

Moves points horizontally by $k$ times their y-coordinate.

### Projection

Project onto x-axis:
$$P_x = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$$

```python
# All the geometric transforms
x = np.array([3.0, 2.0])

S = np.diag([2, 3])          # scale
R = np.array([[0, -1], [1, 0]])  # 90-deg rotation
F = np.array([[1, 0], [0, -1]])  # x-axis reflection
H = np.array([[1, 1], [0, 1]])   # shear k=1
P = np.array([[1, 0], [0, 0]])   # project to x-axis

print("Original:", x)
print("Scaled:", S @ x)       # [6, 6]
print("Rotated:", R @ x)      # [-2, 3]
print("Reflected:", F @ x)    # [3, -2]
print("Sheared:", H @ x)      # [5, 2]
print("Projected:", P @ x)    # [3, 0]
```

---

## 14.4 Composition of Transformations

Applying transformation $T_1$ then $T_2$ is the same as multiplying their matrices: $T = T_2 T_1$ (note the order!).

### Numerical Example

Rotate 90 degrees, then scale by 2:

$$T = S \cdot R = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 0 & -2 \\ 2 & 0 \end{bmatrix}$$

```python
R = np.array([[0, -1], [1, 0]])
S = np.diag([2.0, 2.0])

# Apply R first, then S: T = S @ R
T = S @ R
x = np.array([1.0, 0.0])

# Method 1: compose
print(T @ x)          # [0, 2]

# Method 2: step by step
print(S @ (R @ x))    # [0, 2] -- same!
```

**In Deep Learning:** The forward pass through multiple linear layers is exactly composition of linear transformations:

$$\mathbf{y} = W_L \cdots W_2 W_1 \mathbf{x}$$

Without non-linearities, this collapses to a single linear map: $\mathbf{y} = (W_L \cdots W_1)\mathbf{x}$.

This is why deep linear networks have the same expressive power as shallow ones -- you need non-linearities to get more!

---

## 14.5 Affine Transformations

An **affine transformation** adds a translation (bias) to a linear transformation:

$$T(\mathbf{x}) = A\mathbf{x} + \mathbf{b}$$

Affine maps do not have to fix the origin! They can shift, rotate, and scale.

**In Deep Learning:** Every fully connected layer is an affine transformation:

$$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$

The activation function $\sigma(\mathbf{y})$ makes it non-linear, but the underlying computation is affine.

```python
# Simulate a linear layer
np.random.seed(42)
W = np.random.randn(256, 512)   # (output_dim, input_dim)
b = np.zeros(256)

x = np.random.randn(512)        # input vector

# Forward pass (affine transformation)
y = W @ x + b                   # shape (256,)

# With activation (ReLU makes it non-linear)
y_relu = np.maximum(0, y)

# Batch version
batch_size = 64
X_batch = np.random.randn(batch_size, 512)
Y_batch = X_batch @ W.T + b     # shape (64, 256)
```

---

## 14.6 Homogeneous Coordinates (Affine = Linear in Higher Dim)

An affine transformation $A\mathbf{x} + \mathbf{b}$ can be written as a **linear** transformation in one higher dimension using homogeneous coordinates:

$$\begin{bmatrix} A & \mathbf{b} \\ \mathbf{0}^T & 1 \end{bmatrix} \begin{bmatrix} \mathbf{x} \\ 1 \end{bmatrix} = \begin{bmatrix} A\mathbf{x} + \mathbf{b} \\ 1 \end{bmatrix}$$

This trick unifies all affine transformations into a single matrix multiply.

**In Computer Vision:** 2D image transformations (translation, rotation, scaling, shearing) for data augmentation are all computed using 3x3 homogeneous transformation matrices.

```python
def make_homogeneous_2d(x, y):
    """Convert 2D point to homogeneous coordinates."""
    return np.array([x, y, 1.0])

def translation_matrix(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])

def rotation_matrix_2d(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

# Apply: translate then rotate
T = translation_matrix(2, 3)
R = rotation_matrix_2d(np.pi / 4)

p = make_homogeneous_2d(1, 0)

# Step by step
p_translated = T @ p
p_final = R @ p_translated
print("After translate then rotate:", p_final[:2])

# As composition
combined = R @ T
print("Via composition:", (combined @ p)[:2])   # same!
```

**In Computer Vision:** OpenCV uses 2x3 or 3x3 affine matrices for image warping:

```python
import cv2
import numpy as np

# Rotation matrix for image (around center)
center = (200, 200)
theta_deg = 45.0
scale = 1.0
M = cv2.getRotationMatrix2D(center, theta_deg, scale)  # 2x3 affine matrix

# Apply to image
# img_rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
print("Rotation matrix M:\n", M)
```

---

## 14.7 Linear Transformations in Computer Vision CNNs

### Convolution as a Linear Map

A convolutional layer is a linear transformation! For a 1D signal:

$$y[i] = \sum_k w[k] \cdot x[i - k]$$

This can be written as a matrix-vector product where the matrix is **Toeplitz** (diagonals are constant):

$$\begin{bmatrix} y_1 \\ y_2 \\ y_3 \end{bmatrix} = \begin{bmatrix} w_1 & 0 & 0 & 0 \\ w_2 & w_1 & 0 & 0 \\ w_3 & w_2 & w_1 & 0 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \end{bmatrix}$$

```python
def conv1d_as_matmul(x, w, padding=0):
    """1D convolution as matrix multiplication."""
    n, k = len(x), len(w)
    if padding > 0:
        x = np.pad(x, padding)
        n = len(x)

    out_len = n - k + 1
    # Build Toeplitz-like matrix
    W_mat = np.zeros((out_len, n))
    for i in range(out_len):
        W_mat[i, i:i+k] = w

    return W_mat @ x

x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
w = np.array([1.0, -1.0])   # difference filter

y_conv = conv1d_as_matmul(x, w)
print("Convolution output:", y_conv)   # [1, 1, 1, 1]

# Verify with numpy
y_np = np.convolve(x, w[::-1], mode='valid')
print("numpy convolve:", y_np)   # same!
```

This explains why CNNs have fewer parameters than fully connected layers -- they exploit the Toeplitz structure (shared weights).

---

## 14.8 Kernel Trick: Non-Linear via Linear in Higher Dimension

The **kernel trick** is a beautiful application of linear transformations. Instead of working in the original $\mathbb{R}^d$ space, we implicitly map to a higher-dimensional feature space $\phi: \mathbb{R}^d \to \mathbb{R}^D$ where $D \gg d$ (or even $D = \infty$).

$$k(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x})^T \phi(\mathbf{y})$$

We never compute $\phi$ explicitly -- we only need dot products (kernel evaluations).

**In ML:**
- **SVM with RBF kernel:** Linear classifier in infinite-dimensional space
- **Kernel PCA:** PCA in feature space
- **Gaussian Process:** Kernel = covariance function in feature space

The magic: a linear boundary in $\phi$-space is a non-linear boundary in the original space!

---

## 14.9 Summary: Geometric Effects of Matrices

| Operation | Matrix Form | Effect |
|-----------|------------|--------|
| Scaling | $\text{diag}(s_1, \ldots, s_n)$ | Stretch/compress axes |
| Rotation (2D) | $\begin{bmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{bmatrix}$ | Rotate by $\theta$ |
| Reflection | $I - 2\mathbf{n}\mathbf{n}^T$ | Reflect across hyperplane with normal $\mathbf{n}$ |
| Projection | $A(A^TA)^{-1}A^T$ | Project onto col space of $A$ |
| Shear | Ones on diagonal, off-diagonal entries | Slant |
| Identity | $I$ | Do nothing |
| Zero | $O$ | Collapse to origin |
| Singular | $\det(A) = 0$ | Collapse to lower dimension |

---

## 14.10 Jacobian: Linear Approximation of Non-Linear Maps

For a non-linear function $f: \mathbb{R}^n \to \mathbb{R}^m$, the **Jacobian** is the matrix of all partial derivatives:

$$J_{ij} = \frac{\partial f_i}{\partial x_j}$$

The Jacobian $J$ is the **linear approximation** of $f$ at a point: $f(\mathbf{x} + \delta) \approx f(\mathbf{x}) + J\delta$.

**In Deep Learning:** Backpropagation is exactly computing Jacobians of each layer and chaining them via the chain rule (Jacobian product)!

```python
# Jacobian of a simple function
def f(x):
    """f: R^3 -> R^2"""
    return np.array([x[0]**2 + x[1], x[1] * x[2]])

def jacobian_numerical(f, x, eps=1e-5):
    """Numerical Jacobian via finite differences."""
    m = len(f(x))
    n = len(x)
    J = np.zeros((m, n))
    for j in range(n):
        dx = np.zeros(n)
        dx[j] = eps
        J[:, j] = (f(x + dx) - f(x - dx)) / (2 * eps)
    return J

x0 = np.array([1.0, 2.0, 3.0])
J = jacobian_numerical(f, x0)
print("Jacobian at x0:\n", J)
# [[2*x[0], 1, 0],    (df1/dx1=2x1, df1/dx2=1, df1/dx3=0)
#  [0, x[2], x[1]]]   (df2/dx1=0, df2/dx2=x3, df2/dx3=x2)

# Analytical Jacobian for comparison
J_analytical = np.array([
    [2*x0[0], 1, 0],
    [0, x0[2], x0[1]]
])
print("Analytical Jacobian:\n", J_analytical)
print("Match:", np.allclose(J, J_analytical, atol=1e-6))
```

---

## Key Takeaways

- Every linear transformation can be represented as a matrix. The columns of the matrix are where the basis vectors go.
- Common geometric operations (rotate, scale, reflect, project, shear) all have specific matrix forms.
- Composition of transformations corresponds to matrix multiplication (apply rightmost first).
- Affine transformations ($A\mathbf{x} + \mathbf{b}$) generalize linear maps by including translation. Every neural network layer is an affine transformation.
- Convolution is a linear transformation with a Toeplitz weight matrix -- this is why CNNs can be viewed as efficient linear layers with shared weights.
- The Jacobian is the linear approximation of a non-linear function. Backpropagation in neural networks chains Jacobians together via the chain rule.
