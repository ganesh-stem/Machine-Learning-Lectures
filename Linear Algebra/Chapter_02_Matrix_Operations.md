# Chapter 2: Matrix Operations

Now that we know what matrices are, let's learn what we can *do* with them. These operations are the bread and butter of every ML forward pass, gradient computation, and data transformation.

---

## 2.1 Vector Addition and Scalar Multiplication

### Vector Addition

Add two vectors element-wise. They must have the same shape.

$$\mathbf{a} + \mathbf{b} = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} + \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix} = \begin{bmatrix} 5 \\ 7 \\ 9 \end{bmatrix}$$

### Scalar Multiplication

Multiply every element by a scalar.

$$3 \cdot \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} = \begin{bmatrix} 3 \\ 6 \\ 9 \end{bmatrix}$$

### Analogy: Grocery Shopping

If $\mathbf{a}$ = Monday's grocery list [2 apples, 3 bananas, 1 milk], and $\mathbf{b}$ = Tuesday's list [1 apple, 2 bananas, 2 milk], then $\mathbf{a} + \mathbf{b}$ = total groceries for both days = [3, 5, 3].

Scalar multiplication: If you need to triple Monday's list for a party, $3\mathbf{a}$ = [6, 9, 3].

```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(a + b)    # [5 7 9]
print(3 * a)    # [3 6 9]
```

---

## 2.2 Matrix Addition

Two matrices can be added if they have the **same shape**. Add element-wise.

$$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} + \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 10 & 12 \end{bmatrix}$$

**In ML:** When you add gradients from multiple loss terms, or apply bias to activations, it's matrix addition.

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A + B)
# [[ 6  8]
#  [10 12]]
```

---

## 2.3 Dot Product (Inner Product)

The **dot product** of two vectors is a single number (scalar). Multiply element-wise, then sum.

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i$$

### Numerical Example

$$\mathbf{a} = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix}$$

$$\mathbf{a} \cdot \mathbf{b} = (1)(4) + (2)(5) + (3)(6) = 4 + 10 + 18 = 32$$

### Analogy: Weighted Score

Imagine features $\mathbf{x}$ = [hours studied, sleep hours, meals eaten] = [5, 7, 3] and weights $\mathbf{w}$ = [0.6, 0.3, 0.1].

$$\text{score} = \mathbf{w} \cdot \mathbf{x} = (0.6)(5) + (0.3)(7) + (0.1)(3) = 3.0 + 2.1 + 0.3 = 5.4$$

This is literally what a linear neuron does! A weighted combination of inputs.

### Geometric Interpretation

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \|\mathbf{b}\| \cos\theta$$

Where $\theta$ is the angle between the vectors.

- If $\mathbf{a} \cdot \mathbf{b} > 0$: vectors point in similar directions (angle < 90 degrees)
- If $\mathbf{a} \cdot \mathbf{b} = 0$: vectors are **perpendicular** (orthogonal)
- If $\mathbf{a} \cdot \mathbf{b} < 0$: vectors point in opposite directions (angle > 90 degrees)

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

dot = np.dot(a, b)         # 32
dot2 = a @ b               # also 32 (cleaner syntax)
```

---

## 2.4 Matrix Multiplication

This is the most important operation in all of ML. Matrix multiplication combines the dot product idea across rows and columns.

To multiply $A$ (shape $m \times k$) by $B$ (shape $k \times n$), the result $C = AB$ has shape $m \times n$.

**The inner dimensions must match!**

$$C_{ij} = \sum_{k=1}^{K} A_{ik} B_{kj} = \text{(row } i \text{ of } A) \cdot \text{(column } j \text{ of } B)$$

### Numerical Example

$$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \quad B = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}$$

$$C = AB = \begin{bmatrix} (1)(5)+(2)(7) & (1)(6)+(2)(8) \\ (3)(5)+(4)(7) & (3)(6)+(4)(8) \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$$

Let's verify $C_{11}$: row 1 of A = [1, 2], col 1 of B = [5, 7]. Dot product = 1*5 + 2*7 = 19. Correct!

### Analogy: Matrix Multiply as a Coordinate Transformer

Multiplying a vector by a matrix transforms it into a new vector in a different space. A neural network layer is literally a matrix multiply that transforms your input into a new representation.

### Shape Rules (Critical for ML!)

```
(m x k) @ (k x n) = (m x n)

Examples:
(64, 512) @ (512, 256) = (64, 256)     # fully connected layer
(4, 3) @ (3, 1) = (4, 1)               # 4 predictions from 4 samples
(1, 3) @ (3, 3) = (1, 3)               # single sample through a layer
```

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

C = A @ B          # preferred syntax
C2 = np.dot(A, B)  # equivalent

print(C)
# [[19 22]
#  [43 50]]
```

### Matrix Multiplication is NOT Commutative

$$AB \neq BA \text{ in general!}$$

This is a big difference from regular multiplication. Order matters.

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[0, 1], [1, 0]])

print(A @ B)   # [[2, 1], [4, 3]]
print(B @ A)   # [[3, 4], [1, 2]]
# Different results!
```

### But Matrix Multiplication IS Associative

$$(AB)C = A(BC)$$

And it distributes over addition:

$$A(B + C) = AB + AC$$

---

## 2.5 Matrix-Vector Multiplication

When you multiply a matrix by a vector, you get a new vector.

$$A\mathbf{x} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix}$$

Shape check: (2, 3) @ (3, 1) = (2, 1). Output is a 2D vector.

$$= \begin{bmatrix} 1(1) + 2(2) + 3(1) \\ 4(1) + 5(2) + 6(1) \end{bmatrix} = \begin{bmatrix} 8 \\ 20 \end{bmatrix}$$

**In ML:** A forward pass through a linear layer is exactly this: $\mathbf{y} = W\mathbf{x} + \mathbf{b}$.

---

## 2.6 Transpose

The **transpose** of a matrix flips it along its diagonal. Rows become columns and columns become rows.

$$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \quad \Rightarrow \quad A^T = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$$

- Shape of A: (2, 3)
- Shape of $A^T$: (3, 2)

### Properties of Transpose

| Property | Formula |
|----------|---------|
| Double transpose | $(A^T)^T = A$ |
| Transpose of sum | $(A + B)^T = A^T + B^T$ |
| Transpose of product | $(AB)^T = B^T A^T$ (order reverses!) |
| Scalar | $(cA)^T = cA^T$ |

The reversal rule $(AB)^T = B^T A^T$ trips people up all the time. Remember: the socks-shoes rule. You put socks on before shoes; to undo it, you take shoes off first, then socks.

```python
A = np.array([[1, 2, 3], [4, 5, 6]])
print(A.T)
# [[1 4]
#  [2 5]
#  [3 6]]

print(A.T.shape)   # (3, 2)
```

---

## 2.7 Element-wise (Hadamard) Product

Multiply matrices element-by-element. Both must have the **same shape**.

$$A \odot B = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \odot \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 5 & 12 \\ 21 & 32 \end{bmatrix}$$

**In ML:** Dropout masks, attention masks, and gradient gating all use element-wise multiplication.

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(A * B)    # element-wise (NOT matrix multiply!)
# [[ 5 12]
#  [21 32]]
```

---

## 2.8 Broadcasting

Broadcasting lets you do operations between arrays of different shapes by stretching the smaller one.

### Rules
1. If arrays have different number of dimensions, prepend 1s to the smaller shape.
2. Dimensions of size 1 are stretched to match the other.

### Numerical Example

```python
A = np.array([[1, 2, 3],    # shape (3, 3)
              [4, 5, 6],
              [7, 8, 9]])

b = np.array([10, 20, 30])  # shape (3,) -> broadcasts to (3, 3)

print(A + b)
# [[11 22 33]
#  [14 25 36]
#  [17 28 39]]
```

**In ML:** Adding a bias vector to every row of a batch output is broadcasting.

```python
# Batch of 64 samples, 256 outputs
activations = np.zeros((64, 256))
bias = np.zeros(256)             # shape (256,)

output = activations + bias      # broadcasts bias to each of the 64 rows
print(output.shape)              # (64, 256)
```

---

## 2.9 Matrix Inverse

The inverse of a square matrix $A$, written $A^{-1}$, is the matrix that satisfies:

$$A A^{-1} = A^{-1} A = I$$

Where $I$ is the identity matrix (ones on diagonal, zeros elsewhere).

**Not all matrices have an inverse!** A matrix without an inverse is called **singular** or **non-invertible**.

### Numerical Example

$$A = \begin{bmatrix} 2 & 1 \\ 5 & 3 \end{bmatrix} \quad \Rightarrow \quad A^{-1} = \begin{bmatrix} 3 & -1 \\ -5 & 2 \end{bmatrix}$$

Verify: $A A^{-1} = \begin{bmatrix} 2(3)+1(-5) & 2(-1)+1(2) \\ 5(3)+3(-5) & 5(-1)+3(2) \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ Yes!

```python
A = np.array([[2, 1], [5, 3]])
A_inv = np.linalg.inv(A)

print(A_inv)
# [[ 3. -1.]
#  [-5.  2.]]

print(A @ A_inv)   # should be identity
# [[1. 0.]
#  [0. 1.]]
```

**In ML:** We rarely compute inverses directly because it's expensive and numerically unstable. Instead, we use decompositions (Chapter 10) or iterative methods.

---

## 2.10 Trace

The **trace** of a square matrix is the sum of its diagonal elements.

$$\text{tr}(A) = \sum_{i=1}^{n} A_{ii}$$

$$\text{tr}\left(\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}\right) = 1 + 4 = 5$$

### Properties

- $\text{tr}(A) = \text{tr}(A^T)$
- $\text{tr}(A + B) = \text{tr}(A) + \text{tr}(B)$
- $\text{tr}(AB) = \text{tr}(BA)$ (even though $AB \neq BA$!)
- The trace equals the sum of eigenvalues (more on this in Chapter 9)

```python
A = np.array([[1, 2], [3, 4]])
print(np.trace(A))   # 5
```

**In ML:** The trace appears in loss functions, covariance matrix analysis, and Bayesian optimization.

---

## 2.11 Summary Table

| Operation | Notation | Shape Rule | ML Use |
|-----------|---------|-----------|--------|
| Vector addition | $\mathbf{a} + \mathbf{b}$ | Same shape | Residual connections |
| Scalar multiply | $c\mathbf{a}$ | Any | Learning rate scaling |
| Dot product | $\mathbf{a} \cdot \mathbf{b}$ | Same length -> scalar | Similarity, attention |
| Matrix multiply | $AB$ | (m,k) @ (k,n) -> (m,n) | Forward pass, linear layers |
| Transpose | $A^T$ | (m,n) -> (n,m) | Gram matrix, backprop |
| Element-wise | $A \odot B$ | Same shape | Dropout, gates |
| Broadcast | various | Stretch dim 1 | Bias addition |
| Inverse | $A^{-1}$ | Square only | Closed-form solutions |
| Trace | $\text{tr}(A)$ | Square only | Loss functions, stats |

---

## Key Takeaways

- Matrix multiplication is the core operation of neural networks. Every linear layer is a matmul.
- Shape compatibility is everything. Check shapes before multiplying!
- Matrix multiplication is not commutative but is associative.
- Transpose reverses order in products: $(AB)^T = B^T A^T$.
- Broadcasting makes it easy to combine matrices of compatible shapes without explicit loops.
