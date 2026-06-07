# Chapter 4: Systems of Linear Equations

Almost every ML problem eventually comes down to solving a system of equations. Linear regression, finding optimal weights, computing principal components -- all of these involve solving $A\mathbf{x} = \mathbf{b}$. This chapter covers the theory and practical tools.

---

## 4.1 What Is a System of Linear Equations?

A system of linear equations looks like this:

$$2x_1 + x_2 = 5$$
$$x_1 + 3x_2 = 10$$

In matrix form $A\mathbf{x} = \mathbf{b}$:

$$\underbrace{\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}}_{A} \underbrace{\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}}_{\mathbf{x}} = \underbrace{\begin{bmatrix} 5 \\ 10 \end{bmatrix}}_{\mathbf{b}}$$

We want to find $\mathbf{x}$.

### Analogy: Mixing Recipes

Imagine you have two types of trail mix:
- Mix A: 2 cups nuts, 1 cup raisins
- Mix B: 1 cup nuts, 3 cups raisins

You want to make a batch using exactly 5 cups nuts and 10 cups raisins total. How much of each mix do you need? That's a system of linear equations!

### Three Possible Outcomes

Given $A\mathbf{x} = \mathbf{b}$:

1. **Unique solution:** Exactly one $\mathbf{x}$ satisfies the system. Lines/planes intersect at one point.
2. **No solution:** The system is inconsistent (parallel lines).
3. **Infinitely many solutions:** Underdetermined system (lines are identical).

```
Case 1: Unique          Case 2: No solution     Case 3: Infinite
    \   /                    / /                    ----
     \ /                    / /                    ----
      X                    / /                    ----
```

---

## 4.2 Gaussian Elimination

**Gaussian elimination** is the systematic algorithm for solving linear systems. It transforms the system into an upper triangular form (row echelon form) and then solves by back substitution.

### The Three Allowed Row Operations

1. **Swap** two rows: $R_i \leftrightarrow R_j$
2. **Scale** a row by a non-zero scalar: $R_i \leftarrow c R_i$
3. **Add a multiple** of one row to another: $R_i \leftarrow R_i + c R_j$

These operations change the matrix but preserve the solution!

### Numerical Example: Solving a 3x3 System

$$\begin{aligned}
2x_1 + x_2 - x_3 &= 8 \\
-3x_1 - x_2 + 2x_3 &= -11 \\
-2x_1 + x_2 + 2x_3 &= -3
\end{aligned}$$

Write as augmented matrix $[A | \mathbf{b}]$:

$$\left[\begin{array}{ccc|c} 2 & 1 & -1 & 8 \\ -3 & -1 & 2 & -11 \\ -2 & 1 & 2 & -3 \end{array}\right]$$

**Step 1:** Eliminate below the first pivot (entry [1,1] = 2).

$R_2 \leftarrow R_2 + \frac{3}{2} R_1$:

$[-3 + 3, -1 + 1.5, 2 + (-1.5), -11 + 12] = [0, 0.5, 0.5, 1]$

$R_3 \leftarrow R_3 + 1 \cdot R_1$:

$[-2 + 2, 1 + 1, 2 + (-1), -3 + 8] = [0, 2, 1, 5]$

$$\left[\begin{array}{ccc|c} 2 & 1 & -1 & 8 \\ 0 & 0.5 & 0.5 & 1 \\ 0 & 2 & 1 & 5 \end{array}\right]$$

**Step 2:** Eliminate below the second pivot (entry [2,2] = 0.5).

$R_3 \leftarrow R_3 - 4 \cdot R_2$:

$[0, 2-2, 1-2, 5-4] = [0, 0, -1, 1]$

$$\left[\begin{array}{ccc|c} 2 & 1 & -1 & 8 \\ 0 & 0.5 & 0.5 & 1 \\ 0 & 0 & -1 & 1 \end{array}\right]$$

Now it's upper triangular! **Back substitute:**

- From row 3: $-x_3 = 1 \Rightarrow x_3 = -1$
- From row 2: $0.5 x_2 + 0.5(-1) = 1 \Rightarrow x_2 = 3$
- From row 1: $2x_1 + 3 - (-1) = 8 \Rightarrow x_1 = 2$

**Solution: $\mathbf{x} = [2, 3, -1]^T$**

```python
import numpy as np

A = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], dtype=float)
b = np.array([8, -11, -3], dtype=float)

x = np.linalg.solve(A, b)
print(x)   # [2. 3. -1.]
```

---

## 4.3 Row Echelon Form and Reduced Row Echelon Form

**Row Echelon Form (REF):** Upper triangular shape. Each leading entry (pivot) is to the right of the pivot above it.

$$\begin{bmatrix} 1 & 2 & 3 \\ 0 & 1 & 4 \\ 0 & 0 & 1 \end{bmatrix}$$

**Reduced Row Echelon Form (RREF):** Each pivot is 1 and all other entries in the pivot column are 0.

$$\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

RREF directly gives the solution: you can just read off the variables.

```python
from sympy import Matrix

A_aug = Matrix([[2, 1, -1, 8], [-3, -1, 2, -11], [-2, 1, 2, -3]])
rref, pivots = A_aug.rref()
print(rref)
# Matrix([[1, 0, 0, 2],
#         [0, 1, 0, 3],
#         [0, 0, 1, -1]])
# Solution: x1=2, x2=3, x3=-1
```

---

## 4.4 Pivot Variables and Free Variables

When you have more unknowns than equations, some variables are **free** (you can set them to anything) and others are **pivot variables** (determined by the free variables).

### Example: Underdetermined System

$$x_1 + 2x_2 + x_3 = 4$$

Here we have 1 equation and 3 unknowns. Let $x_2 = s$ and $x_3 = t$ be free:

$$x_1 = 4 - 2s - t$$

So the general solution is:

$$\mathbf{x} = \begin{bmatrix} 4 \\ 0 \\ 0 \end{bmatrix} + s \begin{bmatrix} -2 \\ 1 \\ 0 \end{bmatrix} + t \begin{bmatrix} -1 \\ 0 \\ 1 \end{bmatrix}$$

**In ML:** Underdetermined systems arise when you have more parameters than data points. This is why neural networks with millions of parameters trained on fewer examples can find many solutions, and regularization is needed to pick a good one.

---

## 4.5 Solving $A\mathbf{x} = \mathbf{b}$ via the Inverse

If $A$ is square and invertible:

$$A\mathbf{x} = \mathbf{b} \quad \Rightarrow \quad \mathbf{x} = A^{-1}\mathbf{b}$$

### Numerical Example

$$A = \begin{bmatrix} 2 & 1 \\ 5 & 3 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 4 \\ 7 \end{bmatrix}$$

$$A^{-1} = \begin{bmatrix} 3 & -1 \\ -5 & 2 \end{bmatrix}$$

$$\mathbf{x} = A^{-1}\mathbf{b} = \begin{bmatrix} 3(4) + (-1)(7) \\ (-5)(4) + 2(7) \end{bmatrix} = \begin{bmatrix} 5 \\ -6 \end{bmatrix}$$

**Warning:** Computing the inverse is $O(n^3)$ and numerically unstable. In practice, use `np.linalg.solve(A, b)` which uses Gaussian elimination internally. It's faster and more accurate.

```python
# Don't do this:
x = np.linalg.inv(A) @ b

# Do this instead:
x = np.linalg.solve(A, b)
```

---

## 4.6 The Normal Equations (Linear Regression)

The most famous application of linear systems in ML is **linear regression**.

Given data matrix $X$ (shape $n \times d$) and labels $\mathbf{y}$ (shape $n \times 1$), we want to find weights $\mathbf{w}$ that minimize:

$$\|X\mathbf{w} - \mathbf{y}\|^2$$

The solution (the **normal equations**) is:

$$\mathbf{w} = (X^T X)^{-1} X^T \mathbf{y}$$

### Numerical Example

3 data points, 2 features plus bias:

$$X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}, \quad \mathbf{y} = \begin{bmatrix} 2 \\ 4 \\ 5 \end{bmatrix}$$

(The first column of 1s is the bias term.)

```python
X = np.array([[1, 1], [1, 2], [1, 3]], dtype=float)
y = np.array([2, 4, 5], dtype=float)

# Normal equations
w = np.linalg.solve(X.T @ X, X.T @ y)
print(w)   # [0.67, 1.5] -> y-intercept = 0.67, slope = 1.5
```

The matrix $X^T X$ is always symmetric and PSD. It's invertible when columns of $X$ are linearly independent.

---

## 4.7 Consistency and the Rank Condition

The system $A\mathbf{x} = \mathbf{b}$ has a solution if and only if $\mathbf{b}$ is in the **column space** of $A$ (we'll cover column space in Chapter 5).

**Rank condition:** $A\mathbf{x} = \mathbf{b}$ is consistent if and only if:

$$\text{rank}(A) = \text{rank}([A | \mathbf{b}])$$

### Numerical Example: Inconsistent System

$$\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix} \mathbf{x} = \begin{bmatrix} 3 \\ 7 \end{bmatrix}$$

Row 2 is 2 times row 1, so rank(A) = 1. But the augmented matrix:

$$\begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 7 \end{bmatrix} \to \begin{bmatrix} 1 & 2 & 3 \\ 0 & 0 & 1 \end{bmatrix}$$

Rank of augmented = 2. Since $1 \neq 2$, the system is **inconsistent (no solution)**.

The last row says $0 = 1$, which is impossible!

---

## 4.8 LU Decomposition for Efficient Solving

When you need to solve $A\mathbf{x} = \mathbf{b}$ for **many different $\mathbf{b}$ vectors** but the same $A$, LU decomposition is efficient.

$$A = LU$$

Where $L$ is lower triangular and $U$ is upper triangular.

Solve in two steps:
1. Forward solve: $L\mathbf{y} = \mathbf{b}$ (fast, triangular)
2. Back solve: $U\mathbf{x} = \mathbf{y}$ (fast, triangular)

```python
from scipy.linalg import lu_factor, lu_solve

A = np.array([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], dtype=float)
lu, piv = lu_factor(A)   # Compute once

b1 = np.array([8, -11, -3], dtype=float)
b2 = np.array([1, 2, 3], dtype=float)

x1 = lu_solve((lu, piv), b1)   # Reuse factorization
x2 = lu_solve((lu, piv), b2)
```

**In ML:** When fitting GP models, Bayesian ridge regression, or solving many least-squares problems with the same design matrix, LU (or Cholesky) decomposition is used to amortize the upfront cost.

---

## 4.9 When the System Has No Solution: Least Squares

What if $A\mathbf{x} = \mathbf{b}$ has no exact solution? This happens all the time in ML (more data points than parameters)! We find the **best approximate solution** that minimizes $\|A\mathbf{x} - \mathbf{b}\|^2$.

This is least squares regression! The solution is:

$$\mathbf{x}^* = (A^T A)^{-1} A^T \mathbf{b}$$

Or equivalently, solve $A^T A \mathbf{x} = A^T \mathbf{b}$ (the normal equations).

```python
# np.linalg.lstsq handles the overdetermined case
A = np.array([[1, 1], [1, 2], [1, 3], [1, 4]])
b = np.array([2, 3.5, 4.8, 6.2])

x, residuals, rank, sv = np.linalg.lstsq(A, b, rcond=None)
print(x)   # [0.3, 1.34] -- best fit line coefficients
```

---

## 4.10 Summary

| Situation | System Type | Solution |
|-----------|------------|---------|
| Square A, full rank | Determined | Unique: $\mathbf{x} = A^{-1}\mathbf{b}$ |
| More unknowns than equations | Underdetermined | Infinitely many solutions |
| More equations than unknowns | Overdetermined | Usually no exact solution; use least squares |
| Rows are linearly dependent | Singular/rank-deficient | No unique solution |

---

## Key Takeaways

- Any system of linear equations can be written as $A\mathbf{x} = \mathbf{b}$.
- Gaussian elimination systematically solves linear systems in $O(n^3)$ time.
- Use `np.linalg.solve` in practice; it's faster and more stable than computing the inverse.
- Linear regression is just a linear system with more equations than unknowns. Solve it with least squares.
- LU decomposition is great when you solve many systems with the same $A$.
