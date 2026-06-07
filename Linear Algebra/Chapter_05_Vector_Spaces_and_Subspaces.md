# Chapter 5: Vector Spaces and Subspaces

Vector spaces are the abstract framework that gives meaning to everything we do in linear algebra. They define where our vectors "live" and what operations we're allowed to perform. This chapter bridges pure math and ML intuition.

---

## 5.1 What Is a Vector Space?

A **vector space** $V$ is a set of objects (vectors) along with two operations (addition and scalar multiplication) that satisfy 8 axioms.

The two operations:
1. **Addition:** $\mathbf{u} + \mathbf{v} \in V$ (closed under addition)
2. **Scalar multiplication:** $c\mathbf{v} \in V$ for any scalar $c$ (closed under scaling)

The 8 axioms (all the "obvious" things you'd expect):
- Commutativity: $\mathbf{u} + \mathbf{v} = \mathbf{v} + \mathbf{u}$
- Associativity of addition and scalar multiplication
- Zero vector exists: $\mathbf{v} + \mathbf{0} = \mathbf{v}$
- Negatives exist: $\mathbf{v} + (-\mathbf{v}) = \mathbf{0}$
- Distributivity of scalar multiplication over addition
- ...etc.

### The Most Important Examples

| Vector Space | Vectors | Scalar Field |
|-------------|---------|-------------|
| $\mathbb{R}^n$ | Column vectors of length $n$ | Real numbers |
| $\mathbb{R}^{m \times n}$ | $m \times n$ matrices | Real numbers |
| Polynomials degree $\leq n$ | $a_0 + a_1 x + \ldots + a_n x^n$ | Real numbers |
| Functions $f: \mathbb{R} \to \mathbb{R}$ | All real-valued functions | Real numbers |

**In ML:** We almost always work in $\mathbb{R}^n$ or $\mathbb{R}^{m \times n}$.

### Analogy: A Closed Club

A vector space is like a club where:
- Any two members can combine (add) to make another member (still in the club)
- You can scale any member by any number and stay in the club

If either rule breaks, it's not a vector space.

---

## 5.2 Subspaces

A **subspace** $S$ is a subset of a vector space that is itself a vector space. To check if $S$ is a subspace, verify:

1. The **zero vector** is in $S$
2. $S$ is **closed under addition**: $\mathbf{u}, \mathbf{v} \in S \Rightarrow \mathbf{u} + \mathbf{v} \in S$
3. $S$ is **closed under scalar multiplication**: $\mathbf{v} \in S \Rightarrow c\mathbf{v} \in S$

### Example: Is a Plane Through the Origin a Subspace?

Consider all vectors of the form $[x, y, 0]^T$ in $\mathbb{R}^3$.

- Zero vector: $[0, 0, 0]^T$ has form $[x, y, 0]^T$? Yes.
- Closed under addition: $[x_1, y_1, 0] + [x_2, y_2, 0] = [x_1+x_2, y_1+y_2, 0]$? Yes.
- Closed under scaling: $c[x, y, 0] = [cx, cy, 0]$? Yes.

So the $xy$-plane is a subspace of $\mathbb{R}^3$.

### Example: Is a Plane NOT Through the Origin a Subspace?

Consider the plane $x + y + z = 1$. The zero vector $[0, 0, 0]$ satisfies $0+0+0=0 \neq 1$. So the zero vector is **not** in this set. Therefore, it is **not** a subspace.

---

## 5.3 Column Space (Range / Image)

The **column space** (or range) of matrix $A$, written $\text{Col}(A)$ or $\mathcal{R}(A)$, is the set of all possible outputs $A\mathbf{x}$:

$$\text{Col}(A) = \{A\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\} = \text{span of columns of } A$$

### Analogy: What Can a Matrix "Reach"?

Think of $A\mathbf{x}$ as using the columns of $A$ as "ingredients" and $\mathbf{x}$ as the "recipe" (how much of each ingredient). The column space is everything you can cook with those ingredients.

### Numerical Example

$$A = \begin{bmatrix} 1 & 2 \\ 2 & 4 \\ 3 & 6 \end{bmatrix}$$

Column 2 = 2 * Column 1. So both columns point in the same direction! The column space is just a **line** through the origin in $\mathbb{R}^3$, even though $A$ is a 3x2 matrix.

$$A = \begin{bmatrix} 1 & 3 \\ 2 & 5 \\ 1 & 0 \end{bmatrix}$$

Here columns are linearly independent. The column space is a **2D plane** in $\mathbb{R}^3$.

### Importance in ML

$A\mathbf{x} = \mathbf{b}$ has a solution if and only if $\mathbf{b} \in \text{Col}(A)$.

In regression, $X\mathbf{w} = \mathbf{y}$ has an exact solution only if $\mathbf{y}$ lies exactly in the column space of $X$ (which is almost never true with real noisy data, hence least squares).

---

## 5.4 Null Space (Kernel)

The **null space** (or kernel) of $A$ is the set of all vectors $\mathbf{x}$ that $A$ maps to the zero vector:

$$\text{Null}(A) = \{\mathbf{x} : A\mathbf{x} = \mathbf{0}\}$$

### Why Does the Null Space Matter?

If $A\mathbf{x}_0 = \mathbf{b}$ is one solution, then $\mathbf{x}_0 + \mathbf{v}$ is also a solution for any $\mathbf{v} \in \text{Null}(A)$.

The null space tells you the "wiggle room" -- how many other solutions exist.

### Numerical Example

$$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix}$$

Solve $A\mathbf{x} = \mathbf{0}$. After row reduction, we find that $x_3$ is free.

Setting $x_3 = 1$: $\mathbf{x} = [1, -2, 1]^T$ is in the null space.

Verify: $A\begin{bmatrix} 1 \\ -2 \\ 1 \end{bmatrix} = \begin{bmatrix} 1-4+3 \\ 4-10+6 \\ 7-16+9 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix}$. Yes!

**In ML:** The null space of the design matrix $X$ is the space of weight vectors that produce zero change in the output. Neural network overparameterization means the null space is large, giving gradient descent many directions to explore.

```python
from scipy.linalg import null_space

A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
ns = null_space(A)
print(ns)          # Vector(s) in null space
print(A @ ns)      # Should be ~zero
```

---

## 5.5 Row Space and Left Null Space

There are actually **four fundamental subspaces** for any matrix $A$ (shape $m \times n$):

| Subspace | Definition | Lives in | Dimension |
|---------|-----------|---------|----------|
| Column space $\text{Col}(A)$ | Span of columns | $\mathbb{R}^m$ | $r$ (rank) |
| Null space $\text{Null}(A)$ | $A\mathbf{x} = \mathbf{0}$ | $\mathbb{R}^n$ | $n - r$ |
| Row space $\text{Row}(A)$ | Span of rows = $\text{Col}(A^T)$ | $\mathbb{R}^n$ | $r$ |
| Left null space $\text{Null}(A^T)$ | $A^T\mathbf{y} = \mathbf{0}$ | $\mathbb{R}^m$ | $m - r$ |

Where $r = \text{rank}(A)$.

### Orthogonality Relationships

- Column space and left null space are **orthogonal complements** in $\mathbb{R}^m$.
- Row space and null space are **orthogonal complements** in $\mathbb{R}^n$.

This is the **Fundamental Theorem of Linear Algebra** (Gilbert Strang's famous result).

```
In R^n:   Row space  |_  Null space
In R^m:   Col space  |_  Left Null space
```

---

## 5.6 Span

The **span** of a set of vectors $\{\mathbf{v}_1, \mathbf{v}_2, \ldots, \mathbf{v}_k\}$ is all possible linear combinations:

$$\text{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \ldots + c_k\mathbf{v}_k : c_i \in \mathbb{R}\}$$

### Analogy: Mixing Paint

If you have red and blue paint, you can mix them in any proportion to get any purple. The set of all purples you can make is the span of {red, blue}.

If you only have red paint, you can only get shades of red (scaling). The span is just a line.

### Numerical Examples

- $\text{span}\left(\begin{bmatrix} 1 \\ 0 \end{bmatrix}\right)$ = horizontal axis in $\mathbb{R}^2$ (just a line)

- $\text{span}\left(\begin{bmatrix} 1 \\ 0 \end{bmatrix}, \begin{bmatrix} 0 \\ 1 \end{bmatrix}\right)$ = entire $\mathbb{R}^2$ (any 2D vector)

- $\text{span}\left(\begin{bmatrix} 1 \\ 0 \end{bmatrix}, \begin{bmatrix} 2 \\ 0 \end{bmatrix}\right)$ = horizontal axis only (vectors are parallel, redundant)

---

## 5.7 Basis

A **basis** of a vector space $V$ is a set of vectors that:
1. **Spans** $V$ (can reach every vector in $V$)
2. Are **linearly independent** (no redundancy)

### Why Bases Matter

A basis gives you a coordinate system. Every vector in the space can be written **uniquely** as a linear combination of basis vectors.

### The Standard Basis of $\mathbb{R}^n$

$$\mathbf{e}_1 = \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix}, \quad \mathbf{e}_2 = \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix}, \quad \mathbf{e}_3 = \begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix}$$

Any vector $\mathbf{v} = [3, 5, 2]^T = 3\mathbf{e}_1 + 5\mathbf{e}_2 + 2\mathbf{e}_3$.

### Other Valid Bases

$$\mathbf{b}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad \mathbf{b}_2 = \begin{bmatrix} 1 \\ -1 \end{bmatrix}$$

These are also a basis for $\mathbb{R}^2$. They're linearly independent and span $\mathbb{R}^2$.

To write $[3, 5]^T$ in this basis: $c_1[1,1]^T + c_2[1,-1]^T = [3,5]^T \Rightarrow c_1 = 4, c_2 = -1$.

**In ML:** PCA finds a new basis (principal components) for your data. Instead of using pixel values as coordinates, you use principal components -- a more informative basis.

---

## 5.8 Dimension

The **dimension** of a vector space is the number of vectors in any basis. All bases of the same space have the same number of vectors.

- $\mathbb{R}^n$ has dimension $n$.
- A plane through the origin in $\mathbb{R}^3$ has dimension 2.
- A line through the origin has dimension 1.
- The zero subspace $\{\mathbf{0}\}$ has dimension 0.

### Rank-Nullity Theorem

For a matrix $A$ with shape $m \times n$:

$$\underbrace{\text{rank}(A)}_{\dim(\text{Col}(A))} + \underbrace{\text{nullity}(A)}_{\dim(\text{Null}(A))} = n$$

### Numerical Example

$$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$$

Shape: (2, 3), so $n = 3$. After row reduction, rank = 2 (two pivots).

So: rank + nullity = 2 + 1 = 3 = $n$. Checks out!

The null space is 1-dimensional (one free variable in the solution).

---

## 5.9 Change of Basis

Changing from one basis to another is a fundamental operation in ML (think PCA, Fourier transforms, attention in transformers).

If $B = [\mathbf{b}_1, \mathbf{b}_2, \ldots, \mathbf{b}_k]$ is a matrix whose columns are basis vectors, then to represent vector $\mathbf{v}$ in this new basis:

$$\mathbf{v}_{new} = B^{-1} \mathbf{v}$$

And to go back:

$$\mathbf{v}_{original} = B \cdot \mathbf{v}_{new}$$

**In ML:** This is exactly what happens in PCA. The PCA basis $B$ consists of principal component vectors. Projecting your data into PCA space is $\mathbf{z} = B^T (\mathbf{x} - \mu)$.

---

## 5.10 Summary

| Concept | Definition | ML Connection |
|---------|-----------|--------------|
| Vector space | Closed set under addition and scaling | The space where data lives |
| Subspace | Subset that is also a vector space | Feature subspaces, latent spaces |
| Column space | All possible $A\mathbf{x}$ | Reachable outputs of a layer |
| Null space | All $\mathbf{x}$ with $A\mathbf{x} = 0$ | Directions that don't affect output |
| Span | All linear combinations | Everything reachable from a set of vectors |
| Basis | Independent spanning set | Coordinate system for a space |
| Dimension | Number of basis vectors | Intrinsic dimensionality |
| Rank-Nullity | rank + nullity = n | Counting constraints vs. freedom |

---

## Key Takeaways

- Vector spaces define where your data and parameters "live."
- The column space tells you what outputs a matrix can produce. If your target is not in the column space, you can't fit it exactly.
- The null space is the "invisible direction" -- changes in this direction have no effect on output.
- A basis gives you coordinates. Changing the basis (like in PCA) can reveal structure that's hidden in the original coordinates.
- The rank-nullity theorem is a conservation law: the total degrees of freedom in the input equals rank + nullity.
