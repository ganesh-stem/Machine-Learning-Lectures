# Chapter 1: Foundations of Probability

Probability is the language of uncertainty. Every ML model is fundamentally a probabilistic system -- it takes inputs and makes uncertain predictions. This chapter builds the rigorous foundation.

---

## 1.1 Sample Space, Events, and Probability

- **Experiment:** A process with an uncertain outcome (e.g., rolling a die)
- **Sample space $\Omega$:** The set of all possible outcomes
- **Event $A$:** A subset of $\Omega$ (a set of outcomes we care about)
- **Probability $P(A)$:** A number in $[0,1]$ assigned to each event

### The Kolmogorov Axioms

1. $P(A) \geq 0$ for all events $A$
2. $P(\Omega) = 1$ (something must happen)
3. For mutually exclusive events: $P(A \cup B) = P(A) + P(B)$

Everything else in probability theory follows from these three axioms!

### Common Probability Rules

$$P(A^c) = 1 - P(A) \quad \text{(complement)}$$
$$P(A \cup B) = P(A) + P(B) - P(A \cap B) \quad \text{(inclusion-exclusion)}$$
$$P(\emptyset) = 0$$

**Numerical Example:**

Dice roll. $\Omega = \{1,2,3,4,5,6\}$. Each outcome has probability $1/6$.

$A$ = "even" = $\{2,4,6\}$, $P(A) = 3/6 = 0.5$

$B$ = "greater than 4" = $\{5,6\}$, $P(B) = 2/6 = 1/3$

$P(A \cup B) = P(A) + P(B) - P(A \cap B) = 0.5 + 1/3 - P(\{6\}) = 0.5 + 1/3 - 1/6 = 2/3$

```python
import numpy as np
from fractions import Fraction

# Simulate dice rolls
np.random.seed(42)
n_rolls = 100000
rolls = np.random.randint(1, 7, size=n_rolls)

P_A = np.mean(rolls % 2 == 0)           # P(even)
P_B = np.mean(rolls > 4)               # P(> 4)
P_AandB = np.mean((rolls % 2 == 0) & (rolls > 4))   # P(even AND > 4)
P_AorB = np.mean((rolls % 2 == 0) | (rolls > 4))    # P(even OR > 4)

print(f"P(even) = {P_A:.4f}")        # ~0.5
print(f"P(>4) = {P_B:.4f}")          # ~0.333
print(f"P(even AND >4) = {P_AandB:.4f}")  # ~0.167
print(f"P(even OR >4) = {P_AorB:.4f}")   # ~0.667
print(f"Inclusion-exclusion check: {P_A + P_B - P_AandB:.4f}")  # = P_AorB
```

---

## 1.2 Conditional Probability

$$P(A|B) = \frac{P(A \cap B)}{P(B)}, \quad P(B) > 0$$

"The probability of $A$, given that $B$ has occurred."

### Analogy: Narrowing the Sample Space

Conditional probability is like zooming in. If you know $B$ occurred, the sample space is no longer $\Omega$ but just $B$. You're asking: within $B$, what fraction is also $A$?

**Numerical Example:**

Dice: $A$ = "even", $B$ = "> 3". $P(A|B) = ?$

$P(A \cap B) = P(\{4, 6\}) = 2/6$

$P(B) = P(\{4,5,6\}) = 3/6$

$P(A|B) = \frac{2/6}{3/6} = 2/3$

Makes sense: among outcomes greater than 3 (which are 4, 5, 6), two out of three are even.

```python
rolls = np.random.randint(1, 7, size=100000)

# P(even | > 3)
cond_mask = rolls > 3              # condition B
P_AgivenB = np.mean(rolls[cond_mask] % 2 == 0)
print(f"P(even | >3) = {P_AgivenB:.4f}")   # ~0.667
```

---

## 1.3 Multiplication Rule and Independence

### Multiplication Rule

$$P(A \cap B) = P(A|B) \cdot P(B) = P(B|A) \cdot P(A)$$

### Statistical Independence

$A$ and $B$ are independent if:

$$P(A \cap B) = P(A) \cdot P(B) \quad \Leftrightarrow \quad P(A|B) = P(A)$$

"Knowing $B$ tells you nothing about $A$."

**Numerical Example:**

Flip a fair coin twice. $A$ = "first flip is heads", $B$ = "second flip is heads".

$P(A) = 0.5, P(B) = 0.5, P(A \cap B) = 0.25 = 0.5 \times 0.5$. Independent!

Now: $A$ = "sum of two dice > 10", $B$ = "first die shows 6".

$P(A) = 3/36 = 1/12$, $P(B) = 1/6$, $P(A|B) = P(\{(6,5),(6,6)\} \text{ sum}>10 | \text{first}=6) = 2/6 \neq 1/12$. Not independent.

```python
# Independence test
np.random.seed(42)
n = 1000000
coin1 = np.random.randint(0, 2, n)   # 0=tails, 1=heads
coin2 = np.random.randint(0, 2, n)

P_A = coin1.mean()
P_B = coin2.mean()
P_AB = np.mean((coin1 == 1) & (coin2 == 1))

print(f"P(A)*P(B) = {P_A*P_B:.6f}")
print(f"P(A∩B) = {P_AB:.6f}")
print(f"Independent: {np.isclose(P_A*P_B, P_AB, atol=0.001)}")   # True
```

**In ML:** Feature independence is assumed in **Naive Bayes** classifiers. This rarely holds exactly, but the model works surprisingly well in practice!

---

## 1.4 Bayes' Theorem

$$P(A|B) = \frac{P(B|A) P(A)}{P(B)}$$

Using the law of total probability: $P(B) = \sum_i P(B|A_i)P(A_i)$

**The Most Important Formula in ML Probability!**

```python
# Bayes theorem: Spam filter example
# Prior: P(spam) = 0.3
# P("free" | spam) = 0.8, P("free" | not spam) = 0.1

P_spam = 0.3
P_not_spam = 0.7
P_free_given_spam = 0.8
P_free_given_not_spam = 0.1

P_free = P_free_given_spam * P_spam + P_free_given_not_spam * P_not_spam
P_spam_given_free = P_free_given_spam * P_spam / P_free

print(f"P(spam | 'free' in email) = {P_spam_given_free:.4f}")  # 0.774
```

---

## 1.5 Law of Total Probability

If $\{B_1, B_2, \ldots, B_n\}$ partition $\Omega$:

$$P(A) = \sum_{i=1}^n P(A|B_i) P(B_i)$$

**Numerical Example:**

A factory has 3 machines producing 30%, 45%, 25% of items. Defect rates: 2%, 3%, 5%.

$P(\text{defect}) = 0.30 \times 0.02 + 0.45 \times 0.03 + 0.25 \times 0.05 = 0.006 + 0.0135 + 0.0125 = 0.032$

```python
machines = [0.30, 0.45, 0.25]   # Production proportions
defect_rates = [0.02, 0.03, 0.05]

P_defect = sum(m * d for m, d in zip(machines, defect_rates))
print(f"P(defect) = {P_defect:.4f}")   # 0.032

# Which machine most likely caused the defect? (Bayes)
P_machine_given_defect = [(d * m) / P_defect for d, m in zip(defect_rates, machines)]
for i, p in enumerate(P_machine_given_defect):
    print(f"P(machine {i+1} | defect) = {p:.4f}")
```

---

## 1.6 Counting: Permutations and Combinations

### Permutations

Ordered arrangements of $r$ items from $n$:

$$P(n, r) = \frac{n!}{(n-r)!}$$

### Combinations

Unordered selections of $r$ items from $n$:

$$\binom{n}{r} = \frac{n!}{r!(n-r)!}$$

**Numerical Example:**

How many ways to choose 3 features from 10?

$\binom{10}{3} = \frac{10!}{3! \cdot 7!} = \frac{10 \times 9 \times 8}{3 \times 2 \times 1} = 120$

```python
from math import comb, perm, factorial

print("C(10,3):", comb(10, 3))    # 120
print("P(10,3):", perm(10, 3))    # 720

# Number of possible neural network architectures (toy example)
# Choose 5 from 10 possible layer sizes
n_architectures = comb(10, 5)
print(f"Possible architectures: {n_architectures}")  # 252
```

**In ML:** Counting is used in:
- Computing exact probabilities for discrete distributions
- Understanding the search space in hyperparameter optimization
- Analyzing feature subset selection complexity ($2^d$ subsets for $d$ features)

---

## 1.7 Probability Spaces in ML

Every ML problem implicitly assumes a probability space:

| ML Concept | Probability Space |
|-----------|-----------------|
| Training data | i.i.d. samples from $P(X, Y)$ |
| Generalization | Performance on samples from same $P(X, Y)$ |
| Train/test split | Both are samples from same distribution |
| Distribution shift | Test comes from different $P'(X, Y)$ |
| Data augmentation | Expanding support of training distribution |
| Dropout | Stochastic forward passes |
| SGD mini-batches | Random subsets of training data |

---

## Key Takeaways

- Probability axioms are the foundation: non-negativity, normalization, additivity for disjoint events.
- Conditional probability updates beliefs when new information arrives.
- Independence means knowing one event gives no information about another.
- Bayes' theorem reverses conditional probability: from $P(B|A)$ to $P(A|B)$.
- All of ML assumes data is drawn i.i.d. from some unknown distribution $P(X,Y)$.
