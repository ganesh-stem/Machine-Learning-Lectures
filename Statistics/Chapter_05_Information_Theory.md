# Chapter 5: Information Theory

Information theory quantifies uncertainty, surprise, and the information content of signals. It's the mathematical foundation of cross-entropy loss, KL divergence in VAEs, mutual information in feature selection, and compression in NLP tokenization.

---

## 5.1 Entropy

**Shannon entropy** measures the average uncertainty (or information content) of a random variable:

$$H(X) = -\sum_{x} P(x) \log_2 P(x) = \mathbb{E}[-\log P(X)]$$

Units: bits (log base 2) or nats (log base $e$).

### Analogy: Measuring Surprise

If I tell you "the sun rose today," you're not surprised (low information). If I tell you "a coin flip landed heads 10 times in a row," you're very surprised (high information). Entropy measures the average surprise across all outcomes.

### Numerical Examples

**Fair coin** ($P(H)=P(T)=0.5$):
$$H = -0.5\log_2(0.5) - 0.5\log_2(0.5) = 1 \text{ bit}$$

**Biased coin** ($P(H)=0.9, P(T)=0.1$):
$$H = -0.9\log_2(0.9) - 0.1\log_2(0.1) \approx 0.469 \text{ bits}$$

**Always heads** ($P(H)=1$):
$$H = -1\log_2(1) = 0 \text{ bits}$$

Maximum entropy is achieved by the uniform distribution!

```python
import numpy as np
from scipy.stats import entropy as scipy_entropy

def entropy(p, base=2):
    """Shannon entropy."""
    p = np.array(p)
    p = p[p > 0]   # avoid log(0)
    return -np.sum(p * np.log(p) / np.log(base))

# Examples
print(entropy([0.5, 0.5]))        # 1.0 bit (maximum for binary)
print(entropy([0.9, 0.1]))        # 0.469 bits
print(entropy([1.0, 0.0]))        # 0.0 bits (no uncertainty)
print(entropy([0.25]*4))          # 2.0 bits (uniform over 4 classes)

# Using scipy
probs = [0.3, 0.4, 0.2, 0.1]
print(scipy_entropy(probs, base=2))   # entropy in bits
```

**In ML:**
- High entropy predictions = uncertain model
- Decision trees split to maximize **information gain** = reduction in entropy
- Entropy regularization in RL encourages exploration

---

## 5.2 Cross-Entropy

Cross-entropy measures how many bits are needed to encode outcomes of distribution $P$ using an optimal code for distribution $Q$:

$$H(P, Q) = -\sum_x P(x) \log Q(x)$$

Always: $H(P,Q) \geq H(P)$. Equality when $P = Q$.

### The Most Important Loss Function in ML!

In classification, the true labels are distribution $P$ (one-hot) and the model's predictions are $Q$ (softmax probabilities):

$$\text{Loss} = H(P, Q) = -\sum_c y_c \log \hat{y}_c$$

For one-hot labels with true class $k$: $\text{Loss} = -\log \hat{y}_k$.

**Numerical Example:**

True label: class 2. Model output: $[0.1, 0.7, 0.2]$.

$$\text{Loss} = -\log(0.2) = 1.609 \text{ nats} = 2.322 \text{ bits}$$

If the model was confident and correct: $[0.05, 0.9, 0.05]$:

$$\text{Loss} = -\log(0.05) = 2.996 \text{ nats}$$

Oops, worse! The true class is class 2 (index 1), so $\hat{y}_k = 0.7$:

$$\text{Loss} = -\log(0.7) = 0.357 \text{ nats}$$ 

```python
import torch
import torch.nn.functional as F

# Binary cross-entropy
y_true = torch.tensor([1.0, 0.0, 1.0, 1.0])
y_pred = torch.tensor([0.9, 0.1, 0.8, 0.3])   # sigmoid outputs

bce = F.binary_cross_entropy(y_pred, y_true)
print("BCE loss:", bce.item())

# Manual
bce_manual = -np.mean(
    np.array([1., 0., 1., 1.]) * np.log(np.array([0.9, 0.1, 0.8, 0.3]) + 1e-9)
    + (1 - np.array([1., 0., 1., 1.])) * np.log(1 - np.array([0.9, 0.1, 0.8, 0.3]) + 1e-9)
)
print("Manual BCE:", bce_manual)

# Multi-class cross-entropy
logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]])
labels = torch.tensor([0, 1])   # true classes

ce_loss = F.cross_entropy(logits, labels)
print("CE loss:", ce_loss.item())
```

---

## 5.3 KL Divergence

**Kullback-Leibler divergence** measures how much distribution $Q$ differs from reference distribution $P$:

$$D_{KL}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)} = H(P, Q) - H(P)$$

Properties:
- $D_{KL}(P\|Q) \geq 0$ (Gibbs inequality)
- $D_{KL}(P\|Q) = 0$ iff $P = Q$
- **Not symmetric:** $D_{KL}(P\|Q) \neq D_{KL}(Q\|P)$ in general

### Numerical Example

$P = [0.4, 0.6]$ (true), $Q = [0.5, 0.5]$ (model):

$$D_{KL}(P\|Q) = 0.4\log\frac{0.4}{0.5} + 0.6\log\frac{0.6}{0.5}$$
$$= 0.4 \times (-0.223) + 0.6 \times 0.182 = -0.089 + 0.109 = 0.020 \text{ nats}$$

```python
def kl_divergence(p, q, base=np.e):
    """KL divergence D(P||Q)."""
    p, q = np.array(p), np.array(q)
    mask = (p > 0) & (q > 0)
    return np.sum(p[mask] * np.log(p[mask] / q[mask]) / np.log(base))

P = [0.4, 0.6]
Q = [0.5, 0.5]
print("KL(P||Q):", kl_divergence(P, Q))   # 0.020
print("KL(Q||P):", kl_divergence(Q, P))   # 0.020 (symmetric here by coincidence)

P2 = [0.9, 0.1]
Q2 = [0.5, 0.5]
print("KL(P2||Q2):", kl_divergence(P2, Q2))   # 0.368
print("KL(Q2||P2):", kl_divergence(Q2, P2))   # 0.510 (not symmetric!)
```

**In ML:**
- **VAE:** ELBO = $\mathbb{E}[\log P(x|z)] - D_{KL}(q(z|x) \| p(z))$. The KL term regularizes the latent space.
- **Knowledge distillation:** Train student to match teacher's soft probabilities using KL divergence.
- **Policy gradient (PPO):** KL constraint keeps new policy close to old policy.
- **Reinforcement learning:** Maximum entropy RL adds entropy bonus.

```python
import torch
import torch.nn.functional as F

# KL divergence loss (PyTorch)
P = torch.tensor([0.4, 0.6]).log()   # log probabilities
Q = torch.tensor([0.5, 0.5])

kl = F.kl_div(P, Q, reduction='sum')   # KL(Q || P) note the order!
print("KL divergence:", kl.item())

# VAE KL term: KL(q(z|x) || N(0,I))
mu = torch.tensor([0.5, -0.3])
log_var = torch.tensor([-0.2, 0.1])
kl_vae = -0.5 * torch.sum(1 + log_var - mu**2 - log_var.exp())
print("VAE KL loss:", kl_vae.item())
```

---

## 5.4 Mutual Information

Mutual information (MI) measures how much information one variable $X$ tells us about another $Y$:

$$I(X; Y) = H(X) - H(X|Y) = H(Y) - H(Y|X) = D_{KL}(P(X,Y) \| P(X)P(Y))$$

- $I(X;Y) = 0$: $X$ and $Y$ are independent
- $I(X;Y) = H(X)$: $X$ is fully determined by $Y$

**In ML:**
- **Feature selection:** Select features with highest MI to the target
- **Contrastive learning (InfoNCE):** Maximize MI between augmented views
- **ICA (Independent Component Analysis):** Minimize MI between components
- **Representation learning:** Learn representations that maximize MI with input

```python
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

np.random.seed(42)
X = np.random.randn(500, 10)
y = (X[:, 0] + X[:, 1] > 0).astype(int)   # dependent on features 0 and 1

mi_scores = mutual_info_classif(X, y, random_state=42)
print("Mutual Information scores:")
for i, mi in enumerate(mi_scores):
    print(f"  Feature {i}: MI = {mi:.4f}")
# Features 0 and 1 should have highest MI
```

---

## 5.5 Information Gain (Decision Trees)

A decision tree splits on the feature that gives the most **information gain**:

$$\text{IG}(S, A) = H(S) - \sum_{v \in \text{values}(A)} \frac{|S_v|}{|S|} H(S_v)$$

**Numerical Example:**

Dataset of 14 samples: 9 positive, 5 negative. $H(S) = -\frac{9}{14}\log_2\frac{9}{14} - \frac{5}{14}\log_2\frac{5}{14} = 0.940$ bits.

Split on feature "Weather" (Sunny: 5 samples, Overcast: 4, Rainy: 5):
- Sunny: 2 pos, 3 neg -> $H = 0.971$
- Overcast: 4 pos, 0 neg -> $H = 0$ (pure!)
- Rainy: 3 pos, 2 neg -> $H = 0.971$

$$\text{IG} = 0.940 - \left(\frac{5}{14}(0.971) + \frac{4}{14}(0) + \frac{5}{14}(0.971)\right) = 0.247 \text{ bits}$$

```python
def information_gain(y, y_left, y_right):
    """Compute information gain of a binary split."""
    def entropy_counts(labels):
        n = len(labels)
        if n == 0:
            return 0
        classes, counts = np.unique(labels, return_counts=True)
        probs = counts / n
        return -np.sum(probs * np.log2(probs + 1e-9))

    n = len(y)
    n_left, n_right = len(y_left), len(y_right)

    return (entropy_counts(y)
            - (n_left/n) * entropy_counts(y_left)
            - (n_right/n) * entropy_counts(y_right))

y = np.array([1,1,1,1,1,1,1,1,1,0,0,0,0,0])
y_left  = np.array([1,1,1,1,0])
y_right = np.array([1,1,1,1,1,0,0,0,0])

print("Information gain:", information_gain(y, y_left, y_right))
```

---

## 5.6 Perplexity (Language Models)

Perplexity measures how well a language model predicts text:

$$\text{Perplexity} = 2^{H(P,Q)} = 2^{-\frac{1}{N}\sum_i \log_2 P(w_i)}$$

Lower perplexity = better model. A perplexity of $k$ means the model is as confused as if it had to choose uniformly among $k$ options.

```python
def perplexity(log_probs):
    """Compute perplexity from log probabilities."""
    return np.exp(-np.mean(log_probs))

# Simulated: log probs of each token under a language model
log_probs = np.array([-2.1, -1.5, -3.2, -1.8, -2.5, -1.2, -2.8])
ppl = perplexity(log_probs)
print(f"Perplexity: {ppl:.2f}")

# GPT-2 achieves ~29 on WikiText-103
# GPT-4 achieves ~7-10 on many benchmarks
```

**In NLP/LLMs:** Perplexity is the standard evaluation metric for language models. A perplexity of 10 means the model is on average choosing among 10 equally likely next words -- much better than a random model over a 50k vocab (perplexity = 50,000).

---

## 5.7 Summary Table

| Concept | Formula | ML Use |
|---------|--------|--------|
| Entropy $H(P)$ | $-\sum P\log P$ | Uncertainty, decision trees, RL exploration |
| Cross-entropy $H(P,Q)$ | $-\sum P\log Q$ | Classification loss |
| KL Divergence $D_{KL}(P\|Q)$ | $\sum P\log(P/Q)$ | VAE, distillation, PPO |
| Mutual Information $I(X;Y)$ | $H(X) - H(X|Y)$ | Feature selection, contrastive learning |
| Information Gain | $H(S) - H(S|A)$ | Decision tree splits |
| Perplexity | $e^{H(P,Q)}$ | Language model evaluation |

---

## Key Takeaways

- Entropy measures uncertainty. Maximum entropy = uniform distribution.
- Cross-entropy is the standard classification loss. It's the negative log-likelihood under the true distribution.
- KL divergence measures how much one distribution differs from another. Used in VAEs, distillation, and policy optimization.
- Mutual information measures dependence between variables. Great for feature selection and contrastive learning.
- Perplexity is cross-entropy exponentiated -- it's how LLMs are evaluated.
