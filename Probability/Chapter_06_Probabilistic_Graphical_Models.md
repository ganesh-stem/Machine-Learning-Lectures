# Chapter 6: Probabilistic Graphical Models

Probabilistic graphical models (PGMs) provide a structured way to represent and reason about complex joint distributions. They are the backbone of Bayesian networks, Markov random fields, and modern generative models.

---

## 6.1 Why Graphical Models?

A joint distribution over $d$ binary variables has $2^d - 1$ parameters. For $d=100$: more atoms than in the universe!

Graphical models use **conditional independence structure** to represent the same distribution with far fewer parameters.

### Analogy: A Family Tree

You don't need to know every pairwise relationship in a family. Knowing parent-child relationships tells you everything -- grandparent influences grandchild only through the parent. This sparse structure is what graphical models capture.

---

## 6.2 Bayesian Networks (Directed Graphical Models)

A **Bayesian network** is a directed acyclic graph (DAG) where:
- Nodes = random variables
- Edges = direct dependencies
- Each node has a conditional probability table (CPT) given its parents

### Factorization

$$P(X_1, X_2, \ldots, X_d) = \prod_{i=1}^d P(X_i | \text{Parents}(X_i))$$

### Example: Alarm Network

```
Burglary  Earthquake
    \        /
     Alarm
    /     \
Phone     Radio
```

$$P(B, E, A, P, R) = P(B)P(E)P(A|B,E)P(P|A)P(R|A)$$

Instead of $2^5 - 1 = 31$ parameters, we need far fewer with this structure.

```python
import numpy as np

# Numerical example: simple BN
# P(Rain), P(Sprinkler|Rain), P(Wet|Sprinkler,Rain)

P_Rain = 0.3
P_Sprinkler_given_Rain = {True: 0.01, False: 0.4}
P_Wet_given_Sprinkler_Rain = {
    (True, True): 0.99,
    (True, False): 0.90,
    (False, True): 0.90,
    (False, False): 0.0
}

# P(Wet) via marginalization
P_Wet = 0
for rain in [True, False]:
    for sprinkler in [True, False]:
        P_r = P_Rain if rain else 1 - P_Rain
        P_s = P_Sprinkler_given_Rain[rain] if sprinkler else 1 - P_Sprinkler_given_Rain[rain]
        P_w = P_Wet_given_Sprinkler_Rain[(sprinkler, rain)]
        P_Wet += P_r * P_s * P_w

print(f"P(Wet) = {P_Wet:.4f}")

# Inference: P(Rain | Wet=True) using Bayes
P_Wet_given_Rain_true = sum(
    P_Sprinkler_given_Rain[True] * P_Wet_given_Sprinkler_Rain[(s, True)] +
    (1-P_Sprinkler_given_Rain[True]) * P_Wet_given_Sprinkler_Rain[(not s, True)]
    for s in [True]
)
# More careful calculation:
P_Wet_given_Rain = 0
for sprinkler in [True, False]:
    P_s = P_Sprinkler_given_Rain[True] if sprinkler else 1 - P_Sprinkler_given_Rain[True]
    P_Wet_given_Rain += P_s * P_Wet_given_Sprinkler_Rain[(sprinkler, True)]

P_Rain_given_Wet = P_Wet_given_Rain * P_Rain / P_Wet
print(f"P(Rain | Wet) = {P_Rain_given_Wet:.4f}")
```

---

## 6.3 D-Separation and Conditional Independence

Three fundamental patterns in Bayesian networks:

### Chain: $A \to B \to C$

$A \perp C | B$ (blocked when $B$ is observed)

### Fork: $A \leftarrow B \rightarrow C$

$A \perp C | B$ (blocked when $B$ is observed; common cause explains the correlation)

### Collider: $A \rightarrow B \leftarrow C$

$A \perp C$ (unconditionally independent!) but $A \not\perp C | B$ (observing the effect induces dependence!)

**In ML:** The collider pattern explains **selection bias**. If you condition on "being published" (collider), quality and novelty become negatively correlated even if they're independent in the population.

---

## 6.4 Naive Bayes Classifier

A simple but powerful Bayesian network for classification:

$$P(Y, X_1, \ldots, X_d) = P(Y) \prod_{i=1}^d P(X_i|Y)$$

All features are conditionally independent given the class label.

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Text classification with Naive Bayes (classic application)
# Simulated for demonstration
np.random.seed(42)
n_samples = 1000
n_features = 50

X = np.random.rand(n_samples, n_features)
y = (X[:, 0] + X[:, 1] > 1).astype(int)

# Gaussian Naive Bayes (assumes Gaussian features given class)
gnb = GaussianNB()
from sklearn.model_selection import cross_val_score
scores = cross_val_score(gnb, X, y, cv=5, scoring='accuracy')
print(f"Gaussian NB accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

# Why NB works despite independence assumption:
# Even if independence is wrong, rank ordering of P(Y|X) is often preserved
# This is sufficient for classification!
```

---

## 6.5 Hidden Markov Models (HMMs)

A **Hidden Markov Model** has:
- Hidden states $Z_1, Z_2, \ldots, Z_T$ (Markov chain)
- Observations $X_1, X_2, \ldots, X_T$ (emitted from hidden states)

$$P(Z_1, \ldots, Z_T, X_1, \ldots, X_T) = P(Z_1)\prod_{t=2}^T P(Z_t|Z_{t-1}) \prod_{t=1}^T P(X_t|Z_t)$$

**In ML/NLP:**
- Part-of-speech tagging: hidden states = POS tags, observations = words
- Speech recognition (before deep learning dominated)
- Named entity recognition

```python
from hmmlearn import hmm
import numpy as np

# HMM for sequence modeling (3 hidden states, Gaussian observations)
model = hmm.GaussianHMM(n_components=3, n_iter=100, random_state=42)

# Generate training sequences
np.random.seed(42)
X_seq, lengths = model.sample(n_samples=1000)

# Fit HMM to sequences
model.fit(X_seq, lengths=[len(X_seq)])

# Decode: find most likely hidden state sequence (Viterbi algorithm)
logprob, hidden_states = model.decode(X_seq[:50])
print("Most likely states:", hidden_states[:20])
print("Log probability:", logprob)
```

---

## 6.6 Latent Dirichlet Allocation (LDA)

LDA is a Bayesian generative model for topics in text:

$$P(\text{docs}) = \prod_d \int P(\theta_d | \alpha) \prod_{n} \sum_z P(z_{dn}|\theta_d)P(w_{dn}|z_{dn}, \beta) d\theta_d$$

Where:
- $\theta_d$ = topic distribution for document $d$ (Dirichlet prior)
- $z_{dn}$ = topic assignment for word $n$ in document $d$
- $\beta$ = word distribution for each topic

```python
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# Simulated documents
documents = [
    "machine learning deep neural networks",
    "neural networks training backpropagation",
    "sports football basketball teams",
    "teams players sports champions",
    "deep learning convolutional networks image",
    "image recognition computer vision"
]

vectorizer = CountVectorizer()
X_counts = vectorizer.fit_transform(documents)

lda = LatentDirichletAllocation(n_components=2, random_state=42, max_iter=100)
doc_topics = lda.fit_transform(X_counts)

print("Document-topic distributions:")
for i, topics in enumerate(doc_topics):
    print(f"  Doc {i}: {topics.round(3)}")

print("\nTop words per topic:")
feature_names = vectorizer.get_feature_names_out()
for topic_idx, topic in enumerate(lda.components_):
    top_words = [feature_names[i] for i in topic.argsort()[-5:]]
    print(f"  Topic {topic_idx}: {', '.join(top_words)}")
```

---

## 6.7 Variational Autoencoder (VAE) as a Graphical Model

The VAE is a latent variable model:

```
z  ->  x    (generative model: p(x|z) * p(z))
x  ->  z    (inference model: q(z|x) approximates p(z|x))
```

Generative: $p_\theta(x, z) = p_\theta(x|z)p(z)$

Inference (encoder): $q_\phi(z|x)$ (approximate posterior)

ELBO (Evidence Lower BOund):

$$\mathcal{L} = E_{q(z|x)}[\log p(x|z)] - D_{KL}(q(z|x) \| p(z))$$

```python
import torch
import torch.nn as nn

class VAE(nn.Module):
    def __init__(self, input_dim=784, latent_dim=20):
        super().__init__()

        # Encoder q(z|x)
        self.encoder = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU())
        self.mu = nn.Linear(256, latent_dim)
        self.log_var = nn.Linear(256, latent_dim)

        # Decoder p(x|z)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.log_var(h)

    def reparameterize(self, mu, log_var):
        """Reparameterization trick: z = mu + sigma * epsilon."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)

        # ELBO loss
        recon_loss = nn.functional.binary_cross_entropy(x_recon, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + log_var - mu**2 - log_var.exp())
        return recon_loss + kl_loss, x_recon, mu, log_var
```

---

## Key Takeaways

- Graphical models factorize complex joint distributions using conditional independence structure.
- Bayesian networks use DAGs to represent causal/generative structure. The factorization is the product of CPTs.
- D-separation tells you which variables are conditionally independent given observations.
- Naive Bayes assumes features are conditionally independent given the class -- surprisingly effective for text.
- HMMs model temporal sequences with hidden states (NLP, speech processing).
- LDA is a probabilistic generative model for topic discovery in text.
- VAEs are latent variable models trained using variational inference (ELBO).
