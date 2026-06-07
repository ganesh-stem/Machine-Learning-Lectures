# Chapter 7: Monte Carlo Methods and Stochastic Processes

Monte Carlo methods use random sampling to solve deterministic or probabilistic problems. They are essential in RL, Bayesian ML, generative models, and anywhere exact computation is intractable.

---

## 7.1 Monte Carlo Basics

**Idea:** Replace hard integrals with sample averages.

$$E[g(X)] = \int g(x)f(x)dx \approx \frac{1}{N}\sum_{i=1}^N g(x_i), \quad x_i \sim f$$

**Error:** Standard error $= \sigma / \sqrt{N}$ regardless of dimensionality! This is why Monte Carlo is preferred in high dimensions.

```python
import numpy as np

# Estimate integral of sin(x) from 0 to pi
def monte_carlo_integrate(f, a, b, n):
    x = np.random.uniform(a, b, n)
    return (b - a) * f(x).mean()

np.random.seed(42)
result = monte_carlo_integrate(np.sin, 0, np.pi, n=100000)
print(f"Monte Carlo: {result:.6f}")   # 2.0
print(f"True value: 2.000000")

# Accuracy improves as sqrt(N)
for n in [100, 1000, 10000, 100000]:
    results = [monte_carlo_integrate(np.sin, 0, np.pi, n) for _ in range(100)]
    print(f"n={n:7d}: mean={np.mean(results):.4f}, std={np.std(results):.6f}")
```

---

## 7.2 Rejection Sampling

Sample from a hard distribution $p(x)$ using an easy distribution $q(x)$.

**Algorithm:**
1. Sample $x \sim q$
2. Sample $u \sim U[0, cq(x)]$
3. Accept $x$ if $u \leq p(x)$, else reject

Where $c$ is chosen so $cq(x) \geq p(x)$ for all $x$.

```python
from scipy.stats import norm, beta as beta_dist

# Sample from Beta(2, 5) using Uniform[0,1] as proposal
target = beta_dist(2, 5)

# Find M: max of p(x)/q(x) where q = Uniform[0,1]
# Max of Beta(2,5) PDF is at mode = (2-1)/(2+5-2) = 0.2
c = target.pdf(0.2)   # ~2.5 (max PDF value)

samples = []
rejected = 0

while len(samples) < 10000:
    x = np.random.uniform(0, 1)
    u = np.random.uniform(0, c)
    if u <= target.pdf(x):
        samples.append(x)
    else:
        rejected += 1

samples = np.array(samples)
acceptance_rate = len(samples) / (len(samples) + rejected)

print(f"Acceptance rate: {acceptance_rate:.4f}")
print(f"Sample mean: {samples.mean():.4f} (true: {target.mean():.4f})")
print(f"Sample std: {samples.std():.4f} (true: {target.std():.4f})")
```

---

## 7.3 Importance Sampling

Estimate $E_p[g(X)]$ when sampling from $p$ is hard but $q$ is easy:

$$E_p[g(X)] = E_q\left[\frac{p(X)}{q(X)}g(X)\right] \approx \frac{1}{N}\sum_{i=1}^N \frac{p(x_i)}{q(x_i)}g(x_i), \quad x_i \sim q$$

The ratio $w(x) = p(x)/q(x)$ is the **importance weight**.

```python
# Estimate E[X^2] under p=N(3,1) using q=N(0,1)
p = norm(loc=3, scale=1)   # target
q = norm(loc=0, scale=1)   # proposal

n = 10000
x = q.rvs(n)                         # sample from proposal
weights = p.pdf(x) / q.pdf(x)        # importance weights
g_x = x**2                           # function of interest

# Importance sampling estimate
is_estimate = (weights * g_x).mean()
true_value = p.mean()**2 + p.var()   # E[X^2] = mu^2 + sigma^2 = 9+1=10
print(f"IS estimate: {is_estimate:.4f}")
print(f"True value: {true_value:.4f}")

# Effective sample size (measures quality of IS)
ess = weights.sum()**2 / (weights**2).sum()
print(f"Effective sample size: {ess:.0f} / {n} ({ess/n:.2%})")
```

**In ML:**
- **Off-policy RL:** Correct for distribution mismatch between behavior and target policy
- **PPO:** Clipped importance ratios prevent large policy updates
- **Self-normalized IS:** More stable variant used in many ML applications

---

## 7.4 Markov Chain Monte Carlo (MCMC)

When rejection and importance sampling are impractical (high dimensions), MCMC constructs a Markov chain whose stationary distribution is the target $p(x)$.

### Metropolis-Hastings Algorithm

```python
def metropolis_hastings(log_target, n_samples, init, step_size=0.5):
    """General MH sampler."""
    current = init
    samples = [current]
    n_accepted = 0

    for _ in range(n_samples):
        # Propose new state (symmetric proposal)
        proposed = current + np.random.randn(*np.array(current).shape) * step_size

        # Acceptance ratio
        log_ratio = log_target(proposed) - log_target(current)
        accept = np.log(np.random.rand()) < log_ratio

        if accept:
            current = proposed
            n_accepted += 1
        samples.append(current.copy())

    print(f"Acceptance rate: {n_accepted/n_samples:.3f}")
    return np.array(samples)

# Sample from bimodal distribution
def log_bimodal(x):
    return np.log(0.5 * norm.pdf(x, -3, 1) + 0.5 * norm.pdf(x, 3, 1))

samples = metropolis_hastings(log_bimodal, n_samples=10000, init=0.0)
burn_in = 1000
samples = samples[burn_in:]

print(f"Mean: {samples.mean():.4f}")  # ~0 (symmetric)
print(f"Std: {samples.std():.4f}")   # ~3.16

# Trace plot analysis
autocorr = np.correlate(samples - samples.mean(), samples - samples.mean(), mode='full')
autocorr = autocorr[len(autocorr)//2:]
autocorr /= autocorr[0]
print(f"Autocorrelation at lag 1: {autocorr[1]:.4f}")
```

### Gibbs Sampling

Sample each variable conditioned on all others. Useful when conditionals are easy.

```python
def gibbs_sampling_bivariate_gaussian(mu, Sigma, n_samples):
    """Gibbs sampler for 2D Gaussian."""
    mu1, mu2 = mu
    s11, s12, s22 = Sigma[0,0], Sigma[0,1], Sigma[1,1]

    x1, x2 = mu1, mu2
    samples = []

    for _ in range(n_samples):
        # Sample x1 | x2
        mu1_cond = mu1 + s12/s22 * (x2 - mu2)
        sigma1_cond = np.sqrt(s11 - s12**2/s22)
        x1 = np.random.normal(mu1_cond, sigma1_cond)

        # Sample x2 | x1
        mu2_cond = mu2 + s12/s11 * (x1 - mu1)
        sigma2_cond = np.sqrt(s22 - s12**2/s11)
        x2 = np.random.normal(mu2_cond, sigma2_cond)

        samples.append([x1, x2])

    return np.array(samples)

mu = np.array([1.0, 2.0])
Sigma = np.array([[2.0, 1.0], [1.0, 2.0]])

samples_gibbs = gibbs_sampling_bivariate_gaussian(mu, Sigma, n_samples=5000)
print(f"Mean: {samples_gibbs.mean(axis=0)}")
print(f"Cov:\n{np.cov(samples_gibbs.T)}")
```

---

## 7.5 Stochastic Processes

A **stochastic process** is a collection of random variables $\{X_t\}$ indexed by time (or another parameter).

### Markov Chains

A stochastic process where the future depends only on the present:

$$P(X_{t+1} | X_t, X_{t-1}, \ldots, X_0) = P(X_{t+1} | X_t)$$

The **transition matrix** $P$ encodes transition probabilities.

```python
# Discrete Markov chain: weather model
# States: {Sunny, Cloudy, Rainy}
P_transition = np.array([
    [0.7, 0.2, 0.1],   # From Sunny
    [0.3, 0.4, 0.3],   # From Cloudy
    [0.2, 0.3, 0.5]    # From Rainy
])

# Simulate weather sequence
def simulate_markov(P, init_state, n_steps):
    state = init_state
    sequence = [state]
    for _ in range(n_steps):
        state = np.random.choice(len(P), p=P[state])
        sequence.append(state)
    return sequence

weather = simulate_markov(P_transition, init_state=0, n_steps=100)
names = {0:'Sunny', 1:'Cloudy', 2:'Rainy'}
print("First 10 days:", [names[w] for w in weather[:10]])

# Stationary distribution: solve pi @ P = pi, sum(pi) = 1
eigenvalues, eigenvectors = np.linalg.eig(P_transition.T)
stationary = np.real(eigenvectors[:, np.isclose(eigenvalues, 1)])[:, 0]
stationary = stationary / stationary.sum()
print(f"Stationary distribution: {dict(zip(names.values(), stationary.round(4)))}")

# Empirical verification
empirical = np.array([weather.count(i) for i in range(3)]) / len(weather)
print(f"Empirical distribution: {empirical.round(4)}")
```

**In ML:**
- **MCMC sampling:** Markov chains whose stationary distribution is the target posterior
- **PageRank:** Random walk on the web graph; stationary distribution = page importance
- **RL:** MDPs (Markov Decision Processes) model sequential decision making

---

## 7.6 Brownian Motion and Diffusion

**Brownian motion** (Wiener process) $W_t$ is a continuous stochastic process:
- $W_0 = 0$
- $W_t - W_s \sim \mathcal{N}(0, t-s)$ for $t > s$
- Increments are independent

```python
# Simulate Brownian motion
def brownian_motion(n_steps, dt=0.01, seed=42):
    np.random.seed(seed)
    increments = np.random.normal(0, np.sqrt(dt), n_steps)
    path = np.concatenate([[0], np.cumsum(increments)])
    return path

paths = [brownian_motion(1000) for _ in range(5)]
print(f"Final values: {[f'{p[-1]:.3f}' for p in paths]}")
```

**In Deep Learning:** Diffusion models (DDPM, Stable Diffusion) are based on stochastic differential equations. Forward process adds Gaussian noise (like Brownian motion), reverse process learns to denoise:

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t I)$$

---

## 7.7 Monte Carlo in Reinforcement Learning

Monte Carlo methods estimate value functions by averaging returns from complete episodes:

$$V(s) = E[G_t | S_t = s] \approx \frac{1}{N}\sum_{i=1}^N G_t^{(i)}$$

Where $G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}$ is the discounted return.

```python
def monte_carlo_policy_evaluation(env_simulate, policy, n_episodes=1000, gamma=0.99):
    """Estimate state values using Monte Carlo."""
    returns = {}   # state -> list of returns
    counts = {}

    for _ in range(n_episodes):
        episode = env_simulate(policy)   # [(state, action, reward), ...]
        G = 0   # return
        visited = set()

        for state, action, reward in reversed(episode):
            G = reward + gamma * G
            if state not in visited:   # first-visit MC
                visited.add(state)
                if state not in returns:
                    returns[state] = []
                    counts[state] = 0
                returns[state].append(G)
                counts[state] += 1

    V = {s: np.mean(returns[s]) for s in returns}
    return V
```

---

## Key Takeaways

- Monte Carlo estimation replaces intractable integrals with sample averages. Error is $O(1/\sqrt{N})$ regardless of dimension.
- Rejection sampling and importance sampling handle simple cases; MCMC handles complex high-dimensional posteriors.
- MCMC (Metropolis-Hastings, Gibbs) constructs a Markov chain converging to the target distribution.
- Markov chains model sequential processes where the future depends only on the present -- foundational to RL and sequential prediction.
- Diffusion models use stochastic differential equations (related to Brownian motion) for generative modeling.
- Monte Carlo underlies policy evaluation in RL, approximate Bayesian inference, and uncertainty quantification.
