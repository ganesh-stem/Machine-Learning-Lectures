# Chapter 3: Optimization

Optimization is the core computational task in ML -- we minimize a loss function over millions of parameters. This chapter covers the math of optimization: from basic gradient descent to Newton's method to the modern adaptive optimizers used in deep learning.

---

## 3.1 Optimization Fundamentals

We want to find:

$$\theta^* = \arg\min_\theta \mathcal{L}(\theta)$$

### Critical Points

A **critical point** (stationary point) satisfies $\nabla \mathcal{L}(\theta) = 0$.

Types:
- **Local minimum:** $\mathcal{L}(\theta) \leq \mathcal{L}(\theta + \epsilon)$ for small $\epsilon$
- **Global minimum:** $\mathcal{L}(\theta) \leq \mathcal{L}(\theta')$ for all $\theta'$
- **Saddle point:** gradient is zero but it's neither min nor max

**In Deep Learning:** Deep networks have an enormous number of saddle points but (empirically) very few bad local minima. SGD noise helps escape saddle points!

```python
import numpy as np
import matplotlib
matplotlib.use('Agg')

# Visualize different critical points
f = lambda x: x**4 - 4*x**2 + 2

x = np.linspace(-2.5, 2.5, 1000)
y = f(x)

# Critical points: f'(x) = 4x^3 - 8x = 4x(x^2-2) = 0
# x = 0, ±sqrt(2)
crit_x = [0, np.sqrt(2), -np.sqrt(2)]
for xc in crit_x:
    fpp = 12*xc**2 - 8   # f''(x) = 12x^2 - 8
    kind = "local min" if fpp > 0 else "local max" if fpp < 0 else "inflection"
    print(f"x={xc:.4f}: f={f(xc):.4f}, f''={fpp:.4f} -> {kind}")
```

---

## 3.2 Gradient Descent Variants

### Batch Gradient Descent (Full)

$$\theta \leftarrow \theta - \eta \frac{1}{n}\sum_{i=1}^n \nabla \mathcal{L}(\theta; x_i, y_i)$$

Pros: Stable, exact gradient. Cons: Slow for large datasets.

### Stochastic Gradient Descent (SGD)

$$\theta \leftarrow \theta - \eta \nabla \mathcal{L}(\theta; x_i, y_i)$$

One sample at a time. Pros: Fast, noisy updates help escape saddle points. Cons: High variance.

### Mini-Batch SGD (Standard in Practice)

$$\theta \leftarrow \theta - \eta \frac{1}{B}\sum_{i \in \text{batch}} \nabla \mathcal{L}(\theta; x_i, y_i)$$

Batch size $B$ (typically 32-512). Best of both worlds.

```python
def sgd_optimizer(params, grads, lr=0.01):
    """Basic SGD update."""
    return {k: params[k] - lr * grads[k] for k in params}

class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        for k in params:
            params[k] -= self.lr * grads[k]

# Training loop skeleton
def train_epoch(model, data, optimizer, loss_fn, batch_size=32):
    n = len(data)
    indices = np.random.permutation(n)   # shuffle

    total_loss = 0
    for start in range(0, n, batch_size):
        batch_idx = indices[start:start+batch_size]
        x_batch, y_batch = data[batch_idx]

        # Forward
        y_pred = model.forward(x_batch)
        loss = loss_fn(y_pred, y_batch)
        total_loss += loss

        # Backward
        grads = model.backward(y_batch, y_pred)
        optimizer.step(model.params, grads)

    return total_loss / (n // batch_size)
```

---

## 3.3 Momentum

Accelerates SGD by accumulating a velocity vector in directions of persistent gradient:

$$\mathbf{v}_t = \mu \mathbf{v}_{t-1} - \eta \nabla \mathcal{L}(\theta_t)$$
$$\theta_{t+1} = \theta_t + \mathbf{v}_t$$

### Analogy: Rolling a Ball

SGD is like a ball that always goes straight downhill. Momentum is like a ball rolling downhill -- it builds up speed in consistent directions and isn't thrown off by small bumps (noise).

```python
class SGDMomentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocity = {}

    def step(self, params, grads):
        for k in params:
            if k not in self.velocity:
                self.velocity[k] = np.zeros_like(params[k])

            self.velocity[k] = (self.momentum * self.velocity[k]
                                - self.lr * grads[k])
            params[k] += self.velocity[k]

# Numerical comparison: SGD vs Momentum on a pathological function
def optimize(f, grad_f, init, optimizer_class, n_steps=200, **opt_kwargs):
    x = np.array(init, dtype=float)
    history = [x.copy()]
    opt = optimizer_class(**opt_kwargs)
    params = {'x': x}

    for _ in range(n_steps):
        grads = {'x': grad_f(params['x'])}
        opt.step(params, grads)
        history.append(params['x'].copy())

    return np.array(history)

# Rosenbrock function (hard to optimize)
f_ros = lambda x: (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2
grad_ros = lambda x: np.array([
    -2*(1-x[0]) + 100*2*(x[1]-x[0]**2)*(-2*x[0]),
    100*2*(x[1]-x[0]**2)
])

init = np.array([-1.0, 1.0])
hist_sgd = optimize(f_ros, grad_ros, init, SGD, n_steps=500, lr=0.001)
print(f"SGD final f: {f_ros(hist_sgd[-1]):.6f}")
```

---

## 3.4 Adaptive Learning Rate Methods

### AdaGrad

Adapts learning rate per parameter based on historical gradient magnitudes:

$$G_t = G_{t-1} + g_t^2, \quad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{G_t + \epsilon}} g_t$$

Parameters that have large historical gradients get smaller effective learning rates.

Cons: Learning rate monotonically decreases (can stop learning).

### RMSprop

Uses an exponential moving average of squared gradients (fixes AdaGrad's vanishing LR):

$$v_t = \beta v_{t-1} + (1-\beta) g_t^2, \quad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{v_t + \epsilon}} g_t$$

### Adam (Adaptive Moment Estimation)

Combines momentum and RMSprop. Most popular optimizer in deep learning:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \quad \text{(1st moment: mean)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \quad \text{(2nd moment: uncentered variance)}$$

Bias correction:

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

$$\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

Default: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 0.001$

```python
class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}   # first moment
        self.v = {}   # second moment
        self.t = 0    # timestep

    def step(self, params, grads):
        self.t += 1
        for k in params:
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])

            g = grads[k]

            # Update biased moments
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g**2

            # Bias-corrected moments
            m_hat = self.m[k] / (1 - self.beta1**self.t)
            v_hat = self.v[k] / (1 - self.beta2**self.t)

            # Update parameters
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

# AdamW: Adam with decoupled weight decay (default in most modern training)
class AdamW(Adam):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        super().__init__(lr, beta1, beta2, eps)
        self.weight_decay = weight_decay

    def step(self, params, grads):
        self.t += 1
        for k in params:
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])

            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g**2
            m_hat = self.m[k] / (1 - self.beta1**self.t)
            v_hat = self.v[k] / (1 - self.beta2**self.t)

            # Decoupled weight decay (not through adaptive term!)
            params[k] -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
                         + self.weight_decay * self.lr * params[k])
```

---

## 3.5 Learning Rate Schedules

The learning rate $\eta$ is often scheduled to decrease during training.

```python
class LearningRateScheduler:
    def __init__(self, optimizer, schedule_fn):
        self.optimizer = optimizer
        self.schedule_fn = schedule_fn
        self.step_count = 0

    def step(self, params, grads):
        self.step_count += 1
        self.optimizer.lr = self.schedule_fn(self.step_count)
        self.optimizer.step(params, grads)

# Common schedules
def cosine_schedule(step, total_steps=1000, min_lr=1e-6, max_lr=1e-3):
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * step / total_steps))

def warmup_cosine(step, warmup_steps=100, total_steps=1000, max_lr=1e-3):
    if step < warmup_steps:
        return max_lr * step / warmup_steps   # linear warmup
    return cosine_schedule(step - warmup_steps, total_steps - warmup_steps, max_lr=max_lr)

# Visualize schedules
steps = np.arange(1000)
cos_lrs = [cosine_schedule(s, 1000) for s in steps]
warmup_lrs = [warmup_cosine(s, 100, 1000) for s in steps]

print(f"Cosine: {cos_lrs[0]:.6f} -> {cos_lrs[-1]:.6f}")
print(f"Warmup+Cosine: {warmup_lrs[0]:.8f} -> {warmup_lrs[100]:.6f} -> {warmup_lrs[-1]:.8f}")
```

---

## 3.6 Convexity

A function is **convex** if:

$$f(\lambda x + (1-\lambda)y) \leq \lambda f(x) + (1-\lambda)f(y) \quad \forall \lambda \in [0,1]$$

For convex functions:
- Every local minimum is a global minimum
- Gradient descent converges to the global optimum

**In ML:**
- Linear regression (MSE loss) is convex
- Logistic regression (log loss) is convex
- Neural networks are NOT convex (non-linear activations)

```python
def is_convex_numerical(f, a, b, n_points=1000):
    """Numerically check convexity on interval [a, b]."""
    x_vals = np.linspace(a, b, n_points)
    y_vals = f(x_vals)

    for i in range(len(x_vals)):
        for j in range(i+1, len(x_vals), 50):   # sample pairs
            lam = 0.5
            midpoint = lam * x_vals[i] + (1-lam) * x_vals[j]
            f_mid = f(np.array([midpoint]))[0]
            f_chord = lam * y_vals[i] + (1-lam) * y_vals[j]

            if f_mid > f_chord + 1e-10:   # allows for numerical error
                return False
    return True

f_convex = lambda x: x**2          # convex
f_non_convex = lambda x: np.cos(x) # non-convex

print("x^2 is convex:", is_convex_numerical(lambda x: x**2, -5, 5))
print("cos(x) is convex:", is_convex_numerical(np.cos, 0, 5))
```

---

## 3.7 Newton's Method

Uses curvature (Hessian) for faster convergence:

$$\theta_{t+1} = \theta_t - H^{-1} \nabla \mathcal{L}(\theta_t)$$

Pros: Quadratic convergence (much faster than gradient descent).
Cons: Computing and inverting $H$ is $O(n^3)$ for $n$ parameters. Infeasible for deep learning!

**Quasi-Newton (L-BFGS):** Approximates $H^{-1}$ efficiently. Used for small-to-medium ML models (e.g., logistic regression in scikit-learn).

```python
from scipy.optimize import minimize

# Using L-BFGS via scipy
def rosenbrock(x):
    return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2

def rosenbrock_grad(x):
    df_dx0 = -2*(1-x[0]) - 400*x[0]*(x[1]-x[0]**2)
    df_dx1 = 200*(x[1]-x[0]**2)
    return np.array([df_dx0, df_dx1])

result = minimize(rosenbrock, x0=[-1, 1], jac=rosenbrock_grad, method='L-BFGS-B')
print(f"L-BFGS optimum: {result.x}")        # ~[1, 1]
print(f"f at optimum: {result.fun:.10f}")    # ~0
print(f"Iterations: {result.nit}")          # much fewer than SGD!
```

---

## 3.8 Gradient Clipping

Prevents exploding gradients by capping the gradient norm:

$$g \leftarrow g \cdot \frac{\text{max\_norm}}{\max(\|g\|, \text{max\_norm})}$$

```python
def clip_gradients(grads, max_norm=1.0):
    """Clip gradients to have norm <= max_norm."""
    total_norm = np.sqrt(sum(np.sum(g**2) for g in grads.values()))

    if total_norm > max_norm:
        clip_coef = max_norm / total_norm
        return {k: g * clip_coef for k, g in grads.items()}
    return grads

# PyTorch way:
# torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

## 3.9 Optimizer Comparison

| Optimizer | Memory | Convergence | LR Sensitivity | When to Use |
|-----------|--------|------------|----------------|-------------|
| SGD | O(1) | Slow | High | Simple models, image classification with tuned LR |
| SGD + Momentum | O(n) | Medium | Medium | Image classification (common with LR schedule) |
| AdaGrad | O(n) | Good (sparse) | Low | Sparse features, NLP |
| RMSprop | O(n) | Good | Low | RNNs |
| Adam | O(2n) | Good | Low | Default choice for most tasks |
| AdamW | O(2n) | Best | Low | Transformers, BERT, GPT |
| L-BFGS | O(n^2) | Excellent | Very low | Small models, logistic regression |

---

## Key Takeaways

- Gradient descent minimizes loss by following the negative gradient. Step size is the learning rate.
- Mini-batch SGD is the standard: balances computational efficiency with gradient quality.
- Momentum accelerates SGD by accumulating velocity. Helps navigate saddle points and flat regions.
- Adam combines momentum (first moment) and adaptive learning rates (second moment). Default choice.
- AdamW decouples weight decay from the adaptive term -- use it for transformers.
- Learning rate schedules (cosine, warmup) are crucial for achieving the best performance.
- Newton's method is much faster theoretically but impractical for deep learning. L-BFGS is a practical quasi-Newton approximation for smaller models.
