# Chapter 5: Automatic Differentiation and Backpropagation

Backpropagation is the algorithm that makes deep learning possible. It's the chain rule applied efficiently through a computation graph. This chapter builds deep understanding from first principles.

---

## 5.1 The Computation Graph

Every computation in a neural network can be represented as a **directed acyclic graph** (DAG):
- **Nodes:** Variables (inputs, intermediate values, output/loss)
- **Edges:** Operations (addition, multiplication, activations)

```python
import numpy as np

# Forward pass as computation graph
# z = w * x + b, loss = (z - y)^2

w, x, b, y = 2.0, 3.0, 1.0, 8.0

# Computation graph
node_wx = w * x        # node: multiplication
node_z = node_wx + b   # node: addition
node_diff = node_z - y # node: subtraction
node_loss = node_diff**2  # node: square

print(f"z = {node_z}")       # 7.0
print(f"loss = {node_loss}") # 1.0
```

---

## 5.2 Forward Mode vs Reverse Mode AD

### Forward Mode

Compute derivatives alongside the forward pass. Efficient when $n_{inputs} \ll n_{outputs}$.

### Reverse Mode (Backpropagation)

Compute derivatives from output backward. Efficient when $n_{inputs} \gg n_{outputs}$.

**For ML:** We have $n_{inputs}$ = millions of parameters, $n_{outputs}$ = 1 (the loss). Reverse mode is the right choice!

---

## 5.3 Backpropagation from Scratch

The chain rule in reverse mode:

$$\frac{\partial \mathcal{L}}{\partial x} = \sum_{\text{children } c} \frac{\partial \mathcal{L}}{\partial c} \cdot \frac{\partial c}{\partial x}$$

Each node propagates gradients backward through its local Jacobian.

```python
class Value:
    """Autograd scalar value (mini-PyTorch for illustration)."""
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad    # d(a+b)/da = 1
            other.grad += 1.0 * out.grad   # d(a+b)/db = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad   # d(a*b)/da = b
            other.grad += self.data * out.grad   # d(a*b)/db = a
        out._backward = _backward
        return out

    def __pow__(self, n):
        out = Value(self.data**n, (self,), f'**{n}')

        def _backward():
            self.grad += n * (self.data**(n-1)) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'ReLU')

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        """Compute gradients via reverse mode AD (backprop)."""
        # Topological sort
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0   # d(loss)/d(loss) = 1
        for node in reversed(topo):
            node._backward()

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

# Test our mini-autograd
w = Value(2.0, label='w')
x = Value(3.0, label='x')
b = Value(1.0, label='b')
y = Value(8.0, label='y')

z = w * x + b            # z = 7.0
diff = z + (y * -1)      # diff = -1.0
loss = diff ** 2          # loss = 1.0

loss.backward()

print(f"loss = {loss.data}")
print(f"dL/dw = {w.grad}")   # should be 2 * diff * x = 2*(-1)*3 = -6
print(f"dL/db = {b.grad}")   # should be 2 * diff * 1 = -2

# Verify with finite differences
def numerical_grad(param, forward_fn, h=1e-7):
    orig = param.data
    param.data = orig + h
    fplus = forward_fn()
    param.data = orig - h
    fminus = forward_fn()
    param.data = orig
    return (fplus - fminus) / (2*h)

def forward():
    z = w.data * x.data + b.data
    return (z - y.data)**2

print(f"\nNumerical dL/dw: {numerical_grad(w, forward):.4f}")  # should match w.grad
print(f"Numerical dL/db: {numerical_grad(b, forward):.4f}")  # should match b.grad
```

---

## 5.4 Backpropagation Through a Neural Network

```python
import numpy as np

class NeuralNet:
    """2-layer neural net with manual backprop."""

    def __init__(self, d_in, d_hidden, d_out, lr=0.01):
        # Xavier initialization
        self.W1 = np.random.randn(d_in, d_hidden) * np.sqrt(2/(d_in+d_hidden))
        self.b1 = np.zeros(d_hidden)
        self.W2 = np.random.randn(d_hidden, d_out) * np.sqrt(2/(d_hidden+d_out))
        self.b2 = np.zeros(d_out)
        self.lr = lr

    def relu(self, x):
        return np.maximum(0, x)

    def relu_grad(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def forward(self, X):
        """Forward pass: store intermediate values for backprop."""
        self.X = X                              # input
        self.Z1 = X @ self.W1 + self.b1        # pre-activation layer 1
        self.A1 = self.relu(self.Z1)           # activation layer 1
        self.Z2 = self.A1 @ self.W2 + self.b2  # pre-activation layer 2
        self.A2 = self.softmax(self.Z2)         # output probabilities
        return self.A2

    def cross_entropy_loss(self, y_pred, y_true_onehot):
        return -np.mean(np.sum(y_true_onehot * np.log(y_pred + 1e-9), axis=1))

    def backward(self, y_true_onehot):
        """Backward pass: chain rule through all layers."""
        n = len(self.X)

        # dL/dZ2: gradient of cross-entropy + softmax combined
        dZ2 = (self.A2 - y_true_onehot) / n  # (n, d_out)

        # Gradients for W2, b2
        dW2 = self.A1.T @ dZ2               # (d_hidden, d_out)
        db2 = dZ2.sum(axis=0)               # (d_out,)

        # Backprop through ReLU layer
        dA1 = dZ2 @ self.W2.T               # (n, d_hidden)
        dZ1 = dA1 * self.relu_grad(self.Z1) # (n, d_hidden)

        # Gradients for W1, b1
        dW1 = self.X.T @ dZ1               # (d_in, d_hidden)
        db1 = dZ1.sum(axis=0)              # (d_hidden,)

        # Update parameters (SGD)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

# Train on XOR problem
X_xor = np.array([[0,0], [0,1], [1,0], [1,1]], dtype=float)
y_xor = np.array([[1,0], [0,1], [0,1], [1,0]], dtype=float)  # classes: not-XOR, XOR

np.random.seed(42)
net = NeuralNet(2, 8, 2, lr=0.1)

for epoch in range(2000):
    y_pred = net.forward(X_xor)
    loss = net.cross_entropy_loss(y_pred, y_xor)
    net.backward(y_xor)

    if epoch % 500 == 0:
        preds = np.argmax(y_pred, axis=1)
        acc = np.mean(preds == np.argmax(y_xor, axis=1))
        print(f"Epoch {epoch}: loss={loss:.4f}, acc={acc:.4f}")
```

---

## 5.5 Gradient Flow Analysis

### Vanishing Gradients

In deep networks, gradients can shrink exponentially:

$$\frac{\partial \mathcal{L}}{\partial W_1} = \frac{\partial \mathcal{L}}{\partial h_L} \cdot \prod_{k=2}^{L} \frac{\partial h_k}{\partial h_{k-1}} \cdot \frac{\partial h_1}{\partial W_1}$$

If each $\|\partial h_k / \partial h_{k-1}\| < 1$ (e.g., sigmoid saturates), the product shrinks to 0.

```python
# Demonstrate vanishing gradients
n_layers = 20
grad = 1.0

# Sigmoid activations: max gradient is 0.25 at x=0
sigmoid_max_grad = 0.25

print("Gradient magnitude through layers:")
for layer in range(n_layers):
    grad *= sigmoid_max_grad   # each sigmoid layer multiplies by at most 0.25
    print(f"Layer {layer+1:2d}: {grad:.2e}")
# Gradient for deep networks with sigmoid: essentially 0
```

### Solutions to Vanishing Gradients

```python
# ReLU: gradient is exactly 1 for positive inputs (no shrinkage)
relu_grad_in_positive_region = 1.0

grad = 1.0
for layer in range(20):
    grad *= relu_grad_in_positive_region   # stays at 1!
print(f"\nWith ReLU after {20} layers: {grad:.4f}")   # 1.0

# Batch Normalization: renormalizes activations, prevents gradient issues
# Residual connections: gradient can bypass layers (identity shortcut)
# Skip connection gradient: dL/dh = dL/d(h + F(h)) = dL/d_output * (1 + dF/dh)
# The "1" ensures gradient is at least 1, preventing vanishing!
```

### Exploding Gradients

```python
# RNNs: gradients through time involve matrix powers
W_rnn = np.array([[1.1, 0.1], [0.0, 1.1]])   # eigenvalue > 1
T = 20  # sequence length

grad_T = np.eye(2)
for t in range(T):
    grad_T = grad_T @ W_rnn
    norm = np.linalg.norm(grad_T)
    if t % 5 == 0:
        print(f"After {t+1} steps, gradient norm: {norm:.2f}")
# Grows exponentially -> exploding gradients!
```

---

## 5.6 PyTorch Automatic Differentiation

```python
import torch
import torch.nn as nn

# PyTorch builds the computation graph dynamically
x = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=False)
W = torch.randn(3, 4, requires_grad=True)
b = torch.zeros(4, requires_grad=True)

# Forward pass (builds graph)
z = x @ W + b           # (1, 4)
a = torch.relu(z)       # (1, 4)
loss = a.sum()

# Backward pass (traverses graph in reverse)
loss.backward()

print("W.grad:", W.grad)   # dL/dW
print("b.grad:", b.grad)   # dL/db

# Gradient accumulates: zero it before each step!
W.grad.zero_()
b.grad.zero_()

# In training loop:
# optimizer.zero_grad()   # zeros all parameter gradients
# loss.backward()         # computes gradients
# optimizer.step()        # updates parameters

# torch.no_grad() disables gradient tracking (for inference)
with torch.no_grad():
    y_pred = x @ W + b  # no graph built, faster
```

---

## 5.7 Gradient Checkpointing

For very large models, storing all intermediate activations (needed for backprop) requires too much memory. **Gradient checkpointing** trades memory for compute by recomputing activations during the backward pass.

```python
import torch
from torch.utils.checkpoint import checkpoint

class LargeLayer(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        return self.net(x)

# Without checkpointing: stores all intermediate activations
# With checkpointing: recomputes forward pass during backward

class MemoryEfficientModel(nn.Module):
    def __init__(self, n_layers=24):
        super().__init__()
        self.layers = nn.ModuleList([LargeLayer() for _ in range(n_layers)])

    def forward(self, x):
        for layer in self.layers:
            # checkpoint saves ~50% memory by recomputing activations
            x = checkpoint(layer, x, use_reentrant=False)
        return x
```

---

## 5.8 Summary: Backpropagation at Different Layers

| Layer Type | Forward | Backward |
|-----------|---------|---------|
| Linear $z = Wx + b$ | $z = Wx + b$ | $\frac{\partial L}{\partial W} = \delta \cdot x^T$, $\frac{\partial L}{\partial x} = W^T \delta$ |
| ReLU $a = \max(0, z)$ | $a = \max(0, z)$ | $\frac{\partial L}{\partial z} = \delta \odot (z > 0)$ |
| Sigmoid $s = \sigma(z)$ | $s = 1/(1+e^{-z})$ | $\frac{\partial L}{\partial z} = \delta \odot s(1-s)$ |
| Softmax + CE | $p = softmax(z)$, $L = CE(p,y)$ | $\frac{\partial L}{\partial z} = (p - y)/n$ |
| BatchNorm | normalize + scale/shift | complex but tractable |

---

## Key Takeaways

- Backpropagation is the chain rule applied in reverse through a computation graph.
- Every operation stores its local gradient; backprop multiplies them together along the path.
- Vanishing gradients occur when layer Jacobians have eigenvalues < 1 (sigmoid in deep nets). ReLU, skip connections, and layer normalization fix this.
- Exploding gradients occur when Jacobians have eigenvalues > 1 (RNNs over long sequences). Gradient clipping is the standard fix.
- PyTorch/TensorFlow build dynamic computation graphs and automatically compute gradients via reverse-mode AD.
- Gradient checkpointing trades compute for memory -- essential for training very large models.
