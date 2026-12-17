<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/deoliveirajoshua/torchtangents/main/imgs/logo_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/deoliveirajoshua/torchtangents/main/imgs/logo_light.svg">
    <img alt="TorchTangents: Neural Tangent Kernels in PyTorch" src="https://raw.githubusercontent.com/deoliveirajoshua/torchtangents/main/imgs/logo_light.svg" width="600">
  </picture>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.03000"><img src="https://img.shields.io/badge/arXiv-2612.03000-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv" /></a>
  <a href="https://pypi.org/project/torchtangents/"><img src="https://img.shields.io/pypi/v/torchtangents.svg?logo=pypi" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/torchtangents/"><img src="https://img.shields.io/pypi/pyversions/torchtangents.svg?logo=python" alt="Python Versions" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg?logo=pytorch" alt="PyTorch 2.2+" /></a>
  <a href="https://github.com/deoliveirajoshua/torchtangents/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License" /></a>
  <a href="https://app.codspeed.io/deoliveirajoshua/torchtangents?utm_source=badge"><img src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" alt="CodSpeed"/></a>
</p>

> **News:** Accepted for presentation at the **NeurIPS 2026 Workshop on Optimization for Machine Learning (OPT 2026)** — [*TorchTangents: An Accessible Bridge for Architecture-Preconditioned Optimizers*](https://neurips.cc/virtual/2026/161547) ([OpenReview](https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/OPT)).

[arXiv Version](https://arxiv.org/abs/2612.03000)

<p align="left">
  <a href="#installation">Installation</a> |
  <a href="#30-second-quickstart">Quickstart</a> |
  <a href="#package-architecture">Architecture</a> |
  <a href="#core-usage-recipes">Examples</a> |
  <a href="#performance">Performance</a> 
</p>

**TorchTangents** (`torchtangents`) is a **PyTorch-native** library for exact infinite-width NNGP and NTK computation. Designed as an actively maintained PyTorch successor to Google's archived JAX [neural-tangents](https://github.com/google/neural-tangents), it lifts standard `torch.nn.Module` networks into closed-form, autograd-compatible kernels without architectural rewrites. `torchtangents` delivers fast eager-mode or compiled evaluation of NTK-driven signals.

---

## Installation

### From PyPI
```bash
pip install torchtangents
```

### From GitHub Source
```bash
git clone https://github.com/deoliveirajoshua/torchtangents.git
cd torchtangents
pip install -e .
```

For running PyTorch-vs-JAX parity tests or benchmarks, see the **[Developer & Benchmark Installation Guide](DEVELOPER_INSTALL.md)**.

**Requirements:** Python >= 3.9, PyTorch >= 2.2, NumPy >= 1.20

---

## 30-Second Quickstart

```python
import torch
import torch.nn as nn
import torchtangents as tt

x_train = torch.randn(16, 10)
y_train = torch.randn(16, 2).to(torch.float64)
x_test  = torch.randn(4, 10)

# 1. Build a dual-mode TorchTangents model (drop-in replacement for torch.nn)
model = tt.nn.Sequential(
    tt.nn.Linear(10, 128),
    tt.nn.ReLU(),
    tt.nn.Linear(128, 2),
)
out   = model(x_test)                              # Finite-width forward pass: (4, 2)
k_inf = model.inf_kernel(x_train, x_test)          # Infinite-width NNGP & NTK: (16, 4)
k_emp = model.empirical_ntk(x_train, x_test)       # Finite-width empirical NTK: (16, 4, 2, 2)

# 2. Or lift ANY existing vanilla PyTorch model in one line via torch.fx
vanilla_model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 2))
lifted_model  = tt.convert.lift(vanilla_model)
k_lifted      = lifted_model.inf_kernel(x_train, x_test, get="ntk")  # Shape: (16, 4)

# 3. Train an infinitely wide network in closed form (zero training loop!)
k_tr_tr = model.inf_kernel(x_train, None, get=("nngp", "ntk"))
k_te_tr = model.inf_kernel(x_test, x_train, get=("nngp", "ntk"))
gp_pred = tt.predict.gp_inference(k_tr_tr, y_train, diag_reg=1e-4)
y_pred  = gp_pred(get="ntk", k_test_train=k_te_tr).mean              # Shape: (4, 2)
```

---

## Package Architecture

`torchtangents` is organized into four core submodules:

| Submodule | Role | When to Use |
| :--- | :--- | :--- |
| **[`torchtangents.nn`](torchtangents/nn.py)** | Stateful `torch.nn.Module` drop-in layers (`Linear`, `Conv2d`, `ReLU`, `Sequential`, etc.) | When you want **both** standard finite-width forward passes (`model(x)`), `.empirical_ntk()`, and exact infinite-width kernels (`model.inf_kernel(x1, x2)`). |
| **[`torchtangents.stax`](torchtangents/stax.py)** | Stateless functional kernel layers (mirrors `neural_tangents.stax`) | When you **only** need analytical infinite-width kernels (`kernel_fn(x1, x2)`) without allocating finite-width layer weights. |
| **[`torchtangents.convert`](torchtangents/convert.py)** | Automatic PyTorch-to-TorchTangents conversion (`lift`, `make_tangential`, `infinite_analog`, `inject`, `optimize_model`) | When you already have a vanilla `torch.nn.Module` (including residual/branched graphs) and want its infinite-width or empirical NTK without rewriting it. |
| **[`torchtangents.predict`](torchtangents/predict.py)** | Closed-form infinite-width training & Bayesian GP inference (`gp_inference`, `gradient_descent_mse`, `gradient_descent`) | When you want exact infinite-width test predictions at $t = \infty$ or any continuous training time $t$ without running an optimizer loop. |

---

## Theory at a Glance

### 1. Finite-Width (Empirical) NTK: Dot Product in Gradient Space
For a parameterized neural network $f(x; \theta) \in \mathbb{R}^K$ with finite width and parameters $\theta \in \mathbb{R}^P$, the **Empirical Neural Tangent Kernel** (`model.empirical_ntk(x1, x2)`) measures how a gradient step at input $x'$ changes the network's output at $x$. Mathematically, it is the inner product of the per-sample parameter Jacobians in gradient space:

$$\hat{\Theta}(x, x') = \left\langle \nabla_\theta f(x; \theta),\, \nabla_\theta f(x'; \theta) \right\rangle = \sum_{p=1}^{P} \frac{\partial f(x; \theta)}{\partial \theta_p} \left(\frac{\partial f(x'; \theta)}{\partial \theta_p}\right)^\top \in \mathbb{R}^{K \times K}$$

At finite width, $\hat{\Theta}(x, x')$ depends on the random initialization of $\theta$ and evolves non-linearly during training.

### 2. Infinite-Width Limit: Layer-Wise Recursive NNGP & NTK
As the hidden layer widths approach infinity ($n_1, \dots, n_{L-1} \to \infty$) under NTK parameterization, two remarkable simplifications occur:
1. **At Initialization (NNGP)**: Pre-activations at each layer $\ell$ converge by the Central Limit Theorem to an exact zero-mean Gaussian Process with covariance kernel $\Sigma^{(\ell)}(x, x')$.
2. **During Training (NTK)**: The empirical kernel $\hat{\Theta}(x, x')$ converges deterministically to a scalar-output multiple $\Theta^{(L)}(x, x') \otimes I_K$ that remains **constant (frozen)** throughout gradient descent.

Both $\Sigma^{(L)}$ and $\Theta^{(L)}$ are computed analytically (`model.inf_kernel(x1, x2)`) via a closed-form layer-by-layer recursion:

- **Base Case (First Linear Layer)**:
  $$\Sigma^{(1)}(x, x') = \frac{\sigma_w^2}{d_{\text{in}}} \langle x, x' \rangle + \sigma_b^2, \qquad \Theta^{(1)}(x, x') = \Sigma^{(1)}(x, x')$$

- **Recursive Step (Layer $\ell \to \ell + 1$ with nonlinearity $\phi$)**:
  $$\Sigma^{(\ell+1)}(x, x') = \sigma_w^2 \, \mathbb{E}_{(u, v) \sim \mathcal{N}\left(0,\, \Lambda^{(\ell)}(x, x')\right)} \Big[\phi(u)\,\phi(v)\Big] + \sigma_b^2$$
  $$\Theta^{(\ell+1)}(x, x') = \Sigma^{(\ell+1)}(x, x') + \sigma_w^2 \, \dot{\Sigma}^{(\ell+1)}(x, x') \, \Theta^{(\ell)}(x, x')$$

where the derivative covariance is

$$\dot{\Sigma}^{(\ell+1)}(x, x') = \mathbb{E}_{(u, v) \sim \mathcal{N}\left(0,\, \Lambda^{(\ell)}(x, x')\right)} \Big[\dot{\phi}(u)\,\dot{\phi}(v)\Big], \qquad \Lambda^{(\ell)}(x, x') = \begin{pmatrix} \Sigma^{(\ell)}(x, x) & \Sigma^{(\ell)}(x, x') \\ \Sigma^{(\ell)}(x', x) & \Sigma^{(\ell)}(x', x') \end{pmatrix}$$

### 3. Closed-Form Infinite-Width Training
Because $\Theta^{(L)}$ is constant during training in the infinite-width limit, training a deep network with continuous-time gradient descent under MSE loss reduces to linear ODE dynamics with an exact closed-form solution at $t \to \infty$:

$$\mu(x^{\star}) = \Theta^{(L)}(x^{\star}, X) \Big(\Theta^{(L)}(X, X) + \lambda I\Big)^{-1} Y$$

where $(X, Y)$ is the training dataset, $x^{\star}$ is the test input, and $\lambda$ is ridge regularization.

---

## Core Usage Recipes

All examples below have standalone runnable scripts in [`examples/`](examples/).

### 1. Stateful (`tt.nn`) vs. Stateless (`tt.stax`) Construction
See [`examples/1_model_construction.py`](examples/1_model_construction.py):
```python
import torch
import torchtangents as tt

x1, x2 = torch.randn(4, 10), torch.randn(2, 10)

# Option A: Stateful PyTorch-style module (finite forward + infinite kernel)
model = tt.nn.Sequential(tt.nn.Linear(10, 128), tt.nn.ReLU(), tt.nn.Linear(128, 5))
out  = model(x1)                   # Finite-width forward pass: (4, 5)
k_nn = model.inf_kernel(x1, x2)    # Infinite-width NNGP & NTK: (4, 2)

# Option B: Stateless functional stax (infinite kernel only, zero weights allocated)
kernel_fn = tt.stax.Sequential(tt.stax.Linear(128), tt.stax.ReLU(), tt.stax.Linear(5))
k_stax    = kernel_fn(x1, x2)      # Identical NNGP & NTK:      (4, 2)
```

### 2. Kernel Utilities: Empirical NTK, Input Gradients & Hessians
See [`examples/2_kernel_utilities.py`](examples/2_kernel_utilities.py):
```python
x1 = torch.randn(2, 10, requires_grad=True)
x2 = torch.randn(3, 10)

# Analytical infinite-width kernel vs. finite-width empirical NTK
k_inf = model.inf_kernel(x1, x2)     # k_inf.nngp: (2, 3), k_inf.ntk: (2, 3)
k_emp = model.empirical_ntk(x1, x2)  # Shape: (2, 3, 5, 5) -> (N1, N2, Out, Out)

# First-order Jacobians and second-order Hessians of the infinite-width NTK w.r.t. x1
grad_pairs = model.ntk_gradient(x1, x2, mode="all_pairs")  # Shape: (2, 3, 10)
grad_gram  = model.ntk_gradient(x1, x2, mode="gram")       # Shape: (2, 10)
hess_pairs = model.ntk_hessian(x1, x2, mode="all_pairs")   # Shape: (2, 3, 10, 10)
hess_gram  = model.ntk_hessian(x1, x2, mode="gram")        # Shape: (2, 10, 2, 10)
```

### 3. Lifting Existing Vanilla PyTorch Models
See [`examples/3_model_lifting.py`](examples/3_model_lifting.py) and [`examples/example_auto_converter.py`](examples/example_auto_converter.py):
```python
import torch.nn as nn

class ResMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(10, 16)
        self.fc2  = nn.Linear(16, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h)) + h  # Residual skip connection traces automatically
        return self.head(h)

# Lift into a dual-mode StaxModule
import torchtangents as tt
lifted = tt.convert.lift(ResMLP())
ntk    = lifted.inf_kernel(x1, x2, get="ntk")  # Shape: (2, 3)

# Or extract a lightweight stateless kernel function
kernel_fn = tt.convert.infinite_analog(ResMLP())
ntk       = kernel_fn(x1, x2, get="ntk")       # Shape: (2, 3)
```

### 4. Closed-Form Infinite-Width Training & GP Inference
See [`examples/5_infinite_width_prediction.py`](examples/5_infinite_width_prediction.py):
```python
x_train = torch.randn(16, 8)
y_train = torch.sin(x_train[:, :1]).to(torch.float64)
x_test  = torch.randn(4, 8)

kernel_fn     = tt.stax.Sequential(tt.stax.Linear(256), tt.stax.ReLU(), tt.stax.Linear(1))
k_train_train = kernel_fn(x_train, None, get=("nngp", "ntk"))
k_test_train  = kernel_fn(x_test, x_train, get=("nngp", "ntk"))

# Exact Bayesian NNGP & NTK posterior mean
gp_predict = tt.predict.gp_inference(k_train_train, y_train, diag_reg=1e-4)
ntk_mean   = gp_predict(get="ntk", k_test_train=k_test_train).mean   # Shape: (4, 1)

# Exact continuous-time gradient descent trajectory at finite time t=1.0
gd_predict = tt.predict.gradient_descent_mse(k_train_train, y_train, diag_reg=1e-4)
fx_tr, fx_te = gd_predict(
    t=1.0,
    fx_train_0=torch.zeros_like(y_train),
    fx_test_0=torch.zeros(len(x_test), 1, dtype=torch.float64),
    k_test_train=k_test_train,
)
```

### 5. Mini-Batching & `torch.compile` Acceleration
See [`examples/6_batched_and_compiled_kernels.py`](examples/6_batched_and_compiled_kernels.py):
```python
# Compute exact kernels in mini-batches to fit large datasets in GPU memory
batched_kernel_fn = tt.stax.batch(kernel_fn, batch_size=8)
k_batched         = batched_kernel_fn(x_train, x_test, get=("nngp", "ntk"))

# Fuse and accelerate kernel evaluation with torch.compile
compiled_kernel_fn = tt.convert.optimize_model(kernel_fn)
k_compiled         = compiled_kernel_fn(x_train, x_test, get=("nngp", "ntk"))
```

---

## Platform Support

- **OS:** Windows, Windows + WSL2, Linux
- **Hardware:** CPU, or CPU + NVIDIA GPUs (CUDA 12.x or later)

---

## Performance

Runtime benchmarks comparing `TorchTangents` (**tt**) against Google's JAX-based `neural-tangents` (**nt**) for computing exact infinite-width analytical NTK Gram matrices across three standard architectures (see [`benchmarking/benchmark.py`](benchmarking/benchmark.py) and [`benchmarking/benchmark_neural_tangents.py`](benchmarking/benchmark_neural_tangents.py)):

1. **MLP** (`--model mlp`): 10-layer ReLU MLP (width 512, 10-class output) on inputs in $\mathbb{R}^{64}$ (`batch_size=128`).
2. **CNN** (`--model cnn`): Three `Conv2d`–`ReLU` blocks (32, 64, 128 channels, $3 \times 3$ kernels, `SAME` padding), $2 \times 2$ average pooling, and 10-class linear readout on $3 \times 32 \times 32$ images (`batch_size=4`).
3. **WideResNet** (`--model resnet`): WideResNet ($k = 1$, `block_size=1`) with an initial 16-channel $3 \times 3$ convolution, three residual groups (16, 32, 64 channels with stride-$(2, 2)$ downsampling and projection shortcuts), $8 \times 8$ average pooling, and 10-class linear readout on $3 \times 32 \times 32$ images (`batch_size=4`).


### Uncompiled Runtime (`mean ± std` per NTK entry)

In uncompiled execution, `TorchTangents` consistently outperforms `neural-tangents` across every architecture, GPU, and precision (`10.9–17.9×` faster on MLP, `1.2–5.5×` faster on CNN, and `3.7–15.6×` faster on WideResNet) with substantially lower run-to-run variance:

| Hardware | Prec. | MLP ($\mu\text{s}$ / NTK)<br>`tt` (ours) | MLP ($\mu\text{s}$ / NTK)<br>`nt` (original) | CNN ($\text{ms}$ / NTK)<br>`tt` (ours) | CNN ($\text{ms}$ / NTK)<br>`nt` (original) | ResNet ($\text{ms}$ / NTK)<br>`tt` (ours) | ResNet ($\text{ms}$ / NTK)<br>`nt` (original) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 4090** | FP16 | **0.461 ± 0.080** | 7.023 ± 0.686 | **0.81 ± 0.05** | 4.50 ± 0.20 | **1.11 ± 0.08** | 17.33 ± 1.14 |
| | FP32 | **0.634 ± 0.211** | 7.210 ± 0.729 | **1.27 ± 0.03** | 4.28 ± 0.15 | **1.70 ± 0.02** | 19.54 ± 1.55 |
| | FP64 | **0.667 ± 0.216** | 7.283 ± 0.730 | **2.78 ± 0.11** | 4.24 ± 0.17 | **3.89 ± 0.09** | 19.13 ± 1.67 |
| **L40S** | FP16 | **0.537 ± 0.008** | 9.616 ± 1.369 | **4.24 ± 0.01** | 4.89 ± 0.51 | **5.73 ± 0.76** | 25.37 ± 4.01 |
| | FP32 | **0.546 ± 0.003** | 9.712 ± 1.510 | **4.24 ± 0.01** | 5.34 ± 0.98 | **5.52 ± 0.02** | 20.63 ± 3.23 |
| | FP64 | **0.551 ± 0.006** | 9.716 ± 1.541 | **4.24 ± 0.01** | 5.25 ± 1.05 | **5.56 ± 0.07** | 24.18 ± 4.46 |
| **A100** | FP16 | **0.724 ± 0.008** | 10.300 ± 1.241 | **2.08 ± 0.02** | 5.38 ± 0.05 | **3.27 ± 0.79** | 28.26 ± 2.34 |
| | FP32 | **0.741 ± 0.008** | 10.488 ± 1.465 | **2.08 ± 0.01** | 5.50 ± 0.06 | **3.20 ± 0.01** | 28.54 ± 2.67 |
| | FP64 | **0.743 ± 0.011** | 10.436 ± 1.377 | **2.08 ± 0.01** | 5.48 ± 0.03 | **3.19 ± 0.02** | 28.51 ± 2.58 |
| **H100** | FP16 | **0.474 ± 0.016** | 7.923 ± 0.975 | **1.27 ± 0.02** | 3.99 ± 0.14 | **2.07 ± 0.63** | 21.59 ± 1.87 |
| | FP32 | **0.478 ± 0.002** | 8.055 ± 1.076 | **1.28 ± 0.01** | 4.12 ± 0.62 | **2.03 ± 0.04** | 21.66 ± 1.85 |
| | FP64 | **0.487 ± 0.040** | 8.058 ± 0.957 | **1.28 ± 0.01** | 4.12 ± 0.62 | **2.04 ± 0.05** | 21.48 ± 1.98 |
| **H200** | FP16 | **0.502 ± 0.017** | 8.222 ± 1.382 | **1.06 ± 0.02** | 4.13 ± 0.21 | **1.85 ± 0.60** | 22.88 ± 2.64 |
| | FP32 | **0.509 ± 0.007** | 8.418 ± 1.449 | **1.07 ± 0.02** | 4.24 ± 0.77 | **1.80 ± 0.01** | 22.87 ± 2.85 |
| | FP64 | **0.514 ± 0.003** | 8.362 ± 1.512 | **1.07 ± 0.03** | 4.30 ± 0.75 | **1.82 ± 0.09** | 22.45 ± 2.95 |

### Compiled Runtime (`torch.compile` vs. `jax.jit`, `mean ± std` per NTK entry)

Under compiled execution, `TorchTangents` with `torch.compile` delivers `1.8–3.2×` speedups on CNN and `1.7–2.4×` speedups on WideResNet (and up to `4.5×` on MLP) over eager execution, achieving sub-millisecond to millisecond-scale per-entry kernel evaluation natively inside PyTorch:

| Hardware | Prec. | MLP ($\mu\text{s}$ / NTK)<br>`tt` (ours) | MLP ($\mu\text{s}$ / NTK)<br>`nt` (original) | CNN ($\text{ms}$ / NTK)<br>`tt` (ours) | CNN ($\text{ms}$ / NTK)<br>`nt` (original) | ResNet ($\text{ms}$ / NTK)<br>`tt` (ours) | ResNet ($\text{ms}$ / NTK)<br>`nt` (original) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 4090** | FP16 | 0.155 ± 0.025 | 0.008 ± 0.003 | 0.29 ± 0.03 | 0.31 ± 0.03 | 0.46 ± 0.05 | 0.77 ± 0.05 |
| | FP32 | 0.140 ± 0.029 | 0.013 ± 0.003 | 0.51 ± 0.03 | 0.49 ± 0.07 | 0.80 ± 0.03 | 0.81 ± 0.20 |
| | FP64 | 0.164 ± 0.034 | 0.081 ± 0.015 | 1.55 ± 0.04 | 0.90 ± 0.01 | 1.95 ± 0.02 | 1.28 ± 0.13 |
| **L40S** | FP16 | 0.518 ± 0.019 | 0.004 ± 0.000 | 1.52 ± 0.00 | 0.28 ± 0.00 | 2.52 ± 0.02 | 0.41 ± 0.00 |
| | FP32 | 0.545 ± 0.007 | 0.004 ± 0.000 | 1.52 ± 0.00 | 0.28 ± 0.00 | 2.41 ± 0.03 | 0.41 ± 0.00 |
| | FP64 | 0.542 ± 0.009 | 0.004 ± 0.000 | 1.54 ± 0.01 | 0.28 ± 0.00 | 2.42 ± 0.01 | 0.41 ± 0.00 |
| **A100** | FP16 | 0.572 ± 0.014 | 0.005 ± 0.000 | 0.64 ± 0.01 | 0.24 ± 0.01 | 1.57 ± 0.02 | 0.36 ± 0.01 |
| | FP32 | 0.606 ± 0.007 | 0.006 ± 0.000 | 0.64 ± 0.01 | 0.24 ± 0.01 | 1.64 ± 0.04 | 0.36 ± 0.01 |
| | FP64 | 0.605 ± 0.006 | 0.005 ± 0.000 | 0.64 ± 0.00 | 0.24 ± 0.01 | 1.63 ± 0.02 | 0.36 ± 0.01 |
| **H100** | FP16 | 0.422 ± 0.046 | 0.005 ± 0.000 | 0.40 ± 0.00 | 0.15 ± 0.00 | 1.03 ± 0.03 | 0.25 ± 0.00 |
| | FP32 | 0.449 ± 0.048 | 0.004 ± 0.000 | 0.41 ± 0.01 | 0.15 ± 0.00 | 1.06 ± 0.04 | 0.25 ± 0.00 |
| | FP64 | 0.451 ± 0.016 | 0.003 ± 0.000 | 0.41 ± 0.02 | 0.15 ± 0.00 | 1.09 ± 0.04 | 0.25 ± 0.00 |
| **H200** | FP16 | 0.475 ± 0.089 | 0.004 ± 0.000 | 0.35 ± 0.00 | 0.14 ± 0.00 | 1.01 ± 0.09 | 0.22 ± 0.00 |
| | FP32 | 0.480 ± 0.005 | 0.005 ± 0.000 | 0.35 ± 0.01 | 0.14 ± 0.00 | 1.04 ± 0.09 | 0.22 ± 0.00 |
| | FP64 | 0.485 ± 0.065 | 0.004 ± 0.001 | 0.35 ± 0.01 | 0.14 ± 0.00 | 1.07 ± 0.10 | 0.22 ± 0.00 |

---

## Citation

If you use `torchtangents` in your research, please cite our NeurIPS 2026 OPT Workshop paper:

```bibtex
@inproceedings{deoliveira2026torchtangents,
  title={{TorchTangents}: An Accessible Bridge for Architecture-Preconditioned Optimizers},
  author={DeOliveira, Joshua and Rundensteiner, Elke},
  booktitle={{NeurIPS} 2026 Workshop on Optimization for Machine Learning ({OPT})},
  year={2026},
  url={https://arxiv.org/abs/2612.03000}
}
```

## License & Acknowledgments

**TorchTangents** operates under the open-source **[Apache License 2.0](LICENSE)**.

Because TorchTangents' `stax` sub-module (`torchtangents.stax`) mirrors and ports the core mathematical abstractions of Google's original [Neural Tangents](https://github.com/google/neural-tangents) (JAX), we proudly acknowledge and extend the original computational logic developed by the Google team. For legal attributions, see the `NOTICE` and `LICENSE` files.
