<div align="center">

![OUROBOROS Banner](assets/banner.png)

# 🐍 OUROBOROS

### *Optimal Unified Residual Operations with Bounded Orthogonal Reflection and Spectral Control*

**Teaching Neural Networks the Art of Forgetting**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace%20Compatible-yellow.svg)](https://huggingface.co/)

[**Overview**](#-overview) • [**Architecture**](#%EF%B8%8F-architecture) • [**Installation**](#-installation) • [**Quick Start**](#-quick-start) • [**Theory**](#-mathematical-foundations) • [**Insights**](#-key-insights)

---

*"The serpent that devours itself to be reborn — features consumed, transformed, and emerged anew."*

</div>

---

## 🌀 Overview

<table>
<tr>
<td width="60%">

### The Problem

Standard residual networks can only **add** information. They lack the ability to **erase**, **forget**, or **reflect** — leading to **residual accumulation** where noisy features persist indefinitely.

### Our Solution

A **geometric residual connection** that learns:
- 🧠 **When to remember** — preserve critical features
- 🗑️ **When to forget** — erase noise and outdated info  
- 🔄 **When to transform** — flip representations

</td>
<td width="40%">

```
┌─────────────────────────┐
│   Traditional ResNet    │
│                         │
│  X_{l+1} = X_l + F(X)   │
│                         │
│    ❌ Can only ADD      │
└─────────────────────────┘

┌─────────────────────────┐
│      OUROBOROS          │
│                         │
│  X_{l+1} = A·X + β·k·vᵀ │
│                         │
│ ✅ ADD, ERASE, REFLECT  │
└─────────────────────────┘
```

</td>
</tr>
</table>

**OUROBOROS** enables neural networks to:

| Capability | Description |
|------------|-------------|
| ✨ **Selective Forgetting** | Surgically erase outdated or noisy information |
| 🔄 **Feature Reflection** | Model oscillatory and oppositional dynamics |
| 🎯 **Spectral Control** | Shape layer-wise transitions with precision |
| ⚡ **Gradient Stability** | Maintain gradient flow with gated identity |

---

## 🏗️ Architecture

### The Delta Operator

At the heart of OUROBOROS lies the **Delta Operator** — a generalized Householder transformation:

<div align="center">

### `A(X) = I − β(X) · k(X) · k(X)ᵀ`

</div>

| Symbol | Name | Description | Range |
|:------:|------|-------------|-------|
| **k(X)** | Reflection Direction | Unit vector defining transformation axis | ‖k‖ = 1 |
| **β(X)** | Scalar Gate | Controls transformation intensity | [0, 2] |
| **v(X)** | Value Vector | New information to inject | ℝᵈᵛ |

---

### ⚡ The Magic of β — One Scalar, Three Transformations

<div align="center">

![Beta Spectrum](assets/beta_spectrum.png)

</div>

A **single learnable scalar** dynamically interpolates between three geometric operations:

| β Value | Transformation | Eigenvalue | Effect |
|:-------:|----------------|:----------:|--------|
| **β → 0** | Identity | λ = 1 | Pass through unchanged |
| **β → 1** | Projection | λ = 0 | Erase component along k |
| **β → 2** | Reflection | λ = -1 | Flip direction along k |

---

### 🔄 Geometric Visualization

<div align="center">

![Geometric Transformations](assets/geometric_transform.png)

*Vector **v** transformed by Delta Operator. **P(v)** = projection (β=1), **R(v)** = reflection (β=2). Vector **k** = hyperplane normal.*

</div>

---

### 🌊 Data Flow

<div align="center">

![Data Flow](assets/dataflow.png)

</div>

The input **X** splits into three learnable branches that compute **k**, **β**, and **v**, which combine through the Delta operation with a skip connection.

---

### 🏛️ Full Model Architecture

<div align="center">

![Model Architecture](assets/model_architecture.png)

</div>

Each **OuroborosBlock** contains:
- **RMSNorm** → **Attention** → **Ouroboros Residual**
- **RMSNorm** → **MLP** → **Ouroboros Residual**

---

## 🧬 The Ouroboros Residual Block

<div align="center">

![Ouroboros Block Architecture](assets/architecture.png)

</div>

### Core Update Rule — The Delta Rule

<div align="center">

```
X_{l+1} = X_l + β · k · (vᵀ − kᵀ · X_l)
                        ↑         ↑
                     TARGET    CURRENT
               (what to write) (what exists)
```

</div>

This unifies three operations with a **single gate**:

| Operation | Formula | Effect |
|-----------|---------|--------|
| **Erasure** | `−β · k · (kᵀ · X)` | Removes component along k |
| **Writing** | `+β · k · vᵀ` | Injects new information |
| **Sync** | Same `β` | Both scale together |

---

## 📐 Mathematical Foundations

### Spectral Decomposition Theorem

> **Theorem**: *For `A = I − β·k·kᵀ` where `‖k‖ = 1`:*

<div align="center">

```
σ(A) = { 1, 1, ..., 1, (1−β) }
         └────┬────┘
         (d−1) times
```

</div>

| Property | Formula | Notes |
|----------|---------|-------|
| **Eigenvalue along k** | `λ_k = 1 − β` | Controlled by gate |
| **Eigenvalues in k⊥** | `λ = 1` | Multiplicity: d−1 |
| **Determinant** | `det(A) = 1 − β` | Zero at β=1 |
| **Orthogonality** | `AᵀA = I` | When β ∈ {0, 2} |
| **Involution** | `A² = I` | When β = 2 |

### Why Standard ResNets Are Limited

| Property | ResNet | OUROBOROS |
|----------|:------:|:---------:|
| Eigenvalues | ≈ 1 + ε | ∈ [-1, 1] |
| Negative λ | ❌ No | ✅ Yes |
| Singular | ❌ No | ✅ Yes (β=1) |
| Data-dependent | ❌ Fixed | ✅ Learnable |

---

## 📊 Feature Coupling

<div align="center">

![Feature Coupling](assets/feature_coupling.png)

</div>

**Key Insight**: The geometric coherence term `k_i · k_j` enables learned feature interactions without explicit cross-attention.

---

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/DivyamTalwar/OUROBOROS.git
cd ouroboros

# Install dependencies
pip install torch>=2.0 transformers einops

# Install in development mode
pip install -e .
```

### Requirements

| Package | Version | Purpose |
|---------|---------|---------|
| Python | ≥ 3.8 | Runtime |
| PyTorch | ≥ 2.0 | Deep learning |
| Transformers | ≥ 4.30 | HuggingFace |
| einops | ≥ 0.6 | Tensor ops |

---

## ⚡ Quick Start

### Basic Usage

```python
from model.ouroboros import OuroborosModel, OuroborosConfig
import torch

# Configure the model
config = OuroborosConfig(
    vocab_size=50304,
    hidden_size=768,
    num_hidden_layers=12,
    num_attention_heads=6,
    head_dim=128,
)

# Initialize model
model = OuroborosModel(config)
print(f"Parameters: {model.get_num_params():,}")

# Forward pass
input_ids = torch.randint(0, 50304, (2, 512))
labels = input_ids.clone()

logits, loss = model(input_ids, targets=labels)
print(f"Loss: {loss.item():.4f}")
```

### Training Loop

```python
from torch.optim import AdamW

model = OuroborosModel(config).cuda()
optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

for batch in dataloader:
    input_ids, labels = batch['input_ids'].cuda(), batch['labels'].cuda()
    
    logits, loss = model(input_ids, targets=labels)
    
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    print(f"Loss: {loss.item():.4f}")
```

---

## 🔧 Configuration Reference

### Model Parameters

| Parameter | Type | Default | Description |
|-----------|:----:|:-------:|-------------|
| `vocab_size` | int | 50304 | Vocabulary size |
| `hidden_size` | int | 768 | Model dimension |
| `num_hidden_layers` | int | 12 | Number of blocks |
| `num_attention_heads` | int | 6 | Attention heads |
| `head_dim` | int | 128 | Dimension per head |
| `block_size` | int | 1024 | Max sequence length |

### Ouroboros Parameters

| Parameter | Type | Default | Description |
|-----------|:----:|:-------:|-------------|
| `ouroboros_k_eps` | float | 1e-6 | k normalization ε |
| `ouroboros_beta_init` | float | 1.0 | Initial β [0, 2] |
| `ouroboros_v_sigmoid` | bool | True | Sigmoid on v |
| `ouroboros_v_sigmoid_scale` | float | 4.0 | v scale factor |

---

## 📁 Project Structure

```
OUROBOROS/
├── 📄 README.md              # Documentation
├──  assets/                # Images
│   ├── banner.png
│   ├── architecture.png
│   ├── beta_spectrum.png
│   ├── geometric_transform.png
│   ├── dataflow.png
│   ├── model_architecture.png
│   └── feature_coupling.png
└── 📁 model/
    └── ouroboros.py          # Core implementation
```

---

## 💡 Key Insights

### Why OUROBOROS Works

| Challenge | ResNet | OUROBOROS |
|-----------|:------:|:---------:|
| Noisy features accumulate | ❌ Can only add | ✅ Can erase |
| Oscillatory patterns | ❌ No negative λ | ✅ λ ∈ [-1, 1] |
| Feature interference | ❌ No filter | ✅ Projection |
| Gradient stability | ✅ Identity | ✅ Gated identity |

### Depth-Wise Delta Rule

OUROBOROS is the **depth-wise dual** of time-wise recurrence:

```
Time (DeltaNet):     S_t     = A · S_{t-1}  + β · k · vᵀ
Depth (OUROBOROS):   X_{l+1} = A · X_l      + β · k · vᵀ
```

---

## 🔬 Advanced Topics

### Invertibility

When `β ≠ 1`, the Delta Operator is invertible:

```
A⁻¹ = I + (β / (1−β)) · k · kᵀ
```

At `β = 2`: **A = A⁻¹** (orthogonal involution).

---

## 📝 Citation

```bibtex
@software{ouroboros2025,
  title   = {OUROBOROS: Optimal Unified Residual Operations with 
             Bounded Orthogonal Reflection and Spectral Control},
  year    = {2025},
  url     = {https://github.com/DivyamTalwar/OUROBOROS}
}
```

---

## 🤝 Contributing

1. **Fork** the repository
2. **Create** feature branch: `git checkout -b feature/amazing`
3. **Commit** changes: `git commit -m 'Add feature'`
4. **Push**: `git push origin feature/amazing`
5. **Open** a Pull Request

---

## 📜 License

**Creative Commons Attribution 4.0 International (CC-BY-4.0)**

---

<div align="center">

## 🐍 OUROBOROS

*The ancient serpent eating its own tail — a symbol of cyclical transformation.*

*Features are consumed, transformed, and reborn through each layer.*

---

**Built with 💜 for the ML community**

[⬆️ Back to Top](#-ouroboros)

</div>
