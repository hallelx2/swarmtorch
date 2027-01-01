# SwarmTorch 🐝🔥
**A PyTorch Library for Metaheuristic Optimization in Deep Learning**

[![CI](https://github.com/hallelx2/swarmtorch/actions/workflows/ci.yml/badge.svg)](https://github.com/hallelx2/swarmtorch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-green.svg)](https://pytorch.org/)
[![codecov](https://img.shields.io/badge/coverage-83%25-brightgreen.svg)](.)

---

## 📄 About

SwarmTorch is a comprehensive PyTorch library that brings **~59 metaheuristic optimization algorithms** to the deep learning ecosystem, each exposed as both a model-training optimizer and a hyperparameter searcher. It provides a unified API for:

- **~59 model-training optimizers** — gradient-free weight optimization for neural networks
- **~59 hyperparameter searchers** — intelligent hyperparameter optimization (HPO)

---

## 🚀 Key Features

- **~59 Algorithms Across 6 Families**: Swarm Intelligence, Evolutionary, Physics-based, Human-based, Bio-inspired, and Hybrid methods
- **Native PyTorch Integration**: Drop-in replacement for `torch.optim.Optimizer`
- **GPU-Accelerated**: Full tensor parallelism using PyTorch's CUDA support
- **Box-Bounds API**: Specify lower/upper bounds for benchmark optimization
- **Configurable Schedules**: All algorithms support user-defined iteration counts

---

## 📊 Key Research Findings

Empirical evaluation on standard benchmarks shows:

- Metaheuristics achieve significantly lower loss on multimodal (non-convex) test functions where gradient-based methods fail
- Up to **17.4×** GPU speedup for models with >50K parameters
- PSO and CMA-ES are competitive with established libraries (pyswarms, pycma)

---

## 📦 Installation

```bash
pip install swarmtorch
```

**With development dependencies:**

```bash
pip install -e ".[dev]"
```

---

## 💻 Usage Examples

### Model Weight Optimization

```python
import torch.nn as nn
from swarmtorch import PSO

# Define model
model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)

# Use PSO as optimizer
optimizer = PSO(model.parameters(), swarm_size=30)

# Training loop
for epoch in range(100):
    def closure():
        optimizer.zero_grad()
        output = model(inputs)
        loss = criterion(output, targets)
        loss.backward()
        return loss
    
    optimizer.step(closure)
```

### Hyperparameter Optimization

```python
from swarmtorch import PSOSearch

# Define search space
searcher = PSOSearch(
    model_fn=build_model,
    param_space={
        'lr': (0.001, 0.1),
        'hidden_dim': [32, 64, 128],
        'batch_size': [16, 32, 64]
    },
    train_fn=train_fn,
    iterations=50,
    swarm_size=20
)

# Run optimization
best_params = searcher.search()
```

---

## 📂 Repository Structure

```
swarmtorch/
├── swarmtorch/          # Main library
│   ├── swarm/          # Swarm Intelligence algorithms
│   ├── evolutionary/   # Evolutionary algorithms
│   ├── physics/       # Physics-based algorithms
│   ├── bio_inspired/  # Bio-inspired algorithms
│   ├── human_based/  # Human-based algorithms
│   └── hybrid/        # Hybrid algorithms
├── benchmarks/         # Experimental benchmarks
├── paper/             # Research paper & figures
└── README.md
```

---

## 📚 Benchmark Results

Detailed experimental results are available in:
- **[COMPREHENSIVE_EXPERIMENT_REPORT.md](benchmarks/COMPREHENSIVE_EXPERIMENT_REPORT.md)**
- **[BENCHMARKS.md](benchmarks/BENCHMARKS.md)**

### Top Performing HPO Searchers

| Rank | Algorithm | Best Accuracy |
|------|-----------|---------------|
| 1 | SA Search | 98.5% |
| 2 | DVBA Search | 98.5% |
| 3 | PBIL Search | 98.0% |
| 4 | AFSA Search | 98.0% |
| 5 | JSO Search | 98.0% |

### Top Performing Training Optimizers

| Rank | Algorithm | Final Loss |
|------|-----------|------------|
| 1 | Adam (baseline) | 0.033 |
| 2 | CA | 0.132 |
| 3 | HHO | 0.167 |
| 4 | CEM | 0.199 |
| 5 | PFA | 0.239 |

---

## 🔧 Hardware & Reproducibility

All benchmarks were run on:
- **GPU**: NVIDIA T4x2 (Kaggle)
- **CPU**: Intel Core i7-12700K (workstation)
- **Software**: PyTorch 2.9.0+cu126, Python 3.11, NumPy 1.26

Random seeds fixed at 42 for reproducibility.

---

## 📝 Citation

If you use SwarmTorch in your research, please cite:

```bibtex
@software{swarmtorch2026,
  author  = {Halleluyah Darasimi Oludele},
  title   = {SwarmTorch: A PyTorch Library for Metaheuristic Optimization},
  year    = {2026},
  url     = {https://github.com/hallelx2/swarmtorch}
}
```

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.

---

## 🤝 Acknowledgments

Inspired by [pyMetaheuristic](https://github.com/mariosv/pyMetaheuristic) and the broader metaheuristic optimization community.
