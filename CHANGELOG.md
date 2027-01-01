# Changelog

All notable changes to this project will be documented in this file.

## [0.4.0] - 2027-01-01

### Fixed
- **GWO origin bias bug**: Fixed beta/delta leaders staying at zero. The update conditions incorrectly compared against the just-updated alpha fitness, preventing beta/delta from ever updating. Leaders are now selected from the combined pool of current population and previous leaders.
- **Jaya (JY and JSO)**: Each iteration now uses the current population's best and worst, the Rao (2016) update `X' = X + r1*(best - |X|) - r2*(worst - |X|)`, and greedy acceptance. A separate global best is kept for the model weights. JY and JSO also accept `lower_bound`/`upper_bound`.
- **DE double evaluation bug**: DE was re-evaluating the entire population every generation in addition to trial vectors. Now survivors retain their fitness values, reducing evaluations from ~2N to N per generation (after initial evaluation).
- **GA best retention bug**: GA was loading weights from an unevaluated new population. Added elitism (default=1) to preserve best solutions, and the model now always loads the globally best weights found. Elites overwrite the first offspring slots.
- **Hard-coded 1000-iteration schedules**: Added `max_iter` parameter to ~15 algorithms (GWO, WOA, HHO, SSA, SineCosine, MFO, PFA, FDA, Coati, Salp, AOA, DVBA, GOA, IGWO, IWOA, ACGWO) so control parameters decay properly for any run length.

### Added
- **Box-bounds API**: New `lower_bound` and `upper_bound` parameters in `SwarmOptimizer` base class. Supports scalar or per-dimension bounds for benchmark optimization. Bounds are enforced via `_clip_to_bounds()` after position updates.
- **Comprehensive regression tests**: Tests for shifted-optimum optimization (GWO), evaluation counting (DE), best retention (GA), worst tracking (Jaya), and iteration schedule correctness.
- **Community guidelines**: Added CONTRIBUTING.md and CODE_OF_CONDUCT.md for JOSS compliance.

### Changed
- **Honest algorithm count**: README now accurately reports ~59 distinct algorithms (not 120). Each algorithm is exposed as both a training optimizer and HPO searcher.
- **Removed false arXiv claims**: Removed the "Published on arXiv" badge and dead paper link from README.
- **Improved test coverage**: Test coverage on algorithm modules now exceeds 80% (up from ~42%).
- **CI green**: All ruff lint errors fixed.

### Notes
- This release addresses findings from an external audit in preparation for JOSS submission.
- Version 0.4.0 is not published to PyPI; it is a pre-submission release.

## [0.1.9] - 2026-03-10

### Fixed
- IWOA bug: Fixed undefined variable `l` (should be `l_val`)
- IGWO bug: Fixed discarded expressions for `A2`, `C2` calculation
- SOS bug: Fixed missing second random factor `r2` in mutualism
- DE bug: Fixed missing `j_rand` for mandatory crossover dimension
- HHO: Removed dead code from hot path
- GorillaTroopsOptimizer: Removed dead expression
- Removed dead `defaults = dict(...)` from 7 optimizer constructors

### Changed
- Refactored duplicated `_set_params`, `_get_params`, `_evaluate_fitness` methods into base `SwarmOptimizer` class (~400 lines removed)
- Moved `pandas` and `matplotlib` to optional dependencies (`pip install swarmtorch[benchmarks]`)
- Expanded top-level exports to include all 120 classes (60 optimizers + 60 HPO searchers)

### Added
- `GorillaTroopsOptimizerSearch` for complete 60+60 algorithm coverage

## [0.1.0] - 2026-03-08

### Added
- **120 Metaheuristic Algorithms** (60 model-training + 60 HPO searchers):
  - Swarm Intelligence (PSO, GWO, HHO, SSA, etc.) - 32 optimizers
  - Evolutionary (GA, DE, CEM, etc.) - 8 optimizers
  - Physics-Based (SA, GSA, FPA, etc.) - 3 optimizers
  - Human-Based (TLBO, Harmony Search) - 2 optimizers
  - Bio-Inspired (ALO, BBO, MVO, etc.) - 5 optimizers
  - Hybrid Optimizers (SMA, Gorilla, etc.) - 10 optimizers
- **Gradient-Free Training**: Native PyTorch `Optimizer` interface for training models without backpropagation.
- **Advanced HPO Searchers**: Automated hyperparameter optimization with a standardized API.
- **Massive-Scale Benchmarks**: Research artifacts for all algorithms included in `benchmarks/`.
- **Production Visuals**: High-resolution scientific plots documenting library performance.
- **CI/CD Pipeline**: GitHub Actions for automated linting, testing, and PyPI deployment.

### Changed
- Standardized project structure into a standalone PyTorch package.
- Optimized numerical stability by switching to `BCEWithLogitsLoss` for metaheuristic training.

### References
- Core algorithmic references derived from the `pyMetaheuristic` library.
