# Contributing to SwarmTorch

Thank you for your interest in contributing to SwarmTorch! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/swarmtorch.git`
3. Install development dependencies: `pip install -e ".[dev,benchmark]"`
4. Create a branch for your changes: `git checkout -b feature/your-feature-name`

## Development Setup

```bash
# Install in development mode with all dependencies
pip install -e ".[dev,benchmark]"

# Run tests
pytest tests/

# Run linting
ruff check .

# Check coverage
pytest tests/ --cov=swarmtorch --cov-report=term-missing
```

## Code Standards

- Follow PEP 8 style guidelines
- Use type hints for all function signatures
- Write docstrings for all public functions and classes
- Ensure all tests pass before submitting a PR
- Add tests for new functionality
- Keep test coverage above 80% on algorithm modules

## Adding a New Algorithm

When adding a new optimization algorithm:

1. Create the optimizer class in the appropriate category folder (e.g., `swarmtorch/swarm/model_training/`)
2. Inherit from `SwarmOptimizer` and implement `_init_swarm()` and `_update_positions()`
3. Add the class to the category's `__init__.py`
4. Add to the main `swarmtorch/__init__.py` exports
5. Create the corresponding HPO searcher in `hyperparameter_tuning/`
6. Add tests in `tests/`
7. Include a reference citation in the docstring

### Algorithm Implementation Guidelines

- Use `self.max_iter` for any iteration-dependent schedules (not hard-coded values)
- Call `self._clip_to_bounds()` after position updates if bounds are relevant
- Track global best in `self.best_position` and `self.best_fitness`
- Use `self._evaluate_fitness()` for batch evaluation when possible

## Pull Request Process

1. Update documentation if needed
2. Add or update tests as appropriate
3. Ensure CI passes (lint + tests)
4. Update CHANGELOG.md with your changes
5. Request review from maintainers

## Reporting Issues

When reporting bugs, please include:

- Python version
- PyTorch version
- SwarmTorch version
- Minimal reproducible example
- Expected vs actual behavior

## Questions?

Feel free to open an issue for questions or discussions about the project.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
