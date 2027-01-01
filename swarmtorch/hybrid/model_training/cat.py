from typing import Any

import torch

from swarmtorch.base import SwarmOptimizer


class CatSwarm(SwarmOptimizer):
    """Cat Swarm Optimization (CSO/CatSwarm) optimizer for PyTorch models."""

    def __init__(
        self, params: Any, swarm_size: int = 30, smp: int = 5, device: str = "cpu"
    ) -> None:
        super().__init__(params, swarm_size=swarm_size, device=device, smp=smp)
        self.smp = smp
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]
        self.positions = self._init_positions(param_shape[0])
        self.velocities = torch.zeros_like(self.positions)
        self.flags = torch.randint(0, 2, (self.swarm_size,), device=self.device)
        self.best_position = torch.zeros(param_shape[0], device=self.device)
        self.best_fitness = torch.tensor(float("inf"), device=self.device)

    def _update_positions(self) -> None:
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return
        fitness = self._evaluate_fitness(self.positions, closure)
        best_idx = torch.argmin(fitness)
        if fitness[best_idx] < self.best_fitness:
            self.best_fitness = fitness[best_idx]
            self.best_position = self.positions[best_idx].clone()

        for i in range(self.swarm_size):
            if self.flags[i] == 0:
                dim = self.positions.shape[1]
                idx = torch.randint(0, dim, (self.smp,)).tolist()
                candidate = self.positions[i].clone()
                for j in idx:
                    candidate[j] = self.best_position[j]
                self._set_params(candidate)
                if closure().detach() < fitness[i]:
                    self.positions[i] = candidate
            else:
                self.positions[i] = self.positions[i] + self.velocities[i]

        self._set_params(self.best_position)
        self.iteration_count += 1

    def step(self, closure: Any = None) -> Any:
        self._current_closure = closure
        return super().step(closure)


class Cockroach(SwarmOptimizer):
    """Cockroach Swarm Optimization (CSO/Cockroach) optimizer for PyTorch models."""

    def __init__(self, params: Any, swarm_size: int = 30, device: str = "cpu") -> None:
        super().__init__(params, swarm_size=swarm_size, device=device)
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]
        self.positions = self._init_positions(param_shape[0])
        self.best_position = torch.zeros(param_shape[0], device=self.device)
        self.best_fitness = torch.tensor(float("inf"), device=self.device)

    def _update_positions(self) -> None:
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return
        fitness = self._evaluate_fitness(self.positions, closure)
        best_idx = torch.argmin(fitness)
        if fitness[best_idx] < self.best_fitness:
            self.best_fitness = fitness[best_idx]
            self.best_position = self.positions[best_idx].clone()

        for i in range(self.swarm_size):
            j = torch.randint(0, self.swarm_size, (1,)).item()
            k = torch.randint(0, self.swarm_size, (1,)).item()
            self.positions[i] = (
                self.positions[i]
                + 0.3 * (self.best_position - self.positions[i])
                + 0.1 * (self.positions[j] - self.positions[k])
            )

        self._set_params(self.best_position)
        self.iteration_count += 1

    def step(self, closure: Any = None) -> Any:
        self._current_closure = closure
        return super().step(closure)


class Coati(SwarmOptimizer):
    """Coati Optimization Algorithm (COA/Coati) optimizer for PyTorch models.

    Args:
        params: Model parameters to optimize.
        swarm_size: Number of individuals in the swarm (default: 30).
        max_iter: Maximum number of iterations for the schedule (default: 1000).
        device: Device to run computations on (default: "cpu").
    """

    def __init__(
        self, params: Any, swarm_size: int = 30, max_iter: int = 1000, device: str = "cpu"
    ) -> None:
        super().__init__(params, swarm_size=swarm_size, device=device)
        self.max_iter = max_iter
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]
        self.positions = self._init_positions(param_shape[0])
        self.best_position = torch.zeros(param_shape[0], device=self.device)
        self.best_fitness = torch.tensor(float("inf"), device=self.device)

    def _update_positions(self) -> None:
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return
        fitness = self._evaluate_fitness(self.positions, closure)
        best_idx = torch.argmin(fitness)
        if fitness[best_idx] < self.best_fitness:
            self.best_fitness = fitness[best_idx]
            self.best_position = self.positions[best_idx].clone()

        t = self.iteration_count / self.max_iter

        for i in range(self.swarm_size):
            if t < 0.5:
                j = torch.randint(0, self.swarm_size, (1,)).item()
                self.positions[i] = self.positions[i] + torch.rand_like(
                    self.positions[i]
                ) * (self.positions[j] - self.positions[i])
            else:
                self.positions[i] = (
                    self.best_position
                    + (torch.rand(self.positions.shape[1], device=self.device) * 2 - 1)
                    * t
                )

        self._set_params(self.best_position)
        self.iteration_count += 1

    def step(self, closure: Any = None) -> Any:
        self._current_closure = closure
        return super().step(closure)


class GorillaTroopsOptimizer(SwarmOptimizer):
    """Gorilla Troops Optimization (GTO) optimizer for PyTorch models."""

    def __init__(self, params: Any, swarm_size: int = 30, device: str = "cpu") -> None:
        super().__init__(params, swarm_size=swarm_size, device=device)
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]
        self.positions = self._init_positions(param_shape[0])
        self.best_position = torch.zeros(param_shape[0], device=self.device)
        self.best_fitness = torch.tensor(float("inf"), device=self.device)

    def _update_positions(self) -> None:
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return
        fitness = self._evaluate_fitness(self.positions, closure)
        best_idx = torch.argmin(fitness)
        if fitness[best_idx] < self.best_fitness:
            self.best_fitness = fitness[best_idx]
            self.best_position = self.positions[best_idx].clone()

        p = 0.03
        g = 0.5
        for i in range(self.swarm_size):
            if torch.rand(1, device=self.device).item() < p:
                self.positions[i] = g * torch.rand(
                    self.positions.shape[1], device=self.device
                )
            else:
                c1 = torch.rand(1, device=self.device).item()
                c2 = torch.rand(1, device=self.device).item()
                if c1 > 0.5:
                    self.positions[i] = self.best_position + c2 * (
                        torch.rand(self.positions.shape[1], device=self.device) * 2 - 1
                    )
                else:
                    self.positions[i] = self.positions[i] - c2 * (
                        self.best_position - self.positions[i]
                    )

        self._set_params(self.best_position)
        self.iteration_count += 1

    def step(self, closure: Any = None) -> Any:
        self._current_closure = closure
        return super().step(closure)


class Gorilla(GorillaTroopsOptimizer):
    """Gorilla Troops Optimization (GTO/Gorilla) optimizer for PyTorch models."""



class JSO(SwarmOptimizer):
    """Jaya Optimization (JSO) optimizer for PyTorch models.

    Implements the Jaya algorithm from Rao (2016). Each iteration:
    1. Find the best and worst positions in the CURRENT population
    2. Generate candidate positions using: X' = X + r1*(best - |X|) - r2*(worst - |X|)
    3. Greedy acceptance: keep the candidate only if it improves on the individual's old fitness
    4. Track a global best for model weights (separate from per-iteration best)

    Args:
        params: Model parameters to optimize.
        swarm_size: Number of individuals in the swarm (default: 30).
        lower_bound: Lower bound for positions (scalar or per-dimension).
        upper_bound: Upper bound for positions (scalar or per-dimension).
        device: Device to run computations on (default: "cpu").
        **kwargs: Additional arguments passed to base class.
    """

    def __init__(
        self,
        params: Any,
        swarm_size: int = 30,
        lower_bound: float | torch.Tensor | None = None,
        upper_bound: float | torch.Tensor | None = None,
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            params,
            swarm_size=swarm_size,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            device=device,
            **kwargs,
        )
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]
        self.positions = self._init_positions(param_shape[0])
        # Fitness for each individual (for greedy acceptance)
        self.fitness = torch.full((self.swarm_size,), float("inf"), device=self.device)
        # Global best (for model weights)
        self.best_position = torch.zeros(param_shape[0], device=self.device)
        self.best_fitness = torch.tensor(float("inf"), device=self.device)
        # Per-iteration best/worst (recomputed each iteration)
        self.current_best_position = torch.zeros(param_shape[0], device=self.device)
        self.current_worst_position = torch.zeros(param_shape[0], device=self.device)

    def _update_positions(self) -> None:
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return

        # Re-evaluate the current population so best/worst match this closure
        # (needed when the objective changes between steps, e.g. mini-batches).
        self.fitness = self._evaluate_fitness(self.positions, closure)

        # Find current population's best and worst
        best_idx = torch.argmin(self.fitness)
        worst_idx = torch.argmax(self.fitness)
        self.current_best_position = self.positions[best_idx].clone()
        self.current_worst_position = self.positions[worst_idx].clone()

        # Update global best if improved
        if self.fitness[best_idx] < self.best_fitness:
            self.best_fitness = self.fitness[best_idx].clone()
            self.best_position = self.positions[best_idx].clone()

        # Generate candidates and apply greedy acceptance
        for i in range(self.swarm_size):
            r1 = torch.rand_like(self.positions[i])
            r2 = torch.rand_like(self.positions[i])
            abs_x = torch.abs(self.positions[i])
            # Rao (2016): X' = X + r1*(best - |X|) - r2*(worst - |X|)
            candidate = (
                self.positions[i]
                + r1 * (self.current_best_position - abs_x)
                - r2 * (self.current_worst_position - abs_x)
            )
            candidate = self._clip_to_bounds(candidate.unsqueeze(0)).squeeze(0)

            # Greedy acceptance: keep candidate only if it improves
            self._set_params(candidate)
            candidate_fitness = closure().detach()
            if candidate_fitness < self.fitness[i]:
                self.positions[i] = candidate
                self.fitness[i] = candidate_fitness
                # Update global best if this is the new best
                if candidate_fitness < self.best_fitness:
                    self.best_fitness = candidate_fitness.clone()
                    self.best_position = candidate.clone()

        # Refresh current best/worst so they describe the post-update population
        best_idx = torch.argmin(self.fitness)
        worst_idx = torch.argmax(self.fitness)
        self.current_best_position = self.positions[best_idx].clone()
        self.current_worst_position = self.positions[worst_idx].clone()

        # Set model weights to global best
        self._set_params(self.best_position)
        self.iteration_count += 1

    def step(self, closure: Any = None) -> Any:
        self._current_closure = closure
        return super().step(closure)


class KHA(SwarmOptimizer):
    """Krill Herd Algorithm (KHA) optimizer for PyTorch models."""

    def __init__(self, params: Any, swarm_size: int = 30, device: str = "cpu") -> None:
        super().__init__(params, swarm_size=swarm_size, device=device)
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]
        self.positions = self._init_positions(param_shape[0])
        self.velocities = torch.zeros_like(self.positions)
        self.best_position = torch.zeros(param_shape[0], device=self.device)
        self.best_fitness = torch.tensor(float("inf"), device=self.device)

    def _update_positions(self) -> None:
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return
        fitness = self._evaluate_fitness(self.positions, closure)
        best_idx = torch.argmin(fitness)
        if fitness[best_idx] < self.best_fitness:
            self.best_fitness = fitness[best_idx]
            self.best_position = self.positions[best_idx].clone()

        for i in range(self.swarm_size):
            center = torch.mean(self.positions, dim=0)
            target_idx = torch.randint(0, self.swarm_size, (1,)).item()

            self.velocities[i] = (
                0.1 * self.velocities[i]
                + 0.5
                * torch.rand_like(self.velocities[i])
                * (self.best_position - self.positions[i])
                + 0.5
                * torch.rand_like(self.velocities[i])
                * (center - self.positions[i])
                + 0.5
                * torch.rand_like(self.velocities[i])
                * (self.positions[target_idx] - self.positions[i])
            )

            self.positions[i] = self.positions[i] + self.velocities[i]

        self._set_params(self.best_position)
        self.iteration_count += 1

    def step(self, closure: Any = None) -> Any:
        self._current_closure = closure
        return super().step(closure)
