from typing import Any

import torch

from swarmtorch.base import SwarmOptimizer


class SSA(SwarmOptimizer):
    """Sparrow Search Algorithm (SSA) optimizer for PyTorch models.

    SSA simulates the foraging and anti-predator behavior of sparrows.
    It uses producers (leaders) and scroungers (followers) with
    discovery and joining behaviors.

    Args:
        params: Model parameters to optimize.
        swarm_size: Number of sparrows in the swarm (default: 30).
        max_iter: Maximum number of iterations for the schedule (default: 1000).
        device: Device to run computations on (default: "cpu").

    Example:
        >>> model = torch.nn.Linear(10, 2)
        >>> optimizer = SSA(model.parameters(), swarm_size=30)
        >>> for data, target in dataloader:
        ...     def closure():
        ...         output = model(data)
        ...         return loss_fn(output, target)
        ...     optimizer.zero_grad()
        ...     optimizer.step(closure)
    """

    def __init__(
        self,
        params: Any,
        swarm_size: int = 30,
        max_iter: int = 1000,
        device: str = "cpu",
    ) -> None:
        super().__init__(params, swarm_size=swarm_size, device=device)
        self.max_iter = max_iter
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        """Initialize sparrow positions and fitness."""
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]

        self.positions = self._init_positions(param_shape[0])

        self.fitness = torch.full(
            (self.swarm_size,),
            float("inf"),
            device=self.device,
        )

        self.best_position = torch.zeros(param_shape[0], device=self.device)
        self.best_fitness = torch.tensor(float("inf"), device=self.device)

    def _update_positions(self) -> None:
        """Update sparrow positions based on SSA equations."""
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return

        fitness = self._evaluate_fitness(self.positions, closure)

        sorted_indices = torch.argsort(fitness)
        worst_indices = sorted_indices[-int(self.swarm_size * 0.2) :]
        best_indices = sorted_indices[: int(self.swarm_size * 0.1)]

        best_idx = sorted_indices[0]
        if fitness[best_idx] < self.best_fitness:
            self.best_fitness = fitness[best_idx]
            self.best_position = self.positions[best_idx].clone()

        pd = 0.8

        for i in range(self.swarm_size):
            if i in best_indices:
                r1 = torch.rand(1, device=self.device).item()
                if r1 < pd:
                    self.positions[i] = (
                        self.positions[i]
                        * torch.exp(
                            -self.iteration_count
                            / (torch.rand(1, device=self.device) * self.max_iter)
                        ).item()
                        + torch.randn(self.positions.shape[1], device=self.device)
                        * 0.01
                    )
                else:
                    self.positions[i] = self.best_position + torch.randn(
                        self.positions.shape[1], device=self.device
                    ) * torch.rand(1, device=self.device)
            elif i in worst_indices:
                self.positions[i] = (
                    self.best_position.reshape(1, -1)
                    + torch.randn(self.positions.shape[1], device=self.device)
                    * torch.abs(self.positions[i] - self.best_position)
                    * (torch.rand(1, device=self.device).item() - 0.5)
                    * 2
                ).squeeze()
            else:
                self.positions[i] = self.positions[i] + (
                    torch.rand(1, device=self.device).item() - 0.5
                ) * 2 * (self.positions[i] - self.best_position) / (
                    fitness[i] - self.best_fitness + 1e-10
                )

        self._set_params(self.best_position)
        self.iteration_count += 1

    def step(self, closure: Any | None = None) -> Any:
        """Perform one SSA optimization step.

        Args:
            closure: A closure that reevaluates the model and returns the loss.

        Returns:
            The loss value if closure is provided, None otherwise.
        """
        self._current_closure = closure
        return super().step(closure)
