from typing import Any

import torch

from swarmtorch.base import SwarmOptimizer


class GWO(SwarmOptimizer):
    """Grey Wolf Optimizer (GWO) optimizer for PyTorch models.

    GWO is a swarm intelligence algorithm that simulates the hunting behavior
    and social hierarchy of grey wolves. The algorithm maintains three best
    solutions (alpha, beta, delta) that guide the search, with omega wolves
    following their leaders.

    Args:
        params: Model parameters to optimize.
        swarm_size: Number of wolves in the pack (default: 30).
        max_iter: Maximum number of iterations for the schedule (default: 1000).
            The coefficient 'a' decays linearly from 2 to 0 over this many steps.
        device: Device to run computations on (default: "cpu").
        lower_bound: Lower bound for positions (scalar or per-dimension tensor).
        upper_bound: Upper bound for positions (scalar or per-dimension tensor).

    Example:
        >>> model = torch.nn.Linear(10, 2)
        >>> optimizer = GWO(model.parameters(), swarm_size=30, max_iter=500)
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
        **kwargs: Any,
    ) -> None:
        super().__init__(params, swarm_size=swarm_size, device=device, **kwargs)
        self.max_iter = max_iter
        self.iteration_count = 0

    def _init_swarm(self) -> None:
        """Initialize wolf positions and fitness."""
        param_shape = self._get_param_shape()
        self.swarm_size = self.defaults["swarm_size"]

        self.positions = self._init_positions(param_shape[0])

        self.fitness = torch.full(
            (self.swarm_size,),
            float("inf"),
            device=self.device,
        )

        self.alpha_position = torch.zeros(param_shape[0], device=self.device)
        self.alpha_fitness = torch.tensor(float("inf"), device=self.device)

        self.beta_position = torch.zeros(param_shape[0], device=self.device)
        self.beta_fitness = torch.tensor(float("inf"), device=self.device)

        self.delta_position = torch.zeros(param_shape[0], device=self.device)
        self.delta_fitness = torch.tensor(float("inf"), device=self.device)

    def _update_positions(self) -> None:
        """Update wolf positions based on alpha, beta, delta (vectorized)."""
        closure = getattr(self, "_current_closure", None)
        if closure is None:
            return

        fitness = self._evaluate_fitness(self.positions, closure)

        # Merge current leaders with new candidates and select top 3.
        # This ensures alpha/beta/delta always reflect the best solutions seen.
        all_positions = torch.cat(
            [
                self.alpha_position.unsqueeze(0),
                self.beta_position.unsqueeze(0),
                self.delta_position.unsqueeze(0),
                self.positions,
            ],
            dim=0,
        )
        all_fitness = torch.cat(
            [
                self.alpha_fitness.unsqueeze(0),
                self.beta_fitness.unsqueeze(0),
                self.delta_fitness.unsqueeze(0),
                fitness,
            ],
            dim=0,
        )

        sorted_indices = torch.argsort(all_fitness)

        self.alpha_fitness = all_fitness[sorted_indices[0]].clone()
        self.alpha_position = all_positions[sorted_indices[0]].clone()
        self.beta_fitness = all_fitness[sorted_indices[1]].clone()
        self.beta_position = all_positions[sorted_indices[1]].clone()
        self.delta_fitness = all_fitness[sorted_indices[2]].clone()
        self.delta_position = all_positions[sorted_indices[2]].clone()

        a = 2 - self.iteration_count * (2 / self.max_iter)

        r1_alpha = torch.rand_like(self.positions)
        r2_alpha = torch.rand_like(self.positions)
        A1 = 2 * a * r1_alpha - a
        C1 = 2 * r2_alpha
        D1 = torch.abs(C1 * self.alpha_position - self.positions)
        X1 = self.alpha_position - A1 * D1

        r1_beta = torch.rand_like(self.positions)
        r2_beta = torch.rand_like(self.positions)
        A2 = 2 * a * r1_beta - a
        C2 = 2 * r2_beta
        D2 = torch.abs(C2 * self.beta_position - self.positions)
        X2 = self.beta_position - A2 * D2

        r1_delta = torch.rand_like(self.positions)
        r2_delta = torch.rand_like(self.positions)
        A3 = 2 * a * r1_delta - a
        C3 = 2 * r2_delta
        D3 = torch.abs(C3 * self.delta_position - self.positions)
        X3 = self.delta_position - A3 * D3

        self.positions = (X1 + X2 + X3) / 3

        # Apply bounds if configured
        self.positions = self._clip_to_bounds(self.positions)

        self._set_params(self.alpha_position)
        self.iteration_count += 1

    def step(self, closure: Any | None = None) -> Any:
        """Perform one GWO optimization step.

        Args:
            closure: A closure that reevaluates the model and returns the loss.

        Returns:
            The loss value if closure is provided, None otherwise.
        """
        self._current_closure = closure
        return super().step(closure)
