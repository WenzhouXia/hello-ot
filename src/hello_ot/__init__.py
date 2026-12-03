"""
CN: HELLO 的公开 Python API。
EN: Public Python API for HELLO.
"""

from __future__ import annotations

from typing import Any

from .config import SolverOptions
from .types import PointCloudCostType, PrewarmStats, Problem, Result
from .variants import (
    GromovResult,
    SemiDiscreteResult,
    UOTConvergenceBounds,
    UOTInitialization,
    UnbalancedResult,
    solve_gromov,
    solve_semidiscrete,
    solve_unbalanced,
)


def prewarm(*args: Any, **kwargs: Any) -> PrewarmStats:
    """
    CN: 预热选定 HELLO 后端使用的内核和求解器。
    EN: Prewarm the kernels and solvers used by the selected HELLO backend.
    """
    try:
        from .prewarm import prewarm as implementation
        return implementation(*args, **kwargs)
    finally:
        # CN: 子模块首次导入会覆盖同名包属性，恢复公开的可调用入口。
        # EN: Initial submodule import replaces the package attribute; restore the public callable.
        globals()["prewarm"] = _prewarm_dispatch


_prewarm_dispatch = prewarm


def solve(
    source_points: Problem | Any,
    target_points: Any | None = None,
    *,
    source_mass: Any | None = None,
    target_mass: Any | None = None,
    cost: PointCloudCostType | None = None,
    max_iterations: int = 100,
    random_seed: int = 42,
    options: SolverOptions | None = None,
) -> Result:
    """
    CN: 求解平衡点云最优传输；数组调用默认使用平方欧氏代价和均匀质量。
    EN: Solve balanced point-cloud OT; array calls default to squared Euclidean cost and uniform masses.

    CN: options.tolerance 同时控制 LP 和完整对偶可行性容差，默认保留论文设置 1e-6。
    EN: options.tolerance controls LP and full dual-feasibility tolerances, retaining the paper default 1e-6.
    """
    if isinstance(source_points, Problem):
        if target_points is not None or source_mass is not None or target_mass is not None or cost is not None:
            raise TypeError(
                "When the first argument is Problem, target_points, masses, and cost must not be repeated."
            )
        problem = source_points
    else:
        if target_points is None:
            raise TypeError("target_points is required when solving from arrays")
        problem = Problem(
            source_points=source_points,
            target_points=target_points,
            source_mass=source_mass,
            target_mass=target_mass,
            cost_type="l2^2" if cost is None else cost,
        )
    if int(max_iterations) < 1:
        raise ValueError("max_iterations must be >= 1")
    if not isinstance(random_seed, int):
        raise TypeError("random_seed must be an int")
    resolved_options = SolverOptions() if options is None else options
    if not isinstance(resolved_options, SolverOptions):
        raise TypeError("options must be SolverOptions or None")

    from .api import solve_problem

    return solve_problem(
        problem,
        resolved_options._to_internal_config(
            max_iterations=int(max_iterations),
            random_seed=int(random_seed),
        ),
    )


__all__ = [
    "GromovResult",
    "PrewarmStats",
    "Problem",
    "Result",
    "SemiDiscreteResult",
    "SolverOptions",
    "UOTConvergenceBounds",
    "UOTInitialization",
    "UnbalancedResult",
    "prewarm",
    "solve",
    "solve_gromov",
    "solve_semidiscrete",
    "solve_unbalanced",
]
