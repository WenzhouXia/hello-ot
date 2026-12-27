from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Callable, Optional, Tuple

import numpy as np

from hello_ot.config import SolverOptions
from hello_ot.types import SparseOTSolution
from hello_ot.variants._balanced import (
    algorithm_config,
    inherited_dual_from_state,
    solve_bilinear_subproblem,
)
from hello_ot.variants._validation import matrix, positive_mass

from .correction import fully_correct_atom_weights
from .dual_atoms import DualAtomMixture, canonicalize_atom
from .initialization import initialize_unbalanced_fcfw
from .objective import (
    compute_translated_dual_state,
    evaluate_primal_certificate,
)
from .types import (
    UOTConvergenceBounds,
    UOTIterationRecord,
    UnbalancedResult,
    _UOTIterationSnapshot,
    UOTInitialization,
)


ProgressCallback = Callable[[UOTIterationRecord], None]


def _relative_primal_dual_gap(primal_objective: float, dual_objective: float) -> float:
    """
    CN: 计算相对 primal-dual gap，并拒绝实质弱对偶违反。
    EN: Compute the relative primal-dual gap and reject material weak-duality violations.
    """
    gap = float(primal_objective) - float(dual_objective)
    scale = max(abs(float(primal_objective)), abs(float(dual_objective)), 1e-15)
    if not np.isfinite(gap) or gap < -1e-10*scale:
        raise FloatingPointError(f'Invalid UOT primal/dual bounds: primal={primal_objective}, dual={dual_objective}')
    return float(gap / scale)


def _is_better_primal_snapshot(
    candidate: _UOTIterationSnapshot,
    incumbent: Optional[_UOTIterationSnapshot],
) -> bool:
    """
    CN: 按 primal objective、paired dual objective、较早迭代的顺序选择 snapshot。
    EN: Select a snapshot by primal objective, paired dual objective, then earlier iteration.
    """
    if incumbent is None:
        return True
    if candidate.primal_objective != incumbent.primal_objective:
        return candidate.primal_objective < incumbent.primal_objective
    if candidate.dual_objective != incumbent.dual_objective:
        return candidate.dual_objective > incumbent.dual_objective
    return candidate.iteration < incumbent.iteration


def _sqeuclidean_factors(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # CN: 保留原始 FP32 坐标，以显式 dot_scale=2 避免 sqrt(2) 缩放引入额外几何误差。
    # EN: Keep original FP32 coordinates and explicit dot_scale=2 to avoid extra rounding from sqrt(2) scaling.
    factors = np.ascontiguousarray(points, dtype=np.float32)
    exact = factors.astype(np.float64)
    offsets = np.einsum('ij,ij->i', exact, exact)
    return factors, offsets


def solve_unbalanced(
    source_points: Any,
    target_points: Any,
    source_mass: Optional[Any] = None,
    target_mass: Optional[Any] = None,
    *,
    rho_source: float = 1.0,
    rho_target: float = 1.0,
    max_iterations: int = 300,
    tolerance: float = 1e-4,
    initialization: Optional[str] | UOTInitialization = "ott_sinkhorn",
    options: Optional[SolverOptions] = None,
    progress_callback: Optional[ProgressCallback] = None,
    candidate_callback: Optional[Callable[[SparseOTSolution, int], None]] = None,
    warm_start_marginal_change_threshold: float | None = 1e-2,
    correction_max_iterations: int = 200,
    correction_tolerance: float = 1e-12,
    random_seed: int = 42,
) -> UnbalancedResult:
    """
    CN: 求解基于 Fully-Corrective Frank-Wolfe (FCFW) 的 KL 非平衡最优传输。
    EN: Solve KL-unbalanced optimal transport via Fully-Corrective Frank-Wolfe (FCFW).
    """
    started_total = time.perf_counter()

    # CN: 1. 严格输入校验与特征转换
    # EN: 1. Strict input validation and feature factorization
    src_pts = matrix(source_points, name="source_points")
    tgt_pts = matrix(target_points, name="target_points")
    if src_pts.shape[1] != tgt_pts.shape[1]:
        raise ValueError(
            f"Point cloud feature dimensions must match; got {src_pts.shape[1]} != {tgt_pts.shape[1]}"
        )
    n_source = int(src_pts.shape[0])
    n_target = int(tgt_pts.shape[0])

    src_mass = positive_mass(source_mass, size=n_source, name="source_mass")
    tgt_mass = positive_mass(target_mass, size=n_target, name="target_mass")

    if float(rho_source) <= 0.0 or float(rho_target) <= 0.0:
        raise ValueError("rho_source and rho_target must be strictly positive")
    if int(max_iterations) < 1:
        raise ValueError("max_iterations must be at least 1")
    if float(tolerance) <= 0.0:
        raise ValueError("tolerance must be strictly positive")

    source_factors, source_offset = _sqeuclidean_factors(src_pts)
    target_factors, target_offset = _sqeuclidean_factors(tgt_pts)

    if (warm_start_marginal_change_threshold is not None
            and (not np.isfinite(warm_start_marginal_change_threshold)
                 or not 0 <= warm_start_marginal_change_threshold <= 1)):
        raise ValueError('warm_start_marginal_change_threshold must be in [0,1] or None')
    if correction_max_iterations < 1 or not np.isfinite(correction_tolerance) or correction_tolerance <= 0:
        raise ValueError('Correction requires positive iteration and tolerance limits')
    if options is None:
        options = SolverOptions(cost_precision="finest_fp64", cost_perturbation="on")
    cfg = replace(
        algorithm_config(options, random_seed=random_seed, allow_cost_perturbation=True),
        ensure_final_dual_feasible=True,
    )
    source_total = float(np.sum(src_mass))
    target_total = float(np.sum(tgt_mass))
    log_src_mass = np.log(src_mass)
    log_tgt_mass = np.log(tgt_mass)

    # CN: 2. 初始化 DualAtomMixture 与首个 primal certificate
    # EN: 2. Initialize DualAtomMixture and first primal certificate
    mixture, initial_snapshot, subproblem = initialize_unbalanced_fcfw(
        source_factors=source_factors,
        target_factors=target_factors,
        source_offset=source_offset,
        target_offset=target_offset,
        source_points=src_pts,
        target_points=tgt_pts,
        source_mass=src_mass,
        target_mass=tgt_mass,
        rho_source=float(rho_source),
        rho_target=float(rho_target),
        config=cfg,
        initialization=initialization,
    )
    best_primal_snapshot = initial_snapshot
    best_primal = float("inf") if initial_snapshot is None else float(initial_snapshot.primal_objective)
    best_primal_iteration = -1 if initial_snapshot is None else int(initial_snapshot.iteration)
    best_dual = -float("inf") if initial_snapshot is None else float(initial_snapshot.dual_objective)
    best_dual_iteration = -1 if initial_snapshot is None else int(initial_snapshot.iteration)
    backend_warm_start: Any = None if subproblem is None else subproblem.state
    previous_marginals = (None if not isinstance(initialization, UOTInitialization) else
                          (initialization.source_marginal / np.sum(initialization.source_marginal),
                           initialization.target_marginal / np.sum(initialization.target_marginal)))
    if previous_marginals is None and subproblem is not None:
        previous_marginals = subproblem.diagnostics.get('uot_initial_marginals')
    oracle_audit = []

    def notify(snapshot):
        """
        CN: 向实验观察者提供真实 primal 候选；主算法不依赖观察者返回值。
        EN: Expose actual primal candidates to observers without consuming their return values.
        """
        if candidate_callback is not None:
            coo = snapshot.coupling.tocoo(copy=False)
            candidate_callback(SparseOTSolution(shape=(n_source, n_target), rows=coo.row.copy(),
                cols=coo.col.copy(), values=coo.data.copy(), source_dual=snapshot.source_potential.copy(),
                target_dual=snapshot.target_potential.copy()), snapshot.iteration)

    if initial_snapshot is not None:
        notify(initial_snapshot)

    records: list[UOTIterationRecord] = []
    converged = False
    convergence_reason = "max_iterations"
    iterations_run = 0

    # CN: 3. FCFW 外部主循环
    # EN: 3. FCFW outer loop
    for outer_iter in range(int(max_iterations)):
        iterations_run += 1
        t_iter = time.perf_counter()

        # CN: 3a. 计算当前 dual potentials 与归一化边际
        # EN: 3a. Compute current combined potentials and normalized marginals
        f_curr, g_curr = mixture.current()
        state = compute_translated_dual_state(
            f_curr,
            g_curr,
            log_src_mass,
            log_tgt_mass,
            float(rho_source),
            float(rho_target),
            source_total,
            target_total,
        )
        current_dual = float(state["dual_objective"])
        if current_dual > best_dual:
            best_dual = current_dual
            best_dual_iteration = int(outer_iter + 1)

        # CN: 3b. 求解平衡 OT 子问题以生成新 Frank-Wolfe atom
        # EN: 3b. Solve balanced OT subproblem to find next Frank-Wolfe atom
        marginal_change = (None if previous_marginals is None else max(
            .5*float(np.abs(state['source_normalized']-previous_marginals[0]).sum()),
            .5*float(np.abs(state['target_normalized']-previous_marginals[1]).sum())))
        eligible = (backend_warm_start is not None and (warm_start_marginal_change_threshold is None
                    or marginal_change is not None and marginal_change <= warm_start_marginal_change_threshold))
        inherited = (
            inherited_dual_from_state(backend_warm_start)
            if eligible
            else None
        )
        subproblem = solve_bilinear_subproblem(
            source_points=source_factors,
            target_points=target_factors,
            source_offset=source_offset,
            target_offset=target_offset,
            source_mass=state["source_normalized"],
            target_mass=state["target_normalized"],
            config=cfg,
            inherited_dual=inherited,
            preparation="preserve",
            dot_scale=2.,
        )
        backend_warm_start = subproblem.state

        atom_src, atom_tgt = canonicalize_atom(
            subproblem.hello_result.solution.source_dual,
            subproblem.hello_result.solution.target_dual,
        )

        # CN: 3c. 方向导数与对偶 gap 检查
        # EN: 3c. Directional derivative and duality gap check
        d_src = atom_src - state["source_potential"]
        d_tgt = atom_tgt - state["target_potential"]
        fw_gap = float(
            np.dot(state["source_gradient"], d_src)
            + np.dot(state["target_gradient"], d_tgt)
        )
        initial_gap = fw_gap
        retried = False
        refinement_attempts = 0
        if not np.isfinite(fw_gap):
            raise FloatingPointError('Nonfinite UOT FW directional gap')
        while fw_gap < -1e-10 and refinement_attempts < 4:
            retried = True
            refinement_attempts += 1
            retry_cfg = replace(cfg, lp_tolerance=cfg.lp_tolerance/10**refinement_attempts,
                                dual_feasibility_tolerance=cfg.dual_feasibility_tolerance/10**refinement_attempts)
            subproblem = solve_bilinear_subproblem(
                source_points=source_factors, target_points=target_factors,
                source_offset=source_offset, target_offset=target_offset,
                source_mass=state['source_normalized'], target_mass=state['target_normalized'],
                config=retry_cfg, inherited_dual=inherited, preparation='preserve', dot_scale=2.)
            atom_src, atom_tgt = canonicalize_atom(subproblem.hello_result.solution.source_dual,
                                                  subproblem.hello_result.solution.target_dual)
            fw_gap = float(np.dot(state['source_gradient'], atom_src-state['source_potential'])
                           + np.dot(state['target_gradient'], atom_tgt-state['target_potential']))
            if not np.isfinite(fw_gap):
                raise RuntimeError(f'Invalid FW oracle after refinement: initial_gap={initial_gap:.3e}, retry_gap={fw_gap:.3e}')
        if fw_gap < -1e-10:
            raise RuntimeError(f'Invalid FW oracle after refinement: initial_gap={initial_gap:.3e}, retry_gap={fw_gap:.3e}')
        backend_warm_start = subproblem.state
        previous_marginals = (state['source_normalized'].copy(), state['target_normalized'].copy())
        oracle_audit.append(dict(iteration=outer_iter+1, warm_start_used=eligible,
                                 marginal_tv_change=marginal_change, retried=retried,
                                 refinement_attempts=refinement_attempts,
                                 initial_fw_gap=initial_gap, fw_gap=fw_gap))

        # CN: 评估当前子问题的 primal certificate
        # EN: Evaluate primal certificate of current subproblem
        cert = evaluate_primal_certificate(
            subproblem.coupling,
            state["transported_mass"],
            src_mass,
            tgt_mass,
            source_factors,
            target_factors,
            source_offset,
            target_offset,
            float(rho_source),
            float(rho_target),
            dot_scale=2.,
        )
        snapshot = _UOTIterationSnapshot.from_state_and_certificate(
            iteration=int(outer_iter + 1),
            state=state,
            certificate=cert,
        )
        notify(snapshot)
        if _is_better_primal_snapshot(snapshot, best_primal_snapshot):
            best_primal_snapshot = snapshot
            best_primal = float(snapshot.primal_objective)
            best_primal_iteration = int(snapshot.iteration)

        snapshot_rel_gap = _relative_primal_dual_gap(snapshot.primal_objective, snapshot.dual_objective)
        best_rel_gap = _relative_primal_dual_gap(best_primal, best_dual)
        snapshot_atom_count = mixture.atom_count
        snapshot_nonzero_atom_count = mixture.nonzero_atom_count

        # CN: 收敛判定
        # EN: Convergence check
        if best_rel_gap <= float(tolerance):
            converged = True
            convergence_reason = 'historical_bounds'
            post_correction_dual = None
        else:
            # CN: 3d. 将新 atom 加入原子池并执行单纯形完全矫正
            # EN: 3d. Append new atom and execute fully corrective simplex optimization
            mixture.append(atom_src, atom_tgt)
            fully_correct_atom_weights(
                mixture,
                log_src_mass,
                log_tgt_mass,
                float(rho_source),
                float(rho_target),
                source_total,
                target_total,
                max_iter=correction_max_iterations,
                ftol=correction_tolerance,
            )
            corrected_state = compute_translated_dual_state(
                *mixture.current(),
                log_src_mass,
                log_tgt_mass,
                float(rho_source),
                float(rho_target),
                source_total,
                target_total,
            )
            post_correction_dual = float(corrected_state["dual_objective"])
            if post_correction_dual > best_dual:
                best_dual = post_correction_dual
                best_dual_iteration = int(outer_iter + 1)
            best_rel_gap = _relative_primal_dual_gap(best_primal, best_dual)
            if best_rel_gap <= float(tolerance):
                converged = True
                convergence_reason = 'historical_bounds'

        rec = UOTIterationRecord(
            iteration=int(outer_iter + 1),
            wall_time=float(time.perf_counter() - t_iter),
            primal_objective=float(snapshot.primal_objective),
            dual_objective=float(snapshot.dual_objective),
            relative_primal_dual_gap=snapshot_rel_gap,
            post_correction_dual_objective=post_correction_dual,
            best_primal_objective=best_primal,
            best_primal_iteration=best_primal_iteration,
            best_dual_objective=best_dual,
            best_dual_iteration=best_dual_iteration,
            best_relative_primal_dual_gap=best_rel_gap,
            fw_directional_gap=fw_gap,
            atom_count=snapshot_atom_count,
            nonzero_atom_count=snapshot_nonzero_atom_count,
        )
        records.append(rec)
        if progress_callback is not None:
            progress_callback(rec)
        if converged:
            break

    total_wall_time = float(time.perf_counter() - started_total)

    # CN: 4. 封装结果对象
    # EN: 4. Wrap final result
    if best_primal_snapshot is None:
        raise RuntimeError("UOT solver completed without producing a primal snapshot")
    best_coo = best_primal_snapshot.coupling.tocoo(copy=False)
    solution = SparseOTSolution(
        shape=(n_source, n_target),
        rows=best_coo.row,
        cols=best_coo.col,
        values=best_coo.data,
        source_dual=best_primal_snapshot.source_potential,
        target_dual=best_primal_snapshot.target_potential,
    )

    snapshot_rel_gap = _relative_primal_dual_gap(
        best_primal_snapshot.primal_objective,
        best_primal_snapshot.dual_objective,
    )
    best_bounds = UOTConvergenceBounds(
        primal_objective=best_primal,
        primal_iteration=best_primal_iteration,
        dual_objective=best_dual,
        dual_iteration=best_dual_iteration,
        relative_primal_dual_gap=_relative_primal_dual_gap(best_primal, best_dual),
    )

    return UnbalancedResult(
        objective=float(best_primal_snapshot.primal_objective),
        dual_objective=float(best_primal_snapshot.dual_objective),
        relative_primal_dual_gap=snapshot_rel_gap,
        solution=solution,
        source_marginal=best_primal_snapshot.source_marginal,
        target_marginal=best_primal_snapshot.target_marginal,
        transported_mass=float(best_primal_snapshot.transported_mass),
        best_bounds=best_bounds,
        snapshot_iteration=int(best_primal_snapshot.iteration),
        convergence_reason=convergence_reason,
        total_wall_time=total_wall_time,
        iterations=iterations_run,
        converged=converged,
        records=tuple(records),
        metadata={
            "rho_source": float(rho_source),
            "rho_target": float(rho_target),
            "initialization": 'external' if isinstance(initialization, UOTInitialization) else str(initialization),
            "backend": str(cfg.backend),
            "oracle_calls": int(initial_snapshot is not None)+len(oracle_audit)+sum(x['retried'] for x in oracle_audit),
            "oracle_audit": oracle_audit,
            "correction_solver": 'lbfgsb',
            "warm_start_marginal_change_threshold": warm_start_marginal_change_threshold,
        },
    )


__all__ = ["solve_unbalanced"]
