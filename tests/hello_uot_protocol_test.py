"""
CN: 用受控 oracle 验证 UOT 的停止、重试和 warm-start 契约。
EN: Verify UOT stopping, retry and warm-start contracts with a controlled oracle.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from hello_ot.variants.unbalanced import algorithm as algo
from hello_ot.variants.unbalanced import correction
from hello_ot.variants.unbalanced import initialization


def controlled(monkeypatch, atoms):
    """
    CN: 构造有限、正质量的模拟 OT 输出，保留真实 outer dual 公式。
    EN: Supply finite positive-mass OT outputs while retaining actual outer dual formulas.
    """
    calls = []
    values = iter(atoms)

    def solve(**kwargs):
        """
        CN: 每次返回指定对偶势并保存精度和继承状态。
        EN: Return the specified dual and record tolerance and inheritance.
        """
        calls.append(kwargs)
        value = next(values)
        return SimpleNamespace(state=object(), coupling=sparse.eye(2, format='coo')*.5,
            hello_result=SimpleNamespace(solution=SimpleNamespace(
                source_dual=np.full(2, value), target_dual=np.full(2, value))))

    monkeypatch.setattr(algo, 'solve_bilinear_subproblem', solve)
    monkeypatch.setattr(algo, 'inherited_dual_from_state', lambda state: state)
    monkeypatch.setattr(algo, 'fully_correct_atom_weights', lambda *args, **kwargs: {})
    return calls


def test_zero_direction_does_not_replace_primal_dual_certificate(monkeypatch):
    """
    CN: FW gap 为零但上下界未闭合时，必须继续至上限且不报成功。
    EN: A zero FW gap with open primal/dual bounds must not certify convergence.
    """
    calls = controlled(monkeypatch, [0., 0.])
    result = algo.solve_unbalanced(np.zeros((2, 1)), np.ones((2, 1)),
                                  initialization=None, max_iterations=2)
    assert not result.converged and result.iterations == 2
    assert result.best_bounds.relative_primal_dual_gap > .1
    assert calls[0]['inherited_dual'] is None
    assert calls[1]['inherited_dual'] is not None
    assert calls[0]['config'].ensure_final_dual_feasible
    assert calls[0]['config'].cost_perturbation == 'on'
    assert calls[0]['config'].cost_precision == 'finest_fp64'


@pytest.mark.parametrize('external', [False, True])
def test_only_explicit_target_potential_warm_starts_first_oracle(monkeypatch, external):
    mass = np.full(2, .5)
    calls = controlled(monkeypatch, [0., 0.])
    oracle = algo.solve_bilinear_subproblem
    monkeypatch.setattr(initialization, 'solve_bilinear_subproblem', lambda **kwargs:
        SimpleNamespace(**vars(oracle(**kwargs)), diagnostics={}))
    monkeypatch.setattr(initialization, '_run_ott_sinkhorn_marginals', lambda *args, **kwargs: (mass, mass))
    init = algo.UOTInitialization(mass, mass, np.zeros(2)) if external else 'ott_sinkhorn'
    algo.solve_unbalanced(np.zeros((2, 1)), np.ones((2, 1)), initialization=init, max_iterations=1)
    assert (calls[0]['inherited_dual'] is not None) == external
    assert calls[0]['config'].cost_perturbation == 'on'


def test_negative_direction_retries_tighter_then_fails(monkeypatch):
    """
    CN: 负方向必须收紧十倍重试，仍非法则失败。
    EN: A negative direction must retry tenfold tighter and fail if still invalid.
    """
    calls = controlled(monkeypatch, [-.1]*5)
    with pytest.raises(RuntimeError, match='Invalid FW oracle after refinement'):
        algo.solve_unbalanced(np.zeros((2, 1)), np.ones((2, 1)), initialization=None)
    assert len(calls) == 5
    assert calls[1]['config'].lp_tolerance == pytest.approx(calls[0]['config'].lp_tolerance/10)
    assert calls[-1]['config'].lp_tolerance == pytest.approx(calls[0]['config'].lp_tolerance/10000)


def test_negative_direction_can_need_multiple_refinements(monkeypatch):
    calls = controlled(monkeypatch, [-.1, -.01, 0.])
    result = algo.solve_unbalanced(np.zeros((2, 1)), np.ones((2, 1)),
                                  initialization=None, max_iterations=1)
    assert len(calls) == 3
    assert result.metadata['oracle_audit'][0]['refinement_attempts'] == 2
    assert not result.converged


def test_negative_direction_can_be_repaired_by_retry(monkeypatch):
    """
    CN: 合法重试的结果可继续，且重试与调用次数进入审计记录。
    EN: A valid retry can continue, recording retry and oracle counts.
    """
    controlled(monkeypatch, [-.1, 0.])
    result = algo.solve_unbalanced(np.zeros((2, 1)), np.ones((2, 1)),
                                  initialization=None, max_iterations=1)
    assert not result.converged
    assert result.metadata['oracle_calls'] == 2
    assert result.metadata['oracle_audit'][0]['retried']


def test_invalid_dual_bound_is_not_clamped_to_convergence():
    """
    CN: 实质弱对偶违反必须报错，不能截成零。
    EN: A material weak-duality violation must raise instead of being clipped to zero.
    """
    with pytest.raises(FloatingPointError, match='Invalid UOT'):
        algo._relative_primal_dual_gap(1., 2.)


def test_correction_iteration_budget_is_a_distinct_terminal_condition(monkeypatch):
    from scipy.optimize import OptimizeResult
    from hello_ot.variants.unbalanced.dual_atoms import DualAtomMixture
    mixture = DualAtomMixture(np.zeros((2, 2)), np.zeros((2, 2)), np.array([1., 0.]))
    monkeypatch.setattr(correction, '_minimize_atom_weights', lambda *a, **k:
        OptimizeResult(x=np.array([1., 0.]), success=False, status=1,
                       message='STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT', nit=200))
    with pytest.raises(correction.CorrectionIterationLimit):
        correction.fully_correct_atom_weights(mixture, np.log([.5, .5]), np.log([.5, .5]),
                                             1., 1., 1., 1.)


def test_optimizer_failure_is_explicit(monkeypatch):
    """
    CN: 优化器失败不得静默变成线段更新或成功结果。
    EN: Optimizer failure must not silently turn into a segment update or success.
    """
    from hello_ot.variants.unbalanced.dual_atoms import DualAtomMixture
    mix = DualAtomMixture(np.zeros((2, 2)), np.zeros((2, 2)), np.array([1., 0.]))
    monkeypatch.setattr(correction, '_minimize_atom_weights', lambda *a, **k:
        SimpleNamespace(success=False, message='iteration limit', x=np.array([1., 0.]), nit=200))
    with pytest.raises(RuntimeError, match='iteration limit'):
        correction.fully_correct_atom_weights(mix, np.log([.5, .5]), np.log([.5, .5]), 1., 1., 1., 1.)


def test_large_marginal_change_uses_cold_hierarchy(monkeypatch):
    """
    CN: 初始边际明显变化时拒绝继承势，不无条件 warm start。
    EN: Reject inherited potentials when marginals change substantially instead of always warm-starting.
    """
    from hello_ot.variants.unbalanced.types import UOTInitialization
    from hello_ot.variants.unbalanced.dual_atoms import DualAtomMixture
    calls = controlled(monkeypatch, [0.])
    monkeypatch.setattr(algo, 'initialize_unbalanced_fcfw', lambda **kwargs:
        (DualAtomMixture.zeros(2, 2), None, SimpleNamespace(state=object())))
    init = UOTInitialization(np.array([.999, .001]), np.array([.5, .5]))
    algo.solve_unbalanced(np.zeros((2, 1)), np.ones((2, 1)), initialization=init, max_iterations=1)
    assert calls[0]['inherited_dual'] is None


def test_native_warm_path_applies_final_correction_before_export(monkeypatch):
    """
    CN: 修正后的状态必须实际流向返回结果，而不是只修改诊断标志。
    EN: The corrected state must reach the result rather than only a diagnostic flag.
    """
    from dataclasses import replace
    import hello_ot
    from hello_ot.variants import _balanced as balanced
    from hello_ot import _native_compat
    from hello_ot.cost import _prepare_bilinear_problem
    cfg = replace(balanced.algorithm_config(hello_ot.SolverOptions()), ensure_final_dual_feasible=True)
    problem = _prepare_bilinear_problem(source_points=np.zeros((2, 1)), target_points=np.zeros((2, 1)),
        source_offset=np.ones(2), target_offset=np.ones(2), source_mass=np.full(2, .5), target_mass=np.full(2, .5))
    raw = dict(warm_start_state=SimpleNamespace(dual_uv=np.ones(4)))
    corrected = SimpleNamespace(dual_uv=np.zeros(4))
    monkeypatch.setattr(_native_compat, 'require_native_runtime_compatibility', lambda: None)
    monkeypatch.setattr(balanced, '_require_cuda_runtime', lambda: None)
    monkeypatch.setattr(balanced, 'build_warm_start_from_dual', lambda *a, **k: (object(), {}))
    monkeypatch.setattr(balanced, '_refine_lowrank_from_warm_start', lambda **k: raw)
    precisions = []

    def correct(state, **kwargs):
        """
        CN: 记录最终认证精度并返回修正状态。
        EN: Record final certification precision and return the corrected state.
        """
        precisions.append(kwargs['compute_precision'])
        return corrected, {'final_dual_feasibility_corrected': True}

    monkeypatch.setattr(balanced, '_ensure_lowrank_final_dual_feasible', correct)
    monkeypatch.setattr(balanced, '_solution', lambda actual, **k: actual['warm_start_state'])
    monkeypatch.setattr(balanced, '_stage_result', lambda *a, **k: None)
    monkeypatch.setattr('torch.cuda.synchronize', lambda: None)
    result = balanced._solve_from_dual_unprofiled(problem, object(), cfg,
        preparation='preserve', support_proposal_problem=None)
    assert result.solution is corrected
    assert precisions == ['fp64']


def test_last_correction_can_certify_convergence(monkeypatch):
    """
    CN: 最后一次系数修正使证书达标时，必须标记收敛。
    EN: Certify convergence when the final coefficient correction closes the bounds.
    """
    controlled(monkeypatch, [0.])
    original = algo.compute_translated_dual_state
    calls = []

    def translated(*args, **kwargs):
        """
        CN: 保留真实状态，只控制最后一次修正产生的对偶下界。
        EN: Retain the actual state while controlling the final corrected lower bound.
        """
        state = original(*args, **kwargs)
        calls.append(state)
        if len(calls) == 2:
            state['dual_objective'] = 1.
        return state

    monkeypatch.setattr(algo, 'compute_translated_dual_state', translated)
    result = algo.solve_unbalanced(np.zeros((2, 1)), np.ones((2, 1)),
                                  initialization=None, max_iterations=1)
    assert result.converged
    assert result.convergence_reason == 'historical_bounds'
    assert result.best_bounds.relative_primal_dual_gap <= 1e-6


def test_asymmetric_dual_objective_and_gradient_agree():
    """
    CN: 非对称 penalty 下用独立指数公式和有限差分验证对偶目标与梯度。
    EN: Verify asymmetric dual values and gradients against an independent exponential formula and finite differences.
    """
    from hello_ot.variants.unbalanced.objective import compute_translated_dual_state
    a, b = np.array([.2, .8]), np.array([.7, .3])
    f, g = np.array([.04, -.02]), np.array([.03, -.01])
    args = (np.log(a), np.log(b), .045, 99.995, 1., 1.)
    state = compute_translated_dual_state(f, g, *args)
    expected = -.045*np.dot(a, np.expm1(-state['source_potential']/.045))
    expected -= 99.995*np.dot(b, np.expm1(-state['target_potential']/99.995))
    assert state['dual_objective'] == pytest.approx(expected, abs=1e-13)
    for index in range(2):
        step = np.zeros(2); step[index] = 1e-6
        plus = compute_translated_dual_state(f+step, g, *args)['dual_objective']
        minus = compute_translated_dual_state(f-step, g, *args)['dual_objective']
        assert (plus-minus)/2e-6 == pytest.approx(state['source_gradient'][index], rel=1e-6)


def test_squared_distance_factorization_preserves_original_geometry():
    """
    CN: 不通过 FP32 sqrt(2) 缩放改变目标几何。
    EN: Preserve the original geometry without FP32 sqrt(2) rescaling.
    """
    from hello_ot.variants.unbalanced.objective import sparse_linear_cost
    x = np.array([[.1, .3], [.2, .7]], dtype=np.float32)
    y = np.array([[.9, .4], [.4, .2]], dtype=np.float32)
    fx, ox = algo._sqeuclidean_factors(x)
    fy, oy = algo._sqeuclidean_factors(y)
    plan = sparse.eye(2, format='coo')*.5
    value = sparse_linear_cost(plan, fx, fy, ox, oy, dot_scale=2.)
    expected = .5*np.square(x.astype(np.float64)-y.astype(np.float64)).sum()
    assert value == pytest.approx(expected, abs=1e-15)
