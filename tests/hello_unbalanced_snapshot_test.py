from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

import hello_ot.variants.unbalanced.algorithm as unbalanced_algorithm


class _FakeMixture:
    def __init__(self) -> None:
        self._atom_count = 1

    def current(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)

    def append(self, source_atom: np.ndarray, target_atom: np.ndarray) -> int:
        self._atom_count += 1
        return self._atom_count - 1

    @property
    def atom_count(self) -> int:
        return self._atom_count

    @property
    def nonzero_atom_count(self) -> int:
        return self._atom_count


def test_unbalanced_result_keeps_snapshot_and_historical_bounds_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    CN: 返回解必须来自最佳 primal snapshot，历史最佳 dual bound 必须单独报告。
    EN: The returned solution must come from the best primal snapshot while the best
    historical dual bound is reported separately.
    """
    mixture = _FakeMixture()
    dual_values = iter([2.0, 5.0, 5.0, 6.0])
    primal_values = iter([8.0, 9.0])
    callbacks = []
    initial_snapshot = unbalanced_algorithm._UOTIterationSnapshot.from_state_and_certificate(
        iteration=0,
        state={
            "source_potential": np.ones(2, dtype=np.float64),
            "target_potential": -np.ones(2, dtype=np.float64),
            "dual_objective": 1.0,
        },
        certificate={
            "coupling": sp.eye(2, format="coo", dtype=np.float64) * 0.5,
            "source_marginal": np.array([0.5, 0.5], dtype=np.float64),
            "target_marginal": np.array([0.5, 0.5], dtype=np.float64),
            "transported_mass": 1.0,
            "primal_objective": 10.0,
        },
    )

    def translated_state(*args, **kwargs):
        dual = next(dual_values)
        return {
            "source_potential": np.full(2, dual, dtype=np.float64),
            "target_potential": np.full(2, -dual, dtype=np.float64),
            "source_normalized": np.full(2, 0.5, dtype=np.float64),
            "target_normalized": np.full(2, 0.5, dtype=np.float64),
            "transported_mass": 1.0,
            "dual_objective": dual,
            "source_gradient": np.ones(2, dtype=np.float64),
            "target_gradient": np.ones(2, dtype=np.float64),
        }

    def primal_certificate(*args, **kwargs):
        primal = next(primal_values)
        return {
            "coupling": sp.eye(2, format="coo", dtype=np.float64) * 0.5,
            "source_marginal": np.array([0.5, 0.5], dtype=np.float64),
            "target_marginal": np.array([0.5, 0.5], dtype=np.float64),
            "transported_mass": 1.0,
            "primal_objective": primal,
        }

    subproblem = SimpleNamespace(
        state=object(),
        coupling=sp.eye(2, format="coo", dtype=np.float64) * 0.5,
        hello_result=SimpleNamespace(
            solution=SimpleNamespace(
                source_dual=np.full(2, 10.0, dtype=np.float64),
                target_dual=np.full(2, 10.0, dtype=np.float64),
            )
        ),
    )
    monkeypatch.setattr(
        unbalanced_algorithm,
        "initialize_unbalanced_fcfw",
        lambda **kwargs: (mixture, initial_snapshot, None),
    )
    monkeypatch.setattr(unbalanced_algorithm, "compute_translated_dual_state", translated_state)
    monkeypatch.setattr(unbalanced_algorithm, "solve_bilinear_subproblem", lambda **kwargs: subproblem)
    monkeypatch.setattr(unbalanced_algorithm, "inherited_dual_from_state", lambda state: None)
    monkeypatch.setattr(
        unbalanced_algorithm,
        "canonicalize_atom",
        lambda source, target: (np.asarray(source), np.asarray(target)),
    )
    monkeypatch.setattr(unbalanced_algorithm, "evaluate_primal_certificate", primal_certificate)
    monkeypatch.setattr(unbalanced_algorithm, "fully_correct_atom_weights", lambda *args, **kwargs: {})

    result = unbalanced_algorithm.solve_unbalanced(
        np.array([[0.0], [1.0]], dtype=np.float32),
        np.array([[0.0], [1.0]], dtype=np.float32),
        initialization=None,
        max_iterations=2,
        tolerance=1e-12,
        progress_callback=callbacks.append,
    )

    assert result.objective == 8.0
    assert result.dual_objective == 2.0
    assert result.relative_primal_dual_gap == pytest.approx(0.75)
    assert result.snapshot_iteration == 1
    assert result.convergence_reason == "max_iterations"
    np.testing.assert_array_equal(result.solution.source_dual, np.full(2, 2.0))
    np.testing.assert_array_equal(result.solution.target_dual, np.full(2, -2.0))
    coupling = result.solution.to_sparse_matrix()
    np.testing.assert_array_equal(result.source_marginal, np.asarray(coupling.sum(axis=1)).reshape(-1))
    np.testing.assert_array_equal(result.target_marginal, np.asarray(coupling.sum(axis=0)).reshape(-1))
    assert result.best_bounds == unbalanced_algorithm.UOTConvergenceBounds(
        primal_objective=8.0,
        primal_iteration=1,
        dual_objective=6.0,
        dual_iteration=2,
        relative_primal_dual_gap=0.25,
    )
    assert result.records[0]["primal_objective"] == 8.0
    assert result.records[0]["dual_objective"] == 2.0
    assert result.records[0]["post_correction_dual_objective"] == 5.0
    assert result.records[-1]["best_dual_objective"] == 6.0
    assert result.records[-1]["best_dual_iteration"] == 2
    assert callbacks == list(result.records)
    assert all(left is right for left, right in zip(callbacks, result.records))


def test_best_primal_snapshot_uses_paired_dual_as_tie_breaker() -> None:
    """
    CN: primal objective 相同时应选择 paired dual 更高的 snapshot，并在完全相同时保留较早迭代。
    EN: Equal primal objectives prefer the higher paired dual, while exact ties retain the earlier iteration.
    """
    certificate = {
        "coupling": sp.eye(1, format="coo", dtype=np.float64),
        "source_marginal": np.ones(1, dtype=np.float64),
        "target_marginal": np.ones(1, dtype=np.float64),
        "transported_mass": 1.0,
        "primal_objective": 5.0,
    }

    def snapshot(iteration: int, dual: float):
        state = {
            "source_potential": np.array([dual], dtype=np.float64),
            "target_potential": np.array([-dual], dtype=np.float64),
            "dual_objective": dual,
        }
        return unbalanced_algorithm._UOTIterationSnapshot.from_state_and_certificate(
            iteration=iteration,
            state=state,
            certificate=certificate,
        )

    earlier = snapshot(1, 2.0)
    stronger_dual = snapshot(2, 3.0)
    exact_tie_later = snapshot(3, 3.0)

    assert unbalanced_algorithm._is_better_primal_snapshot(stronger_dual, earlier)
    assert not unbalanced_algorithm._is_better_primal_snapshot(exact_tie_later, stronger_dual)
