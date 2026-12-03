# HELLO-UOT source protocol

HELLO-UOT solves the translation-invariant KL-UOT dual using fully corrective
Frank--Wolfe and balanced HELLO oracles. Fully corrective coefficients use
L-BFGS-B, with 200 iterations and function tolerance `1e-12` by default.
An optimizer failure, invalid simplex weights, or a worsening correction raises
an explicit error; the solver does not silently replace the correction by a
segment-only update.

The stopping certificate uses the best observed primal upper bound and best
dual lower bound. A small or negative FW directional derivative alone is not a
convergence certificate. Material negative primal--dual gaps raise an error.
Negative FW directional gaps trigger one oracle retry with tenfold tighter
inner tolerances, then an error if the direction remains invalid.

Each UOT oracle requests final dual-feasibility correction, including the
inherited-dual path. The native warm-start path applies that correction before
export and includes the correction in its solve time and memory accounting.
Final feasibility correction uses FP64 independently of the inner solver's
cost precision. Bounds are checked again after coefficient correction, including
the last allowed outer iteration.
An eligible previous dual is reused only when the maximum source/target
normalized marginal total-variation change is at most `0.01` by default.
Passing `warm_start_marginal_change_threshold=None` explicitly removes this
gate. Calls without an eligible dual use the full hierarchy. By default the
hierarchy runs with cost perturbation on, then refines with the original cost.
Native calls with an eligible dual use single-level original-cost refinement.
The default outer limit is 300, with outer tolerance `1e-4`, inner tolerance
`1e-6`, and `finest_fp64` cost precision.

The default OTT initialization uses FP32, epsilon `0.01`, batch size 512,
threshold `0.001`, and at most 1,000,000 Sinkhorn iterations. The first balanced
oracle uses these marginals and starts at the coarsest level. Callers can
explicitly request a dual warm start for that initial oracle by providing
`UOTInitialization` with equal-mass marginals and a target potential. HELLO
solves the initial balanced problem before FCFW in both cases.

The returned solution is the best primal snapshot. Its paired dual and gap
remain distinct from `best_bounds`, which may combine bounds from different
iterations. `candidate_callback(solution, iteration)` observes copies of actual
primal candidates, including initialization; its return value is ignored.

These are source changes, not a rebuilt binary release. Existing release tags
and wheel artifacts are unchanged. Native source/binary ABI requirements remain
unchanged. Paper experiments separately pin outer caps, inner tolerances, timing
and memory protocols; a source update does not relabel archived measurements.
