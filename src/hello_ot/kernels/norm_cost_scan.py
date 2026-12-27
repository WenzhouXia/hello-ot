from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Literal, Optional, Tuple
import numpy as np
import torch
from hello_ot.kernels.scan_contract import (_TOPK_SLOT_BYTES, DualFeasibilityCertificate, DualViolationScanResult, custom_topk_bucket, plan_resident_side, plan_stream_chunk_rows, reusable_cuda_memory_bytes)
from hello_ot.costs.metric_perturbation import _fused_perturb_arguments

MetricCostType = Literal["l1", "linf", "l2"]
_FUSED_TOP_K_VALUES = (1, 2, 4, 8, 16, 32)
_COST_TYPE_IDS = {"l1": 0, "linf": 1, "l2": 2}
_COMPUTE_PRECISION_IDS = {"fp32": 0, "fp64": 1}

def _require_norm_cost_scan_ext() -> Any:
    """
    CN: 统一扫描负责initial/pricing/证书，稀疏点对扩展只在实际调用时加载。
    EN: Unified scans handle initial, pricing and certificates; load sparse-pair extensions only when exercised.
    """
    from hello_ot.kernels.generic_scan import ScanExtension
    return ScanExtension()


def _fused_cost_type_id(cost_type: MetricCostType) -> int:
    if str(cost_type) not in _COST_TYPE_IDS:
        raise ValueError("metric hello supports cost_type in {'l1', 'linf', 'l2'}.")
    return int(_COST_TYPE_IDS[str(cost_type)])


def _compute_precision_id(compute_precision: str) -> int:
    normalized = str(compute_precision).strip().lower()
    if normalized not in _COMPUTE_PRECISION_IDS:
        raise ValueError("compute_precision must be one of: fp32, fp64")
    return int(_COMPUTE_PRECISION_IDS[normalized])


def _require_compute_precision_capability(ext: Any, compute_precision_id: int) -> None:
    """
    CN: FP64 请求必须由明确声明支持该 ABI 的 native 扩展处理。
    EN: FP64 requests require a native extension that explicitly advertises the matching ABI.
    """
    if int(compute_precision_id) == 1 and not bool(
        getattr(ext, "supports_fp64_accumulation", False)
    ):
        raise RuntimeError(
            "installed norm-cost extension predates FP64 accumulation; rebuild the native extensions"
        )


def _fused_metric_kmin(
    *,
    query_points: np.ndarray,
    database_points: np.ndarray,
    known_dual: np.ndarray | torch.Tensor,
    cost_type: MetricCostType,
    k: int,
    query_is_source: bool = True,
    query_global_index: Optional[np.ndarray] = None,
    database_global_index: Optional[np.ndarray] = None,
    perturbation: Optional[Dict[str, Any]] = None,
    compute_precision: str = "fp32",
    cost_statistics: Optional[Dict[str, Any]] = None,
    prefer_database: bool = True,
    resident_side: Optional[Literal["source", "target"]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    CN: 用 fused kernel 计算每行 (cost+perturb-dual) 的 K 个最小值。
        1..32 的任意 K 向上映射到 CUDA bucket，然后裁剪为请求的 K；不做静默回退。
    EN: Use the fused kernel for the K smallest (cost+perturb-dual) values per
        row. Any K in 1..32 is rounded up to a CUDA bucket and sliced back to the
        requested K; no silent fallback is allowed.
    """
    compute_precision_id = _compute_precision_id(compute_precision)
    k_int = min(int(k), int(database_points.shape[0]))
    if k_int < 1:
        raise ValueError("metric dual assignment requires a non-empty database")
    kernel_k = custom_topk_bucket(k_int, score_family="norm_cost")
    ext = _require_norm_cost_scan_ext()
    _require_compute_precision_capability(ext, compute_precision_id)
    collect_statistics = (cost_statistics is not None and "denominator_sq" not in cost_statistics
                          and bool(getattr(ext, "supports_assignment_statistics", False)))
    fixed_statistics = torch.zeros(2, dtype=torch.float64, device="cuda") if collect_statistics else None
    if not bool(torch.cuda.is_available()):
        raise RuntimeError("custom norm-cost scan requires CUDA")
    query_np = np.asarray(query_points, dtype=np.float32, order="C")
    database_np = np.asarray(database_points, dtype=np.float32, order="C")
    known_dual_values = (
        known_dual.detach()
        if torch.is_tensor(known_dual)
        else np.asarray(known_dual, dtype=np.float64)
    )
    device = torch.device("cuda")
    available_bytes, driver_free_bytes, reclaimable_cache_bytes = reusable_cuda_memory_bytes(device)
    memory_plan = plan_resident_side(
        source_count=int(query_np.shape[0]),
        target_count=int(database_np.shape[0]),
        feature_dim=int(query_np.shape[1]),
        topk_bucket=int(kernel_k),
        available_bytes=int(available_bytes),
        driver_free_bytes=int(driver_free_bytes),
        reclaimable_cache_bytes=int(reclaimable_cache_bytes),
        preferred_resident_side=resident_side or ("target" if prefer_database else None),
    )
    if resident_side is not None and memory_plan.resident_side != resident_side:
        raise RuntimeError(f"norm-cost assignment shard cannot keep {resident_side} resident")
    streamed_count = (
        int(query_np.shape[0])
        if memory_plan.streamed_side == "source"
        else int(database_np.shape[0])
    )
    chunk_rows = plan_stream_chunk_rows(
        memory_plan,
        streamed_count=streamed_count,
        feature_dim=int(query_np.shape[1]),
        max_rows=8192,
    )

    def run_chunk(
        query_t: torch.Tensor,
        database_t: torch.Tensor,
        dual_t: torch.Tensor,
        query_index: Optional[np.ndarray],
        database_index: Optional[np.ndarray],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sigma, seed, mode, q_idx_t, d_idx_t, coeffs = _fused_perturb_arguments(
            perturbation=perturbation,
            query_global_index=query_index,
            database_global_index=database_index,
            device=device,
        )
        outputs = ext.fused_gcost_topk(
            query_t,
            database_t,
            dual_t,
            int(kernel_k),
            int(_fused_cost_type_id(cost_type)),
            q_idx_t,
            d_idx_t,
            float(sigma),
            int(seed),
            mode,
            bool(query_is_source),
            coeffs,
            compute_precision_id,
            *([True] if collect_statistics else []),
        )
        if collect_statistics:
            fixed_statistics[0].add_(outputs[2][0])
            fixed_statistics[1].copy_(torch.maximum(fixed_statistics[1], outputs[2][1]))
        return outputs[0], outputs[1]

    def finish(values, indices):
        """
        CN: 完整 traversal 成功后才发布本层固定 cost 统计。
        EN: Publish level-local fixed-cost statistics only after successful complete traversal.
        """
        if collect_statistics:
            cost_statistics.update(denominator_sq=float(fixed_statistics[0]), cost_linf=float(fixed_statistics[1]),
                                   pair_count=int(query_np.shape[0])*int(database_np.shape[0]))
        return values, indices

    if memory_plan.resident_side == "target":
        database_t = torch.as_tensor(database_np, dtype=torch.float32, device=device).contiguous()
        dual_t = torch.as_tensor(known_dual_values, dtype=torch.float64, device=device).contiguous().view(-1)
        values_parts = []
        indices_parts = []
        for q_start in range(0, int(query_np.shape[0]), chunk_rows):
            q_stop = min(int(query_np.shape[0]), q_start + chunk_rows)
            query_t = torch.as_tensor(query_np[q_start:q_stop], dtype=torch.float32, device=device).contiguous()
            q_index = None if query_global_index is None else np.asarray(query_global_index)[q_start:q_stop]
            values_t, indices_t = run_chunk(
                query_t,
                database_t,
                dual_t,
                q_index,
                database_global_index,
            )
            values_parts.append(values_t[:, :k_int].contiguous())
            indices_parts.append(indices_t[:, :k_int].to(torch.int64).contiguous())
        return finish(torch.cat(values_parts, dim=0), torch.cat(indices_parts, dim=0))

    query_t = torch.as_tensor(query_np, dtype=torch.float32, device=device).contiguous()
    best_values = torch.full((int(query_np.shape[0]), k_int), torch.inf, dtype=torch.float64, device=device)
    best_indices = torch.full((int(query_np.shape[0]), k_int), -1, dtype=torch.int64, device=device)
    for d_start in range(0, int(database_np.shape[0]), chunk_rows):
        d_stop = min(int(database_np.shape[0]), d_start + chunk_rows)
        database_t = torch.as_tensor(database_np[d_start:d_stop], dtype=torch.float32, device=device).contiguous()
        dual_t = torch.as_tensor(known_dual_values[d_start:d_stop], dtype=torch.float64, device=device).contiguous()
        d_index = None if database_global_index is None else np.asarray(database_global_index)[d_start:d_stop]
        values_t, indices_t = run_chunk(query_t, database_t, dual_t, query_global_index, d_index)
        candidate_values = torch.cat([best_values, values_t[:, :k_int]], dim=1)
        candidate_indices = torch.cat(
            [best_indices, indices_t[:, :k_int].to(torch.int64) + int(d_start)], dim=1
        )
        best_values, order = torch.topk(candidate_values, k=k_int, dim=1, largest=False, sorted=True)
        best_indices = torch.gather(candidate_indices, 1, order).contiguous()
    return finish(best_values.contiguous(), best_indices.contiguous())


def detect_metric_violations_and_check_feasibility(
    *,
    source_points: np.ndarray,
    target_points: np.ndarray,
    source_dual: np.ndarray | torch.Tensor,
    target_dual: np.ndarray | torch.Tensor,
    cost_type: MetricCostType,
    topk: int,
    perturbation: Optional[Dict[str, Any]] = None,
    source_global_index: Optional[np.ndarray] = None,
    target_global_index: Optional[np.ndarray] = None,
    compute_precision: str = "fp32",
    resident_side: Optional[Literal["source", "target"]] = None,
) -> DualViolationScanResult:
    """
    CN: 以 resident-streamed custom traversal 完成双向违例检测与完整 certificate。
    EN: Complete bidirectional violation detection and the full certificate with resident-streamed custom traversals.
    """
    if not bool(torch.cuda.is_available()):
        raise RuntimeError("custom norm-cost fused refinement requires CUDA")
    requested_k = int(topk)
    compute_precision_id = _compute_precision_id(compute_precision)
    kernel_k = custom_topk_bucket(requested_k, score_family="norm_cost")
    source_np = np.asarray(source_points, dtype=np.float32, order="C")
    target_np = np.asarray(target_points, dtype=np.float32, order="C")
    source_dual_values = (
        source_dual.detach()
        if torch.is_tensor(source_dual)
        else np.asarray(source_dual, dtype=np.float64)
    )
    target_dual_values = (
        target_dual.detach()
        if torch.is_tensor(target_dual)
        else np.asarray(target_dual, dtype=np.float64)
    )
    device = torch.device("cuda")
    available_bytes, driver_free_bytes, reclaimable_cache_bytes = reusable_cuda_memory_bytes(device)
    memory_plan = plan_resident_side(
        source_count=int(source_np.shape[0]),
        target_count=int(target_np.shape[0]),
        feature_dim=int(source_np.shape[1]),
        topk_bucket=int(kernel_k),
        available_bytes=int(available_bytes),
        driver_free_bytes=int(driver_free_bytes),
        reclaimable_cache_bytes=int(reclaimable_cache_bytes),
        preferred_resident_side=resident_side,
    )
    if resident_side is not None and memory_plan.resident_side != resident_side:
        raise RuntimeError(f"norm-cost pricing shard cannot keep {resident_side} resident")
    ext = _require_norm_cost_scan_ext()
    _require_compute_precision_capability(ext, compute_precision_id)
    if not hasattr(ext, "fused_gcost_bidir_certificate"):
        raise RuntimeError(
            "Installed norm-cost scan extension is outdated and lacks fused_gcost_bidir_certificate; "
            "reinstall hierarchical_ot."
        )

    if memory_plan.resident_side == "target":
        resident_points_np, resident_dual = target_np, target_dual_values
        stream_points_np, stream_dual = source_np, source_dual_values
        resident_index, stream_index = target_global_index, source_global_index
        row_is_source = True
    else:
        resident_points_np, resident_dual = source_np, source_dual_values
        stream_points_np, stream_dual = target_np, target_dual_values
        resident_index, stream_index = source_global_index, target_global_index
        row_is_source = False
    resident_points_t = torch.as_tensor(resident_points_np, dtype=torch.float32, device=device).contiguous()
    resident_dual_t = torch.as_tensor(resident_dual, dtype=torch.float64, device=device).contiguous()
    n_resident = int(resident_points_np.shape[0])
    n_stream = int(stream_points_np.shape[0])
    # CN: norm-cost CUDA partials 与最终状态都使用 FP64 value 和 int64 index。
    # EN: Norm-cost CUDA partials and final state both use FP64 values and int64 indices.
    partial_bytes_per_block = max(1, n_resident * kernel_k * _TOPK_SLOT_BYTES)
    scratch_budget = max(0, int(memory_plan.usable_bytes - memory_plan.resident_bytes))
    minimum_stream_bytes = 8 * (int(stream_points_np.shape[1]) + 1) * 4
    if partial_bytes_per_block + minimum_stream_bytes > scratch_budget:
        raise RuntimeError(
            "norm-cost fused refinement exceeds single-GPU scratch capacity after placing the resident side: "
            f"requires at least {partial_bytes_per_block + minimum_stream_bytes} scratch bytes, "
            f"but {scratch_budget} bytes remain."
        )
    # CN: 最多将剩余 scratch 的一半分给 column partials，保留另一半给 stream feature 与临时输出。
    # EN: Give column partials at most half the remaining scratch, reserving the other half for streamed features and outputs.
    max_blocks = max(1, (scratch_budget // 2) // max(partial_bytes_per_block, 1))
    stream_row_bytes = max(1, (int(stream_points_np.shape[1]) + 4) * 4)
    max_feature_rows = (scratch_budget // 2) // stream_row_bytes
    stream_chunk = min(n_stream, 8192, int(max_blocks) * 8, int(max_feature_rows))
    if stream_chunk < 1:
        raise RuntimeError(
            "norm-cost fused refinement cannot fit one streamed feature row after reserving column partials"
        )

    resident_values = torch.full((n_resident, requested_k), -torch.inf, dtype=torch.float64, device=device)
    resident_indices = torch.full((n_resident, requested_k), -1, dtype=torch.int64, device=device)
    stream_values_parts = []
    stream_indices_parts = []
    total_num = torch.zeros((), dtype=torch.float64, device=device)
    total_den = torch.zeros((), dtype=torch.float64, device=device)
    max_violation = torch.zeros((), dtype=torch.float64, device=device)
    cost_linf = torch.zeros((), dtype=torch.float64, device=device)
    positive_count = torch.zeros((), dtype=torch.int64, device=device)
    for start in range(0, n_stream, stream_chunk):
        stop = min(n_stream, start + stream_chunk)
        query_t = torch.as_tensor(stream_points_np[start:stop], dtype=torch.float32, device=device).contiguous()
        query_dual_t = torch.as_tensor(stream_dual[start:stop], dtype=torch.float64, device=device).contiguous()
        query_index = None if stream_index is None else np.asarray(stream_index)[start:stop]
        sigma, seed, mode, q_idx_t, d_idx_t, coeffs = _fused_perturb_arguments(
            perturbation=perturbation,
            query_global_index=query_index,
            database_global_index=resident_index,
            device=device,
        )
        q_values, q_indices, r_values, r_indices, num_t, den_t, max_t, cost_linf_t, count_t = (
            ext.fused_gcost_bidir_certificate(
                query_t,
                resident_points_t,
                query_dual_t,
                resident_dual_t,
                int(kernel_k),
                int(_fused_cost_type_id(cost_type)),
                q_idx_t,
                d_idx_t,
                float(sigma),
                int(seed),
                mode,
                bool(row_is_source),
                coeffs,
                compute_precision_id,
            )
        )
        stream_values_parts.append(q_values[:, :requested_k].contiguous())
        stream_indices_parts.append(q_indices[:, :requested_k].to(torch.int64).contiguous())
        candidate_values = torch.cat([resident_values, r_values[:, :requested_k]], dim=1)
        candidate_indices = torch.cat(
            [resident_indices, r_indices[:, :requested_k].to(torch.int64) + int(start)], dim=1
        )
        resident_values, order = torch.topk(
            candidate_values, k=requested_k, dim=1, largest=True, sorted=True
        )
        resident_indices = torch.gather(candidate_indices, 1, order).contiguous()
        total_num.add_(num_t)
        total_den.add_(den_t)
        max_violation = torch.maximum(max_violation, max_t)
        cost_linf = torch.maximum(cost_linf, cost_linf_t)
        positive_count.add_(count_t)

    stream_values = torch.cat(stream_values_parts, dim=0)
    stream_indices = torch.cat(stream_indices_parts, dim=0)
    if memory_plan.resident_side == "target":
        source_values, source_indices = stream_values, stream_indices
        target_values, target_indices = resident_values, resident_indices
    else:
        source_values, source_indices = resident_values, resident_indices
        target_values, target_indices = stream_values, stream_indices
    return DualViolationScanResult(
        source_values=source_values,
        source_indices=source_indices,
        target_values=target_values,
        target_indices=target_indices,
        certificate=DualFeasibilityCertificate(
            l2_numerator_sq=total_num,
            l2_denominator_sq=total_den,
            max_positive_violation=max_violation,
            cost_linf=cost_linf,
            positive_count=positive_count,
        ),
        diagnostics={
            "scan_backend": "custom",
            "kernel_backend": ext.last_backend,
            "score_family": "norm_cost",
            "cost_compute_precision": str(compute_precision),
            "resident_side": str(memory_plan.resident_side),
            "resident_bytes": int(memory_plan.resident_bytes),
            "stream_chunk_rows": int(stream_chunk),
            "topk": int(requested_k),
            "topk_bucket": int(kernel_k),
            "certificate_mode": "l2_and_linf",
            "pairwise_passes": 1,
            "scan_traversal": "fused_one_pass_custom",
        },
    )


def sharded_metric_violations_and_check_feasibility(
    *, source_points, target_points, source_dual, target_dual, cost_type, topk,
    gpu_ids, perturbation=None, source_global_index=None, target_global_index=None,
    compute_precision="fp32",
) -> DualViolationScanResult:
    """
    CN: 分片常驻侧，合并流式侧的全局 top-k，并对互不重叠的点对汇总证书。
    EN: Shard the resident side, merge top-k for streamed points, and reduce certificates over disjoint pairs.
    """
    m, n, count = len(source_points), len(target_points), len(gpu_ids)
    devices = tuple(torch.device("cuda", index) for index in gpu_ids)
    candidates = {"source": m, "target": n}
    available = min(reusable_cuda_memory_bytes(gpu)[0] for gpu in devices)
    plan = plan_resident_side(source_count=(m + count - 1) // count, target_count=(n + count - 1) // count,
                              feature_dim=source_points.shape[1],
                              topk_bucket=custom_topk_bucket(topk, score_family="norm_cost"),
                              available_bytes=available)
    side = plan.resident_side
    size = candidates[side]
    if size < count:
        side = plan.streamed_side
        size = candidates[side]
    spans = [slice(size * rank // count, size * (rank + 1) // count) for rank in range(count)]
    whole = slice(None)

    def scan_shard(task):
        gpu, span = task
        source, target = (span, whole) if side == "source" else (whole, span)
        with torch.cuda.device(gpu):
            result = detect_metric_violations_and_check_feasibility(
                source_points=source_points[source], target_points=target_points[target],
                source_dual=source_dual[source], target_dual=target_dual[target], cost_type=cost_type,
                topk=topk, perturbation=perturbation, compute_precision=compute_precision,
                source_global_index=None if source_global_index is None else source_global_index[source],
                target_global_index=None if target_global_index is None else target_global_index[target],
                resident_side=side,
            )
            torch.cuda.synchronize(gpu)
            return result

    with ThreadPoolExecutor(count) as pool:
        shards = list(pool.map(scan_shard, zip(devices, spans, strict=True)))
    primary = devices[0]

    def gather(query_side):
        values = [getattr(shard, f"{query_side}_values") for shard in shards]
        indices = [getattr(shard, f"{query_side}_indices") for shard in shards]
        if query_side == side:
            result_values = values[0].new_empty((size, topk))
            result_indices = indices[0].new_empty((size, topk))
            for span, value, index in zip(spans, values, indices, strict=True):
                result_values[span].copy_(value)
                result_indices[span].copy_(index)
            return result_values, result_indices
        result_values = torch.empty_like(values[0])
        result_indices = torch.empty_like(indices[0])
        for start in range(0, len(values[0]), 65536):
            part = slice(start, start + 65536)
            scores = torch.cat([value[part].to(primary) for value in values], dim=1)
            neighbors = torch.cat([index[part].to(primary) + span.start
                                   for index, span in zip(indices, spans, strict=True)], dim=1)
            selected, order = torch.topk(scores, topk, dim=1)
            result_values[part] = selected
            result_indices[part] = neighbors.gather(1, order).masked_fill_(selected == -torch.inf, -1)
        return result_values, result_indices

    def reduce(name, operation):
        return operation(torch.stack([getattr(shard.certificate, name).to(primary) for shard in shards]))

    source_values, source_indices = gather("source")
    target_values, target_indices = gather("target")
    return DualViolationScanResult(
        source_values=source_values, source_indices=source_indices,
        target_values=target_values, target_indices=target_indices,
        certificate=DualFeasibilityCertificate(
            l2_numerator_sq=reduce("l2_numerator_sq", torch.sum),
            l2_denominator_sq=reduce("l2_denominator_sq", torch.sum),
            max_positive_violation=reduce("max_positive_violation", torch.amax),
            cost_linf=reduce("cost_linf", torch.amax),
            positive_count=reduce("positive_count", torch.sum),
        ),
        diagnostics={**shards[0].diagnostics, "scan_gpu_ids": gpu_ids, "scan_backend": "sharded_custom"},
    )


def check_metric_dual_feasibility(
    *,
    source_points: np.ndarray,
    target_points: np.ndarray,
    source_dual: np.ndarray | torch.Tensor,
    target_dual: np.ndarray | torch.Tensor,
    cost_type: MetricCostType,
    perturbation: Optional[Dict[str, Any]] = None,
    source_global_index: Optional[np.ndarray] = None,
    target_global_index: Optional[np.ndarray] = None,
    compute_denominator: bool = True,
    compute_precision: str = "fp32",
) -> Tuple[DualFeasibilityCertificate, Dict[str, Any]]:
    """
    CN: 单侧常驻、另一侧流式地计算完整 L2/Linf dual-feasibility certificate。
    EN: Compute the complete L2/Linf dual-feasibility certificate with one resident side and one streamed side.
    """
    if not bool(torch.cuda.is_available()):
        raise RuntimeError("custom norm-cost certificate requires CUDA")
    compute_precision_id = _compute_precision_id(compute_precision)
    source_np = np.asarray(source_points, dtype=np.float32, order="C")
    target_np = np.asarray(target_points, dtype=np.float32, order="C")
    source_dual_np = (
        source_dual.detach().to(device="cpu", dtype=torch.float64).numpy()
        if torch.is_tensor(source_dual)
        else np.asarray(source_dual, dtype=np.float64)
    )
    target_dual_np = (
        target_dual.detach().to(device="cpu", dtype=torch.float64).numpy()
        if torch.is_tensor(target_dual)
        else np.asarray(target_dual, dtype=np.float64)
    )
    device = torch.device("cuda")
    available_bytes, driver_free_bytes, reclaimable_cache_bytes = reusable_cuda_memory_bytes(device)
    memory_plan = plan_resident_side(
        source_count=int(source_np.shape[0]),
        target_count=int(target_np.shape[0]),
        feature_dim=int(source_np.shape[1]),
        topk_bucket=1,
        available_bytes=int(available_bytes),
        driver_free_bytes=int(driver_free_bytes),
        reclaimable_cache_bytes=int(reclaimable_cache_bytes),
    )
    ext = _require_norm_cost_scan_ext()
    _require_compute_precision_capability(ext, compute_precision_id)
    cid = int(_fused_cost_type_id(cost_type))
    total_num = torch.zeros((), dtype=torch.float64, device=device)
    total_den = torch.zeros((), dtype=torch.float64, device=device)
    max_violation = torch.zeros((), dtype=torch.float64, device=device)
    cost_linf = torch.zeros((), dtype=torch.float64, device=device)
    positive_count = torch.zeros((), dtype=torch.int64, device=device)

    if memory_plan.resident_side == "target":
        resident_points = torch.as_tensor(target_np, dtype=torch.float32, device=device).contiguous()
        resident_dual = torch.as_tensor(target_dual_np, dtype=torch.float64, device=device).contiguous()
        stream_points = source_np
        stream_dual = source_dual_np
        stream_index = source_global_index
        resident_index = target_global_index
        row_is_source = True
    else:
        resident_points = torch.as_tensor(source_np, dtype=torch.float32, device=device).contiguous()
        resident_dual = torch.as_tensor(source_dual_np, dtype=torch.float64, device=device).contiguous()
        stream_points = target_np
        stream_dual = target_dual_np
        stream_index = target_global_index
        resident_index = source_global_index
        row_is_source = False

    chunk_rows = plan_stream_chunk_rows(
        memory_plan,
        streamed_count=int(stream_points.shape[0]),
        feature_dim=int(stream_points.shape[1]),
        max_rows=8192,
    )

    for start in range(0, int(stream_points.shape[0]), chunk_rows):
        stop = min(int(stream_points.shape[0]), start + chunk_rows)
        query_t = torch.as_tensor(stream_points[start:stop], dtype=torch.float32, device=device).contiguous()
        query_dual_t = torch.as_tensor(stream_dual[start:stop], dtype=torch.float64, device=device).contiguous()
        query_index = None if stream_index is None else np.asarray(stream_index)[start:stop]
        sigma, seed, mode, q_idx_t, d_idx_t, coeffs = _fused_perturb_arguments(
            perturbation=perturbation,
            query_global_index=query_index,
            database_global_index=resident_index,
            device=device,
        )
        num_t, den_t, max_t, cost_linf_t, count_t = ext.fused_gcost_certificate(
            query_t,
            resident_points,
            query_dual_t,
            resident_dual,
            cid,
            q_idx_t,
            d_idx_t,
            float(sigma),
            int(seed),
            mode,
            bool(row_is_source),
            coeffs,
            int(bool(compute_denominator)),
            compute_precision_id,
        )
        total_num.add_(num_t)
        if bool(compute_denominator):
            total_den.add_(den_t)
        max_violation = torch.maximum(max_violation, max_t)
        cost_linf = torch.maximum(cost_linf, cost_linf_t)
        positive_count.add_(count_t)

    certificate = DualFeasibilityCertificate(
        l2_numerator_sq=total_num,
        l2_denominator_sq=total_den,
        max_positive_violation=max_violation,
        cost_linf=cost_linf,
        positive_count=positive_count,
    )
    return certificate, {
        "scan_backend": "custom",
        "score_family": "norm_cost",
        "cost_compute_precision": str(compute_precision),
        "resident_side": str(memory_plan.resident_side),
        "resident_bytes": int(memory_plan.resident_bytes),
        "stream_chunk_rows": int(chunk_rows),
        "certificate_mode": "l2_and_linf",
        "pairwise_passes": 1,
    }
