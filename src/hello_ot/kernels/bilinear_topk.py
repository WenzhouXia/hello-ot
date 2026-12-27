from __future__ import annotations

from hello_ot.kernels.scan_planner import (
    streamed_memory_estimate_mib as _raw_memory_estimate_mib,
    select_streamed_tiles,
)
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from hello_ot.kernels.scan_contract import (
    custom_topk_bucket,
    plan_resident_side,
    reusable_cuda_memory_bytes,
)

_EXT_MODULE: Any = None
_EXT_LOAD_ERROR: str | None = None


@dataclass
class ColumnTopTwo:
    """
    CN: 同一层上次 pricing 的每列前两名有符号分数与第一名行号。
    EN: Signed top-two scores and the winning source per column from the preceding scan.
    """
    scores: torch.Tensor
    winner: torch.Tensor

    @classmethod
    def allocate(cls, columns, device):
        return cls(
            torch.empty((columns, 2), dtype=torch.float64, device=device),
            torch.empty(columns, dtype=torch.int32, device=device),
        )

    def contracts(self, old_f, old_g, f, g, threshold, scale):
        """
        CN: 旧第一名逐点更新，其余源点使用旧第二名上界。
        EN: Update the old winner exactly and bound other sources by the runner-up.
        """
        delta = f - old_f
        maximum = delta.amax()
        bounds = []
        for start in range(0, g.numel(), 65536):
            part = slice(start, start + 65536)
            scores = self.scores[part]
            winner = scores[:, 0] + delta[self.winner[part].long()]
            others = scores[:, 1] + maximum
            bounds.append((torch.maximum(winner, others) + (g[part] - old_g[part])).amax())
        magnitude = torch.stack([v.abs().amax() for v in (f, old_f, g, old_g)]).amax()
        guard = 64 * torch.finfo(torch.float64).eps * (1 + magnitude + scale)
        return bool(torch.stack(bounds).amax() + guard <= threshold)

    def store(self, part, scores, indices):
        self.scores[part].copy_(scores[:, :2])
        self.winner[part].copy_(indices[:, 0])


@dataclass
class LowrankBidirScanResult:
    """
    CN: raw bidirectional lowrank scan 的结果。
    EN: Result of the raw bidirectional lowrank scan.
    """

    dual_feasibility: float
    rows: np.ndarray | torch.Tensor
    cols: np.ndarray | torch.Tensor
    diagnostics: Dict[str, Any]
    column_top_two: ColumnTopTwo | None = None


def _load_extension() -> Any:
    """
    CN: 加载统一扫描入口，并验证发行包中的成本扩展。
    EN: Load unified scan entry points and verify the packaged cost extension.
    """
    global _EXT_MODULE, _EXT_LOAD_ERROR
    if _EXT_MODULE is None:
        from hello_ot.kernels.generic_scan import ScanExtension, _module
        try:
            _module("cost")
        except Exception as exc:
            _EXT_LOAD_ERROR = f"Unified scan CUDA extension unavailable; rebuild hello-ot-native: {exc!r}"
            raise RuntimeError(_EXT_LOAD_ERROR) from exc
        _EXT_MODULE = ScanExtension()
    return _EXT_MODULE


def extension_available() -> bool:
    try:
        _load_extension()
        return True
    except Exception:  # noqa: BLE001
        return False


def last_extension_error() -> str | None:
    return _EXT_LOAD_ERROR


def _parse_supported_topk(value: float) -> int:
    k_round = int(round(float(value)))
    if abs(float(value) - float(k_round)) > 1e-9:
        raise ValueError("fused inner-product scan requires an integer pricing_topk")
    custom_topk_bucket(k_round, score_family="inner_product")
    return int(k_round)


def validate_fused_lowrank_bidir_scan_config(config: Any, *, cost_type: str) -> int:
    """
    CN: 校验 warm_start fused scan 支持范围，并返回整数 top-k。
    EN: Validate the supported warm-start fused scan scope and return integer top-k.
    """
    if str(cost_type).lower() != "lowrank":
        raise ValueError("fused lowrank feasibility pricing only supports cost_type='lowrank'")
    if str(getattr(config, "pricing_strategy", "")).lower() != "nodewise_full":
        raise ValueError("fused lowrank feasibility pricing only supports pricing_strategy='nodewise_full'")
    if str(getattr(config, "pricing_direction", "")).lower() != "both":
        raise ValueError("fused lowrank feasibility pricing only supports pricing_direction='both'")
    if not torch.cuda.is_available():
        raise RuntimeError("fused lowrank feasibility pricing requires CUDA")
    _load_extension()
    return _parse_supported_topk(float(getattr(config, "pricing_topk", 1.0)))


def _empty_cpu_staging(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    CN: 分配有界 pinned staging；不支持 pinned allocation 时保留同样有界的普通 CPU buffer。
    EN: Allocate bounded pinned staging, retaining the same bounded ordinary CPU buffer when pinning is unavailable.
    """
    try:
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
    except Exception:  # noqa: BLE001
        return torch.empty(shape, dtype=dtype, device="cpu")


def _copy_cpu_slice_to_staging(
    array: Any,
    *,
    start: int,
    end: int,
    staging: torch.Tensor,
) -> torch.Tensor:
    """
    CN: 把一个 CPU slice 写入复用 staging，不物化完整 pinned feature。
    EN: Copy one CPU slice into reusable staging without materializing a full pinned feature.
    """
    rows = int(end) - int(start)
    output = staging[:rows]
    if torch.is_tensor(array):
        source = array.detach()[int(start):int(end)].to(
            device="cpu", dtype=staging.dtype
        ).contiguous()
        output.copy_(source)
        return output
    np_dtype = np.float64 if staging.dtype == torch.float64 else np.float32
    source_np = np.asarray(array[int(start):int(end)], dtype=np_dtype, order="C")
    np.copyto(output.numpy(), source_np)
    return output


def _to_device_1d(array: Any, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.detach().to(device=device, dtype=torch.float64).contiguous().view(-1)
    return torch.as_tensor(np.ascontiguousarray(array, dtype=np.float64), dtype=torch.float64, device=device).contiguous().view(-1)


def _to_device_2d(array: Any, device: torch.device, *, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(array):
        return array.detach().to(device=device, dtype=dtype).contiguous()
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    return torch.as_tensor(np.ascontiguousarray(array, dtype=np_dtype), dtype=dtype, device=device).contiguous()


def _merge_topk(old_vals: torch.Tensor, old_idx: torch.Tensor, new_vals: torch.Tensor, new_idx: torch.Tensor, *, topk: int) -> Tuple[torch.Tensor, torch.Tensor]:
    vals = torch.cat([old_vals, new_vals], dim=1)
    merged_vals, order = torch.topk(vals, int(topk), dim=1, largest=True, sorted=True)
    del vals
    idx = torch.cat([old_idx, new_idx], dim=1)
    merged_idx = torch.gather(idx, 1, order)
    return merged_vals.contiguous(), merged_idx.contiguous()


def _select_tiles(**kwargs):
    """
    CN: 扫描后端在同一规划入口申报工作区，执行器直接使用规划结果。
    EN: Scan backends declare scratch through one planning entry point, and executors consume the resulting plan directly.
    """
    return select_streamed_tiles(**kwargs)




def _flatten_positive_query_candidates(
    vals: torch.Tensor,
    idx: torch.Tensor,
    *,
    query_offset: int,
    query_is_source: bool,
    theta: float,
    on_device: bool = False,
):
    mask = (vals > float(theta)) & (idx >= 0)
    query_local = torch.nonzero(mask, as_tuple=False)[:, 0].to(torch.int64) + int(query_offset)
    match = idx[mask].to(torch.int64)
    if bool(query_is_source):
        rows_t = query_local
        cols_t = match
    else:
        rows_t = match
        cols_t = query_local
    if on_device:
        return rows_t, cols_t
    return rows_t.cpu().numpy(), cols_t.cpu().numpy()


def raw_lowrank_bidir_feasibility_pricing_scan(
    source_feat: Any,
    target_feat: Any,
    source_cost: Any,
    target_cost: Any,
    source_dual: Any,
    target_dual: Any,
    *,
    topk: int,
    theta: float = 0.0,
    gpu_id: int = 0,
    memory_floor_mib: float = 768.0,
    resident_multiplier: float = 1.10,
    col_reduce_tile: int = 256,
    col_kernel: str = "auto",
    collect_timing: bool = False,
    collect_linf_diagnostics: bool = False,
    dot_scale: float = 1.0,
    compute_precision: str = "fp32",
    retain_column_top_two: bool = False,
    _resident_side: str | None = None,
    _stream_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
    _preferred_tile: tuple[int, int] | None = None,
) -> LowrankBidirScanResult:
    """
    CN: 执行 raw lowrank 双向 top-k scan，同时计算 dual feasibility。
    EN: Run a raw lowrank bidirectional top-k scan while computing dual feasibility.
    """
    # CN: 校验 top-k/CUDA/extension，并确定本次 scan 使用的 GPU。
    # EN: Validate top-k/CUDA/extension availability and choose the GPU for this scan.
    k = _parse_supported_topk(int(topk))
    query_depth = k if _stream_topk is None else _stream_topk[0].shape[1]
    depth = max(query_depth, 2 if retain_column_top_two else k)
    kernel_k = custom_topk_bucket(depth, score_family="inner_product")
    if not torch.cuda.is_available():
        raise RuntimeError("fused lowrank feasibility pricing requires CUDA")
    ext = _load_extension()
    device = torch.device(f"cuda:{int(gpu_id)}")
    if str(compute_precision) not in {"fp32", "fp64"}:
        raise ValueError("compute_precision must be one of: fp32, fp64")
    feature_dtype = torch.float64 if str(compute_precision) == "fp64" else torch.float32
    feature_itemsize = 8 if feature_dtype == torch.float64 else 4

    # CN: 读取问题规模并检查 source/target 的 lowrank feature 维度一致。
    # EN: Read problem sizes and ensure source/target lowrank feature dimensions match.
    n_source = int(source_feat.shape[0])
    n_target = int(target_feat.shape[0])
    if n_source <= 0 or n_target <= 0:
        raise ValueError("source and target must both be non-empty")
    d = int(source_feat.shape[1])
    if int(target_feat.shape[1]) != d:
        raise ValueError("source and target feature dimensions must match")

    with nullcontext() as memory_span:
        summary = ColumnTopTwo.allocate(n_target, device) if retain_column_top_two else None
        available_bytes, driver_free_bytes, reclaimable_cache_bytes = reusable_cuda_memory_bytes(device)
        memory_plan = plan_resident_side(
            source_count=int(n_source),
            target_count=int(n_target),
            feature_dim=int(d * feature_itemsize // 4),
            topk_bucket=int(kernel_k),
            available_bytes=int(available_bytes),
            driver_free_bytes=int(driver_free_bytes),
            reclaimable_cache_bytes=int(reclaimable_cache_bytes),
            preferred_resident_side=_resident_side,
        )
        # CN: planner 选择能完整常驻的一侧，另一侧流式上传。
        # EN: The planner selects one side that fully fits and streams the other side.
        resident_is_source = memory_plan.resident_side == "source"
        if _resident_side is not None and memory_plan.resident_side != _resident_side:
            raise RuntimeError("pricing shard does not fit its selected GPU")
        if resident_is_source:
            resident_feat = _to_device_2d(source_feat, device, dtype=feature_dtype)
            resident_cost = _to_device_1d(source_cost, device)
            resident_dual = _to_device_1d(source_dual, device)
            stream_feat_source = target_feat
            stream_cost_source = target_cost
            stream_dual_source = target_dual
        else:
            resident_feat = _to_device_2d(target_feat, device, dtype=feature_dtype)
            resident_cost = _to_device_1d(target_cost, device)
            resident_dual = _to_device_1d(target_dual, device)
            stream_feat_source = source_feat
            stream_cost_source = source_cost
            stream_dual_source = source_dual

        # CN: 根据 resident/stream 规模和显存预算选择 stream chunk、query tile、database tile。
        # EN: Select stream chunk, query tile, and database tile from resident/stream sizes and the memory budget.
        n_resident = int(resident_feat.shape[0])
        n_stream = int(stream_feat_source.shape[0])
        tile = _select_tiles(
            n_stream=int(n_stream),
            n_resident=int(n_resident),
            d=int(d),
            topk=int(kernel_k),
            memory_floor_mib=float(memory_floor_mib),
            resident_multiplier=float(resident_multiplier),
            max_budget_mib=float(memory_plan.usable_bytes) / float(1024 * 1024),
            feature_itemsize=int(feature_itemsize),
            preferred_tile=_preferred_tile,
        )
        source_chunk = int(tile["source_chunk"])
        query_tile = int(tile["query_tile"])
        db_tile = int(tile["db_tile"])
        staging_rows = min(int(source_chunk), int(n_stream))
        # CN: 双缓冲允许 CPU 准备下一块时上一块仍在 GPU 计算；总 pinned 内存固定为 O(chunk*d)。
        # EN: Double buffering lets the CPU prepare the next chunk while the previous chunk runs on GPU; pinned memory stays O(chunk*d).
        feature_staging = [
            _empty_cpu_staging((staging_rows, d), dtype=feature_dtype)
            for _ in range(2)
        ]
        cost_staging = [
            _empty_cpu_staging((staging_rows,), dtype=torch.float64)
            for _ in range(2)
        ]
        device_potential = torch.is_tensor(stream_dual_source) and stream_dual_source.is_cuda
        dual_staging = [] if device_potential else [
            _empty_cpu_staging((staging_rows,), dtype=torch.float64) for _ in range(2)
        ]
        staging_events: list[torch.cuda.Event | None] = [None, None]
        # CN: 选择 CUDA extension 内部的列归约 kernel 变体；auto 会按 top-k 选择。
        # EN: Select the column-reduction kernel variant used by the CUDA extension; auto depends on top-k.
        if str(col_kernel) == "auto":
            col_kernel_id = 2 if int(kernel_k) == 2 else (1 if int(kernel_k) == 4 else 0)
        else:
            col_kernel_id = {"current": 0, "warp4": 1, "warp2": 2}.get(str(col_kernel))
        if col_kernel_id is None:
            raise ValueError("col_kernel must be one of {auto, current, warp2, warp4}")

        # CN: 初始化 resident 侧常驻 buffer 和累计统计量；这些 tensor 贯穿整个 scan 生命周期。
        # EN: Initialize resident-side persistent buffers and accumulated statistics; these tensors live for the full scan.
        resident_bias = (resident_dual - resident_cost).contiguous()
        carry = kernel_k >= 8
        resident_depth = kernel_k if carry else (depth if retain_column_top_two and not resident_is_source else k)
        resident_vals = torch.full((n_resident, resident_depth), -torch.inf, dtype=torch.float64, device=device)
        resident_idx = torch.full((n_resident, resident_depth), -1, dtype=torch.int64, device=device)
        total_stats = torch.zeros((4,), dtype=torch.float64, device=device)
        rows_parts: List[np.ndarray] = []
        cols_parts: List[np.ndarray] = []
        max_violation = 0.0
        start_time = time.perf_counter()
        # CN: 所有支持的k均在一次完整遍历中计算双向候选和证书。
        # EN: Compute both candidate directions and the certificate in one traversal for every supported k.
        for chunk_index, start in enumerate(range(0, int(n_stream), int(source_chunk))):
            end = min(int(n_stream), int(start) + int(source_chunk))
            staging_slot = int(chunk_index % 2)
            prior_copy = staging_events[staging_slot]
            if prior_copy is not None:
                prior_copy.synchronize()
            query_feat_cpu = _copy_cpu_slice_to_staging(
                stream_feat_source,
                start=int(start),
                end=int(end),
                staging=feature_staging[staging_slot],
            )
            query_cost_cpu = _copy_cpu_slice_to_staging(
                stream_cost_source,
                start=int(start),
                end=int(end),
                staging=cost_staging[staging_slot],
            )
            if device_potential:
                dual_chunk = stream_dual_source[start:end]
            else:
                dual_chunk = _copy_cpu_slice_to_staging(
                    stream_dual_source, start=start, end=end, staging=dual_staging[staging_slot],
                )
            # CN: 当前 chunk 的 feature/cost/dual 会临时驻留 GPU，是该循环内主要的 PyTorch 分配之一。
            # EN: The current chunk's feature/cost/dual temporarily live on GPU and are one main PyTorch allocation in this loop.
            query_feat = query_feat_cpu.to(device=device, dtype=feature_dtype, non_blocking=True).contiguous()
            query_cost = query_cost_cpu.to(device=device, dtype=torch.float64, non_blocking=True).contiguous()
            query_dual = dual_chunk.to(device=device, dtype=torch.float64, non_blocking=True).contiguous()
            copy_complete = torch.cuda.Event()
            copy_complete.record(torch.cuda.current_stream(device))
            staging_events[staging_slot] = copy_complete
            query_bias = (query_dual - query_cost).contiguous()
            inputs = query_feat, resident_feat, query_cost, resident_cost, query_bias, resident_bias
            q_vals, q_idx, r_vals, r_idx, stats, _phase_ms = ext.fused_bidir_topk_stats_raw(
                *inputs, query_tile, db_tile, col_reduce_tile, kernel_k, True,
                collect_linf_diagnostics, False, col_kernel_id, dot_scale,
                column_state=(resident_vals, resident_idx, start) if carry else None,
            )
            # CN: query 侧 top-k 立即筛出正 dual-score 候选边并转回 CPU 保存。
            # EN: Query-side top-k candidates are filtered for positive dual score and copied back to CPU immediately.
            if summary is not None and resident_is_source:
                summary.store(slice(start, end), q_vals, q_idx)
            q_vals = q_vals[:, :query_depth].contiguous()
            q_idx = q_idx[:, :query_depth].contiguous()
            if _stream_topk is None:
                q_rows, q_cols = _flatten_positive_query_candidates(
                    q_vals, q_idx, query_offset=int(start),
                    query_is_source=not bool(resident_is_source), theta=float(theta),
                )
                max_violation = max(max_violation, float(torch.max(q_vals).item()))
                if q_rows.size > 0:
                    rows_parts.append(q_rows)
                    cols_parts.append(q_cols)
            else:
                _stream_topk[0][start:end].copy_(q_vals)
                _stream_topk[1][start:end].copy_(q_idx)
            # CN: warp 队列已原地更新全局列候选，小 k 才需单独合并。
            # EN: Warp selection already updated global columns. Only small k needs a merge.
            if not carry:
                resident_vals, resident_idx = _merge_topk(
                    resident_vals, resident_idx, r_vals[:, :resident_depth].contiguous(),
                    r_idx[:, :resident_depth].to(torch.int64) + int(start), topk=resident_depth,
                )
            stats64 = stats.to(torch.float64)
            total_stats[:3].add_(stats64[:3])
            if bool(collect_linf_diagnostics):
                total_stats[3] = torch.maximum(total_stats[3], stats64[3])

        # CN: 所有 stream chunk 扫描完成后，再从 resident 侧累计 top-k 中抽取正候选边。
        # EN: After all stream chunks are scanned, extract positive candidates from the accumulated resident-side top-k.
        if summary is not None and not resident_is_source:
            summary.store(slice(None), resident_vals, resident_idx)
        r_rows, r_cols = _flatten_positive_query_candidates(
            resident_vals[:, :k], resident_idx[:, :k], query_is_source=resident_is_source,
            query_offset=0, theta=theta, on_device=_stream_topk is not None,
        )
        if len(r_rows) > 0:
            rows_parts.append(r_rows)
            cols_parts.append(r_cols)

        # CN: 将 kernel 累计统计量转回 CPU，计算双可行性指标。
        # EN: Move accumulated kernel statistics back to CPU and compute the dual-feasibility metric.
        stats_cpu = total_stats.detach().cpu().to(torch.float64)
        num_sq = float(stats_cpu[0].item())
        den_sq = float(stats_cpu[1].item())
        positive_count = int(round(float(stats_cpu[2].item())))
        cost_linf = float(stats_cpu[3].item()) if bool(collect_linf_diagnostics) else None
        dual_feas = math.sqrt(max(num_sq, 0.0)) / (1.0 + math.sqrt(max(den_sq, 0.0)))
        # CN: 合并 query/resident 两侧候选边；没有候选时返回空 int64 数组以保持下游类型稳定。
        # EN: Merge query/resident candidate edges; return empty int64 arrays when no candidates exist to keep downstream types stable.
        if _stream_topk is not None:
            rows, cols = r_rows, r_cols
        elif rows_parts:
            rows = np.concatenate(rows_parts).astype(np.int64, copy=False)
            cols = np.concatenate(cols_parts).astype(np.int64, copy=False)
        else:
            rows = np.empty(0, dtype=np.int64)
            cols = np.empty(0, dtype=np.int64)
        elapsed = time.perf_counter() - start_time
        # CN: diagnostics 记录实际 scan 结果和 tile 选择；其中 tile 的 est_peak 是预算估算，不是实测 driver peak。
        # EN: Diagnostics record scan results and tile selection; tile est_peak is a budget estimate, not a measured driver peak.
        diagnostics: Dict[str, Any] = {
            "dual_feasibility": float(dual_feas),
            "kernel_backend": ext.last_backend,
            "memory_estimate_scope": "active_geometry",
            "dual_feasibility_num_sq": float(num_sq),
            "dual_feasibility_den_sq": float(den_sq),
            "dual_feasibility_positive_count": int(positive_count),
            "dual_feasibility_max_violation": float(max(max_violation, 0.0)),
            "dual_feasibility_source": "early_fused_lowrank_bidir_scan",
            "fused_scan_time": float(elapsed),
            "fused_scan_candidate_count": len(rows),
            "fused_scan_resident_side": "source" if resident_is_source else "target",
            "fused_scan_resident_bytes": int(memory_plan.resident_bytes),
            "fused_scan_n_source": int(n_source),
            "fused_scan_n_target": int(n_target),
            "fused_scan_topk": int(k),
            "fused_scan_topk_bucket": int(kernel_k),
            "fused_scan_col_kernel_id": int(col_kernel_id),
            "pairwise_passes": 1,
            "scan_traversal": "fused_one_pass_custom",
            "host_staging_mode": "bounded_double_buffer",
            "host_staging_rows": int(staging_rows),
            "host_staging_buffer_count": 2,
            "host_staging_pinned": bool(all(buffer.is_pinned() for buffer in feature_staging)),
            "host_staging_bytes": int(
                2 * int(staging_rows) * (int(d) * int(feature_itemsize) + (1 if device_potential else 2) * 8)
            ),
            "cost_compute_precision": str(compute_precision),
        }
        if cost_linf is not None:
            diagnostics.update(
                {
                    "dual_feasibility_cost_linf": float(cost_linf),
                    "relative_linf_dual_feasibility": float(max(max_violation, 0.0))
                    / (1.0 + float(cost_linf)),
                }
            )
        diagnostics.update({f"fused_scan_{key}": value for key, value in tile.items()})
        if memory_span is not None:
            memory_span.update_metadata(dict(diagnostics))
        return LowrankBidirScanResult(
            dual_feasibility=float(dual_feas),
            rows=rows,
            cols=cols,
            diagnostics=diagnostics, column_top_two=summary,
        )


def sharded_lowrank_bidir_feasibility_pricing_scan(
    source_feat, target_feat, source_cost, target_cost, source_dual, target_dual,
    *, gpu_ids: tuple[int, ...], topk: int, theta: float = 0.0,
    memory_floor_mib: float = 768.0, collect_linf_diagnostics: bool = False,
    dot_scale: float = 1.0, compute_precision: str = "fp32", device_output: bool = False, retain_column_top_two: bool = False,
) -> LowrankBidirScanResult:
    """
    CN: 切分常驻侧，复用单卡流式 scan，并合并被切分搜索空间的 top-k 与证书。
    EN: Shard the resident side, reuse the streaming scan, and merge top-k and certificates across search partitions.
    """
    count = len(gpu_ids)
    if count < 2 or len(set(gpu_ids)) != count:
        raise ValueError("sharded pricing requires distinct CUDA devices")
    started = time.perf_counter()
    k = _parse_supported_topk(topk)
    depth = max(k, 2) if retain_column_top_two else k
    bucket = custom_topk_bucket(depth, score_family="inner_product")
    n_source, n_target = len(source_feat), len(target_feat)
    devices = tuple(torch.device("cuda", index) for index in gpu_ids)
    available, driver_free, reclaimable = min(reusable_cuda_memory_bytes(device) for device in devices)
    plan = plan_resident_side(
        source_count=(n_source + count - 1) // count, target_count=(n_target + count - 1) // count,
        feature_dim=source_feat.shape[1] * (2 if compute_precision == "fp64" else 1),
        topk_bucket=bucket, available_bytes=available, driver_free_bytes=driver_free,
        reclaimable_cache_bytes=reclaimable,
    )
    resident_is_source = plan.resident_side == "source"
    n_resident, n_stream = (n_source, n_target) if resident_is_source else (n_target, n_source)
    if n_resident < count:
        raise ValueError("sharded pricing requires at least one resident point per device")
    preferred_tile = None
    resident_rows_per_gpu = (n_resident + count - 1) // count
    if (count in (2, 4, 8) and compute_precision == "fp64" and n_stream >= 1_048_576
            and 65_536 <= resident_rows_per_gpu <= max(262_144, 1_048_576 // count)
            and all("A100" in torch.cuda.get_device_name(device) for device in devices)):
        # CN: A100 的百万点多卡实验统一使用同一优先分块。
        # EN: Use the same preferred tile across A100 million-point multi-GPU runs.
        preferred_tile = (2048, 16384)
    # CN: 各分片直接读取设备上的势；只有点云和静态 offset 使用 host staging。
    # EN: Read CUDA potentials directly across shards; stage host geometry and offsets separately.
    local_duals = [(torch.as_tensor(source_dual).to(gpu), torch.as_tensor(target_dual).to(gpu))
                   for gpu in devices]

    def scan(rank):
        source_dual, target_dual = local_duals[rank]
        start, end = n_resident * rank // count, n_resident * (rank + 1) // count
        part = slice(start, end)
        stream_depth = depth if resident_is_source else k
        stream_topk = (torch.empty((n_stream, stream_depth), dtype=torch.float64, device=devices[rank]),
                       torch.empty((n_stream, stream_depth), dtype=torch.int64, device=devices[rank]))
        if resident_is_source:
            pieces = source_feat[part], target_feat, source_cost[part], target_cost, source_dual[part], target_dual
        else:
            pieces = source_feat, target_feat[part], source_cost, target_cost[part], source_dual, target_dual[part]
        with torch.cuda.device(devices[rank]):
            result = raw_lowrank_bidir_feasibility_pricing_scan(
                *pieces, gpu_id=gpu_ids[rank], topk=k, theta=theta, memory_floor_mib=memory_floor_mib,
                collect_linf_diagnostics=collect_linf_diagnostics, dot_scale=dot_scale,
                compute_precision=compute_precision, _resident_side=plan.resident_side, _stream_topk=stream_topk,
                retain_column_top_two=retain_column_top_two and not resident_is_source,
                _preferred_tile=preferred_tile,
            )
        values, indices = stream_topk
        if start:
            invalid = indices < 0
            indices.add_(start).masked_fill_(invalid, -1)
        return result, values, indices, start

    with ThreadPoolExecutor(max_workers=count) as pool:
        shards = tuple(pool.map(scan, range(count)))
    scanned_at = time.perf_counter()
    rows_parts, cols_parts = [], []
    for result, _, _, start in shards:
        rows_parts.append((result.rows + start if resident_is_source else result.rows).to(devices[0]))
        cols_parts.append((result.cols if resident_is_source else result.cols + start).to(devices[0]))
    summary = ColumnTopTwo.allocate(n_target, devices[0]) if retain_column_top_two else None
    if summary is not None and not resident_is_source:
        for result, _, _, offset in shards:
            local = result.column_top_two
            part = slice(offset, offset + len(local.winner))
            summary.scores[part].copy_(local.scores)
            summary.winner[part].copy_(local.winner)
            result.column_top_two = None
    max_violation = 0.0
    # CN: 每个流式点的 top-k 只需合并各卡提供的同一点的候选。
    # EN: Merge a streamed point's candidates only with candidates for that point from the other devices.
    for start in range(0, n_stream, 65536):
        part = slice(start, start + 65536)
        values = torch.cat([shard[1][part].to(devices[0]) for shard in shards], dim=1)
        indices = torch.cat([shard[2][part].to(devices[0]) for shard in shards], dim=1)
        ordered = torch.argsort(values, dim=1, descending=True, stable=True)[:, :depth]
        selected_values, selected_ids = values.gather(1, ordered), indices.gather(1, ordered)
        if summary is not None and resident_is_source:
            summary.store(part, selected_values, selected_ids)
        selected_values, selected_ids = selected_values[:, :k], selected_ids[:, :k]
        max_violation = max(max_violation, float(selected_values.max()))
        rows, cols = _flatten_positive_query_candidates(
            selected_values, selected_ids, query_offset=start, query_is_source=not resident_is_source,
            theta=theta, on_device=True,
        )
        rows_parts.append(rows)
        cols_parts.append(cols)
    measures = [shard[0].diagnostics for shard in shards]
    numerator = math.fsum(item["dual_feasibility_num_sq"] for item in measures)
    denominator = math.fsum(item["dual_feasibility_den_sq"] for item in measures)
    dual_feas = math.sqrt(numerator) / (1 + math.sqrt(denominator))
    finished = time.perf_counter()
    diagnostics = {
        "dual_feasibility": dual_feas,
        "dual_feasibility_num_sq": numerator,
        "dual_feasibility_den_sq": denominator,
        "dual_feasibility_positive_count": sum(item["dual_feasibility_positive_count"] for item in measures),
        "dual_feasibility_max_violation": max_violation,
        "dual_feasibility_source": "sharded_fused_lowrank_bidir_scan",
        "fused_scan_time": finished - started,
        "fused_scan_merge_time": finished - scanned_at,
        "fused_scan_resident_side": plan.resident_side,
        "fused_scan_shards": measures,
        "cost_compute_precision": compute_precision,
        "pairwise_passes": 1,
    }
    if collect_linf_diagnostics:
        cost_linf = max(item["dual_feasibility_cost_linf"] for item in measures)
        diagnostics.update(dual_feasibility_cost_linf=cost_linf,
                           relative_linf_dual_feasibility=max_violation / (1 + cost_linf))
    rows, cols = torch.cat(rows_parts), torch.cat(cols_parts)
    if not device_output:
        rows, cols = rows.cpu().numpy(), cols.cpu().numpy()
    return LowrankBidirScanResult(dual_feas, rows, cols, diagnostics, summary)
