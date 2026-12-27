#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <limits>
#include "warp_queue.cuh"

// CN: 保留FP64值，用IEEE保序键比较；零同分及小索引规则与原生一致。
// EN: Retain FP64 values with IEEE order keys, matching native signed-zero and smaller-index tie
// rules.
__device__ bool better(double a, int64_t ai, double b, int64_t bi) {
#if __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900
    // CN: 比较方式只随GPU架构变化，不依赖普通维度或数据集。
    // EN: Comparison strategy depends only on GPU architecture, never ordinary dimensions or
    // datasets.
    return a > b || (a == b && ai < bi);
#else
    unsigned long long x = __double_as_longlong(a), y = __double_as_longlong(b);
    constexpr unsigned long long sign = 0x8000000000000000ULL, mag = 0x7fffffffffffffffULL;
    if ((x & mag) > 0x7ff0000000000000ULL || (y & mag) > 0x7ff0000000000000ULL)
        return false;
    if ((x & mag) == 0)
        x = 0;
    if ((y & mag) == 0)
        y = 0;
    x = (x & sign) ? ~x : x ^ sign;
    y = (y & sign) ? ~y : y ^ sign;
    return x > y || (x == y && ai < bi);
#endif
}
__device__ void max_atomic(double *p, double v) {
    auto a = reinterpret_cast<unsigned long long *>(p);
    auto old = *a;
    while (__longlong_as_double(old) < v) {
        auto assumed = old;
        old = atomicCAS(a, assumed, __double_as_longlong(v));
        if (old == assumed)
            break;
    }
}
template <int K, int P = K>
__global__ void reduce_columns(const double *v, const int64_t *idx, int tiles, int n, double *out,
                               int64_t *ids) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, col = blockIdx.x * 4 + warp;
    if (col >= n)
        return;
    using Sort = cub::WarpMergeSort<Candidate, 3, 32>;
    __shared__ typename Sort::TempStorage storage[4];
    __shared__ Candidate queues[4][32];
    Candidate *queue = queues[warp];
    queue[lane] = {-INFINITY, -1};
    __syncwarp();
    Candidate local[2] = {{-INFINITY, -1}, {-INFINITY, -1}};
    int count = 0;
    for (int base = 0; base < tiles * P; base += 32) {
        int p = base + lane;
        if (p < tiles * P) {
            int64_t pos = ((int64_t)(p / P) * n + col) * P + p % P;
            int64_t index = idx[pos];
            Candidate candidate = {v[pos], static_cast<int32_t>(index)};
            if (index >= 0 && index < INT_MAX && better(candidate, queue[K - 1])) {
                local[1] = local[0];
                local[0] = candidate;
                ++count;
            }
        }
        if (__any_sync(0xffffffffu, count == 2))
            merge_queue<Sort>(local, count, queue, storage[warp]);
    }
    merge_queue<Sort>(local, count, queue, storage[warp]);
    if (lane < K) {
        out[(int64_t)col * K + lane] = queue[lane].value;
        ids[(int64_t)col * K + lane] = queue[lane].index;
    }
}

#include "matrix_selection.cuh"

// CN: 单支按全局索引跨块续选，合批直接生成扁平边编号。
// EN: Carry global indices across tiles or emit flat batched edge IDs.
enum Mode { Raw, Matrix, Batch };
template <Mode mode, bool Rows, class T>
__global__ void select_topk(const T *dots, const double *f, const double *g, const double *nx,
                            const double *ny, int n, int m, double *values, int64_t *keys,
                            double *stats, int k, int offset) {
    const int64_t b = blockIdx.y;
    if constexpr (mode == Batch) {
        dots += b * n * m;
        f += b * n;
        g += b * m;
        stats += 4 * b;
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int query = blockIdx.x * 4 + warp;
    const int queries = Rows ? n : m, length = Rows ? m : n;
    if (query >= queries)
        return;
    int positive = 0;
    using Sort = cub::WarpMergeSort<Candidate, 3, 32>;
    __shared__ typename Sort::TempStorage storage[4];
    __shared__ Candidate queues[4][32];
    Candidate *queue = queues[warp];
    const int64_t slot = int64_t(query) * k + lane;
    queue[lane] = mode != Batch && offset && lane < k
        ? Candidate{values[slot], int(keys[slot])} : Candidate{-INFINITY, -1};
    __syncwarp();
    Candidate local[2] = {{-INFINITY, -1}, {-INFINITY, -1}};
    int count = 0;
    double pos2 = 0, cost2 = 0, violation = 0, scale = 0;
    for (int base = 0; base < length; base += 32) {
        const int j = base + lane;
        if (j < length) {
            const int row = Rows ? query : j, col = Rows ? j : query;
            double cost, score;
            const int64_t pos = int64_t(row) * m + col;
            if constexpr (mode == Batch) {
                cost = -dots[pos];
                score = (dots[pos] + f[row]) + g[col];
            } else {
                score = matrix_score<T, mode == Raw>(dots, pos, row, col, f, g, nx, ny, f, g, cost);
            }
            const Candidate next{score, mode == Batch ? j : offset + j};
            if (better(next, queue[k - 1])) {
                local[1] = local[0];
                local[0] = next;
                ++count;
            }
            if constexpr (Rows) {
                cost2 += cost * cost;
                scale = fmax(scale, fabs(cost));
                if (score > 0) {
                    ++positive;
                    pos2 += score * score;
                    violation = fmax(violation, score);
                }
            }
        }
        if (__any_sync(0xffffffffu, count == 2))
            merge_queue<Sort>(local, count, queue, storage[warp]);
    }
    if (__any_sync(0xffffffffu, count != 0))
        merge_queue<Sort>(local, count, queue, storage[warp]);
    if (lane < k) {
        int64_t dest = slot, index = queue[lane].index;
        if constexpr (mode == Batch) {
            dest = b * (n + m) * k + (Rows ? slot : n * k + lane * m + query);
            index = Rows ? int64_t(query) * m + index : index * m + query;
        }
        keys[dest] = index;
        values[dest] = queue[lane].value;
    }
    if constexpr (Rows) {
        for (int delta = 16; delta; delta /= 2) {
            positive += __shfl_down_sync(0xffffffffu, positive, delta);
            pos2 += __shfl_down_sync(0xffffffffu, pos2, delta);
            cost2 += __shfl_down_sync(0xffffffffu, cost2, delta);
            violation = fmax(violation, __shfl_down_sync(0xffffffffu, violation, delta));
            scale = fmax(scale, __shfl_down_sync(0xffffffffu, scale, delta));
        }
        if (!lane) {
            atomicAdd(stats, pos2);
            atomicAdd(stats + 1, cost2);
            max_atomic(stats + 2, violation);
            max_atomic(stats + 3, scale);
            if constexpr (mode != Batch)
                atomicAdd(stats + 4, double(positive));
        }
    }
}

using Tensor = torch::Tensor;
template <Mode mode, typename T>
std::vector<Tensor> select_tile(Tensor a, Tensor f, Tensor g, int k, Tensor nx = {},
                                Tensor ny = {}, std::vector<Tensor> out = {}, int row = 0, int col = 0) {
    constexpr bool batch = mode == Batch;
    const int b = batch ? a.size(0) : 1, n = a.size(-2), m = a.size(-1);
    if (out.empty()) {
        auto rv = batch ? torch::empty({b, (n+m)*k}, f.options()) : torch::empty({n,k}, f.options());
        auto ri = torch::empty_like(rv, torch::kInt64);
        auto cv = batch ? rv : torch::empty({m,k}, f.options());
        auto ci = batch ? ri : torch::empty_like(cv, torch::kInt64);
        auto stats = batch ? torch::zeros({b,4}, f.options()) : torch::zeros({5}, f.options());
        out = {rv, ri, cv, ci, stats};
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto direction, Tensor v, Tensor i) {
        constexpr bool rows = decltype(direction)::value;
        select_topk<mode, rows, T><<<dim3(((rows ? n : m) + 3) / 4, b), 128, 0, stream>>>(
            a.data_ptr<T>(), f.data_ptr<double>(), g.data_ptr<double>(),
            mode == Raw ? nx.data_ptr<double>() : nullptr,
            mode == Raw ? ny.data_ptr<double>() : nullptr, n, m, v.data_ptr<double>(),
            i.data_ptr<int64_t>(), out[4].data_ptr<double>(), k, rows ? col : row);
    };
    launch(std::true_type{}, out[0], out[1]);
    launch(std::false_type{}, out[2], out[3]);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (batch)
        return {out[1], out[0], out[4]};
    return out;
}

template <typename T, bool raw>
std::vector<Tensor> select_single(Tensor x, Tensor y, Tensor f, Tensor g, int k, Tensor matrix,
                                  Tensor nx, Tensor ny, Tensor qb, Tensor dbb,
                                  const std::vector<Tensor>& out, int row, int col) {
    if (k == 4)
        return matrix_run<4, T, raw>(x, y, f, g, matrix, nx, ny, qb, dbb);
    if constexpr (raw)
        return select_tile<Raw, T>(matrix, qb, dbb, k, nx, ny, out, row, col);
    return select_tile<Matrix, T>(matrix, f, g, k, {}, {}, out, row, col);
}

std::vector<Tensor> scan(Tensor x, Tensor y, Tensor f, Tensor g, int kind, int k, Tensor matrix,
                         bool raw, Tensor nx, Tensor ny, Tensor qb, Tensor dbb,
                         const std::vector<Tensor>& out, int row, int col) {
    TORCH_CHECK(k == 4 || k == 8 || k == 16 || k == 32, "Expected pricing bucket 4, 8, 16 or 32");
    TORCH_CHECK(
        matrix.is_cuda() && matrix.is_contiguous() && matrix.dim() == 2 &&
            matrix.size(0) == x.size(0) && matrix.size(1) == y.size(0) &&
            (matrix.scalar_type() == torch::kFloat32 || matrix.scalar_type() == torch::kFloat64),
        "Expected a contiguous CUDA pricing matrix");
    const auto n = matrix.size(0), m = matrix.size(1);
    TORCH_CHECK(n > 0 && m > 0 && n <= INT_MAX / k && m <= INT_MAX / k &&
                x.device() == matrix.device() && y.device() == matrix.device());
    auto check = [&](const Tensor &v, int64_t length) {
        TORCH_CHECK(v.device() == matrix.device() && v.scalar_type() == torch::kFloat64 &&
                        v.is_contiguous() && v.numel() == length,
                    "Invalid pricing vector");
    };
    check(f, n);
    check(g, m);
    if (raw) {
        check(nx, n);
        check(ny, m);
        check(qb, n);
        check(dbb, m);
    }
    if (!out.empty()) {
        TORCH_CHECK(k >= 8 && out.size() == 5 && row >= 0 && col >= 0 &&
                    row + n <= INT_MAX && col + m <= INT_MAX, "Invalid carried scan offsets");
        for (int h = 0; h < 5; ++h) {
            TORCH_CHECK(out[h].device() == matrix.device() && out[h].is_contiguous() &&
                        out[h].scalar_type() == (h == 1 || h == 3 ? torch::kInt64 : torch::kFloat64) &&
                        out[h].numel() == (h == 4 ? 5 : (h < 2 ? n : m) * k),
                        "Invalid carried scan output");
        }
    }
    c10::cuda::CUDAGuard guard(matrix.device());
    return AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "select_single", [&] {
        if (raw)
            return select_single<scalar_t, true>(x, y, f, g, k, matrix, nx, ny, qb, dbb, out, row, col);
        return select_single<scalar_t, false>(x, y, f, g, k, matrix, nx, ny, qb, dbb, out, row, col);
    });
}
template <int K> std::vector<torch::Tensor> merge_k(torch::Tensor values, torch::Tensor indices) {
    auto v = torch::empty({values.size(1), K}, values.options());
    auto i = torch::empty({values.size(1), K}, indices.options());
    reduce_columns<K><<<(values.size(1) + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        values.data_ptr<double>(), indices.data_ptr<int64_t>(), values.size(0), values.size(1),
        v.data_ptr<double>(), i.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {v, i};
}
std::vector<torch::Tensor> merge(torch::Tensor v, torch::Tensor i) {
#define CASE(K)                                                                                    \
    case K:                                                                                        \
        return merge_k<K>(v, i)
    switch (v.size(2)) {
        CASE(1);
        CASE(2);
        CASE(4);
        CASE(8);
        CASE(16);
        CASE(32);
    default:
        TORCH_CHECK(false, "Invalid bucket");
    }
#undef CASE
}
std::vector<torch::Tensor> batched_raw(torch::Tensor dots, torch::Tensor f, torch::Tensor g,
                                       int k) {
    TORCH_CHECK(dots.dim() == 3 && f.dim() == 2 && g.dim() == 2,
                "Expected BxNxM dots and batched potentials");
    for (const auto &t : {dots, f, g})
        TORCH_CHECK(t.is_cuda() && t.device() == dots.device() && t.is_contiguous() &&
                        t.scalar_type() == torch::kFloat64,
                    "Expected contiguous FP64 tensors on one GPU");
    const auto b = dots.size(0), n = dots.size(1), m = dots.size(2);
    TORCH_CHECK(b > 0 && b <= 65535 && k > 0 && k <= 32 && k <= n && k <= m &&
                    (n + m) <= INT_MAX / k && f.size(0) == b && f.size(1) == n && g.size(0) == b &&
                    g.size(1) == m,
                "Invalid batch dimensions or k");
    c10::cuda::CUDAGuard guard(dots.device());

    return select_tile<Batch, double>(dots, f, g, k);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scan", &scan, pybind11::arg("x"), pybind11::arg("y"), pybind11::arg("f"),
          pybind11::arg("g"), pybind11::arg("kind"), pybind11::arg("k"), pybind11::arg("matrix"),
          pybind11::arg("raw"), pybind11::arg("nx"), pybind11::arg("ny"), pybind11::arg("qb"),
          pybind11::arg("dbb"), pybind11::arg("out") = std::vector<Tensor>{},
          pybind11::arg("row") = 0, pybind11::arg("col") = 0);
    m.def("merge", &merge);
    m.def("batched_raw", &batched_raw);
}
