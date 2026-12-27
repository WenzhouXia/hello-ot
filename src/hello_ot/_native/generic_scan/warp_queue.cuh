#pragma once
#include <cub/warp/warp_merge_sort.cuh>
struct Candidate {
    double value;
    int32_t index;
};
__device__ __forceinline__ bool better(Candidate a, Candidate b) {
    return a.value > b.value ||
           (a.value == b.value && a.index >= 0 && (b.index < 0 || a.index < b.index));
}
struct Compare {
    __device__ __forceinline__ bool operator()(const Candidate &a, const Candidate &b) const {
        return better(a, b);
    }
};
template <typename Sort>
__device__ __forceinline__ void merge_queue(Candidate (&thread_queue)[2], int &count,
                                            Candidate *queue, typename Sort::TempStorage &storage) {
    int lane = threadIdx.x % 32;
    Candidate local[3] = {queue[lane], thread_queue[0], thread_queue[1]};
    Sort(storage).Sort(local, Compare{});
    // CN: 直接从排序后的寄存器交换前32项，省去96项共享中转。
    // EN: Shuffle the first 32 sorted register items without a 96-item shared staging buffer.
    Candidate selected;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        Candidate item = {__shfl_sync(0xffffffffu, local[j].value, lane / 3),
                          __shfl_sync(0xffffffffu, local[j].index, lane / 3)};
        if (lane % 3 == j)
            selected = item;
    }
    queue[lane] = selected;
    thread_queue[0] = {-INFINITY, -1};
    thread_queue[1] = {-INFINITY, -1};
    count = 0;
    __syncwarp();
}
