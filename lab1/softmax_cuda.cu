#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                                        \
    do {                                                                                        \
        cudaError_t err__ = (call);                                                             \
        if (err__ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                            \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

constexpr double FLOPS_PER_ELEM = 5.0;
constexpr double BYTES_PER_ELEM = 2.0 * sizeof(float);
constexpr int BLOCK_SIZE = 256;

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

// One block per row; coalesced strided passes with warp-shuffle + shared memory reduction.
__global__ void softmax_cuda_kernel(const float* __restrict__ x, float* __restrict__ y,
                                    int M, int N) {
    int row = blockIdx.x;
    if (row >= M) return;

    const float* row_in = x + static_cast<size_t>(row) * N;
    float* row_out = y + static_cast<size_t>(row) * N;

    __shared__ float smem[BLOCK_SIZE / 32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    // Pass 1: row max
    float local_max = -INFINITY;
    for (int j = tid; j < N; j += blockDim.x) {
        local_max = fmaxf(local_max, row_in[j]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();

    float row_max = (tid < num_warps) ? smem[lane] : -INFINITY;
    if (wid == 0) {
        row_max = warp_reduce_max(row_max);
        if (lane == 0) smem[0] = row_max;
    }
    __syncthreads();
    row_max = smem[0];

    // Pass 2: exp(x - max) and row sum
    float local_sum = 0.0f;
    for (int j = tid; j < N; j += blockDim.x) {
        float e = expf(row_in[j] - row_max);
        row_out[j] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();

    float row_sum = (tid < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        row_sum = warp_reduce_sum(row_sum);
        if (lane == 0) smem[0] = row_sum;
    }
    __syncthreads();
    float inv_sum = 1.0f / smem[0];

    // Pass 3: normalize
    for (int j = tid; j < N; j += blockDim.x) {
        row_out[j] *= inv_sum;
    }
}

void softmax_ref_f64(const float* x, double* y, int M, int N) {
    for (int i = 0; i < M; ++i) {
        const float* row_in = x + static_cast<size_t>(i) * N;
        double* row_out = y + static_cast<size_t>(i) * N;
        double m = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < N; ++j) m = std::max(m, static_cast<double>(row_in[j]));
        double s = 0.0;
        for (int j = 0; j < N; ++j) {
            double e = std::exp(static_cast<double>(row_in[j]) - m);
            row_out[j] = e;
            s += e;
        }
        double inv = 1.0 / s;
        for (int j = 0; j < N; ++j) row_out[j] *= inv;
    }
}

std::vector<float> make_input(size_t count) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> x(count);
    for (float& v : x) v = dist(rng);
    return x;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string csv_path;
    int warmup = 5;
    int iters = 20;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::fprintf(stderr, "No CUDA-capable GPU detected.\n");
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("# GPU: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    std::vector<std::pair<std::string, std::pair<int, int>>> cases;
    if (mode == "all" || mode == "fixed_m") {
        for (int N : {128, 256, 512, 1024, 2048, 4096, 8192})
            cases.push_back({"fixed_m", {1024, N}});
    }
    if (mode == "all" || mode == "fixed_n") {
        for (int M : {128, 256, 512, 1024, 2048, 4096, 8192})
            cases.push_back({"fixed_n", {M, 1024}});
    }

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "sweep,M,N,version,time_ms,gflops,gbps,max_abs_err,max_rel_err\n";
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::printf("%-10s %-11s %-10s %10s %10s %10s %11s %11s\n",
                "sweep", "size", "version", "time_ms", "GFLOPS", "GB/s", "max_abs", "max_rel");

    for (const auto& c : cases) {
        int M = c.second.first;
        int N = c.second.second;
        size_t count = static_cast<size_t>(M) * N;
        size_t bytes = count * sizeof(float);

        auto h_x = make_input(count);
        std::vector<float> h_y(count);
        std::vector<double> ref(count);
        softmax_ref_f64(h_x.data(), ref.data(), M, N);

        float *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, bytes));
        CUDA_CHECK(cudaMalloc(&d_y, bytes));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

        for (int i = 0; i < warmup; ++i) {
            softmax_cuda_kernel<<<M, BLOCK_SIZE>>>(d_x, d_y, M, N);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> times(iters);
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaEventRecord(start));
            softmax_cuda_kernel<<<M, BLOCK_SIZE>>>(d_x, d_y, M, N);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
        }
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));

        std::sort(times.begin(), times.end());
        double ms = (iters % 2 == 1) ? times[iters / 2]
                                     : 0.5 * (times[iters / 2 - 1] + times[iters / 2]);
        double sec = ms * 1e-3;
        double elems = static_cast<double>(M) * N;
        double gflops = (FLOPS_PER_ELEM * elems) / (sec * 1e9);
        double gbps = (BYTES_PER_ELEM * elems) / (sec * 1e9);

        double max_abs = 0.0, max_rel = 0.0;
        for (size_t i = 0; i < count; ++i) {
            double ae = std::abs(static_cast<double>(h_y[i]) - ref[i]);
            double re = ae / std::max(std::abs(ref[i]), 1e-12);
            max_abs = std::max(max_abs, ae);
            max_rel = std::max(max_rel, re);
        }

        char sz[32];
        std::snprintf(sz, sizeof(sz), "%dx%d", M, N);
        std::printf("%-10s %-11s %-10s %10.4f %10.3f %10.3f %11.3e %11.3e\n",
                    c.first.c_str(), sz, "cuda", ms, gflops, gbps, max_abs, max_rel);
        if (csv.is_open()) {
            csv << c.first << "," << M << "," << N << ",cuda,"
                << std::fixed << std::setprecision(6) << ms << "," << gflops << "," << gbps << ","
                << std::scientific << std::setprecision(4) << max_abs << "," << max_rel << "\n";
        }
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
}
