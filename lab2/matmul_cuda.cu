#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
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

// 1. Naive CUDA kernel: one thread per output element C(row, col).
__global__ void matmul_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[static_cast<size_t>(row) * K + k] * B[static_cast<size_t>(k) * N + col];
    }
    C[static_cast<size_t>(row) * N + col] = acc;
}

// 2. Shared-memory tiled CUDA kernel (TILE x TILE).
template <int TILE = 32>
__global__ void matmul_shared_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     float* __restrict__ C, int M, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < K; t += TILE) {
        int a_col = t + threadIdx.x;
        int b_row = t + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[static_cast<size_t>(row) * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[static_cast<size_t>(b_row) * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = acc;
    }
}

// 3. 2D Register-blocked shared-memory CUDA kernel:
//    Block computes BM x BN tile, each thread computes TM x TN sub-tile in registers.
template <int BM = 64, int BN = 64, int BK = 16, int TM = 4, int TN = 4>
__global__ void matmul_regblock_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                       float* __restrict__ C, int M, int K, int N) {
    static_assert((BM / TM) * (BN / TN) == 256, "Expected 16x16 = 256 threads per block");

    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;  // 0 .. BN/TN - 1 (0..15)
    int ty = threadIdx.y;  // 0 .. BM/TM - 1 (0..15)
    int tid = ty * blockDim.x + tx;

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (int kt = 0; kt < K; kt += BK) {
        // Cooperatively load BM x BK (64x16 = 1024) elements of A: 4 elements per thread.
        #pragma unroll
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK;
            int c = idx % BK;
            int gr = block_row + r;
            int gc = kt + c;
            As[r][c] = (gr < M && gc < K) ? A[static_cast<size_t>(gr) * K + gc] : 0.0f;
        }
        // Cooperatively load BK x BN (16x64 = 1024) elements of B: 4 elements per thread.
        #pragma unroll
        for (int idx = tid; idx < BK * BN; idx += 256) {
            int r = idx / BN;
            int c = idx % BN;
            int gr = kt + r;
            int gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? B[static_cast<size_t>(gr) * N + gc] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float regA[TM];
            float regB[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) regA[i] = As[ty * TM + i][k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regB[j] = Bs[k][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(regA[i], regB[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gr = block_row + ty * TM + i;
        if (gr >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gc = block_col + tx * TN + j;
            if (gc < N) {
                C[static_cast<size_t>(gr) * N + gc] = acc[i][j];
            }
        }
    }
}

std::vector<float> make_matrix(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> m(count);
    for (float& v : m) v = dist(rng);
    return m;
}

std::pair<double, double> verify_f64_sampled(const float* A, const float* B, const float* C, int N) {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> dist(0, N - 1);
    int samples = std::min(N * N, 2048);
    double max_abs = 0.0, max_rel = 0.0;
    for (int s = 0; s < samples; ++s) {
        int i = (N <= 32) ? (s / N) : dist(rng);
        int j = (N <= 32) ? (s % N) : dist(rng);
        double ref = 0.0;
        for (int k = 0; k < N; ++k) {
            ref += static_cast<double>(A[static_cast<size_t>(i) * N + k]) *
                   static_cast<double>(B[static_cast<size_t>(k) * N + j]);
        }
        double ae = std::abs(static_cast<double>(C[static_cast<size_t>(i) * N + j]) - ref);
        double re = ae / std::max(std::abs(ref), 1e-12);
        max_abs = std::max(max_abs, ae);
        max_rel = std::max(max_rel, re);
    }
    return {max_abs, max_rel};
}

template <typename Fn>
double bench_kernel(Fn launch, int warmup, int iters,
                    cudaEvent_t start, cudaEvent_t stop) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
    }
    std::sort(times.begin(), times.end());
    return (iters % 2 == 1) ? times[iters / 2] : 0.5 * (times[iters / 2 - 1] + times[iters / 2]);
}

std::vector<int> parse_sizes(const std::string& s) {
    std::vector<int> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) res.push_back(std::stoi(item));
    }
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> sizes = {64, 128, 256, 512, 1024, 2048, 4096, 8192};
    std::string csv_path;
    int warmup = 3;
    int iters = 10;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sizes" && i + 1 < argc) sizes = parse_sizes(argv[++i]);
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

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "N,version,time_ms,gflops,gbps,speedup_vs_cuda_naive,max_abs_err,max_rel_err\n";
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::printf("%-14s %-15s %10s %10s %10s %8s %11s %11s\n",
                "size", "version", "time_ms", "GFLOPS", "GB/s", "speedup", "max_abs", "max_rel");

    for (int N : sizes) {
        size_t count = static_cast<size_t>(N) * N;
        size_t bytes = count * sizeof(float);
        auto h_A = make_matrix(count, 42);
        auto h_B = make_matrix(count, 1337);
        std::vector<float> h_C(count);

        float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

        double dn = static_cast<double>(N);
        double flops = 2.0 * dn * dn * dn;
        double io_bytes = 3.0 * dn * dn * sizeof(float);
        double naive_ms = 0.0;

        auto run_ver = [&](const std::string& name, auto launch) {
            double ms = bench_kernel(launch, warmup, iters, start, stop);
            if (name == "cuda_naive") naive_ms = ms;
            CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
            std::pair<double, double> err = verify_f64_sampled(h_A.data(), h_B.data(), h_C.data(), N);
            double max_abs = err.first;
            double max_rel = err.second;

            double sec = ms * 1e-3;
            double gflops = flops / (sec * 1e9);
            double gbps = io_bytes / (sec * 1e9);
            double speedup = (naive_ms > 0.0) ? (naive_ms / ms) : 1.0;

            char sz[32];
            std::snprintf(sz, sizeof(sz), "%dx%dx%d", N, N, N);
            std::printf("%-14s %-15s %10.4f %10.3f %10.3f %8.2f %11.3e %11.3e\n",
                        sz, name.c_str(), ms, gflops, gbps, speedup, max_abs, max_rel);
            if (csv.is_open()) {
                csv << N << "," << name << "," << std::fixed << std::setprecision(6) << ms << ","
                    << gflops << "," << gbps << "," << speedup << ","
                    << std::scientific << std::setprecision(4) << max_abs << "," << max_rel << "\n";
            }
        };

        dim3 blk16(16, 16);
        dim3 grd16((N + 15) / 16, (N + 15) / 16);
        run_ver("cuda_naive", [&] { matmul_naive_kernel<<<grd16, blk16>>>(d_A, d_B, d_C, N, N, N); });

        dim3 blk32(32, 32);
        dim3 grd32((N + 31) / 32, (N + 31) / 32);
        run_ver("cuda_shared", [&] { matmul_shared_kernel<32><<<grd32, blk32>>>(d_A, d_B, d_C, N, N, N); });

        dim3 blk_rb(16, 16);
        dim3 grd_rb((N + 63) / 64, (N + 63) / 64);
        run_ver("cuda_regblock",
                [&] { matmul_regblock_kernel<64, 64, 16, 4, 4><<<grd_rb, blk_rb>>>(d_A, d_B, d_C, N, N, N); });

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
}
