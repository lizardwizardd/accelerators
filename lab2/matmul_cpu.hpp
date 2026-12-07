#pragma once

#include <algorithm>
#include <cstring>
#include <omp.h>

// 1. Naive single-threaded scalar CPU matmul (i-j-k).
__attribute__((noinline, optimize("no-tree-vectorize")))
inline void matmul_naive(const float* __restrict__ A, const float* __restrict__ B,
                         float* __restrict__ C, int M, int K, int N) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[static_cast<size_t>(i) * K + k] * B[static_cast<size_t>(k) * N + j];
            }
            C[static_cast<size_t>(i) * N + j] = acc;
        }
    }
}

// 2. OpenMP parallel scalar CPU matmul (i-j-k).
__attribute__((noinline, optimize("no-tree-vectorize")))
inline void matmul_omp(const float* __restrict__ A, const float* __restrict__ B,
                       float* __restrict__ C, int M, int K, int N, int num_threads) {
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[static_cast<size_t>(i) * K + k] * B[static_cast<size_t>(k) * N + j];
            }
            C[static_cast<size_t>(i) * N + j] = acc;
        }
    }
}

// 3. Cache-blocked OpenMP + SIMD vectorized CPU matmul (i-k-j micro-loop).
__attribute__((noinline))
inline void matmul_omp_vec(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int M, int K, int N, int num_threads) {
    constexpr int BM = 64;
    constexpr int BK = 64;
    constexpr int BN = 64;

    std::memset(C, 0, static_cast<size_t>(M) * N * sizeof(float));

    #pragma omp parallel for collapse(2) schedule(static) num_threads(num_threads)
    for (int ii = 0; ii < M; ii += BM) {
        for (int jj = 0; jj < N; jj += BN) {
            int i_end = std::min(ii + BM, M);
            int j_end = std::min(jj + BN, N);
            for (int kk = 0; kk < K; kk += BK) {
                int k_end = std::min(kk + BK, K);
                for (int i = ii; i < i_end; ++i) {
                    float* __restrict__ c_row = C + static_cast<size_t>(i) * N;
                    for (int k = kk; k < k_end; ++k) {
                        float a_ik = A[static_cast<size_t>(i) * K + k];
                        const float* __restrict__ b_row = B + static_cast<size_t>(k) * N;
                        #pragma omp simd
                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
