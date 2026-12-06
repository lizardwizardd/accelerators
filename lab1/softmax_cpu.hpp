#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>
#include <vector>

// Exact double-precision reference for accuracy verification.
inline void softmax_ref_f64(const float* x, double* y, int M, int N) {
    for (int i = 0; i < M; ++i) {
        const float* row_in = x + static_cast<size_t>(i) * N;
        double* row_out = y + static_cast<size_t>(i) * N;

        double max_val = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < N; ++j) {
            max_val = std::max(max_val, static_cast<double>(row_in[j]));
        }
        double sum = 0.0;
        for (int j = 0; j < N; ++j) {
            double e = std::exp(static_cast<double>(row_in[j]) - max_val);
            row_out[j] = e;
            sum += e;
        }
        double inv_sum = 1.0 / sum;
        for (int j = 0; j < N; ++j) {
            row_out[j] *= inv_sum;
        }
    }
}

// 1. Naive single-threaded scalar CPU implementation.
__attribute__((noinline, optimize("no-tree-vectorize")))
inline void softmax_naive(const float* __restrict__ x, float* __restrict__ y, int M, int N) {
    for (int i = 0; i < M; ++i) {
        const float* row_in = x + static_cast<size_t>(i) * N;
        float* row_out = y + static_cast<size_t>(i) * N;

        float max_val = row_in[0];
        for (int j = 1; j < N; ++j) {
            if (row_in[j] > max_val) max_val = row_in[j];
        }
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            float e = std::exp(row_in[j] - max_val);
            row_out[j] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;
        for (int j = 0; j < N; ++j) {
            row_out[j] *= inv_sum;
        }
    }
}

// 2. OpenMP parallel scalar CPU implementation.
__attribute__((noinline, optimize("no-tree-vectorize")))
inline void softmax_omp(const float* __restrict__ x, float* __restrict__ y,
                        int M, int N, int num_threads) {
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = 0; i < M; ++i) {
        const float* row_in = x + static_cast<size_t>(i) * N;
        float* row_out = y + static_cast<size_t>(i) * N;

        float max_val = row_in[0];
        for (int j = 1; j < N; ++j) {
            if (row_in[j] > max_val) max_val = row_in[j];
        }
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            float e = std::exp(row_in[j] - max_val);
            row_out[j] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;
        for (int j = 0; j < N; ++j) {
            row_out[j] *= inv_sum;
        }
    }
}

// 3. OpenMP + SIMD vectorized CPU implementation (AVX2 + libmvec).
__attribute__((noinline))
inline void softmax_omp_vec(const float* __restrict__ x, float* __restrict__ y,
                            int M, int N, int num_threads) {
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = 0; i < M; ++i) {
        const float* __restrict__ row_in = x + static_cast<size_t>(i) * N;
        float* __restrict__ row_out = y + static_cast<size_t>(i) * N;

        float max_val = -std::numeric_limits<float>::max();
        #pragma omp simd reduction(max : max_val)
        for (int j = 0; j < N; ++j) {
            max_val = row_in[j] > max_val ? row_in[j] : max_val;
        }

        float sum = 0.0f;
        #pragma omp simd reduction(+ : sum)
        for (int j = 0; j < N; ++j) {
            float e = std::exp(row_in[j] - max_val);
            row_out[j] = e;
            sum += e;
        }

        float inv_sum = 1.0f / sum;
        #pragma omp simd
        for (int j = 0; j < N; ++j) {
            row_out[j] *= inv_sum;
        }
    }
}
