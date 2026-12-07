#include "matmul_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
};

struct BenchRow {
    std::string sweep;
    int N = 0;
    std::string version;
    int threads = 1;
    double time_ms = 0.0;
    double gflops = 0.0;
    double gbps = 0.0;
    double speedup = 1.0;
    ErrorStats err;
};

std::vector<float> make_matrix(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> m(count);
    for (float& v : m) v = dist(rng);
    return m;
}

// Double-precision verification: full for small/medium N, deterministic sampled positions for large N.
ErrorStats verify_matmul_f64(const float* A, const float* B, const float* C, int N, bool full_ref) {
    ErrorStats stats;
    if (full_ref || N <= 512) {
        double max_abs = 0.0, max_rel = 0.0;
        #pragma omp parallel for reduction(max : max_abs, max_rel) schedule(static)
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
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
        }
        stats.max_abs = max_abs;
        stats.max_rel = max_rel;
    } else {
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> dist(0, N - 1);
        constexpr int SAMPLES = 2048;
        std::vector<std::pair<int, int>> pts(SAMPLES);
        for (auto& p : pts) p = {dist(rng), dist(rng)};

        double max_abs = 0.0, max_rel = 0.0;
        #pragma omp parallel for reduction(max : max_abs, max_rel) schedule(static)
        for (int s = 0; s < SAMPLES; ++s) {
            int i = pts[s].first, j = pts[s].second;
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
        stats.max_abs = max_abs;
        stats.max_rel = max_rel;
    }
    return stats;
}

double measure_median_ms(const std::function<void()>& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(times.begin(), times.end());
    return (iters % 2 == 1) ? times[iters / 2] : 0.5 * (times[iters / 2 - 1] + times[iters / 2]);
}

BenchRow run_case(const std::string& sweep, int N, const std::string& version, int threads,
                  const std::function<void()>& fn, const std::vector<float>& A,
                  const std::vector<float>& B, const std::vector<float>& C,
                  int warmup, int iters, double base_ms, bool full_ref) {
    double ms = measure_median_ms(fn, warmup, iters);
    double sec = ms * 1e-3;
    double dn = static_cast<double>(N);
    double flops = 2.0 * dn * dn * dn;
    double bytes = 3.0 * dn * dn * sizeof(float);

    BenchRow r;
    r.sweep = sweep;
    r.N = N;
    r.version = version;
    r.threads = threads;
    r.time_ms = ms;
    r.gflops = flops / (sec * 1e9);
    r.gbps = bytes / (sec * 1e9);
    r.speedup = (base_ms > 0.0) ? (base_ms / ms) : 1.0;
    r.err = verify_matmul_f64(A.data(), B.data(), C.data(), N, full_ref);
    return r;
}

void print_header() {
    std::printf("%-10s %-14s %-12s %3s %10s %10s %10s %8s %11s %11s\n",
                "sweep", "size", "version", "thr", "time_ms", "GFLOPS", "GB/s",
                "speedup", "max_abs", "max_rel");
}

void print_row(const BenchRow& r) {
    char sz[32];
    std::snprintf(sz, sizeof(sz), "%dx%dx%d", r.N, r.N, r.N);
    std::printf("%-10s %-14s %-12s %3d %10.4f %10.3f %10.3f %8.2f %11.3e %11.3e\n",
                r.sweep.c_str(), sz, r.version.c_str(), r.threads,
                r.time_ms, r.gflops, r.gbps, r.speedup, r.err.max_abs, r.err.max_rel);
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

void write_csv(const std::string& path, const std::vector<BenchRow>& rows) {
    std::ofstream out(path);
    out << "sweep,N,version,threads,time_ms,gflops,gbps,speedup,max_abs_err,max_rel_err\n";
    for (const auto& r : rows) {
        out << r.sweep << "," << r.N << "," << r.version << "," << r.threads << ","
            << std::fixed << std::setprecision(6) << r.time_ms << ","
            << r.gflops << "," << r.gbps << "," << r.speedup << ","
            << std::scientific << std::setprecision(4) << r.err.max_abs << "," << r.err.max_rel << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string csv_path;
    std::vector<int> sizes = {64, 128, 256, 512, 1024, 2048, 4096, 8192};
    int warmup = 2;
    int iters = 5;
    int max_phys_threads = 6;
    int vec_threads = 4;
    int max_naive_n = 1024;
    bool full_ref = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--sizes" && i + 1 < argc) sizes = parse_sizes(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (arg == "--max-threads" && i + 1 < argc) max_phys_threads = std::stoi(argv[++i]);
        else if (arg == "--vec-threads" && i + 1 < argc) vec_threads = std::stoi(argv[++i]);
        else if (arg == "--max-naive-n" && i + 1 < argc) max_naive_n = std::stoi(argv[++i]);
        else if (arg == "--full-ref") full_ref = true;
    }

    if (mode == "quick") {
        sizes = {64, 128, 256, 512};
    }

    std::vector<BenchRow> all_rows;
    print_header();

    if (mode != "scaling") {
        for (int N : sizes) {
            size_t count = static_cast<size_t>(N) * N;
            auto A = make_matrix(count, 42);
            auto B = make_matrix(count, 1337);
            std::vector<float> C(count, 0.0f);

            int cur_warmup = (N >= 2048) ? 1 : warmup;
            int cur_iters = (N >= 2048) ? std::min(iters, 3) : iters;
            double base_ms = 0.0;

            if (N <= max_naive_n) {
                BenchRow naive_row = run_case(
                    "square", N, "naive", 1,
                    [&] { matmul_naive(A.data(), B.data(), C.data(), N, N, N); },
                    A, B, C, cur_warmup, cur_iters, 0.0, full_ref);
                print_row(naive_row);
                all_rows.push_back(naive_row);
                base_ms = naive_row.time_ms;

                for (int t : {1, 2, 4}) {
                    BenchRow r = run_case(
                        "square", N, "omp_" + std::to_string(t) + "t", t,
                        [&] { matmul_omp(A.data(), B.data(), C.data(), N, N, N, t); },
                        A, B, C, cur_warmup, cur_iters, base_ms, full_ref);
                    print_row(r);
                    all_rows.push_back(r);
                }
            }

            BenchRow vec_row = run_case(
                "square", N, "omp_vec", vec_threads,
                [&] { matmul_omp_vec(A.data(), B.data(), C.data(), N, N, N, vec_threads); },
                A, B, C, cur_warmup, cur_iters, base_ms, full_ref);
            print_row(vec_row);
            all_rows.push_back(vec_row);
        }
    }

    if (mode == "all" || mode == "scaling") {
        for (auto [label, N] : std::vector<std::pair<std::string, int>>{
                 {"scale_S", 256}, {"scale_M", 512}, {"scale_L", 1024}}) {
            size_t count = static_cast<size_t>(N) * N;
            auto A = make_matrix(count, 42);
            auto B = make_matrix(count, 1337);
            std::vector<float> C(count, 0.0f);

            double omp_1t_ms = 0.0;
            for (int t = 1; t <= max_phys_threads; ++t) {
                BenchRow r = run_case(
                    label, N, "omp_scale", t,
                    [&] { matmul_omp(A.data(), B.data(), C.data(), N, N, N, t); },
                    A, B, C, warmup, iters, omp_1t_ms, full_ref);
                if (t == 1) {
                    omp_1t_ms = r.time_ms;
                    r.speedup = 1.0;
                }
                print_row(r);
                all_rows.push_back(r);
            }
        }
    }

    if (!csv_path.empty()) {
        write_csv(csv_path, all_rows);
    }
    return 0;
}
