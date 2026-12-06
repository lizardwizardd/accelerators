#include "softmax_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

// Per element: max compare + sub + exp + add + mul = 5 FLOPs; read X + write Y = 8 bytes.
constexpr double FLOPS_PER_ELEM = 5.0;
constexpr double BYTES_PER_ELEM = 2.0 * sizeof(float);

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
};

struct BenchRow {
    std::string sweep;
    int M = 0;
    int N = 0;
    std::string version;
    int threads = 1;
    double time_ms = 0.0;
    double gflops = 0.0;
    double gbps = 0.0;
    double speedup = 1.0;
    ErrorStats err;
};

ErrorStats compute_errors(const float* out, const double* ref, size_t count) {
    ErrorStats stats;
    for (size_t i = 0; i < count; ++i) {
        double abs_err = std::abs(static_cast<double>(out[i]) - ref[i]);
        double rel_err = abs_err / std::max(std::abs(ref[i]), 1e-12);
        stats.max_abs = std::max(stats.max_abs, abs_err);
        stats.max_rel = std::max(stats.max_rel, rel_err);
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

std::vector<float> make_input(size_t count) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> x(count);
    for (float& v : x) v = dist(rng);
    return x;
}

BenchRow run_case(const std::string& sweep, int M, int N, const std::string& version,
                  int threads, const std::function<void()>& fn,
                  const std::vector<float>& y, const std::vector<double>& ref,
                  int warmup, int iters, double base_ms) {
    double ms = measure_median_ms(fn, warmup, iters);
    double elems = static_cast<double>(M) * N;
    double sec = ms * 1e-3;
    BenchRow row;
    row.sweep = sweep;
    row.M = M;
    row.N = N;
    row.version = version;
    row.threads = threads;
    row.time_ms = ms;
    row.gflops = (FLOPS_PER_ELEM * elems) / (sec * 1e9);
    row.gbps = (BYTES_PER_ELEM * elems) / (sec * 1e9);
    row.speedup = (base_ms > 0.0) ? (base_ms / ms) : 1.0;
    row.err = compute_errors(y.data(), ref.data(), y.size());
    return row;
}

void print_header() {
    std::printf("%-10s %-11s %-12s %3s %10s %10s %10s %8s %11s %11s\n",
                "sweep", "size", "version", "thr", "time_ms", "GFLOPS", "GB/s",
                "speedup", "max_abs", "max_rel");
}

void print_row(const BenchRow& r) {
    char sz[32];
    std::snprintf(sz, sizeof(sz), "%dx%d", r.M, r.N);
    std::printf("%-10s %-11s %-12s %3d %10.4f %10.3f %10.3f %8.2f %11.3e %11.3e\n",
                r.sweep.c_str(), sz, r.version.c_str(), r.threads,
                r.time_ms, r.gflops, r.gbps, r.speedup, r.err.max_abs, r.err.max_rel);
}

void write_csv(const std::string& path, const std::vector<BenchRow>& rows) {
    std::ofstream out(path);
    out << "sweep,M,N,version,threads,time_ms,gflops,gbps,speedup,max_abs_err,max_rel_err\n";
    for (const auto& r : rows) {
        out << r.sweep << "," << r.M << "," << r.N << "," << r.version << "," << r.threads << ","
            << std::fixed << std::setprecision(6) << r.time_ms << ","
            << r.gflops << "," << r.gbps << "," << r.speedup << ","
            << std::scientific << std::setprecision(4) << r.err.max_abs << "," << r.err.max_rel << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string csv_path;
    int warmup = 3;
    int iters = 15;
    int max_phys_threads = 6;
    int vec_threads = 4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (arg == "--max-threads" && i + 1 < argc) max_phys_threads = std::stoi(argv[++i]);
        else if (arg == "--vec-threads" && i + 1 < argc) vec_threads = std::stoi(argv[++i]);
    }

    std::vector<std::pair<std::string, std::pair<int, int>>> cases;
    if (mode == "quick") {
        cases = {{"fixed_m", {1024, 128}}, {"fixed_m", {1024, 1024}}, {"fixed_m", {1024, 4096}}};
    } else {
        if (mode == "all" || mode == "fixed_m") {
            for (int N : {128, 256, 512, 1024, 2048, 4096, 8192})
                cases.push_back({"fixed_m", {1024, N}});
        }
        if (mode == "all" || mode == "fixed_n") {
            for (int M : {128, 256, 512, 1024, 2048, 4096, 8192})
                cases.push_back({"fixed_n", {M, 1024}});
        }
    }

    std::vector<BenchRow> all_rows;
    print_header();

    for (const auto& c : cases) {
        const std::string& sweep = c.first;
        int M = c.second.first;
        int N = c.second.second;
        size_t count = static_cast<size_t>(M) * N;

        auto x = make_input(count);
        std::vector<float> y(count);
        std::vector<double> ref(count);
        softmax_ref_f64(x.data(), ref.data(), M, N);

        BenchRow naive_row = run_case(
            sweep, M, N, "naive", 1, [&] { softmax_naive(x.data(), y.data(), M, N); },
            y, ref, warmup, iters, 0.0);
        print_row(naive_row);
        all_rows.push_back(naive_row);
        double base_ms = naive_row.time_ms;

        for (int t : {1, 2, 4}) {
            BenchRow r = run_case(
                sweep, M, N, "omp_" + std::to_string(t) + "t", t,
                [&] { softmax_omp(x.data(), y.data(), M, N, t); },
                y, ref, warmup, iters, base_ms);
            print_row(r);
            all_rows.push_back(r);
        }

        BenchRow vec_row = run_case(
            sweep, M, N, "omp_vec", vec_threads,
            [&] { softmax_omp_vec(x.data(), y.data(), M, N, vec_threads); },
            y, ref, warmup, iters, base_ms);
        print_row(vec_row);
        all_rows.push_back(vec_row);
    }

    if (mode == "all" || mode == "scaling") {
        std::vector<std::pair<std::string, std::pair<int, int>>> scale_cases = {
            {"scale_S", {1024, 128}},
            {"scale_M", {1024, 1024}},
            {"scale_L", {1024, 8192}},
        };
        for (const auto& sc : scale_cases) {
            int M = sc.second.first, N = sc.second.second;
            size_t count = static_cast<size_t>(M) * N;
            auto x = make_input(count);
            std::vector<float> y(count);
            std::vector<double> ref(count);
            softmax_ref_f64(x.data(), ref.data(), M, N);

            double omp_1t_ms = 0.0;
            for (int t = 1; t <= max_phys_threads; ++t) {
                BenchRow r = run_case(
                    sc.first, M, N, "omp_scale", t,
                    [&] { softmax_omp(x.data(), y.data(), M, N, t); },
                    y, ref, warmup, iters, omp_1t_ms);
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
