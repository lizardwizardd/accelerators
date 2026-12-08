#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
extern "C" __global__ __aicore__ void gelu_naive(GM_ADDR x, GM_ADDR y, uint32_t totalLength);
extern "C" __global__ __aicore__ void gelu_ub_tiling(GM_ADDR x, GM_ADDR y,
                                                     uint32_t totalLength, uint32_t tileLength);
extern "C" __global__ __aicore__ void gelu_ref(GM_ADDR x, GM_ADDR y, uint32_t totalLength);
#else
#include "acl/acl.h"
extern void gelu_naive_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y, uint32_t totalLength);
extern void gelu_ub_tiling_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y,
                              uint32_t totalLength, uint32_t tileLength);
extern void gelu_ref_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y, uint32_t totalLength);

#define ACL_CHECK(call)                                                                         \
    do {                                                                                        \
        aclError err__ = (call);                                                                \
        if (err__ != ACL_SUCCESS) {                                                             \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", static_cast<int>(err__),            \
                         __FILE__, __LINE__);                                                   \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)
#endif

namespace {

// GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))): ~6 FLOPs/elem (or erf counted as 1 op), 8 bytes I/O.
constexpr double FLOPS_PER_ELEM = 6.0;
constexpr double BYTES_PER_ELEM = 2.0 * sizeof(float);

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
};

ErrorStats compare_f64(const float* out, const double* ref, size_t n) {
    ErrorStats s;
    for (size_t i = 0; i < n; ++i) {
        double ae = std::abs(static_cast<double>(out[i]) - ref[i]);
        double re = ae / std::max(std::abs(ref[i]), 1e-6);
        s.max_abs = std::max(s.max_abs, ae);
        s.max_rel = std::max(s.max_rel, re);
    }
    return s;
}

ErrorStats compare_f32(const float* out, const float* ref, size_t n) {
    ErrorStats s;
    for (size_t i = 0; i < n; ++i) {
        double ae = std::abs(static_cast<double>(out[i]) - static_cast<double>(ref[i]));
        double re = ae / std::max(std::abs(static_cast<double>(ref[i])), 1e-6);
        s.max_abs = std::max(s.max_abs, ae);
        s.max_rel = std::max(s.max_rel, re);
    }
    return s;
}

std::vector<float> make_input(uint32_t n) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> x(n);
    for (float& v : x) v = dist(rng);
    return x;
}

std::vector<double> gelu_cpu_ref(const std::vector<float>& x) {
    constexpr double INV_SQRT2 = 0.7071067811865475244;
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        double v = static_cast<double>(x[i]);
        y[i] = 0.5 * v * (1.0 + std::erf(v * INV_SQRT2));
    }
    return y;
}

double median_ms(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    size_t n = times.size();
    return (n % 2 == 1) ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]);
}

std::vector<uint32_t> parse_sizes(const std::string& s) {
    std::vector<uint32_t> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) res.push_back(static_cast<uint32_t>(std::stoul(item)));
    }
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<uint32_t> sizes = {4096, 16384, 65536, 262144, 1048576};
    std::string csv_path;
    int warmup = 2;
    int iters = 5;
    uint32_t ub_blocks = 8;
    uint32_t ub_tile = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sizes" && i + 1 < argc) sizes = parse_sizes(argv[++i]);
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (arg == "--blocks" && i + 1 < argc) ub_blocks = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--tile" && i + 1 < argc) ub_tile = static_cast<uint32_t>(std::stoul(argv[++i]));
    }

#ifndef ASCENDC_CPU_DEBUG
    ACL_CHECK(aclInit(nullptr));
    int32_t deviceId = 0;
    ACL_CHECK(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
#endif

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "N,version,blocks,time_ms,gflops,gbps,speedup,max_abs_erf,max_rel_erf,max_abs_ascend_gelu\n";
    }

    std::printf("%-10s %-12s %3s %10s %10s %10s %8s %11s %11s %11s\n",
                "N", "version", "blk", "time_ms", "GFLOPS", "GB/s", "speedup",
                "abs_erf", "rel_erf", "abs_ref");

    for (uint32_t N : sizes) {
        size_t bytes = static_cast<size_t>(N) * sizeof(float);
        auto h_x = make_input(N);
        auto ref_erf = gelu_cpu_ref(h_x);
        std::vector<float> h_y(N, 0.0f);
        std::vector<float> h_ref_ascend(N, 0.0f);

        uint32_t eff_blocks = ub_blocks;
        while (eff_blocks > 1 && (N / eff_blocks < 32 || (N % eff_blocks) != 0)) {
            eff_blocks /= 2;
        }

#ifdef ASCENDC_CPU_DEBUG
        uint8_t* xDev = (uint8_t*)AscendC::GmAlloc(bytes);
        uint8_t* yDev = (uint8_t*)AscendC::GmAlloc(bytes);
        std::memcpy(xDev, h_x.data(), bytes);

        // Reference via AscendC::Gelu
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(gelu_ref, eff_blocks, xDev, yDev, N);
        std::memcpy(h_ref_ascend.data(), yDev, bytes);

        auto bench = [&](const std::function<void()>& run) {
            for (int i = 0; i < warmup; ++i) run();
            std::vector<double> times(iters);
            for (int i = 0; i < iters; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                run();
                auto t1 = std::chrono::steady_clock::now();
                times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            std::memcpy(h_y.data(), yDev, bytes);
            return median_ms(times);
        };

        double naive_ms = bench([&] { ICPU_RUN_KF(gelu_naive, 1, xDev, yDev, N); });
        auto e_naive_erf = compare_f64(h_y.data(), ref_erf.data(), N);
        auto e_naive_ref = compare_f32(h_y.data(), h_ref_ascend.data(), N);

        double ub_ms = bench([&] { ICPU_RUN_KF(gelu_ub_tiling, eff_blocks, xDev, yDev, N, ub_tile); });
        auto e_ub_erf = compare_f64(h_y.data(), ref_erf.data(), N);
        auto e_ub_ref = compare_f32(h_y.data(), h_ref_ascend.data(), N);

        AscendC::GmFree(xDev);
        AscendC::GmFree(yDev);
#else
        uint8_t *xHost = nullptr, *yHost = nullptr;
        uint8_t *xDev = nullptr, *yDev = nullptr;
        ACL_CHECK(aclrtMallocHost((void**)&xHost, bytes));
        ACL_CHECK(aclrtMallocHost((void**)&yHost, bytes));
        ACL_CHECK(aclrtMalloc((void**)&xDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc((void**)&yDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        std::memcpy(xHost, h_x.data(), bytes);
        ACL_CHECK(aclrtMemcpy(xDev, bytes, xHost, bytes, ACL_MEMCPY_HOST_TO_DEVICE));

        // Reference via AscendC::Gelu
        gelu_ref_do(eff_blocks, stream, xDev, yDev, N);
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ACL_CHECK(aclrtMemcpy(yHost, bytes, yDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        std::memcpy(h_ref_ascend.data(), yHost, bytes);

        auto bench = [&](const std::function<void()>& run) {
            for (int i = 0; i < warmup; ++i) {
                run();
                ACL_CHECK(aclrtSynchronizeStream(stream));
            }
            std::vector<double> times(iters);
            for (int i = 0; i < iters; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                run();
                ACL_CHECK(aclrtSynchronizeStream(stream));
                auto t1 = std::chrono::steady_clock::now();
                times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            ACL_CHECK(aclrtMemcpy(yHost, bytes, yDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            std::memcpy(h_y.data(), yHost, bytes);
            return median_ms(times);
        };

        double naive_ms = bench([&] { gelu_naive_do(1, stream, xDev, yDev, N); });
        auto e_naive_erf = compare_f64(h_y.data(), ref_erf.data(), N);
        auto e_naive_ref = compare_f32(h_y.data(), h_ref_ascend.data(), N);

        double ub_ms = bench([&] { gelu_ub_tiling_do(eff_blocks, stream, xDev, yDev, N, ub_tile); });
        auto e_ub_erf = compare_f64(h_y.data(), ref_erf.data(), N);
        auto e_ub_ref = compare_f32(h_y.data(), h_ref_ascend.data(), N);

        ACL_CHECK(aclrtFree(xDev));
        ACL_CHECK(aclrtFree(yDev));
        ACL_CHECK(aclrtFreeHost(xHost));
        ACL_CHECK(aclrtFreeHost(yHost));
#endif

        auto report = [&](const char* ver, uint32_t blk, double ms, double base_ms,
                          ErrorStats e_erf, ErrorStats e_ref) {
            double sec = ms * 1e-3;
            double gflops = (FLOPS_PER_ELEM * N) / (sec * 1e9);
            double gbps = (BYTES_PER_ELEM * N) / (sec * 1e9);
            double sp = base_ms / ms;
            std::printf("%-10u %-12s %3u %10.4f %10.3f %10.3f %8.2f %11.3e %11.3e %11.3e\n",
                        N, ver, blk, ms, gflops, gbps, sp, e_erf.max_abs, e_erf.max_rel, e_ref.max_abs);
            if (csv.is_open()) {
                csv << N << "," << ver << "," << blk << "," << std::fixed << std::setprecision(6)
                    << ms << "," << gflops << "," << gbps << "," << sp << ","
                    << std::scientific << std::setprecision(4)
                    << e_erf.max_abs << "," << e_erf.max_rel << "," << e_ref.max_abs << "\n";
            }
        };

        report("naive", 1, naive_ms, naive_ms, e_naive_erf, e_naive_ref);
        report("ub_tiling", eff_blocks, ub_ms, naive_ms, e_ub_erf, e_ub_ref);
    }

#ifndef ASCENDC_CPU_DEBUG
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
#endif
    return 0;
}
