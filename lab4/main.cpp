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
#include <utility>
#include <vector>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
extern "C" __global__ __aicore__ void matmul_naive(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                                   uint32_t M, uint32_t K, uint32_t N);
#else
#include "acl/acl.h"
extern void matmul_naive_do(uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* c,
                            uint32_t M, uint32_t K, uint32_t N);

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

std::vector<float> make_matrix(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> m(count);
    for (float& v : m) v = dist(rng);
    return m;
}

std::pair<double, double> verify_f64(const float* A, const float* B, const float* C, uint32_t N) {
    double max_abs = 0.0, max_rel = 0.0;
    if (N <= 256) {
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
                double ref = 0.0;
                for (uint32_t k = 0; k < N; ++k) {
                    ref += static_cast<double>(A[static_cast<size_t>(i) * N + k]) *
                           static_cast<double>(B[static_cast<size_t>(k) * N + j]);
                }
                double ae = std::abs(static_cast<double>(C[static_cast<size_t>(i) * N + j]) - ref);
                double re = ae / std::max(std::abs(ref), 1e-6);
                max_abs = std::max(max_abs, ae);
                max_rel = std::max(max_rel, re);
            }
        }
    } else {
        std::mt19937 rng(12345);
        std::uniform_int_distribution<uint32_t> dist(0, N - 1);
        for (int s = 0; s < 2048; ++s) {
            uint32_t i = dist(rng), j = dist(rng);
            double ref = 0.0;
            for (uint32_t k = 0; k < N; ++k) {
                ref += static_cast<double>(A[static_cast<size_t>(i) * N + k]) *
                       static_cast<double>(B[static_cast<size_t>(k) * N + j]);
            }
            double ae = std::abs(static_cast<double>(C[static_cast<size_t>(i) * N + j]) - ref);
            double re = ae / std::max(std::abs(ref), 1e-6);
            max_abs = std::max(max_abs, ae);
            max_rel = std::max(max_rel, re);
        }
    }
    return {max_abs, max_rel};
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
    std::vector<uint32_t> sizes = {64, 128, 256, 512, 1024};
    std::string csv_path;
    int warmup = 1;
    int iters = 3;
    uint32_t blocks = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sizes" && i + 1 < argc) sizes = parse_sizes(argv[++i]);
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (arg == "--blocks" && i + 1 < argc) blocks = static_cast<uint32_t>(std::stoul(argv[++i]));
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
        csv << "N,version,blocks,time_ms,gflops,gbps,max_abs_err,max_rel_err\n";
    }

    std::printf("%-14s %-12s %3s %10s %10s %10s %11s %11s\n",
                "size", "version", "blk", "time_ms", "GFLOPS", "GB/s", "max_abs", "max_rel");

    for (uint32_t N : sizes) {
        if (N % 64 != 0) {
            std::fprintf(stderr, "Skipping N=%u (must be a multiple of 64)\n", N);
            continue;
        }
        size_t count = static_cast<size_t>(N) * N;
        size_t bytes = count * sizeof(float);
        auto h_A = make_matrix(count, 42);
        auto h_B = make_matrix(count, 1337);
        std::vector<float> h_C(count, 0.0f);

        uint32_t totalTiles = (N / 64) * (N / 64);
        uint32_t eff_blocks = std::min(blocks, totalTiles);

#ifdef ASCENDC_CPU_DEBUG
        uint8_t* aDev = (uint8_t*)AscendC::GmAlloc(bytes);
        uint8_t* bDev = (uint8_t*)AscendC::GmAlloc(bytes);
        uint8_t* cDev = (uint8_t*)AscendC::GmAlloc(bytes);
        std::memcpy(aDev, h_A.data(), bytes);
        std::memcpy(bDev, h_B.data(), bytes);

        AscendC::SetKernelMode(KernelMode::AIC_MODE);
        for (int i = 0; i < warmup; ++i) {
            ICPU_RUN_KF(matmul_naive, eff_blocks, aDev, bDev, cDev, N, N, N);
        }
        std::vector<double> times(iters);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            ICPU_RUN_KF(matmul_naive, eff_blocks, aDev, bDev, cDev, N, N, N);
            auto t1 = std::chrono::steady_clock::now();
            times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::memcpy(h_C.data(), cDev, bytes);

        AscendC::GmFree(aDev);
        AscendC::GmFree(bDev);
        AscendC::GmFree(cDev);
#else
        uint8_t *aHost = nullptr, *bHost = nullptr, *cHost = nullptr;
        uint8_t *aDev = nullptr, *bDev = nullptr, *cDev = nullptr;
        ACL_CHECK(aclrtMallocHost((void**)&aHost, bytes));
        ACL_CHECK(aclrtMallocHost((void**)&bHost, bytes));
        ACL_CHECK(aclrtMallocHost((void**)&cHost, bytes));
        ACL_CHECK(aclrtMalloc((void**)&aDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc((void**)&bDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc((void**)&cDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        std::memcpy(aHost, h_A.data(), bytes);
        std::memcpy(bHost, h_B.data(), bytes);
        ACL_CHECK(aclrtMemcpy(aDev, bytes, aHost, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(bDev, bytes, bHost, bytes, ACL_MEMCPY_HOST_TO_DEVICE));

        for (int i = 0; i < warmup; ++i) {
            matmul_naive_do(eff_blocks, stream, aDev, bDev, cDev, N, N, N);
            ACL_CHECK(aclrtSynchronizeStream(stream));
        }
        std::vector<double> times(iters);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            matmul_naive_do(eff_blocks, stream, aDev, bDev, cDev, N, N, N);
            ACL_CHECK(aclrtSynchronizeStream(stream));
            auto t1 = std::chrono::steady_clock::now();
            times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        ACL_CHECK(aclrtMemcpy(cHost, bytes, cDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        std::memcpy(h_C.data(), cHost, bytes);

        ACL_CHECK(aclrtFree(aDev));
        ACL_CHECK(aclrtFree(bDev));
        ACL_CHECK(aclrtFree(cDev));
        ACL_CHECK(aclrtFreeHost(aHost));
        ACL_CHECK(aclrtFreeHost(bHost));
        ACL_CHECK(aclrtFreeHost(cHost));
#endif

        double ms = median_ms(times);
        double sec = ms * 1e-3;
        double dn = static_cast<double>(N);
        double gflops = (2.0 * dn * dn * dn) / (sec * 1e9);
        double gbps = (3.0 * dn * dn * sizeof(float)) / (sec * 1e9);
        auto [max_abs, max_rel] = verify_f64(h_A.data(), h_B.data(), h_C.data(), N);

        char sz[32];
        std::snprintf(sz, sizeof(sz), "%ux%ux%u", N, N, N);
        std::printf("%-14s %-12s %3u %10.4f %10.3f %10.3f %11.3e %11.3e\n",
                    sz, "mmad_naive", eff_blocks, ms, gflops, gbps, max_abs, max_rel);
        if (csv.is_open()) {
            csv << N << ",mmad_naive," << eff_blocks << "," << std::fixed << std::setprecision(6)
                << ms << "," << gflops << "," << gbps << ","
                << std::scientific << std::setprecision(4) << max_abs << "," << max_rel << "\n";
        }
    }

#ifndef ASCENDC_CPU_DEBUG
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
#endif
    return 0;
}
