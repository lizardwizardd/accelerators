#include "kernel_operator.h"

namespace {

// Cube-only naive AscendC Matmul (C = A * B, float32, row-major) using AscendC::Mmad.
// High-level AscendC::Matmul is NOT used.
// Tile dimensions are multiples of 16 (and C0 = 8 for float32), fitting cleanly in L1/L0A/L0B/L0C.
constexpr uint32_t TILE_M = 64;
constexpr uint32_t TILE_N = 64;
constexpr uint32_t TILE_K = 64;
constexpr uint32_t C0_F32 = 8;       // 32B / sizeof(float)
constexpr uint32_t FRAC_M = 16;      // Cube fractal height
constexpr uint32_t FRAC_N = 16;      // Cube fractal width
constexpr uint32_t FRAC_ELEMS = FRAC_M * C0_F32;  // 16 * 8 = 128 floats = 512 bytes

class KernelMatmulNaive {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                uint32_t M, uint32_t K, uint32_t N) {
        M_ = M;
        K_ = K;
        N_ = N;

        aGm_.SetGlobalBuffer((__gm__ float*)a, static_cast<uint64_t>(M) * K);
        bGm_.SetGlobalBuffer((__gm__ float*)b, static_cast<uint64_t>(K) * N);
        cGm_.SetGlobalBuffer((__gm__ float*)c, static_cast<uint64_t>(M) * N);

        pipe_.InitBuffer(inQueueA1_, 1, TILE_M * TILE_K * sizeof(float));
        pipe_.InitBuffer(inQueueB1_, 1, TILE_K * TILE_N * sizeof(float));
        pipe_.InitBuffer(inQueueA2_, 1, TILE_M * TILE_K * sizeof(float));
        pipe_.InitBuffer(inQueueB2_, 1, TILE_K * TILE_N * sizeof(float));
        pipe_.InitBuffer(outQueueCO1_, 1, TILE_M * TILE_N * sizeof(float));
    }

    __aicore__ inline void Process() {
        uint32_t tilesM = M_ / TILE_M;
        uint32_t tilesN = N_ / TILE_N;
        uint32_t totalTiles = tilesM * tilesN;
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();

        for (uint32_t tileId = blockIdx; tileId < totalTiles; tileId += blockNum) {
            uint32_t mTile = tileId / tilesN;
            uint32_t nTile = tileId % tilesN;
            ComputeTile(mTile * TILE_M, nTile * TILE_N);
        }
    }

private:
    __aicore__ inline void ComputeTile(uint32_t rowOffset, uint32_t colOffset) {
        AscendC::LocalTensor<float> c1Local = outQueueCO1_.AllocTensor<float>();

        for (uint32_t kOffset = 0; kOffset < K_; kOffset += TILE_K) {
            // 1. Copy A[rowOffset:rowOffset+TILE_M, kOffset:kOffset+TILE_K] (ND -> NZ) to L1 (A1)
            AscendC::LocalTensor<float> a1Local = inQueueA1_.AllocTensor<float>();
            AscendC::Nd2NzParams aNd2Nz;
            aNd2Nz.ndNum = 1;
            aNd2Nz.nValue = TILE_M;
            aNd2Nz.dValue = TILE_K;
            aNd2Nz.srcNdMatrixStride = 0;
            aNd2Nz.srcDValue = K_;
            aNd2Nz.dstNzC0Stride = TILE_M;
            aNd2Nz.dstNzNStride = 1;
            aNd2Nz.dstNzMatrixStride = 0;
            AscendC::DataCopy(a1Local, aGm_[static_cast<uint64_t>(rowOffset) * K_ + kOffset], aNd2Nz);
            inQueueA1_.EnQue(a1Local);

            // 2. Copy B[kOffset:kOffset+TILE_K, colOffset:colOffset+TILE_N] (ND -> NZ) to L1 (B1)
            AscendC::LocalTensor<float> b1Local = inQueueB1_.AllocTensor<float>();
            AscendC::Nd2NzParams bNd2Nz;
            bNd2Nz.ndNum = 1;
            bNd2Nz.nValue = TILE_K;
            bNd2Nz.dValue = TILE_N;
            bNd2Nz.srcNdMatrixStride = 0;
            bNd2Nz.srcDValue = N_;
            bNd2Nz.dstNzC0Stride = TILE_K;
            bNd2Nz.dstNzNStride = 1;
            bNd2Nz.dstNzMatrixStride = 0;
            AscendC::DataCopy(b1Local, bGm_[static_cast<uint64_t>(kOffset) * N_ + colOffset], bNd2Nz);
            inQueueB1_.EnQue(b1Local);

            // 3. Split A1 (NZ) -> A2 (ZZ) in L0A
            a1Local = inQueueA1_.DeQue<float>();
            AscendC::LocalTensor<float> a2Local = inQueueA2_.AllocTensor<float>();
            constexpr uint16_t mFracs = TILE_M / FRAC_M;  // 4
            constexpr uint16_t kFracs = TILE_K / C0_F32;  // 8
            AscendC::LoadData2dParams loadA;
            loadA.startIndex = 0;
            loadA.repeatTimes = kFracs;
            loadA.srcStride = mFracs;
            loadA.dstGap = 0;
            loadA.ifTranspose = false;
            for (uint32_t i = 0; i < mFracs; ++i) {
                AscendC::LoadData(a2Local[i * kFracs * FRAC_ELEMS], a1Local[i * FRAC_ELEMS], loadA);
            }
            inQueueA2_.EnQue(a2Local);
            inQueueA1_.FreeTensor(a1Local);

            // 4. Split B1 (NZ) -> B2 (ZN) in L0B via Load3DV2 (required for float32 on Ascend 910B)
            b1Local = inQueueB1_.DeQue<float>();
            AscendC::LocalTensor<float> b2Local = inQueueB2_.AllocTensor<float>();
            const uint8_t padList[4] = {0, 0, 0, 0};
            AscendC::SetFmatrix(1, TILE_K, padList, AscendC::FmatrixMode::FMATRIX_RIGHT);
            AscendC::LoadData3DParamsV2Pro load3dB;
            load3dB.channelSize = TILE_N;
            load3dB.extConfig = (static_cast<uint64_t>(TILE_K) << 16) | static_cast<uint64_t>(TILE_N);
            load3dB.fMatrixCtrl = true;
            AscendC::LoadData<float>(b2Local, b1Local, load3dB);
            inQueueB2_.EnQue(b2Local);
            inQueueB1_.FreeTensor(b1Local);

            // 5. Matrix multiply-accumulate on Cube unit: CO1 += A2 * B2
            a2Local = inQueueA2_.DeQue<float>();
            b2Local = inQueueB2_.DeQue<float>();
            AscendC::MmadParams mmadParams;
            mmadParams.m = TILE_M;
            mmadParams.n = TILE_N;
            mmadParams.k = TILE_K;
            mmadParams.cmatrixInitVal = (kOffset == 0);
            AscendC::Mmad(c1Local, a2Local, b2Local, mmadParams);
            inQueueA2_.FreeTensor(a2Local);
            inQueueB2_.FreeTensor(b2Local);
        }

        outQueueCO1_.EnQue(c1Local);

        // 6. Copy accumulated tile from L0C (CO1) -> GM in row-major (ND) via Fixpipe
        c1Local = outQueueCO1_.DeQue<float>();
        AscendC::FixpipeParamsV220 fixpipeParams;
        fixpipeParams.nSize = TILE_N;
        fixpipeParams.mSize = TILE_M;
        fixpipeParams.srcStride = TILE_M;
        fixpipeParams.dstStride = N_;
        fixpipeParams.ndNum = 1;
        fixpipeParams.srcNdStride = 0;
        fixpipeParams.dstNdStride = 0;
        AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
            cGm_[static_cast<uint64_t>(rowOffset) * N_ + colOffset], c1Local, fixpipeParams);
        outQueueCO1_.FreeTensor(c1Local);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::A1, 1> inQueueA1_;
    AscendC::TQue<AscendC::TPosition::B1, 1> inQueueB1_;
    AscendC::TQue<AscendC::TPosition::A2, 1> inQueueA2_;
    AscendC::TQue<AscendC::TPosition::B2, 1> inQueueB2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> outQueueCO1_;
    AscendC::GlobalTensor<float> aGm_;
    AscendC::GlobalTensor<float> bGm_;
    AscendC::GlobalTensor<float> cGm_;
    uint32_t M_ = 0;
    uint32_t K_ = 0;
    uint32_t N_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void matmul_naive(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                                   uint32_t M, uint32_t K, uint32_t N) {
    if ASCEND_IS_AIV {
        return;
    }
    KernelMatmulNaive op;
    op.Init(a, b, c, M, K, N);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
void matmul_naive_do(uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* c,
                     uint32_t M, uint32_t K, uint32_t N) {
    matmul_naive<<<blockDim, nullptr, stream>>>(a, b, c, M, K, N);
}
#endif
