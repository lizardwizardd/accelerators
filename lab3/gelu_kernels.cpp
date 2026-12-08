#include "kernel_operator.h"

namespace {

constexpr float INV_SQRT2 = 0.7071067811865475f;

// -----------------------------------------------------------------------------
// 1. Naive AscendC GELU kernel:
//    Single-buffered (BUFFER_NUM = 1), small fixed tile (256 floats = 1 KB).
//    Computes exact GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) without AscendC::Gelu.
// -----------------------------------------------------------------------------
class KernelGeluNaive {
    static constexpr int32_t BUFFER_NUM = 1;
    static constexpr uint32_t TILE_LEN = 256;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength) {
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t perCore = totalLength / blockNum;
        uint32_t offset = blockIdx * perCore;
        blockLength_ = (blockIdx + 1 == blockNum) ? (totalLength - offset) : perCore;

        xGm_.SetGlobalBuffer((__gm__ float*)x + offset, blockLength_);
        yGm_.SetGlobalBuffer((__gm__ float*)y + offset, blockLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, TILE_LEN * sizeof(float));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, TILE_LEN * sizeof(float));
        pipe_.InitBuffer(scaledBuf_, TILE_LEN * sizeof(float));
        pipe_.InitBuffer(erfTmpBuf_, 3 * TILE_LEN * sizeof(float));
    }

    __aicore__ inline void Process() {
        for (uint32_t pos = 0; pos < blockLength_; pos += TILE_LEN) {
            uint32_t len = (blockLength_ - pos < TILE_LEN) ? (blockLength_ - pos) : TILE_LEN;
            AscendC::LocalTensor<float> xLocal = inQueueX_.AllocTensor<float>();
            AscendC::DataCopy(xLocal, xGm_[pos], len);
            inQueueX_.EnQue(xLocal);

            xLocal = inQueueX_.DeQue<float>();
            AscendC::LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();
            AscendC::LocalTensor<float> scaled = scaledBuf_.Get<float>();
            AscendC::LocalTensor<uint8_t> erfTmp = erfTmpBuf_.Get<uint8_t>();

            AscendC::Muls(scaled, xLocal, INV_SQRT2, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Erf(yLocal, scaled, erfTmp, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(yLocal, yLocal, 1.0f, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(yLocal, yLocal, xLocal, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(yLocal, yLocal, 0.5f, len);

            outQueueY_.EnQue(yLocal);
            inQueueX_.FreeTensor(xLocal);

            yLocal = outQueueY_.DeQue<float>();
            AscendC::DataCopy(yGm_[pos], yLocal, len);
            outQueueY_.FreeTensor(yLocal);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaledBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> erfTmpBuf_;
    AscendC::GlobalTensor<float> xGm_;
    AscendC::GlobalTensor<float> yGm_;
    uint32_t blockLength_ = 0;
};

// -----------------------------------------------------------------------------
// 2. UB-tiling AscendC GELU kernel:
//    Double-buffered (BUFFER_NUM = 2) for MTE2 / Vector / MTE3 pipeline overlap.
//    8 buffers * 4096 floats * 4 B = 128 KB UB (< 192 KB on Ascend 910B).
// -----------------------------------------------------------------------------
class KernelGeluUbTiling {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t MAX_TILE_LEN = 4096;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength) {
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t perCore = totalLength / blockNum;
        uint32_t offset = blockIdx * perCore;
        blockLength_ = (blockIdx + 1 == blockNum) ? (totalLength - offset) : perCore;

        tileLength_ = (tileLength > MAX_TILE_LEN) ? MAX_TILE_LEN : tileLength;
        if (tileLength_ > blockLength_ && blockLength_ >= 32) {
            tileLength_ = (blockLength_ / 32) * 32;
        }
        if (tileLength_ < 32) tileLength_ = 32;

        xGm_.SetGlobalBuffer((__gm__ float*)x + offset, blockLength_);
        yGm_.SetGlobalBuffer((__gm__ float*)y + offset, blockLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(float));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(float));
        pipe_.InitBuffer(scaledBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(erfTmpBuf_, 3 * tileLength_ * sizeof(float));
    }

    __aicore__ inline void Process() {
        for (uint32_t pos = 0; pos < blockLength_; pos += tileLength_) {
            uint32_t len = (blockLength_ - pos < tileLength_) ? (blockLength_ - pos) : tileLength_;
            CopyIn(pos, len);
            Compute(len);
            CopyOut(pos, len);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len) {
        AscendC::LocalTensor<float> xLocal = inQueueX_.AllocTensor<float>();
        AscendC::DataCopy(xLocal, xGm_[offset], len);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t len) {
        AscendC::LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        AscendC::LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();
        AscendC::LocalTensor<float> scaled = scaledBuf_.Get<float>();
        AscendC::LocalTensor<uint8_t> erfTmp = erfTmpBuf_.Get<uint8_t>();

        AscendC::Muls(scaled, xLocal, INV_SQRT2, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Erf(yLocal, scaled, erfTmp, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(yLocal, yLocal, 1.0f, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(yLocal, yLocal, xLocal, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(yLocal, yLocal, 0.5f, len);

        outQueueY_.EnQue(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len) {
        AscendC::LocalTensor<float> yLocal = outQueueY_.DeQue<float>();
        AscendC::DataCopy(yGm_[offset], yLocal, len);
        outQueueY_.FreeTensor(yLocal);
    }

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaledBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> erfTmpBuf_;
    AscendC::GlobalTensor<float> xGm_;
    AscendC::GlobalTensor<float> yGm_;
    uint32_t blockLength_ = 0;
    uint32_t tileLength_ = MAX_TILE_LEN;
};

// -----------------------------------------------------------------------------
// 3. Reference kernel using built-in AscendC::Gelu (verification only).
// -----------------------------------------------------------------------------
class KernelGeluRef {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t TILE_LEN = 2048;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength) {
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t perCore = totalLength / blockNum;
        uint32_t offset = blockIdx * perCore;
        blockLength_ = (blockIdx + 1 == blockNum) ? (totalLength - offset) : perCore;

        xGm_.SetGlobalBuffer((__gm__ float*)x + offset, blockLength_);
        yGm_.SetGlobalBuffer((__gm__ float*)y + offset, blockLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, TILE_LEN * sizeof(float));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, TILE_LEN * sizeof(float));
        pipe_.InitBuffer(tmpBuf_, 2 * TILE_LEN * sizeof(float));
    }

    __aicore__ inline void Process() {
        for (uint32_t pos = 0; pos < blockLength_; pos += TILE_LEN) {
            uint32_t len = (blockLength_ - pos < TILE_LEN) ? (blockLength_ - pos) : TILE_LEN;
            AscendC::LocalTensor<float> xLocal = inQueueX_.AllocTensor<float>();
            AscendC::DataCopy(xLocal, xGm_[pos], len);
            inQueueX_.EnQue(xLocal);

            xLocal = inQueueX_.DeQue<float>();
            AscendC::LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();
            AscendC::LocalTensor<uint8_t> tmp = tmpBuf_.Get<uint8_t>();
            AscendC::Gelu(yLocal, xLocal, tmp, len);
            outQueueY_.EnQue(yLocal);
            inQueueX_.FreeTensor(xLocal);

            yLocal = outQueueY_.DeQue<float>();
            AscendC::DataCopy(yGm_[pos], yLocal, len);
            outQueueY_.FreeTensor(yLocal);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_;
    AscendC::GlobalTensor<float> xGm_;
    AscendC::GlobalTensor<float> yGm_;
    uint32_t blockLength_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void gelu_naive(GM_ADDR x, GM_ADDR y, uint32_t totalLength) {
    KernelGeluNaive op;
    op.Init(x, y, totalLength);
    op.Process();
}

extern "C" __global__ __aicore__ void gelu_ub_tiling(GM_ADDR x, GM_ADDR y,
                                                     uint32_t totalLength, uint32_t tileLength) {
    KernelGeluUbTiling op;
    op.Init(x, y, totalLength, tileLength);
    op.Process();
}

extern "C" __global__ __aicore__ void gelu_ref(GM_ADDR x, GM_ADDR y, uint32_t totalLength) {
    KernelGeluRef op;
    op.Init(x, y, totalLength);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
void gelu_naive_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y, uint32_t totalLength) {
    gelu_naive<<<blockDim, nullptr, stream>>>(x, y, totalLength);
}

void gelu_ub_tiling_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y,
                       uint32_t totalLength, uint32_t tileLength) {
    gelu_ub_tiling<<<blockDim, nullptr, stream>>>(x, y, totalLength, tileLength);
}

void gelu_ref_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* y, uint32_t totalLength) {
    gelu_ref<<<blockDim, nullptr, stream>>>(x, y, totalLength);
}
#endif
