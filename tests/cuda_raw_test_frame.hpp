#pragma once

// TEST-ONLY helper. Not part of oct_core, not installed, and never used by
// the production live path.
//
// The live engine gets its CUDA-readable raw frame straight from BitFlow's
// cudaHostAlloc DMA buffer with no copy and no staging allocation. Tests,
// however, start from synthetic host data, so they need somewhere a CUDA
// kernel can read it from. This tiny RAII holder owns a cudaMalloc'd uint16
// buffer and copies host samples into it once per test.
//
// The staging copy here is test setup only; it must never appear in
// production code.

#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace oct_test {

class CudaRawTestFrame {
private:
    oct::FrameDimensions dims_;
    std::size_t sampleCount_;
    std::uint16_t* deviceData_;

public:
    // Allocates device memory for `dims` and uploads `samples`.
    CudaRawTestFrame(oct::FrameDimensions dims, const std::vector<std::uint16_t>& samples)
        : dims_(dims), sampleCount_(dims.sampleCount()), deviceData_(nullptr) {
        if (samples.size() != sampleCount_) {
            throw oct::ProcessingError("test frame sample count mismatch: expected " +
                                       std::to_string(sampleCount_) + ", got " +
                                       std::to_string(samples.size()));
        }

        void* allocation = nullptr;
        const cudaError_t allocError =
            cudaMalloc(&allocation, sampleCount_ * sizeof(std::uint16_t));
        if (cudaSuccess != allocError) {
            throw oct::ProcessingError(std::string("test frame cudaMalloc failed: ") +
                                       cudaGetErrorString(allocError));
        }
        deviceData_ = static_cast<std::uint16_t*>(allocation);

        const cudaError_t copyError =
            cudaMemcpy(deviceData_, samples.data(), sampleCount_ * sizeof(std::uint16_t),
                       cudaMemcpyHostToDevice);
        if (cudaSuccess != copyError) {
            cudaFree(deviceData_);
            deviceData_ = nullptr;
            throw oct::ProcessingError(std::string("test frame cudaMemcpy failed: ") +
                                       cudaGetErrorString(copyError));
        }
    }

    // Convenience for tests that already built an owning host frame.
    explicit CudaRawTestFrame(const oct::RawFrame& frame)
        : CudaRawTestFrame(frame.dimensions(),
                           std::vector<std::uint16_t>(frame.data(),
                                                      frame.data() + frame.sampleCount())) {}

    ~CudaRawTestFrame() {
        if (deviceData_ != nullptr) {
            cudaFree(deviceData_);
            deviceData_ = nullptr;
        }
    }

    CudaRawTestFrame(const CudaRawTestFrame&) = delete;
    CudaRawTestFrame& operator=(const CudaRawTestFrame&) = delete;
    CudaRawTestFrame(CudaRawTestFrame&&) = delete;
    CudaRawTestFrame& operator=(CudaRawTestFrame&&) = delete;

    oct::CudaRawFrameView view() const { return oct::CudaRawFrameView(deviceData_, dims_); }
};

} // namespace oct_test
