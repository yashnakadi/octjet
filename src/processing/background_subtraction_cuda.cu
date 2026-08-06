#include "oct/background_subtraction.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA background subtraction";

__global__ void subtractBackgroundKernel(const std::uint16_t* raw,
                                         const float* background,
                                         float* output,
                                         std::size_t sampleCount,
                                         std::size_t spectralSamples) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        output[i] = static_cast<float>(raw[i]) - background[i % spectralSamples];
    }
}

} // namespace

namespace {

// Validates the fixed configuration before any device buffer is allocated.
FrameDimensions validateSubtractorSetup(FrameDimensions dims, const BackgroundSpectrum& background) {
    validateBackgroundSubtraction(dims, background);
    return dims;
}

} // namespace

CudaBackgroundSubtractor::CudaBackgroundSubtractor(FrameDimensions dims, const BackgroundSpectrum& background)
    : dims_(validateSubtractorSetup(dims, background)),
    sampleCount_(dims_.sampleCount()),
    dRaw_(kContext, sampleCount_ * sizeof(std::uint16_t)),
    dBackground_(kContext, dims_.spectralSamples * sizeof(float)) {
    const cudaError_t errorCode = cudaMemcpy(dBackground_.get(), background.data(),
                                             dims_.spectralSamples * sizeof(float),
                                             cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload background", errorCode);
    }
}

void CudaBackgroundSubtractor::subtract(const RawFrameView& frame, DeviceFrameBuffer& output) {
    if (frame.dimensions().spectralSamples != dims_.spectralSamples || frame.dimensions().aLines != dims_.aLines) {
        throw ProcessingError(
            "frame dimensions do not match preallocated CUDA buffers: frame=" +
            std::to_string(frame.dimensions().spectralSamples) + "x" +
            std::to_string(frame.dimensions().aLines) + ", buffers=" +
            std::to_string(dims_.spectralSamples) + "x" +
            std::to_string(dims_.aLines));
    }

    const FrameDimensions outputDims = output.dimensions();
    if (outputDims.spectralSamples != dims_.spectralSamples || outputDims.aLines != dims_.aLines) {
        throw ProcessingError(
            "output device buffer dimensions do not match preallocated CUDA buffers: "
            "output=" +
            std::to_string(outputDims.spectralSamples) + "x" +
            std::to_string(outputDims.aLines) + ", buffers=" +
            std::to_string(dims_.spectralSamples) + "x" +
            std::to_string(dims_.aLines));
    }

    // Only the raw frame is uploaded per call; the background already lives
    // on the device.
    cudaError_t errorCode = cudaMemcpy(dRaw_.get(), frame.data(), sampleCount_ * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload raw frame", errorCode);
    }

    constexpr unsigned int kThreads = 256;
    const std::size_t blocks = (sampleCount_ + kThreads - 1) / kThreads;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("frame too large for one-thread-per-sample launch");
    }
    subtractBackgroundKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
        static_cast<const std::uint16_t*>(dRaw_.get()),
        static_cast<const float*>(dBackground_.get()),
        output.deviceData(),
        sampleCount_, dims_.spectralSamples);
    errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel launch", errorCode);
    }

    // The result stays on the device; synchronize so execution errors
    // surface here instead of in a later stage.
    errorCode = cudaDeviceSynchronize();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel execution", errorCode);
    }
}

CudaBackgroundSubtractor::~CudaBackgroundSubtractor() = default;

} // namespace oct
