#include "oct/spectral_window.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA spectral windowing";

__global__ void applyWindowKernel(float* data, const float* window, std::size_t sampleCount, std::size_t spectralSamples) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        data[i] *= window[i % spectralSamples];
    }
}

FrameDimensions validateSpectralWindowerDimensions(FrameDimensions dims) {
    (void)dims.sampleCount(); // reject invalid dimensions before touching the device

    const std::size_t maximumWindowSize = std::numeric_limits<std::size_t>::max() / sizeof(float);

    if (dims.spectralSamples > maximumWindowSize) {
        throw ProcessingError("spectral window byte count overflows: spectralSamples=" + std::to_string(dims.spectralSamples));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA spectral windowing unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

CudaSpectralWindower::CudaSpectralWindower(FrameDimensions dims)
    : dims_(validateSpectralWindowerDimensions(dims)),
    sampleCount_(dims_.sampleCount()),
    dWindow_(kContext, dims_.spectralSamples * sizeof(float)) {}

void CudaSpectralWindower::apply(DeviceFrameBuffer& data, const SpectralWindow& window) {
    const FrameDimensions dataDims = data.dimensions();
    validateSpectralWindowing(dataDims, window);

    if (dataDims.spectralSamples != dims_.spectralSamples || dataDims.aLines != dims_.aLines) {
        throw ProcessingError(
            "frame dimensions do not match preallocated CUDA buffers: frame=" +
            std::to_string(dataDims.spectralSamples) + "x" +
            std::to_string(dataDims.aLines) + ", buffers=" +
            std::to_string(dims_.spectralSamples) + "x" +
            std::to_string(dims_.aLines));
    }

    // The window is small (one float per spectral sample), so it is
    // re-uploaded per call rather than cached across calls.
    cudaError_t errorCode = cudaMemcpy(dWindow_.get(), window.data(),
                                        dims_.spectralSamples * sizeof(float),
                                        cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload window", errorCode);
    }

    constexpr unsigned int kThreads = 256;
    const std::size_t blocks = (sampleCount_ + kThreads - 1) / kThreads;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("frame too large for one-thread-per-sample launch");
    }
    applyWindowKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
        data.deviceData(),
        static_cast<const float*>(dWindow_.get()),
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

CudaSpectralWindower::~CudaSpectralWindower() = default;

} // namespace oct
