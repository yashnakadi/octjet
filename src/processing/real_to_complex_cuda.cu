#include "oct/real_to_complex.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA real-to-complex conversion";

__global__ void realToComplexKernel(const float* realInput, cufftComplex* complexOutput, std::size_t sampleCount) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        complexOutput[i].x = realInput[i];
        complexOutput[i].y = 0.0f;
    }
}

FrameDimensions validateConverterDimensions(FrameDimensions dims) {
    // Throws FrameError when either dimension is zero or the product of the
    // dimensions overflows.
    (void)dims.sampleCount();

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA real-to-complex conversion unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

CudaRealToComplexConverter::CudaRealToComplexConverter(FrameDimensions dims)
    : dims_(validateConverterDimensions(dims)),
    sampleCount_(this->dims_.sampleCount()) {}

CudaRealToComplexConverter::~CudaRealToComplexConverter() = default;

void CudaRealToComplexConverter::convert(const DeviceFrameBuffer& input, DeviceComplexFrameBuffer& output) {
    const FrameDimensions inputDims = input.dimensions();
    if (inputDims.spectralSamples != this->dims_.spectralSamples || inputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "input frame dimensions do not match the converter: input=" +
            std::to_string(inputDims.spectralSamples) + "x" +
            std::to_string(inputDims.aLines) + ", converter=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    const FrameDimensions outputDims = output.dimensions();
    if (outputDims.spectralSamples != this->dims_.spectralSamples || outputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "output frame dimensions do not match the converter: output=" +
            std::to_string(outputDims.spectralSamples) + "x" +
            std::to_string(outputDims.aLines) + ", converter=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    if (output.complexSampleCount() != this->sampleCount_) {
        throw ProcessingError("output complex element count does not match the converter: output=" +
                              std::to_string(output.complexSampleCount()) + ", converter=" +
                              std::to_string(this->sampleCount_));
    }

    constexpr unsigned int kThreads = 256;
    const std::size_t blocks = (this->sampleCount_ + kThreads - 1) / kThreads;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("frame too large for one-thread-per-sample launch");
    }

    realToComplexKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(input.deviceData(), output.deviceData(), this->sampleCount_);
    cudaError_t errorCode = cudaGetLastError();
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

} // namespace oct
