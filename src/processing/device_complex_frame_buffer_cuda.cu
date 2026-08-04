#include "oct/device_complex_frame_buffer.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA complex frame buffer";

FrameDimensions validateComplexFrameDimensions(FrameDimensions dims) {
    // Throws FrameError when either dimension is zero or the product of the
    // dimensions overflows.
    const std::size_t complexSampleCount = dims.sampleCount();

    const std::size_t maximumComplexCount = std::numeric_limits<std::size_t>::max() / sizeof(cufftComplex);
    if (complexSampleCount > maximumComplexCount) {
        throw ProcessingError("complex frame byte count overflows: complexSampleCount=" + std::to_string(complexSampleCount));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA complex frame buffer unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

DeviceComplexFrameBuffer::DeviceComplexFrameBuffer(FrameDimensions dims)
    : dims_(validateComplexFrameDimensions(dims)),
    complexSampleCount_(this->dims_.sampleCount()),
    buffer_(kContext, this->complexSampleCount_ * sizeof(cufftComplex)) {}

DeviceComplexFrameBuffer::~DeviceComplexFrameBuffer() = default;

void DeviceComplexFrameBuffer::upload(const cufftComplex* input, std::size_t inputCount) {
    if (input == nullptr) {
        throw ProcessingError("input buffer must not be null");
    }
    if (inputCount != this->complexSampleCount_) {
        throw ProcessingError("input buffer size does not match complex frame: expected " +
                              std::to_string(this->complexSampleCount_) + " elements, got " +
                              std::to_string(inputCount));
    }

    const cudaError_t errorCode = cudaMemcpy(deviceData(), input, this->complexSampleCount_ * sizeof(cufftComplex), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload", errorCode);
    }
}

void DeviceComplexFrameBuffer::download(cufftComplex* output, std::size_t outputCount) const {
    if (output == nullptr) {
        throw ProcessingError("output buffer must not be null");
    }
    if (outputCount != this->complexSampleCount_) {
        throw ProcessingError("output buffer size does not match complex frame: expected " +
                              std::to_string(this->complexSampleCount_) + " elements, got " +
                              std::to_string(outputCount));
    }

    const cudaError_t errorCode = cudaMemcpy(output, deviceData(), this->complexSampleCount_ * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "download", errorCode);
    }
}

} // namespace oct
