#include "oct/device_frame_buffer.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {
namespace {

const char* const kContext = "CUDA device frame buffer";

FrameDimensions validateDeviceFrameDimensions(FrameDimensions dims) {
    const std::size_t sampleCount = dims.sampleCount();
    const std::size_t maximumFloatCount = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (sampleCount > maximumFloatCount) {
        throw ProcessingError("frame float byte count overflows: sampleCount=" + std::to_string(sampleCount));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA device frame buffer unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

DeviceFrameBuffer::DeviceFrameBuffer(FrameDimensions dims)
    : dims_(validateDeviceFrameDimensions(dims)),
    sampleCount_(dims_.sampleCount()),
    buffer_(kContext, sampleCount_ * sizeof(float)) {}

DeviceFrameBuffer::~DeviceFrameBuffer() = default;

void DeviceFrameBuffer::upload(const float* input, std::size_t inputCount) {
    if (input == nullptr) {
        throw ProcessingError("input buffer must not be null");
    }
    if (inputCount != this->sampleCount_) {
        throw ProcessingError("input buffer size does not match frame: expected " +
                              std::to_string(this->sampleCount_) + " floats, got " +
                              std::to_string(inputCount));
    }

    const cudaError_t errorCode = cudaMemcpy(deviceData(), input, this->sampleCount_ * sizeof(float), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload", errorCode);
    }
}

void DeviceFrameBuffer::download(float* output, std::size_t outputCount) const {
    if (output == nullptr) {
        throw ProcessingError("output buffer must not be null");
    }
    if (outputCount != this->sampleCount_) {
        throw ProcessingError("output buffer size does not match frame: expected " +
                              std::to_string(this->sampleCount_) + " floats, got " +
                              std::to_string(outputCount));
    }

    const cudaError_t errorCode = cudaMemcpy(output, deviceData(), this->sampleCount_ * sizeof(float), cudaMemcpyDeviceToHost);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "download", errorCode);
    }
}

} // namespace oct
