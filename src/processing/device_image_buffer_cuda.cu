#include "oct/device_image_buffer.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA image buffer";

FrameDimensions validateImageDimensions(FrameDimensions dims) {
    // Throws FrameError when either dimension is zero or the product of the
    // dimensions overflows.
    (void)dims.sampleCount();

    // The FFT must split into two equal depth halves.
    if (dims.spectralSamples % 2 != 0) {
        throw ProcessingError("spectralSamples must be even, got " + std::to_string(dims.spectralSamples));
    }

    const std::size_t depthBins = dims.spectralSamples / 2;
    if (depthBins == 0) {
        throw ProcessingError("spectralSamples must be at least 2, got " + std::to_string(dims.spectralSamples));
    }

    if (dims.aLines > std::numeric_limits<std::size_t>::max() / depthBins) {
        throw ProcessingError("image sample count overflows: aLines=" +
                              std::to_string(dims.aLines) + " * depthBins=" +
                              std::to_string(depthBins));
    }

    const std::size_t imageSampleCount = dims.aLines * depthBins;
    const std::size_t maximumFloatCount = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (imageSampleCount > maximumFloatCount) {
        throw ProcessingError("image byte count overflows: imageSampleCount=" + std::to_string(imageSampleCount));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA image buffer unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

DeviceImageBuffer::DeviceImageBuffer(FrameDimensions dims)
    : dims_(validateImageDimensions(dims)),
    depthBins_(this->dims_.spectralSamples / 2),
    imageSampleCount_(this->dims_.aLines * this->depthBins_),
    buffer_(kContext, this->imageSampleCount_ * sizeof(float)) {}

DeviceImageBuffer::~DeviceImageBuffer() = default;

void DeviceImageBuffer::download(float* output, std::size_t outputCount) const {
    if (output == nullptr) {
        throw ProcessingError("output buffer must not be null");
    }
    if (outputCount != this->imageSampleCount_) {
        throw ProcessingError("output buffer size does not match image: expected " +
                              std::to_string(this->imageSampleCount_) + " floats, got " +
                              std::to_string(outputCount));
    }

    const cudaError_t errorCode = cudaMemcpy(output, deviceData(), this->imageSampleCount_ * sizeof(float), cudaMemcpyDeviceToHost);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "download", errorCode);
    }
}

} // namespace oct
