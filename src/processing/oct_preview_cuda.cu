#include "oct/oct_preview.hpp"

#include "cuda_helpers.cuh"

#include <cmath>
#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA display preview";

constexpr unsigned int kThreadsPerBlock = 256;

__global__ void previewKernel(const float* image, std::uint8_t* preview, std::size_t previewSampleCount,
    std::size_t aLines, std::size_t depthBins, float minDb, float scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < previewSampleCount) {
        // preview[depth * aLines + aLine] <- image[aLine * depthBins + depth]
        const std::size_t aLine = i % aLines;
        const std::size_t depth = i / aLines;

        const float valueDb = image[aLine * depthBins + depth];
        float normalized = (valueDb - minDb) * scale;

        // Written as a lower bound test rather than fmaxf so that a NaN, which
        // compares false against everything, also lands on 0.
        if (!(normalized > 0.0f)) {
            normalized = 0.0f;
        }
        if (normalized > 255.0f) {
            normalized = 255.0f;
        }

        preview[i] = static_cast<std::uint8_t>(normalized);
    }
}

FrameDimensions validatePreviewSetup(FrameDimensions dims, float minDb, float maxDb) {
    (void)dims.sampleCount();

    if (dims.spectralSamples % 2 != 0) {
        throw ProcessingError("spectralSamples must be even, got " + std::to_string(dims.spectralSamples));
    }

    if (!std::isfinite(minDb) || !std::isfinite(maxDb)) {
        throw ProcessingError("preview display range must be finite");
    }
    if (!(maxDb > minDb)) {
        throw ProcessingError("preview display maximum must be greater than the minimum: minDb=" +
            std::to_string(minDb) + ", maxDb=" + std::to_string(maxDb));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA display preview unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

CudaPreviewConverter::CudaPreviewConverter(FrameDimensions dims, float minDb, float maxDb)
    : dims_(validatePreviewSetup(dims, minDb, maxDb)),
    depthBins_(this->dims_.spectralSamples / 2),
    previewWidth_(this->dims_.aLines),
    previewHeight_(this->depthBins_),
    previewSampleCount_(this->dims_.aLines * this->depthBins_),
    minDb_(minDb),
    maxDb_(maxDb),
    devicePreview_(kContext, this->previewSampleCount_ * sizeof(std::uint8_t)) {}

CudaPreviewConverter::~CudaPreviewConverter() = default;

void CudaPreviewConverter::convert(const DeviceImageBuffer& image) {
    const FrameDimensions imageDims = image.dimensions();
    if (imageDims.spectralSamples != this->dims_.spectralSamples || imageDims.aLines != this->dims_.aLines) {
        throw ProcessingError("image dimensions do not match the preview converter: image=" +
            std::to_string(imageDims.spectralSamples) + "x" + std::to_string(imageDims.aLines) +
            ", converter=" + std::to_string(this->dims_.spectralSamples) + "x" + std::to_string(this->dims_.aLines));
    }

    if (image.imageSampleCount() != this->previewSampleCount_) {
        throw ProcessingError("image sample count does not match the preview converter: image=" +
            std::to_string(image.imageSampleCount()) + ", converter=" + std::to_string(this->previewSampleCount_));
    }

    const std::size_t blocks = (this->previewSampleCount_ + kThreadsPerBlock - 1) / kThreadsPerBlock;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("preview too large for one-thread-per-pixel launch");
    }

    const float scale = 255.0f / (this->maxDb_ - this->minDb_);

    previewKernel<<<static_cast<unsigned int>(blocks), kThreadsPerBlock>>>(
        image.deviceData(), static_cast<std::uint8_t*>(devicePreview_.get()), this->previewSampleCount_,
        this->dims_.aLines, this->depthBins_, this->minDb_, scale);
    cudaError_t errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel launch", errorCode);
    }

    errorCode = cudaDeviceSynchronize();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel execution", errorCode);
    }
}

void CudaPreviewConverter::download(std::uint8_t* output, std::size_t outputCount) const {
    if (output == nullptr) {
        throw ProcessingError("preview output buffer must not be null");
    }
    if (outputCount != this->previewSampleCount_) {
        throw ProcessingError("preview output size does not match: expected " +
            std::to_string(this->previewSampleCount_) + " bytes, got " + std::to_string(outputCount));
    }

    const cudaError_t errorCode = cudaMemcpy(output, devicePreview_.get(),
        this->previewSampleCount_ * sizeof(std::uint8_t), cudaMemcpyDeviceToHost);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "download", errorCode);
    }
}

} // namespace oct
