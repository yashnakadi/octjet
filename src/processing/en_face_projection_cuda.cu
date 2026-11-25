#include "oct/en_face_projection.hpp"

#include "cuda_helpers.cuh"

#include <cmath>
#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA en face projection";

constexpr unsigned int kRowThreads = 256;
constexpr unsigned int kFinalizeThreads = 256;

// One block per active A-line. Each thread strides over the depth bins, so a
// warp reads consecutive complex samples of one A-line.
__global__ void enFaceRowKernel(const cufftComplex* fftOutput, float* accumulator,
                                std::size_t spectralSamples, std::size_t firstDepth,
                                std::size_t depthBins, std::size_t rowOffset,
                                float inverseDepthCount, int overwrite) {
    __shared__ float partial[kRowThreads];

    const std::size_t aLine = static_cast<std::size_t>(blockIdx.x);
    const cufftComplex* const line = fftOutput + aLine * spectralSamples;

    float sum = 0.0f;
    for (std::size_t depth = firstDepth + threadIdx.x; depth < depthBins; depth += blockDim.x) {
        const cufftComplex value = line[depth];
        sum += value.x * value.x + value.y * value.y;
    }

    partial[threadIdx.x] = sum;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float mean = partial[0] * inverseDepthCount;
        float* const target = accumulator + rowOffset + aLine;
        *target = overwrite ? mean : (*target + mean);
    }
}

// One thread per en face pixel: repeat mean, dB, then the preview's 8-bit
// mapping.
__global__ void enFaceFinalizeKernel(const float* accumulator, std::uint8_t* pixels,
                                     std::size_t pixelCount, float inverseRepeats,
                                     float floorIntensity, float minDb, float scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < pixelCount) {
        // fmaxf returns the non-NaN operand, so a NaN lands on the floor.
        const float mean = fmaxf(accumulator[i] * inverseRepeats, floorIntensity);
        float normalized = (10.0f * log10f(mean) - minDb) * scale;

        if (!(normalized > 0.0f)) {
            normalized = 0.0f;
        }
        if (normalized > 255.0f) {
            normalized = 255.0f;
        }

        pixels[i] = static_cast<std::uint8_t>(normalized);
    }
}

std::size_t validatedPixelCount(FrameDimensions dims, std::size_t yStepsPerVolume, std::size_t bScansPerYStep,
    float magnitudeEpsilon, float minDb, float maxDb) {
    (void)dims.sampleCount();

    if (dims.spectralSamples % 2 != 0) {
        throw ProcessingError("spectralSamples must be even, got " + std::to_string(dims.spectralSamples));
    }

    EnFaceGeometry geometry;
    geometry.width = dims.aLines;
    geometry.yStepsPerVolume = yStepsPerVolume;
    geometry.bScansPerYStep = bScansPerYStep;
    geometry.depthBins = dims.spectralSamples / 2;
    (void)validateEnFaceGeometry(geometry);

    if (dims.aLines > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("too many A-lines for one block per A-line");
    }

    if (!std::isfinite(magnitudeEpsilon) || !(magnitudeEpsilon > 0.0f)) {
        throw ProcessingError("en face magnitude epsilon must be finite and positive");
    }

    if (!std::isfinite(minDb) || !std::isfinite(maxDb) || !(maxDb > minDb)) {
        throw ProcessingError("en face display range must be finite with maximum above minimum");
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA en face projection unavailable: no usable CUDA device");
    }

    const std::size_t pixelCount = dims.aLines * yStepsPerVolume;
    if ((pixelCount + kFinalizeThreads - 1) / kFinalizeThreads >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("en face image too large for one-thread-per-pixel launch");
    }

    return pixelCount;
}

} // namespace

CudaEnFaceProjector::CudaEnFaceProjector(FrameDimensions dims, std::size_t yStepsPerVolume,
    std::size_t bScansPerYStep, float magnitudeEpsilon, float minDb, float maxDb)
    : dims_(dims),
    depthBins_(dims.spectralSamples / 2),
    width_(dims.aLines),
    height_(yStepsPerVolume),
    bScansPerYStep_(bScansPerYStep),
    pixelCount_(validatedPixelCount(dims, yStepsPerVolume, bScansPerYStep, magnitudeEpsilon, minDb, maxDb)),
    magnitudeEpsilon_(magnitudeEpsilon),
    minDb_(minDb),
    maxDb_(maxDb),
    accumulator_(kContext, pixelCount_ * sizeof(float)),
    devicePixels_(kContext, pixelCount_ * sizeof(std::uint8_t)),
    hostPixels_(kContext, pixelCount_ * sizeof(std::uint8_t)) {
    // Defined contents before the first volume; every row is overwritten by
    // its first repeat before it is ever read.
    cudaError_t errorCode = cudaMemset(accumulator_.get(), 0, pixelCount_ * sizeof(float));
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "clear the accumulator", errorCode);
    }

    errorCode = cudaMemset(devicePixels_.get(), 0, pixelCount_ * sizeof(std::uint8_t));
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "clear the device image", errorCode);
    }
}

CudaEnFaceProjector::~CudaEnFaceProjector() = default;

void CudaEnFaceProjector::validateStep(const EnFaceFrameStep& step) const {
    if (!step.project) {
        return;
    }

    if (step.yStep >= this->height_) {
        throw ProcessingError("en face Y step " + std::to_string(step.yStep) + " is outside the " +
            std::to_string(this->height_) + "-row image");
    }

    if (step.repeat >= this->bScansPerYStep_) {
        throw ProcessingError("en face repeat " + std::to_string(step.repeat) + " is outside " +
            std::to_string(this->bScansPerYStep_) + " repeat(s) per Y step");
    }

    if (step.firstRepeat != (step.repeat == 0)) {
        throw ProcessingError("en face step: firstRepeat must match repeat 0");
    }

    validateEnFaceExcludedDepthSamples(step.excludedDepthSamples, this->depthBins_);
}

void CudaEnFaceProjector::accumulate(const DeviceComplexFrameBuffer& fftOutput, const EnFaceFrameStep& step) {
    validateStep(step);
    if (!step.project) {
        return;
    }

    const FrameDimensions inputDims = fftOutput.dimensions();
    if (inputDims.spectralSamples != this->dims_.spectralSamples || inputDims.aLines != this->dims_.aLines) {
        throw ProcessingError("FFT output dimensions do not match the en face projector: input=" +
            std::to_string(inputDims.spectralSamples) + "x" + std::to_string(inputDims.aLines) +
            ", projector=" + std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    const std::size_t depthCount = this->depthBins_ - step.excludedDepthSamples;
    const float inverseDepthCount = 1.0f / static_cast<float>(depthCount);

    enFaceRowKernel<<<static_cast<unsigned int>(this->width_), kRowThreads>>>(
        fftOutput.deviceData(), static_cast<float*>(accumulator_.get()),
        this->dims_.spectralSamples, step.excludedDepthSamples, this->depthBins_,
        step.yStep * this->width_, inverseDepthCount, step.firstRepeat ? 1 : 0);
    const cudaError_t errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "row kernel launch", errorCode);
    }
}

void CudaEnFaceProjector::finalizeAndDownload() {
    const std::size_t blocks = (this->pixelCount_ + kFinalizeThreads - 1) / kFinalizeThreads;
    const float inverseRepeats = 1.0f / static_cast<float>(this->bScansPerYStep_);
    const float floorIntensity = this->magnitudeEpsilon_ * this->magnitudeEpsilon_;
    const float scale = 255.0f / (this->maxDb_ - this->minDb_);

    enFaceFinalizeKernel<<<static_cast<unsigned int>(blocks), kFinalizeThreads>>>(
        static_cast<const float*>(accumulator_.get()), static_cast<std::uint8_t*>(devicePixels_.get()),
        this->pixelCount_, inverseRepeats, floorIntensity, this->minDb_, scale);
    cudaError_t errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "finalize kernel launch", errorCode);
    }

    errorCode = cudaMemcpyAsync(hostPixels_.get(), devicePixels_.get(),
        this->pixelCount_ * sizeof(std::uint8_t), cudaMemcpyDeviceToHost, 0);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "download", errorCode);
    }
}

} // namespace oct
