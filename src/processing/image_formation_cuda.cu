#include "oct/image_formation.hpp"

#include "cuda_helpers.cuh"

#include <cmath>
#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA image formation";

__global__ void formImageKernel(const cufftComplex* fftInput, float* output,
                                std::size_t imageSampleCount, std::size_t depthBins,
                                std::size_t spectralSamples, float epsilon) {
    const std::size_t outputIndex = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (outputIndex < imageSampleCount) {
        // Output layout is image[aLine * depthBins + depth]; the matching FFT
        // bin lives in the first half of that A-line's transform.
        const std::size_t depth = outputIndex % depthBins;
        const std::size_t aLine = outputIndex / depthBins;
        const std::size_t fftIndex = aLine * spectralSamples + depth;

        const cufftComplex value = fftInput[fftIndex];
        const float magnitude = sqrtf(value.x * value.x + value.y * value.y);
        const float safeMagnitude = fmaxf(magnitude, epsilon);
        output[outputIndex] = 20.0f * log10f(safeMagnitude);
    }
}

FrameDimensions validateImageFormerDimensions(FrameDimensions dims, float epsilon) {
    // Throws FrameError when either dimension is zero or the product of the
    // dimensions overflows.
    (void)dims.sampleCount();

    if (dims.spectralSamples % 2 != 0) {
        throw ProcessingError("spectralSamples must be even, got " + std::to_string(dims.spectralSamples));
    }

    if (!std::isfinite(epsilon)) {
        throw ProcessingError("magnitude epsilon must be finite, got " + std::to_string(epsilon));
    }
    if (!(epsilon > 0.0f)) {
        throw ProcessingError("magnitude epsilon must be positive, got " + std::to_string(epsilon));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA image formation unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

CudaImageFormer::CudaImageFormer(FrameDimensions dims, float epsilon)
    : dims_(validateImageFormerDimensions(dims, epsilon)),
    depthBins_(this->dims_.spectralSamples / 2),
    imageSampleCount_(this->dims_.aLines * this->depthBins_),
    epsilon_(epsilon) {}

CudaImageFormer::~CudaImageFormer() = default;

void CudaImageFormer::formImage(const DeviceComplexFrameBuffer& fftInput, DeviceImageBuffer& output) {
    const FrameDimensions inputDims = fftInput.dimensions();
    if (inputDims.spectralSamples != this->dims_.spectralSamples || inputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "FFT input dimensions do not match the image former: input=" +
            std::to_string(inputDims.spectralSamples) + "x" +
            std::to_string(inputDims.aLines) + ", former=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    if (fftInput.complexSampleCount() != this->dims_.sampleCount()) {
        throw ProcessingError("FFT input complex element count does not match the image former: "
                              "input=" +
                              std::to_string(fftInput.complexSampleCount()) + ", expected " +
                              std::to_string(this->dims_.sampleCount()));
    }

    const FrameDimensions outputDims = output.dimensions();
    if (outputDims.spectralSamples != this->dims_.spectralSamples || outputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "output image source dimensions do not match the image former: output=" +
            std::to_string(outputDims.spectralSamples) + "x" +
            std::to_string(outputDims.aLines) + ", former=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    if (output.depthBins() != this->depthBins_) {
        throw ProcessingError("output depth-bin count does not match the image former: output=" +
                              std::to_string(output.depthBins()) + ", former=" +
                              std::to_string(this->depthBins_));
    }

    if (output.imageSampleCount() != this->imageSampleCount_) {
        throw ProcessingError("output image sample count does not match the image former: output=" +
                              std::to_string(output.imageSampleCount()) + ", former=" +
                              std::to_string(this->imageSampleCount_));
    }

    constexpr unsigned int kThreads = 256;
    const std::size_t blocks = (this->imageSampleCount_ + kThreads - 1) / kThreads;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("image too large for one-thread-per-sample launch");
    }

    formImageKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
        fftInput.deviceData(), output.deviceData(),
        this->imageSampleCount_, this->depthBins_, this->dims_.spectralSamples,
        this->epsilon_);
    cudaError_t errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel launch", errorCode);
    }

    // The image stays on the device; synchronize so execution errors surface
    // here instead of in a later stage.
    errorCode = cudaDeviceSynchronize();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel execution", errorCode);
    }
}

} // namespace oct
