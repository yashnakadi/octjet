#include "oct/spectral_preprocessing.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>
#include <vector>

namespace oct {

namespace {

const char* const kContext = "CUDA spectral preprocessing";

constexpr unsigned int kThreadsPerBlock = 256;
constexpr std::size_t kMaximumGridY = 65535;

__global__ void spectralPreprocessKernel(const float* input, const std::uint32_t* leftIndices,
    const float* weights, const cufftComplex* combinedCoefficients, cufftComplex* output,
    std::size_t spectralSamples) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= spectralSamples) {
        return;
    }

    const std::size_t aLine = static_cast<std::size_t>(blockIdx.y);
    const std::size_t base = aLine * spectralSamples;

    const std::uint32_t left = leftIndices[k];
    const float weight = weights[k];

    const float leftValue = input[base + left];
    const float rightValue = input[base + left + 1];

    const float interpolated = fmaf(weight, rightValue - leftValue, leftValue);
    const cufftComplex coefficient = combinedCoefficients[k];
    cufftComplex result;
    result.x = interpolated * coefficient.x;
    result.y = interpolated * coefficient.y;
    output[base + k] = result;
}

FrameDimensions validatePreprocessorSetup(FrameDimensions dims, const InterpolationMap& interpolationMap,
    const SpectralWindow& window) {
    (void)dims.sampleCount();

    validateKLinearization(dims, interpolationMap);
    validateSpectralWindowing(dims, window);

    // grid.x covers the spectral tiles.
    const std::size_t spectralBlocks = (dims.spectralSamples + kThreadsPerBlock - 1) / kThreadsPerBlock;
    if (spectralBlocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("spectralSamples needs too many blocks: " + std::to_string(dims.spectralSamples));
    }

    // grid.y is one block per A-line, and is the tighter of the two limits.
    if (dims.aLines > kMaximumGridY) {
        throw ProcessingError("aLines=" + std::to_string(dims.aLines) +
            " exceeds the CUDA grid.y limit of " + std::to_string(kMaximumGridY));
    }

    const std::size_t maximumComplexCount = std::numeric_limits<std::size_t>::max() / sizeof(cufftComplex);
    if (dims.spectralSamples > maximumComplexCount) {
        throw ProcessingError("combined coefficient byte count overflows: spectralSamples=" +
            std::to_string(dims.spectralSamples));
    }

    return dims;
}

} // namespace

CudaSpectralPreprocessor::CudaSpectralPreprocessor(FrameDimensions dims,
    const InterpolationMap& interpolationMap, const SpectralWindow& window,
    DispersionCoefficients dispersion)
    : dims_(validatePreprocessorSetup(dims, interpolationMap, window)),
    sampleCount_(dims_.sampleCount()),
    dLeftIndices_(kContext, dims_.spectralSamples * sizeof(std::uint32_t)),
    dWeights_(kContext, dims_.spectralSamples * sizeof(float)),
    dCombinedCoefficients_(kContext, dims_.spectralSamples * sizeof(cufftComplex)),
    windowValues_(dims_.spectralSamples),
    combinedHost_(dims_.spectralSamples),
    dispersion_(dispersion) {
    cudaError_t errorCode = cudaMemcpy(dLeftIndices_.get(), interpolationMap.leftIndexData(),
        dims_.spectralSamples * sizeof(std::uint32_t), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload interpolation indices", errorCode);
    }

    errorCode = cudaMemcpy(dWeights_.get(), interpolationMap.weightData(),
        dims_.spectralSamples * sizeof(float), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload interpolation weights", errorCode);
    }

    for (std::size_t k = 0; k < dims_.spectralSamples; k++) {
        windowValues_[k] = window.value(k);
    }

    uploadCombinedCoefficients();
}

void CudaSpectralPreprocessor::uploadCombinedCoefficients() {
    const std::vector<cufftComplex> correction =
        buildDispersionCorrection(dims_.spectralSamples, dispersion_);

    // combinedHost_ was sized once in the constructor.
    for (std::size_t k = 0; k < dims_.spectralSamples; k++) {
        const float windowValue = windowValues_[k];
        combinedHost_[k].x = windowValue * correction[k].x;
        combinedHost_[k].y = windowValue * correction[k].y;
    }

    const cudaError_t errorCode = cudaMemcpy(dCombinedCoefficients_.get(), combinedHost_.data(),
        dims_.spectralSamples * sizeof(cufftComplex), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload combined window and dispersion coefficients", errorCode);
    }
}

bool CudaSpectralPreprocessor::setDispersion(const DispersionCoefficients& dispersion) {
    if (dispersion.c2() == dispersion_.c2() && dispersion.c3() == dispersion_.c3()) {
        return false;
    }

    dispersion_ = dispersion;
    uploadCombinedCoefficients();
    return true;
}

CudaSpectralPreprocessor::~CudaSpectralPreprocessor() = default;

void CudaSpectralPreprocessor::process(const DeviceFrameBuffer& input, DeviceComplexFrameBuffer& output) {
    const FrameDimensions inputDims = input.dimensions();
    if (inputDims.spectralSamples != dims_.spectralSamples || inputDims.aLines != dims_.aLines) {
        throw ProcessingError(
            "input frame dimensions do not match the preprocessor: input=" +
            std::to_string(inputDims.spectralSamples) + "x" +
            std::to_string(inputDims.aLines) + ", preprocessor=" +
            std::to_string(dims_.spectralSamples) + "x" + std::to_string(dims_.aLines));
    }

    const FrameDimensions outputDims = output.dimensions();
    if (outputDims.spectralSamples != dims_.spectralSamples || outputDims.aLines != dims_.aLines) {
        throw ProcessingError(
            "output frame dimensions do not match the preprocessor: output=" +
            std::to_string(outputDims.spectralSamples) + "x" +
            std::to_string(outputDims.aLines) + ", preprocessor=" +
            std::to_string(dims_.spectralSamples) + "x" + std::to_string(dims_.aLines));
    }

    if (output.complexSampleCount() != sampleCount_) {
        throw ProcessingError("output complex element count does not match the preprocessor: output=" +
            std::to_string(output.complexSampleCount()) + ", preprocessor=" +
            std::to_string(sampleCount_));
    }

    // For 2048 x 1024 we get a grid (8, 1024) = 8192 blocks of 256 threads, therefore each
    // block covers one 256-sample section of one A-line.
    const unsigned int spectralBlocks =
        static_cast<unsigned int>((dims_.spectralSamples + kThreadsPerBlock - 1) / kThreadsPerBlock);
    const dim3 grid(spectralBlocks, static_cast<unsigned int>(dims_.aLines));

    spectralPreprocessKernel<<<grid, kThreadsPerBlock>>>(
        input.deviceData(),
        static_cast<const std::uint32_t*>(dLeftIndices_.get()),
        static_cast<const float*>(dWeights_.get()),
        static_cast<const cufftComplex*>(dCombinedCoefficients_.get()),
        output.deviceData(),
        dims_.spectralSamples);
    const cudaError_t errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel launch", errorCode);
    }
}

} // namespace oct
