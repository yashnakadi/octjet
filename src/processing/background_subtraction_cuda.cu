#include "oct/background_subtraction.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA mean-spectrum subtraction";

constexpr unsigned int kThreadsPerBlock = 256;

// Computes the mean spectrum of one frame.
__global__ void meanSpectrumKernel(const std::uint16_t* raw, float* meanSpectrum, std::size_t spectralSamples,
    std::size_t aLines) {
    extern __shared__ float partialSums[];

    const std::size_t k = static_cast<std::size_t>(blockIdx.x);
    const unsigned int thread = threadIdx.x;

    float sum = 0.0f;
    for (std::size_t aLine = thread; aLine < aLines; aLine += blockDim.x) {
        sum += static_cast<float>(raw[aLine * spectralSamples + k]);
    }
    partialSums[thread] = sum;
    __syncthreads();

    // Tree reduction within the block.
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (thread < stride) {
            partialSums[thread] += partialSums[thread + stride];
        }
        __syncthreads();
    }

    if (thread == 0) {
        meanSpectrum[k] = partialSums[0] / static_cast<float>(aLines);
    }
}

// Subtracts the mean spectrum: one thread per raw sample.
__global__ void subtractMeanSpectrumKernel(const std::uint16_t* raw, const float* meanSpectrum, float* output,
    std::size_t sampleCount, std::size_t spectralSamples) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        output[i] = static_cast<float>(raw[i]) - meanSpectrum[i % spectralSamples];
    }
}

FrameDimensions validateSubtractorSetup(FrameDimensions dims) {
    (void)dims.sampleCount();

    // One block per spectral sample, so the count must fit the grid dimension.
    if (dims.spectralSamples > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("spectralSamples too large for one block per spectral sample: " +
            std::to_string(dims.spectralSamples));
    }

    const std::size_t maximumFloatCount = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (dims.spectralSamples > maximumFloatCount) {
        throw ProcessingError("mean spectrum byte count overflows: spectralSamples=" +
            std::to_string(dims.spectralSamples));
    }

    return dims;
}

} // namespace

CudaMeanSpectrumSubtractor::CudaMeanSpectrumSubtractor(FrameDimensions dims)
    : dims_(validateSubtractorSetup(dims)),
    sampleCount_(dims_.sampleCount()),
    dMeanSpectrum_(kContext, dims_.spectralSamples * sizeof(float)) {}

CudaMeanSpectrumSubtractor::~CudaMeanSpectrumSubtractor() = default;

void CudaMeanSpectrumSubtractor::subtract(CudaRawFrameView frame, DeviceFrameBuffer& output) {
    const FrameDimensions frameDims = frame.dimensions();
    if (frameDims.spectralSamples != dims_.spectralSamples || frameDims.aLines != dims_.aLines) {
        throw ProcessingError(
            "frame dimensions do not match preallocated CUDA buffers: frame=" +
            std::to_string(frameDims.spectralSamples) + "x" +
            std::to_string(frameDims.aLines) + ", buffers=" +
            std::to_string(dims_.spectralSamples) + "x" + std::to_string(dims_.aLines));
    }

    const FrameDimensions outputDims = output.dimensions();
    if (outputDims.spectralSamples != dims_.spectralSamples || outputDims.aLines != dims_.aLines) {
        throw ProcessingError(
            "output device buffer dimensions do not match preallocated CUDA buffers: output=" +
            std::to_string(outputDims.spectralSamples) + "x" +
            std::to_string(outputDims.aLines) + ", buffers=" +
            std::to_string(dims_.spectralSamples) + "x" + std::to_string(dims_.aLines));
    }

    const unsigned int meanBlocks = static_cast<unsigned int>(dims_.spectralSamples);
    const std::size_t sharedBytes = kThreadsPerBlock * sizeof(float);

    meanSpectrumKernel<<<meanBlocks, kThreadsPerBlock, sharedBytes>>>(
        frame.data(), static_cast<float*>(dMeanSpectrum_.get()), dims_.spectralSamples, dims_.aLines);
    cudaError_t errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "mean spectrum kernel launch", errorCode);
    }

    const std::size_t subtractBlocks = (sampleCount_ + kThreadsPerBlock - 1) / kThreadsPerBlock;
    if (subtractBlocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("frame too large for one-thread-per-sample launch");
    }

    subtractMeanSpectrumKernel<<<static_cast<unsigned int>(subtractBlocks), kThreadsPerBlock>>>(
        frame.data(), static_cast<const float*>(dMeanSpectrum_.get()), output.deviceData(), sampleCount_,
        dims_.spectralSamples);
    errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "subtraction kernel launch", errorCode);
    }

    errorCode = cudaDeviceSynchronize();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "kernel execution", errorCode);
    }
}

void CudaMeanSpectrumSubtractor::downloadMeanSpectrum(float* output, std::size_t outputCount) const {
    if (output == nullptr) {
        throw ProcessingError("mean spectrum output buffer must not be null");
    }
    if (outputCount != dims_.spectralSamples) {
        throw ProcessingError("mean spectrum output size does not match: expected " +
            std::to_string(dims_.spectralSamples) + " floats, got " + std::to_string(outputCount));
    }

    const cudaError_t errorCode =
        cudaMemcpy(output, dMeanSpectrum_.get(), dims_.spectralSamples * sizeof(float), cudaMemcpyDeviceToHost);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "download mean spectrum", errorCode);
    }
}

} // namespace oct
