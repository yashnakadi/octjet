#include "oct/background_subtraction.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA mean-spectrum subtraction";
constexpr unsigned int kThreadsPerBlock = 256;
constexpr std::size_t kALinesPerChunk = 128;

std::size_t meanSpectrumChunkCount(std::size_t aLines) {
    return (aLines + kALinesPerChunk - 1) / kALinesPerChunk;
}

__global__ void meanSpectrumPartialKernel(const std::uint16_t* raw, float* partialSums,
    std::size_t spectralSamples, std::size_t aLines, std::size_t aLinesPerChunk) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= spectralSamples) {
        return;
    }

    const std::size_t chunk = static_cast<std::size_t>(blockIdx.y);
    const std::size_t chunkStart = chunk * aLinesPerChunk;

    // The last chunk is short whenever aLines is not a multiple of the chunk
    // size.
    std::size_t chunkEnd = chunkStart + aLinesPerChunk;
    if (chunkEnd > aLines) {
        chunkEnd = aLines;
    }

    float sum = 0.0f;
    for (std::size_t aLine = chunkStart; aLine < chunkEnd; aLine++) {
        sum += static_cast<float>(raw[aLine * spectralSamples + k]);
    }

    partialSums[chunk * spectralSamples + k] = sum;
}

__global__ void meanSpectrumFinalizeKernel(const float* partialSums, float* meanSpectrum,
    std::size_t spectralSamples, std::size_t chunkCount, std::size_t aLines) {
    const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= spectralSamples) {
        return;
    }

    float sum = 0.0f;
    for (std::size_t chunk = 0; chunk < chunkCount; chunk++) {
        sum += partialSums[chunk * spectralSamples + k];
    }

    meanSpectrum[k] = sum / static_cast<float>(aLines);
}

// Subtracts the mean spectrum: one thread per raw sample.
__global__ void subtractMeanSpectrumKernel(const std::uint16_t* raw, const float* meanSpectrum, float* output,
    std::size_t sampleCount, std::size_t spectralSamples) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        output[i] = static_cast<float>(raw[i]) - meanSpectrum[i % spectralSamples];
    }
}

constexpr std::size_t kMaximumGridY = 65535;

FrameDimensions validateSubtractorSetup(FrameDimensions dims) {
    (void)dims.sampleCount();

    const std::size_t spectralBlocks = (dims.spectralSamples + kThreadsPerBlock - 1) / kThreadsPerBlock;
    if (spectralBlocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("spectralSamples needs too many blocks: " +
            std::to_string(dims.spectralSamples));
    }

    const std::size_t chunkCount = meanSpectrumChunkCount(dims.aLines);
    if (chunkCount > kMaximumGridY) {
        throw ProcessingError("aLines needs " + std::to_string(chunkCount) +
            " A-line chunks, which exceeds the CUDA grid.y limit of " +
            std::to_string(kMaximumGridY));
    }

    const std::size_t maximumFloatCount = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (dims.spectralSamples > maximumFloatCount) {
        throw ProcessingError("mean spectrum byte count overflows: spectralSamples=" +
            std::to_string(dims.spectralSamples));
    }

    if (chunkCount > std::numeric_limits<std::size_t>::max() / dims.spectralSamples) {
        throw ProcessingError("partial sum count overflows: chunkCount=" + std::to_string(chunkCount) +
            " * spectralSamples=" + std::to_string(dims.spectralSamples));
    }

    const std::size_t partialFloatCount = chunkCount * dims.spectralSamples;
    if (partialFloatCount > maximumFloatCount) {
        throw ProcessingError("partial sum byte count overflows: partialFloatCount=" +
            std::to_string(partialFloatCount));
    }

    return dims;
}

} // namespace

CudaMeanSpectrumSubtractor::CudaMeanSpectrumSubtractor(FrameDimensions dims)
    : dims_(validateSubtractorSetup(dims)),
    sampleCount_(dims_.sampleCount()),
    chunkCount_(meanSpectrumChunkCount(dims_.aLines)),
    dMeanSpectrum_(kContext, dims_.spectralSamples * sizeof(float)),
    dPartialSums_(kContext, chunkCount_ * dims_.spectralSamples * sizeof(float)) {}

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

    const unsigned int spectralBlocks =
        static_cast<unsigned int>((dims_.spectralSamples + kThreadsPerBlock - 1) / kThreadsPerBlock);

    // For 2048 x 1024: grid (8, 8) = 64 blocks of 256 threads.
    const dim3 partialGrid(spectralBlocks, static_cast<unsigned int>(chunkCount_));

    meanSpectrumPartialKernel<<<partialGrid, kThreadsPerBlock>>>(
        frame.data(), static_cast<float*>(dPartialSums_.get()), dims_.spectralSamples, dims_.aLines,
        kALinesPerChunk);
    cudaError_t errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "mean spectrum partial kernel launch", errorCode);
    }

    // For 2048 x 1024: 8 blocks of 256 threads, each add up to 8 partials.
    meanSpectrumFinalizeKernel<<<spectralBlocks, kThreadsPerBlock>>>(
        static_cast<const float*>(dPartialSums_.get()), static_cast<float*>(dMeanSpectrum_.get()),
        dims_.spectralSamples, chunkCount_, dims_.aLines);
    errorCode = cudaGetLastError();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "mean spectrum finalize kernel launch", errorCode);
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
