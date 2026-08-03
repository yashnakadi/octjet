#include "oct/k_linearization.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA k-linearization";

__global__ void kLinearizeKernel(const float* input, float* output,
                                 const std::uint32_t* leftIndices, const float* weights,
                                 std::size_t sampleCount, std::size_t spectralSamples) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        const std::size_t k = i % spectralSamples;
        const std::size_t aLineStart = i - k;
        const std::size_t leftIndex = leftIndices[k];
        const float weight = weights[k];

        output[i] = input[aLineStart + leftIndex] * (1.0f - weight) + input[aLineStart + leftIndex + 1] * weight;
    }
}

FrameDimensions validateLinearizerDimensions(FrameDimensions dims, const InterpolationMap& map) {
    validateKLinearization(dims, map);

    const std::size_t maximumIndexCount = std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t);
    const std::size_t maximumWeightCount = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (dims.spectralSamples > maximumIndexCount || dims.spectralSamples > maximumWeightCount) {
        throw ProcessingError("interpolation map byte count overflows: spectralSamples=" + std::to_string(dims.spectralSamples));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA k-linearization unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

CudaKLinearizer::CudaKLinearizer(FrameDimensions dims, const InterpolationMap& map)
    : dims_(validateLinearizerDimensions(dims, map)),
    sampleCount_(this->dims_.sampleCount()),
    dLeftIndices_(kContext, this->dims_.spectralSamples * sizeof(std::uint32_t)),
    dWeights_(kContext, this->dims_.spectralSamples * sizeof(float)) {
    // The calibration map is uploaded once here; linearize() never uploads it.
    cudaError_t errorCode = cudaMemcpy(dLeftIndices_.get(), map.leftIndexData(),
                                       this->dims_.spectralSamples * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload interpolation indices", errorCode);
    }

    errorCode = cudaMemcpy(dWeights_.get(), map.weightData(), this->dims_.spectralSamples * sizeof(float), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload interpolation weights", errorCode);
    }
}

// Takes frame that is already stored on the GPU, applies k-linearization to every A-line,
// and writes the corrected frame into a different GPU buffer.
void CudaKLinearizer::linearize(const DeviceFrameBuffer& input, DeviceFrameBuffer& output) {
    const FrameDimensions inputDims = input.dimensions();
    if (inputDims.spectralSamples != this->dims_.spectralSamples || inputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "input frame dimensions do not match preallocated CUDA buffers: input=" +
            std::to_string(inputDims.spectralSamples) + "x" +
            std::to_string(inputDims.aLines) + ", buffers=" +
            std::to_string(this->dims_.spectralSamples) + "x" + std::to_string(this->dims_.aLines));
    }

    const FrameDimensions outputDims = output.dimensions();
    if (outputDims.spectralSamples != this->dims_.spectralSamples || outputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "output frame dimensions do not match preallocated CUDA buffers: output=" +
            std::to_string(outputDims.spectralSamples) + "x" +
            std::to_string(outputDims.aLines) + ", buffers=" +
            std::to_string(this->dims_.spectralSamples) + "x" + std::to_string(this->dims_.aLines));
    }

    // Each thread reads two neighbouring input samples, so resampling in
    // place would race against itself.
    const float* inputData = input.deviceData();
    float* outputData = output.deviceData();
    if (inputData == outputData) {
        throw ProcessingError(
            "k-linearization cannot run in place: input and output must be different buffers");
    }

    constexpr unsigned int kThreads = 256;
    const std::size_t blocks = (sampleCount_ + kThreads - 1) / kThreads;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("frame too large for one-thread-per-sample launch");
    }

    kLinearizeKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
        inputData, outputData,
        static_cast<const std::uint32_t*>(dLeftIndices_.get()),
        static_cast<const float*>(dWeights_.get()),
        sampleCount_, this->dims_.spectralSamples);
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

CudaKLinearizer::~CudaKLinearizer() = default;

} // namespace oct
