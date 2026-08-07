#include "oct/real_to_complex.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>
#include <vector>

namespace oct {

namespace {

const char* const kContext = "CUDA real-to-complex conversion";

// Real-to-complex conversion and dispersion multiplication in one pass.
__global__ void realToComplexKernel(const float* realInput, const cufftComplex* correction, cufftComplex* complexOutput,
    std::size_t sampleCount, std::size_t spectralSamples) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        const std::size_t k = i % spectralSamples;
        const float value = realInput[i];
        const cufftComplex phasor = correction[k];

        complexOutput[i].x = value * phasor.x;
        complexOutput[i].y = value * phasor.y;
    }
}

FrameDimensions validateConverterDimensions(FrameDimensions dims) {
    // Throws FrameError when either dimension is zero or the product of the dimensions overflows.
    (void)dims.sampleCount();

    // The dispersion coordinate divides by spectralSamples - 1.
    if (dims.spectralSamples < 2) {
        throw ProcessingError("real-to-complex conversion needs at least 2 spectral samples, got " +
            std::to_string(dims.spectralSamples));
    }

    const std::size_t maximumComplexCount = std::numeric_limits<std::size_t>::max() / sizeof(cufftComplex);
    if (dims.spectralSamples > maximumComplexCount) {
        throw ProcessingError("dispersion correction byte count overflows: spectralSamples=" +
            std::to_string(dims.spectralSamples));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA real-to-complex conversion unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

CudaRealToComplexConverter::CudaRealToComplexConverter(FrameDimensions dims, DispersionCoefficients dispersion)
    : dims_(validateConverterDimensions(dims)),
    sampleCount_(this->dims_.sampleCount()),
    dCorrection_(kContext, this->dims_.spectralSamples * sizeof(cufftComplex)) {
    // The correction is generated on the host once here and uploaded once.
    // convert() never regenerates or re-uploads it.
    const std::vector<cufftComplex> correction = buildDispersionCorrection(this->dims_.spectralSamples, dispersion);

    if (correction.size() != this->dims_.spectralSamples) {
        throw ProcessingError("dispersion correction size does not match spectral samples: correction=" +
            std::to_string(correction.size()) + ", spectralSamples=" +
            std::to_string(this->dims_.spectralSamples));
    }

    const cudaError_t errorCode =
        cudaMemcpy(dCorrection_.get(), correction.data(), this->dims_.spectralSamples * sizeof(cufftComplex), cudaMemcpyHostToDevice);
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "upload dispersion correction", errorCode);
    }
}

CudaRealToComplexConverter::~CudaRealToComplexConverter() = default;

void CudaRealToComplexConverter::convert(const DeviceFrameBuffer& input, DeviceComplexFrameBuffer& output) {
    const FrameDimensions inputDims = input.dimensions();
    if (inputDims.spectralSamples != this->dims_.spectralSamples || inputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "input frame dimensions do not match the converter: input=" +
            std::to_string(inputDims.spectralSamples) + "x" +
            std::to_string(inputDims.aLines) + ", converter=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    const FrameDimensions outputDims = output.dimensions();
    if (outputDims.spectralSamples != this->dims_.spectralSamples || outputDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "output frame dimensions do not match the converter: output=" +
            std::to_string(outputDims.spectralSamples) + "x" +
            std::to_string(outputDims.aLines) + ", converter=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    if (output.complexSampleCount() != this->sampleCount_) {
        throw ProcessingError("output complex element count does not match the converter: output=" +
            std::to_string(output.complexSampleCount()) + ", converter=" +
            std::to_string(this->sampleCount_));
    }

    constexpr unsigned int kThreads = 256;
    const std::size_t blocks = (this->sampleCount_ + kThreads - 1) / kThreads;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("frame too large for one-thread-per-sample launch");
    }

    realToComplexKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
        input.deviceData(),
        static_cast<const cufftComplex*>(dCorrection_.get()),
        output.deviceData(),
        this->sampleCount_, this->dims_.spectralSamples);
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

} // namespace oct
