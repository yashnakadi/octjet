#include "oct/oct_pipeline.hpp"

#include "cuda_helpers.cuh"

#include <chrono>
#include <cstdio>
#include <string>

namespace oct {

namespace {

    const char* const kContext = "CUDA oct-pipeline";
    constexpr std::size_t kWarmUpFrames = 20;

} // namespace

CudaOctPipeline::CudaOctPipeline(FrameDimensions dims, const InterpolationMap& interpolationMap,
    const SpectralWindow& window, DispersionCoefficients dispersion, float magnitudeEpsilon)
    : dims_(dims),
    depthBins_(0),
    imageSampleCount_(0),
    backgroundSubtractor_(dims),
    kLinearizer_(dims, interpolationMap),
    spectralWindower_(dims, window),
    realToComplex_(dims, dispersion),
    fft_(dims),
    imageFormer_(dims, magnitudeEpsilon),
    realBufferA_(dims),
    realBufferB_(dims),
    complexBuffer_(dims),
    imageBuffer_(dims),
    previewConverter_(dims) {
    // The image buffer validated that spectralSamples is even and computed
    // the depth geometry, so reuse its values.
    this->depthBins_ = imageBuffer_.depthBins();
    this->imageSampleCount_ = imageBuffer_.imageSampleCount();
}

CudaOctPipeline::~CudaOctPipeline() = default;

void CudaOctPipeline::processToDevice(const CudaRawFrameView& frame, bool generatePreview) {
    const FrameDimensions frameDims = frame.dimensions();
    if (frameDims.spectralSamples != this->dims_.spectralSamples || frameDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "raw frame dimensions do not match the pipeline: frame=" +
            std::to_string(frameDims.spectralSamples) + "x" +
            std::to_string(frameDims.aLines) + ", pipeline=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    try {
        backgroundSubtractor_.subtract(frame, realBufferA_);
        kLinearizer_.linearize(realBufferA_, realBufferB_);
        spectralWindower_.apply(realBufferB_);
        realToComplex_.convert(realBufferB_, complexBuffer_);
        fft_.execute(complexBuffer_);
        imageFormer_.formImage(complexBuffer_, imageBuffer_);

        if (generatePreview) {
            previewConverter_.convert(imageBuffer_);
        }
    } catch (...) {
        (void)cudaDeviceSynchronize();
        throw;
    }

    const cudaError_t errorCode = cudaDeviceSynchronize();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "oct-pipeline execution", errorCode);
    }
}

void CudaOctPipeline::warmUp() {
    const std::size_t frameBytes = this->dims_.byteCount();
    cuda_helpers::DeviceBuffer dummyFrame(kContext, frameBytes);
    const cudaError_t memsetError = cudaMemset(dummyFrame.get(), 0, frameBytes);
    if (memsetError != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "clear the warm-up frame", memsetError);
    }

    const CudaRawFrameView warmUpFrame(static_cast<const std::uint16_t*>(dummyFrame.get()), this->dims_);
    for (std::size_t i = 0; i < kWarmUpFrames; i++) {
        const auto startTime = std::chrono::steady_clock::now();
        processToDevice(warmUpFrame);
        const auto endTime = std::chrono::steady_clock::now();

        std::printf("warm-up frame %zu processed in %.2f ms\n", i + 1,
            std::chrono::duration<double, std::milli>(endTime - startTime).count());
    }

    const auto previewStart = std::chrono::steady_clock::now();
    previewConverter_.convert(imageBuffer_);
    const auto previewEnd = std::chrono::steady_clock::now();

    std::printf("warm-up preview conversion in %.2f ms\n",
        std::chrono::duration<double, std::milli>(previewEnd - previewStart).count());
}

void CudaOctPipeline::downloadPreview(std::uint8_t* output, std::size_t outputCount) const {
    previewConverter_.download(output, outputCount);
}

void CudaOctPipeline::process(CudaRawFrameView frame, float* hostImage, std::size_t hostImageCount) {
    // Validate the host destination before spending any GPU work on it.
    if (hostImage == nullptr) {
        throw ProcessingError("host image buffer must not be null");
    }
    if (hostImageCount != this->imageSampleCount_) {
        throw ProcessingError("host image buffer size does not match the pipeline: expected " +
            std::to_string(this->imageSampleCount_) + " floats, got " + std::to_string(hostImageCount));
    }

    processToDevice(frame);

    // Only the final image crosses back to the host.
    imageBuffer_.download(hostImage, hostImageCount);
}

} // namespace oct
