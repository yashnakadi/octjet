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

namespace {

void recordEvent(const cuda_helpers::CudaEvent& event, const char* what) {
    const cudaError_t errorCode = cudaEventRecord(event.get());
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, what, errorCode);
    }
}

double elapsedMs(const cuda_helpers::CudaEvent& from, const cuda_helpers::CudaEvent& to, const char* what) {
    float milliseconds = 0.0f;
    const cudaError_t errorCode = cudaEventElapsedTime(&milliseconds, from.get(), to.get());
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, what, errorCode);
    }

    return static_cast<double>(milliseconds);
}

} // namespace

CudaOctPipeline::CudaOctPipeline(FrameDimensions dims, const InterpolationMap& interpolationMap,
    const SpectralWindow& window, DispersionCoefficients dispersion, float magnitudeEpsilon)
    : dims_(dims),
    depthBins_(0),
    imageSampleCount_(0),
    backgroundSubtractor_(dims),
    spectralPreprocessor_(dims, interpolationMap, window, dispersion),
    frameStartEvent_(kContext),
    afterBackgroundEvent_(kContext),
    afterPreprocessingEvent_(kContext),
    afterFftEvent_(kContext),
    afterImageEvent_(kContext),
    afterPreviewEvent_(kContext),
    afterEnFaceEvent_(kContext),
    fft_(dims),
    imageFormer_(dims, magnitudeEpsilon),
    realBufferA_(dims),
    complexBuffer_(dims),
    imageBuffer_(dims),
    previewConverter_(dims),
    magnitudeEpsilon_(magnitudeEpsilon),
    enFaceProjector_() {
    // The image buffer validated that spectralSamples is even and computed
    // the depth geometry, so reuse its values.
    this->depthBins_ = imageBuffer_.depthBins();
    this->imageSampleCount_ = imageBuffer_.imageSampleCount();
}

CudaOctPipeline::~CudaOctPipeline() = default;

void CudaOctPipeline::enableEnFaceProjection(std::size_t yStepsPerVolume, std::size_t bScansPerYStep) {
    if (enFaceProjector_) {
        throw ProcessingError("en face projection is already enabled for this pipeline");
    }

    enFaceProjector_.reset(new CudaEnFaceProjector(this->dims_, yStepsPerVolume, bScansPerYStep,
        this->magnitudeEpsilon_));
}

void CudaOctPipeline::processToDevice(const CudaRawFrameView& frame, bool generatePreview,
    const EnFaceFrameStep& enFace) {
    const FrameDimensions frameDims = frame.dimensions();
    if (frameDims.spectralSamples != this->dims_.spectralSamples || frameDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "raw frame dimensions do not match the pipeline: frame=" +
            std::to_string(frameDims.spectralSamples) + "x" +
            std::to_string(frameDims.aLines) + ", pipeline=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    if (enFace.project) {
        if (!enFaceProjector_) {
            throw ProcessingError("an en face step was requested but en face projection is not enabled");
        }
        enFaceProjector_->validateStep(enFace);
    }

    try {
        recordEvent(frameStartEvent_, "record frame start");

        backgroundSubtractor_.subtract(frame, realBufferA_);
        recordEvent(afterBackgroundEvent_, "record after background subtraction");

        spectralPreprocessor_.process(realBufferA_, complexBuffer_);
        recordEvent(afterPreprocessingEvent_, "record after spectral preprocessing");

        fft_.execute(complexBuffer_);
        recordEvent(afterFftEvent_, "record after FFT");

        imageFormer_.formImage(complexBuffer_, imageBuffer_);
        recordEvent(afterImageEvent_, "record after image formation");

        if (generatePreview) {
            previewConverter_.convert(imageBuffer_);
            recordEvent(afterPreviewEvent_, "record after preview conversion");
        }

        if (enFace.project) {
            enFaceProjector_->accumulate(complexBuffer_, enFace);
            if (enFace.completesVolume) {
                enFaceProjector_->finalizeAndDownload();
            }
            recordEvent(afterEnFaceEvent_, "record after en face projection");
        }
    } catch (...) {
        (void)cudaDeviceSynchronize();
        throw;
    }

    const cudaError_t errorCode = cudaDeviceSynchronize();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "oct-pipeline execution", errorCode);
    }

    // Only when the frame is completed successfully it is safe to read the intervals.
    OctPipelineTiming timing;
    timing.backgroundMs = elapsedMs(frameStartEvent_, afterBackgroundEvent_, "background subtraction");
    timing.spectralPreprocessingMs = elapsedMs(afterBackgroundEvent_, afterPreprocessingEvent_, "spectral preprocessing");
    timing.fftMs = elapsedMs(afterPreprocessingEvent_, afterFftEvent_, "FFT");
    timing.imageFormationMs = elapsedMs(afterFftEvent_, afterImageEvent_, "image formation");

    if (generatePreview) {
        timing.previewGenerated = true;
        timing.previewConversionMs =
            elapsedMs(afterImageEvent_, afterPreviewEvent_, "preview conversion");
    }

    if (enFace.project) {
        timing.enFaceProjected = true;
        timing.enFaceCompletedVolume = enFace.completesVolume;
        const cuda_helpers::CudaEvent& enFaceStart = generatePreview ? afterPreviewEvent_ : afterImageEvent_;
        timing.enFaceMs = elapsedMs(enFaceStart, afterEnFaceEvent_, "en face projection");
    }

    lastTiming_ = timing;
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

    if (enFaceProjector_) {
        // Loads both en face kernels before the live loop. The accumulator
        // contents left behind are never shown: assembly starts at a volume
        // boundary, where every row is overwritten by its first repeat.
        EnFaceFrameStep step;
        step.project = true;
        step.firstRepeat = true;
        step.completesVolume = true;
        step.excludedDepthSamples = 0;

        const auto enFaceStart = std::chrono::steady_clock::now();
        processToDevice(warmUpFrame, false, step);
        const auto enFaceEnd = std::chrono::steady_clock::now();

        std::printf("warm-up en face projection in %.2f ms\n",
            std::chrono::duration<double, std::milli>(enFaceEnd - enFaceStart).count());
    }
}

bool CudaOctPipeline::setDispersion(const DispersionCoefficients& dispersion) {
    return spectralPreprocessor_.setDispersion(dispersion);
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
