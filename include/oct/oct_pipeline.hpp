#pragma once

#include "oct/background_subtraction.hpp"
#include "oct/batched_fft.hpp"
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/device_image_buffer.hpp"
#include "oct/dispersion.hpp"
#include "oct/en_face.hpp"
#include "oct/en_face_projection.hpp"
#include "oct/image_formation.hpp"
#include "oct/k_linearization.hpp"
#include "oct/oct_preview.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/real_to_complex.hpp"
#include "oct/spectral_preprocessing.hpp"
#include "oct/spectral_window.hpp"
#include "oct/cuda_helpers.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace oct {

// Processing order:
//   raw uint16 frame
//     -> mean-spectrum (DC) subtraction writes real buffer A
//     -> fused spectral preprocessing   reads A, writes the complex buffer: k-linearization, 
//                                       spectral window, dispersion/real-to-complex
//     -> batched in-place C2C FFT       transforms the complex buffer
//     -> magnitude + half-depth + log   reads the complex buffer, writes image
//
// Everything is created once during construction:
//   - all GPU buffers are allocated once
//   - the cuFFT plan is created once, inside CudaBatchedComplexFft
//   - the spectral window, interpolation map, and dispersion correction are
//     uploaded to the device once by their owning stages
// Per-frame processing therefore allocates nothing, it uploads only the raw
// frame and, in process(), downloads only the final image. No intermediate
// buffer is ever copied back to the host.
//
// Output layout: image[aLine * depthBins + depth] with
// depthBins = spectralSamples / 2. The values are logarithmic dB floats, not
// display-ready pixels.
// GPU execution time of one processed frame, measured with CUDA events.
//
// These are device times for the stages themselves. They are deliberately not
// comparable to the session's CPU-observed processing time, which also
// includes launch and API overhead and the end-of-frame synchronization.
//
// The preview conversion is kept separate because it only runs on selected
// frames, and the preview device-to-host download is not included here: that
// is measured by the session, outside the pipeline.
struct OctPipelineTiming {
    double backgroundMs = 0.0;
    double spectralPreprocessingMs = 0.0;
    double fftMs = 0.0;
    double imageFormationMs = 0.0;

    bool previewGenerated = false;
    double previewConversionMs = 0.0;

    // The optional en face stage.
    bool enFaceProjected = false;
    bool enFaceCompletedVolume = false;
    double enFaceMs = 0.0;

    // The four always-run stages, excluding preview conversion.
    double pipelineMs() const noexcept {
        return backgroundMs + spectralPreprocessingMs + fftMs + imageFormationMs;
    }
};

class CudaOctPipeline {
private:
    FrameDimensions dims_;
    std::size_t depthBins_;
    std::size_t imageSampleCount_;

    CudaMeanSpectrumSubtractor backgroundSubtractor_;
    CudaSpectralPreprocessor spectralPreprocessor_;

    // Created once and re-recorded every frame, never per-frame allocated.
    cuda_helpers::CudaEvent frameStartEvent_;
    cuda_helpers::CudaEvent afterBackgroundEvent_;
    cuda_helpers::CudaEvent afterPreprocessingEvent_;
    cuda_helpers::CudaEvent afterFftEvent_;
    cuda_helpers::CudaEvent afterImageEvent_;
    cuda_helpers::CudaEvent afterPreviewEvent_;
    cuda_helpers::CudaEvent afterEnFaceEvent_;

    // Published only after the frame's synchronization has succeeded.
    OctPipelineTiming lastTiming_;
    CudaBatchedComplexFft fft_;
    CudaImageFormer imageFormer_;

    // Reusable device buffers, allocated once.
    DeviceFrameBuffer realBufferA_;
    DeviceComplexFrameBuffer complexBuffer_;
    DeviceImageBuffer imageBuffer_;
    CudaPreviewConverter previewConverter_;

    // The image former's floor, reused by the en face logarithm.
    float magnitudeEpsilon_;

    // Created by enableEnFaceProjection(), only for runs that display images.
    std::unique_ptr<CudaEnFaceProjector> enFaceProjector_;

public:
    CudaOctPipeline(FrameDimensions dims, const InterpolationMap& interpolationMap, const SpectralWindow& window,
        DispersionCoefficients dispersion, float magnitudeEpsilon = kDefaultMagnitudeEpsilon);
    ~CudaOctPipeline();
    CudaOctPipeline(CudaOctPipeline&&) = delete;
    CudaOctPipeline& operator=(CudaOctPipeline&&) = delete;
    CudaOctPipeline(const CudaOctPipeline&) = delete;
    CudaOctPipeline& operator=(const CudaOctPipeline&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }
    std::size_t depthBins() const noexcept { return depthBins_; }
    std::size_t imageSampleCount() const noexcept { return imageSampleCount_; }

    // The formed B-scan after the most recent processToDevice() or
    // process() call. Stays resident on the GPU.
    const DeviceImageBuffer& imageBuffer() const noexcept { return imageBuffer_; }

    // Runs the whole pipeline and leaves the result in imageBuffer().
    // The frame dimensions must match the ones given at construction.
    // Everything stays on the GPU: this never transfers to the host, except
    // the finished en face image of a step that completes a volume, which is
    // copied into enFaceHostPixels() before this returns.
    void processToDevice(const CudaRawFrameView& frame, bool generatePreview = false,
        const EnFaceFrameStep& enFace = EnFaceFrameStep());

    // Allocates the en face stage for this volume geometry: the image is
    // activeLines wide and yStepsPerVolume high.
    void enableEnFaceProjection(std::size_t yStepsPerVolume, std::size_t bScansPerYStep);
    bool enFaceProjectionEnabled() const noexcept { return enFaceProjector_ != nullptr; }
    std::size_t enFaceWidth() const noexcept { return enFaceProjector_ ? enFaceProjector_->width() : 0; }
    std::size_t enFaceHeight() const noexcept { return enFaceProjector_ ? enFaceProjector_->height() : 0; }

    // The en face image of the most recent processToDevice() whose step
    // completed a volume. Pinned host memory owned by the pipeline;
    // overwritten by the next completed volume. Null when not enabled.
    const std::uint8_t* enFaceHostPixels() const noexcept {
        return enFaceProjector_ ? enFaceProjector_->hostPixels() : nullptr;
    }

    // GPU stage times for the most recent successful processToDevice().
    const OctPipelineTiming& lastTiming() const noexcept { return lastTiming_; }

    const DispersionCoefficients& dispersion() const noexcept {
        return spectralPreprocessor_.dispersion();
    }

    bool setDispersion(const DispersionCoefficients& dispersion);

    // Runs processToDevice() k times on a zero-filled frame
    void warmUp();

    // Runs the whole pipeline and copies only the final image to the host.
    // hostImageCount must equal aLines * (spectralSamples / 2).
    void process(CudaRawFrameView frame, float* hostImage, std::size_t hostImageCount);

    std::size_t previewWidth() const noexcept { return previewConverter_.previewWidth(); }
    std::size_t previewHeight() const noexcept { return previewConverter_.previewHeight(); }
    std::size_t previewSampleCount() const noexcept { return previewConverter_.previewSampleCount(); }

    // Copies the most recently converted GPU preview to the host.
    void downloadPreview(std::uint8_t* output, std::size_t outputCount) const;
};

} // namespace oct
