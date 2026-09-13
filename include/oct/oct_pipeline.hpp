#pragma once

#include "oct/background_subtraction.hpp"
#include "oct/batched_fft.hpp"
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/device_image_buffer.hpp"
#include "oct/dispersion.hpp"
#include "oct/image_formation.hpp"
#include "oct/k_linearization.hpp"
#include "oct/oct_preview.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/real_to_complex.hpp"
#include "oct/spectral_window.hpp"
#include "oct/cuda_helpers.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace oct {

// Processing order:
//   raw uint16 frame
//     -> mean-spectrum (DC) subtraction writes real buffer A
//     -> k-linearization               reads A, writes real buffer B
//     -> spectral windowing            modifies B in place
//     -> real-to-complex + dispersion  reads B, writes the complex buffer
//     -> batched in-place C2C FFT      transforms the complex buffer
//     -> magnitude + half-depth + log  reads the complex buffer, writes image
//
// The pipeline directly owns every long-lived object: the six
// processing stages and all four device buffers. Everything is created once
// during construction:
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
class CudaOctPipeline {
private:
    FrameDimensions dims_;
    std::size_t depthBins_;
    std::size_t imageSampleCount_;

    CudaMeanSpectrumSubtractor backgroundSubtractor_;
    CudaKLinearizer kLinearizer_;
    CudaSpectralWindower spectralWindower_;
    CudaRealToComplexConverter realToComplex_;
    CudaBatchedComplexFft fft_;
    CudaImageFormer imageFormer_;

    // Reusable device buffers, allocated once.
    DeviceFrameBuffer realBufferA_;
    DeviceFrameBuffer realBufferB_;
    DeviceComplexFrameBuffer complexBuffer_;
    DeviceImageBuffer imageBuffer_;
    CudaPreviewConverter previewConverter_;

public:
    CudaOctPipeline(FrameDimensions dims,
                    const InterpolationMap& interpolationMap,
                    const SpectralWindow& window,
                    DispersionCoefficients dispersion,
                    float magnitudeEpsilon = kDefaultMagnitudeEpsilon);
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
    // Everything stays on the GPU: this never transfers to the host.
    void processToDevice(const CudaRawFrameView& frame, bool generatePreview = false);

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
