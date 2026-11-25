#pragma once

// CUDA en face projection (see oct/en_face.hpp for the definition and the
// image layout).
//
// Per projected B-scan, one kernel launch: one block per active A-line sums
// |X|^2 over the depth bins [excluded, depthBins) of the FFT output, and
// thread 0 writes the mean into row `yStep` of a float accumulator
// (overwriting for the first repeat, adding for the others).
//
// When a volume completes, a second kernel divides by the repeat count,
// takes 10 log10, maps to 8 bits, and an asynchronous copy moves the finished
// image into pinned host memory. Nothing here synchronizes: every launch and
// the copy go on the default stream, so the pipeline's existing end-of-frame
// synchronization covers them.
//
// Memory, allocated once at construction and never resized:
//   accumulator   width * yStepsPerVolume floats       (device)
//   pixels        width * yStepsPerVolume bytes        (device)
//   host pixels   width * yStepsPerVolume bytes        (pinned host)
// No reconstructed volume is ever stored: each B-scan is reduced to one row
// as soon as its FFT is done.

#include "oct/cuda_helpers.hpp"
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/en_face.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>
#include <cstdint>

namespace oct {

class CudaEnFaceProjector {
private:
    FrameDimensions dims_;
    std::size_t depthBins_;
    std::size_t width_;
    std::size_t height_;
    std::size_t bScansPerYStep_;
    std::size_t pixelCount_;
    float magnitudeEpsilon_;
    float minDb_;
    float maxDb_;

    cuda_helpers::DeviceBuffer accumulator_;
    cuda_helpers::DeviceBuffer devicePixels_;
    cuda_helpers::PinnedHostBuffer hostPixels_;

public:
    // `dims` are the processing dimensions (spectral samples x active
    // A-lines). `magnitudeEpsilon` is the image former's magnitude floor; its
    // square floors the mean intensity before the logarithm.
    CudaEnFaceProjector(FrameDimensions dims, std::size_t yStepsPerVolume, std::size_t bScansPerYStep,
        float magnitudeEpsilon, float minDb = kEnFaceMinDb, float maxDb = kEnFaceMaxDb);
    ~CudaEnFaceProjector();
    CudaEnFaceProjector(const CudaEnFaceProjector&) = delete;
    CudaEnFaceProjector& operator=(const CudaEnFaceProjector&) = delete;
    CudaEnFaceProjector(CudaEnFaceProjector&&) = delete;
    CudaEnFaceProjector& operator=(CudaEnFaceProjector&&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }
    std::size_t depthBins() const noexcept { return depthBins_; }
    std::size_t width() const noexcept { return width_; }
    std::size_t height() const noexcept { return height_; }
    std::size_t bScansPerYStep() const noexcept { return bScansPerYStep_; }
    std::size_t pixelCount() const noexcept { return pixelCount_; }

    void validateStep(const EnFaceFrameStep& step) const;

    // Enqueues the row projection of one transformed B-scan. No
    // synchronization.
    void accumulate(const DeviceComplexFrameBuffer& fftOutput, const EnFaceFrameStep& step);

    // Enqueues the conversion of the accumulated volume and its copy into
    // hostPixels(). No synchronization: read hostPixels() only after the
    // caller has synchronized the device.
    void finalizeAndDownload();

    // pixels[yStep * width + aLine], valid after the synchronization that
    // follows finalizeAndDownload().
    const std::uint8_t* hostPixels() const noexcept {
        return static_cast<const std::uint8_t*>(hostPixels_.get());
    }
};

} // namespace oct
