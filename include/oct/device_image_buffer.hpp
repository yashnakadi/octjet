#pragma once

#include "oct/cuda_helpers.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>

namespace oct {

// Device-resident float B-scan image buffer: the output of the image
// formation stage.
//
// The FFT produces spectralSamples depth bins per A-line. Because the signal
// entering the FFT is real valued, the two halves of each transform are
// mirror images of each other and carry no independent information, so only
// one half is kept: depthBins = spectralSamples / 2
//
// Layout:
// image[aLine * depthBins + depth]
// so the buffer holds aLines * depthBins floats. For spectralSamples = 2048
// and aLines = 1024 that is 1024 depth bins x 1024 A-lines = 1048576 floats
// (4 MiB).
//
// Only the depth dimension is reduced; the A-line count is unchanged.
//
// spectralSamples must be even so the transform splits into two equal
// halves. The device memory is allocated once at construction; there is no
// per-frame allocation.
class DeviceImageBuffer {
private:
    FrameDimensions dims_;
    std::size_t depthBins_;
    std::size_t imageSampleCount_;
    cuda_helpers::DeviceBuffer buffer_;

public:
    explicit DeviceImageBuffer(FrameDimensions dims);
    ~DeviceImageBuffer();
    DeviceImageBuffer(DeviceImageBuffer&&) = delete;
    DeviceImageBuffer& operator=(DeviceImageBuffer&&) = delete;
    DeviceImageBuffer(const DeviceImageBuffer&) = delete;
    DeviceImageBuffer& operator=(const DeviceImageBuffer&) = delete;

    // Dimensions of the source frame this image was formed from.
    FrameDimensions dimensions() const noexcept { return dims_; }
    std::size_t depthBins() const noexcept { return depthBins_; }
    std::size_t imageSampleCount() const noexcept { return imageSampleCount_; }

    // Raw device pointers for CUDA stages. These are not host pointers and
    // must not be dereferenced on the CPU.
    float* deviceData() { return static_cast<float*>(buffer_.get()); }
    const float* deviceData() const { return static_cast<const float*>(buffer_.get()); }

    // Copies the whole image back to the host. The host buffer must be
    // non-null and hold exactly imageSampleCount() floats. Provided so tests
    // can inspect the formed image.
    void download(float* output, std::size_t outputCount) const;
};

} // namespace oct
