#pragma once

#include "oct/cuda_helpers.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cufft.h>

#include <cstddef>

namespace oct {

// Device-resident full-length complex frame buffer, used at the FFT boundary
// of the pipeline.
//
// Layout mirrors the packed real buffers exactly:
//   complexData[aLine * spectralSamples + k]
// so the buffer holds spectralSamples * aLines cufftComplex values — for
// example 2048 x 1024 = 2097152 cufftComplex (16 MiB) for a full frame.
//
// This is deliberately NOT the spectralSamples / 2 + 1 real-to-complex
// layout. A full-length complex buffer is used because the transform is
// C2C, every A-line keeps all spectralSamples bins, and a later dispersion
// compensation stage needs to write a complex phase correction into these
// same elements without changing the buffer or the FFT plan.
//
// The device memory is allocated once at construction for frames of exactly
// `dims`; there is no per-frame allocation. The class directly owns its
// device allocation (no PImpl) and is intentionally non-copyable and
// non-movable. Construction throws ProcessingError when no usable CUDA
// device is present.
class DeviceComplexFrameBuffer {
private:
    FrameDimensions dims_;
    std::size_t complexSampleCount_;
    cuda_helpers::DeviceBuffer buffer_;

public:
    explicit DeviceComplexFrameBuffer(FrameDimensions dims);
    ~DeviceComplexFrameBuffer();
    DeviceComplexFrameBuffer(DeviceComplexFrameBuffer&&) = delete;
    DeviceComplexFrameBuffer& operator=(DeviceComplexFrameBuffer&&) = delete;
    DeviceComplexFrameBuffer(const DeviceComplexFrameBuffer&) = delete;
    DeviceComplexFrameBuffer& operator=(const DeviceComplexFrameBuffer&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }
    std::size_t complexSampleCount() const noexcept { return complexSampleCount_; }

    // Raw device pointers for CUDA and cuFFT stages. These are not host
    // pointers and must not be dereferenced on the CPU.
    cufftComplex* deviceData() { return static_cast<cufftComplex*>(buffer_.get()); }
    const cufftComplex* deviceData() const {
        return static_cast<const cufftComplex*>(buffer_.get());
    }

    // Copies host data into the buffer. The host buffer must be non-null and
    // hold exactly complexSampleCount() elements. The production pipeline
    // fills this buffer with the real-to-complex conversion stage; this entry
    // point exists so tests can supply known complex values directly.
    void upload(const cufftComplex* input, std::size_t inputCount);

    // Copies the whole buffer back to the host. The host buffer must be
    // non-null and hold exactly complexSampleCount() elements. Provided so
    // tests can inspect the transformed data.
    void download(cufftComplex* output, std::size_t outputCount) const;
};

} // namespace oct
