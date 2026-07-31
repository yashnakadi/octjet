#pragma once

#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/cuda_helpers.hpp"

#include <cstddef>

namespace oct {

// Device-resident float frame buffer. Processing stages write their results
// here so intermediate data stays on the GPU between stages.
//
// The device memory is allocated once at construction for frames of exactly
// `dims`; there is no per-frame allocation. Construction throws
// ProcessingError when no usable CUDA device is present.
class DeviceFrameBuffer {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    cuda_helpers::DeviceBuffer buffer_;

public:
    explicit DeviceFrameBuffer(FrameDimensions dims);
    ~DeviceFrameBuffer();
    
    DeviceFrameBuffer(DeviceFrameBuffer&&) = delete;
    DeviceFrameBuffer& operator=(DeviceFrameBuffer&&) = delete;
    DeviceFrameBuffer(const DeviceFrameBuffer&) = delete;
    DeviceFrameBuffer& operator=(const DeviceFrameBuffer&) = delete;

    FrameDimensions dimensions() const noexcept { return this->dims_; }
    std::size_t sampleCount() const noexcept { return this->sampleCount_; }

    // Raw device pointer for CUDA processing stages. This is not a host
    // pointer and must not be dereferenced on the CPU.
    float* deviceData() { return static_cast<float*>(buffer_.get()); }
    const float* deviceData() const { return static_cast<const float*>(buffer_.get()); }

    // Host <-> device copies. The host buffer must be non-null and hold
    // exactly sampleCount() floats.
    void upload(const float* input, std::size_t inputCount);
    void download(float* output, std::size_t outputCount) const;
};

} // namespace oct
