#pragma once

#include "oct/bitflow_geometry.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include "BFciLib.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace oct {

// One completed DMA frame.
//
// IMPORTANT: `frame` is a non-owning view into one of the circular BitFlow
// DMA buffers. BitFlow reuses that buffer once acquisition wraps around the
// ring, so the view must not be stored, queued, or read after the next
// nextFrame() call. Copy the data out first if it has to outlive the frame.
struct AcquiredFrame {
    std::uint32_t frameId = 0;
    CudaRawFrameView frame;
};

// Live acquisition from a BitFlow Axion frame grabber using the GPUDirect
// (GPUD) buffer path.
class BitFlowFrameSource {
private:
    FrameDimensions dims_;
    std::size_t bufferCount_;
    std::size_t frameBytes_;

    tCIp device_;
    bool buffersConfigured_;
    bool buffersMapped_;
    bool started_;

    // Original cudaHostAlloc pointers, kept for cudaFreeHost, and the
    // DMA-visible pointers handed to BitFlow. On Jetson these are the same
    // addresses, but both are tracked so cleanup never guesses.
    std::vector<void*> hostAllocations_;
    std::vector<tCIU8*> dmaBuffers_;

    void releaseEverything() noexcept;

public:
    BitFlowFrameSource(int deviceIndex, FrameDimensions dims, std::size_t bufferCount = 4);
    ~BitFlowFrameSource();
    BitFlowFrameSource(const BitFlowFrameSource&) = delete;
    BitFlowFrameSource& operator=(const BitFlowFrameSource&) = delete;
    BitFlowFrameSource(BitFlowFrameSource&&) = delete;
    BitFlowFrameSource& operator=(BitFlowFrameSource&&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }
    std::size_t bufferCount() const noexcept { return bufferCount_; }
    std::size_t frameBytes() const noexcept { return frameBytes_; }

    // Begins continuous acquisition. Safe to call once; throws if BitFlow
    // rejects the start.
    void start();

    // Stops acquisition. Safe to call when already stopped.
    void stop();

    // Blocks until a completed frame is available and returns a view of it.
    // Throws ProcessingError when acquisition was aborted or BitFlow reports
    // an unexpected error.
    AcquiredFrame nextFrame();
};

} // namespace oct
