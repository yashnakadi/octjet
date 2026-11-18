#pragma once

#include "oct/bitflow_geometry.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include "BFciLib.h"

#include <chrono>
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

    // First host observation that BitFlow has completed this DMA frame. The
    // blocking wait for the camera ends before this timestamp, so the service
    // latency never includes time spent waiting for the next frame. A frame
    // already queued when the worker asks is timestamped then, not at DMA
    // completion, so time it spent queued is not included.
    std::chrono::steady_clock::time_point frameReadyAt;

    // From frameReadyAt until the CUDA-readable zero-copy view is ready. There
    // is no host-to-device upload on the Jetson; uploadMs is therefore zero by
    // construction and should be reported as not applicable (zero-copy).
    double stagingMs = 0.0;
    double uploadMs = 0.0;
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

    // True once the Timing Sequencer has been programmed and CC2 routed to
    // CT0, so cleanup knows whether the line clock needs disabling.
    bool lineClockConfigured_;

    void releaseEverything() noexcept;

    // Programs the Axion Timing Sequencer so the camera-derived line clock
    // stays gated LOW until one acquisition frame has completed, then emits
    // one 1 us pulse per LVAL. See the .cpp for the state machine.
    void configureSynchronizedLineClock();

    // Aborts the sequencer and forces CC2 (pin 50) LOW. Never throws.
    void stopSynchronizedLineClock() noexcept;

public:
    BitFlowFrameSource(int deviceIndex, FrameDimensions dims, std::size_t bufferCount = 16);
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

    // Stops acquisition and forces the line clock (pin 50) LOW first, so a
    // downstream MCC AO stream can be torn down safely afterwards. Safe to
    // call when already stopped.
    void stop();

    // Blocks until a completed frame is available and returns a view of it.
    // Throws ProcessingError when acquisition was aborted or BitFlow reports
    // an unexpected error.
    AcquiredFrame nextFrame();
};

} // namespace oct
