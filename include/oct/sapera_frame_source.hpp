#pragma once

// Live acquisition from a Teledyne DALSA Xtium2-CL MX4 through Sapera LT, for
// the Windows workstation. Compiled only when OCT_ENABLE_SAPERA=ON.
//
// No Sapera header is included here; the SDK stays inside
// sapera_frame_source.cpp, so the session and the frontends need no Sapera
// include path.

#include "oct/raw_frame.hpp"
#include "oct/sapera_geometry.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace oct {

// One completed frame.
//
// `frame` is a copy of the frame on the GPU, for the CUDA pipeline: a discrete
// GPU cannot read the grabber's host buffer the way the Jetson's integrated
// GPU reads the BitFlow buffer. `hostSamples` points at the same frame in the
// Sapera buffer the engine currently holds, for host-side reads such as raw
// capture.
//
// IMPORTANT: both stay valid only until the next nextFrame() or stop(). The
// held Sapera buffer is handed back to Sapera on the next nextFrame(), and
// the device copy is overwritten by it.
struct SaperaAcquiredFrame {
    std::uint32_t frameId = 0;
    CudaRawFrameView frame;
    const std::uint16_t* hostSamples = nullptr;

    // Copied from the Sapera completion callback. Staging covers callback to
    // GPU-input readiness; upload covers the host staging copy (when needed)
    // plus the synchronous host-to-device cudaMemcpy.
    std::chrono::steady_clock::time_point frameReadyAt;
    double stagingMs = 0.0;
    double uploadMs = 0.0;
};

class SaperaFrameSource {
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    // Opens the acquisition from the .ccf, sets the crop to `dims`, programs
    // the internal line-trigger frequency to `lineTriggerRateHz` (the
    // session's A-line rate, in Hz), checks that the frames are Mono16 with a
    // 10-bit pixel depth, creates the buffer ring and the device frame, and
    // leaves the strobe (the NI sample clock) off. The rate is validated
    // (saperaLineTriggerFrequencyHz) before any hardware is opened. Throws
    // before anything is started if any of that fails.
    SaperaFrameSource(const SaperaSourceConfig& config, FrameDimensions dims, double lineTriggerRateHz);
    ~SaperaFrameSource();
    SaperaFrameSource(const SaperaFrameSource&) = delete;
    SaperaFrameSource& operator=(const SaperaFrameSource&) = delete;
    SaperaFrameSource(SaperaFrameSource&&) = delete;
    SaperaFrameSource& operator=(SaperaFrameSource&&) = delete;

    FrameDimensions dimensions() const noexcept;
    std::size_t bufferCount() const noexcept;
    std::size_t frameBytes() const noexcept;

    // The internal line-trigger frequency that was programmed, in whole Hz,
    // and what Sapera reported when it was read back. A read-back confirms
    // the board's setting, not the frequency measured on the NI input.
    std::int32_t lineTriggerRequestedHz() const noexcept;
    bool lineTriggerReadBackAvailable() const noexcept;
    std::int32_t lineTriggerReadBackHz() const noexcept;

    // Starts the transfer, then enables the strobe, whose first edge starts
    // the already-armed NI AO and gate tasks.
    void start();

    // Disables the strobe first, so the NI sample clock goes quiet before the
    // DAQ tasks are stopped, then stops the transfer. Safe to call when
    // already stopped.
    void stop();

    // Gives back the previously delivered buffer, waits for the next frame,
    // checks its samples are 10-bit LSB-aligned, and uploads it to the GPU.
    // Throws on a timeout, an ownership violation, or out-of-range samples.
    SaperaAcquiredFrame nextFrame();
};

} // namespace oct
