#pragma once

// Compiled only when OCT_ENABLE_MCC=ON.

#include "oct/processing_error.hpp"
#include "oct/scan_waveform.hpp"

#include <uldaq.h>

#include <cstddef>
#include <vector>

namespace oct {

// Drives the galvo X/Y analog outputs from an MCC USB-2627.
//
// The scan is externally clocked: one AO update per camera A-line, sourced
// from the Axion line clock on XDPCR. The controller never times individual
// A-lines in software; it only loads the waveform and starts the stream.
//
// AO channel 0 carries X and channel 1 carries Y.
class MccScanController {
private:
    std::size_t aLinesPerFrame_;
    std::size_t bufferedFrames_;
    std::vector<double> buffer_;

    DaqDeviceHandle device_;
    bool connected_;
    bool running_;

    void releaseEverything() noexcept;

public:
    // Validates the waveforms, builds the frame-periodic host buffer, then opens and connects the device.
    MccScanController(std::size_t aLinesPerFrame, const std::vector<double>& xWaveform, const std::vector<double>& yWaveform,
        std::size_t bufferedFrames = 10);
    ~MccScanController();
    MccScanController(const MccScanController&) = delete;
    MccScanController& operator=(const MccScanController&) = delete;
    MccScanController(MccScanController&&) = delete;
    MccScanController& operator=(MccScanController&&) = delete;

    std::size_t aLinesPerFrame() const noexcept { return aLinesPerFrame_; }
    std::size_t bufferedFrames() const noexcept { return bufferedFrames_; }
    std::size_t scanCount() const noexcept { return aLinesPerFrame_ * bufferedFrames_; }

    // Starts the continuous, externally clocked AO scan. The device then
    // waits at waveform sample 0 until XDPCR is clocked.
    void start();

    // Stops the scan. Safe when already stopped.
    void stop();
};

} // namespace oct
