#pragma once

// Compiled only when OCT_ENABLE_MCC=ON.

#include "oct/processing_error.hpp"
#include "oct/scan_waveform.hpp"

#include <uldaq.h>

#include <chrono>
#include <cstddef>
#include <vector>

namespace oct {

struct MccScanStatus {
    bool running = false;
    unsigned long long currentScanCount = 0;
    unsigned long long currentTotalCount = 0;
    long long currentIndex = 0;
};

// Drives the galvo X/Y analog outputs from an MCC USB-2627.
//
// The scan is externally clocked: one AO update per camera A-line, sourced
// from the Axion line clock on XDPCR. The controller never times individual
// A-lines in software; it only loads the waveform and starts the stream.
//
// AO channel 0 carries X and channel 1 carries Y.
class MccScanController {
private:
    // Samples in one repetition of the AO waveform.
    std::size_t samplesPerVolume_;
    std::size_t bufferedFrames_;
    std::vector<double> buffer_;
    double xScanStartVolts_;

    DaqDeviceHandle device_;
    bool connected_;
    bool running_;

    void releaseEverything() noexcept;

    void writeAnalogOutput(int channel, double volts);

    void rampAnalogOutput(int channel, double startVolts, double endVolts, std::size_t steps,
        std::chrono::milliseconds duration);

public:
    MccScanController(std::size_t samplesPerVolume, const std::vector<double>& xWaveform, const std::vector<double>& yWaveform,
        std::size_t bufferedFrames = 10);
    ~MccScanController();
    MccScanController(const MccScanController&) = delete;
    MccScanController& operator=(const MccScanController&) = delete;
    MccScanController(MccScanController&&) = delete;
    MccScanController& operator=(MccScanController&&) = delete;

    std::size_t samplesPerVolume() const noexcept { return samplesPerVolume_; }
    std::size_t bufferedFrames() const noexcept { return bufferedFrames_; }
    std::size_t scanCount() const noexcept { return samplesPerVolume_ * bufferedFrames_; }

    // Starts the continuous, externally clocked AO scan. The device then
    // waits at waveform sample 0 until XDPCR is clocked.
    // This is the bare scan primitive: it assumes X already sits at the first
    // waveform sample. Live acquisition should call startScanFromPark().
    void start();

    // Stops the scan. Safe when already stopped. Leaves the outputs wherever
    // the scan left them, so live acquisition should call stopScanAndPark().
    void stop();

    MccScanStatus status() const;

    // Normal startup:
    //   AOUT0 = 0 V, AOUT1 = 0 V
    //   smooth ramp AOUT0: 0 V -> xWaveform.front()
    //   AOUT0 written explicitly to xWaveform.front()
    //   start the externally clocked scan
    void startScanFromPark();

    // Normal shutdown, to be called only after acquisition has stopped and
    // XDPCR has gone quiet:
    //   stop the scan
    //   AOUT0 = 0 V, AOUT1 = 0 V, written directly
    void stopScanAndPark();
};

} // namespace oct
