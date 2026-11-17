#pragma once

// Galvo X/Y output from an NI-DAQmx device, for the Windows workstation.
// Compiled only when OCT_ENABLE_NIDAQMX=ON.

#include "oct/nidaqmx_scan_plan.hpp"
#include "oct/scan_waveform.hpp"

#include <cstddef>
#include <vector>

namespace oct {

// The same fields as MccScanStatus, so the session's diagnostics read either.
struct NiDaqmxScanStatus {
    bool running = false;
    // AO samples generated per channel since start.
    unsigned long long currentScanCount = 0;
    // The same, counted over both channels.
    unsigned long long currentTotalCount = 0;
    // Position in the interleaved one-volume buffer.
    long long currentIndex = 0;
};

class NiDaqmxScanController {
private:
    NiDaqmxScanConfig config_;
    NiDaqmxScanPlan plan_;

    void* aoTask_;
    void* gateTask_;
    bool aoStarted_;
    bool gateStarted_;

    void releaseEverything() noexcept;

    // Static (on-demand) output on both channels through a short-lived task,
    // so the clocked task never holds the channels while it is not running.
    void writeStatic(double xVolts, double yVolts);
    void rampXStatic(double startVolts, double endVolts);

public:
    // Validates everything (makeNiDaqmxScanPlan) before any DAQmx call, then
    // creates and verifies the AO and gate tasks without starting them or
    // writing any output.
    NiDaqmxScanController(const NiDaqmxScanConfig& config, const GalvoScanParameters& scan,
        const std::vector<double>& xWaveform, const std::vector<double>& yWaveform, double maximumClockRateHz);
    ~NiDaqmxScanController();
    NiDaqmxScanController(const NiDaqmxScanController&) = delete;
    NiDaqmxScanController& operator=(const NiDaqmxScanController&) = delete;
    NiDaqmxScanController(NiDaqmxScanController&&) = delete;
    NiDaqmxScanController& operator=(NiDaqmxScanController&&) = delete;

    std::size_t samplesPerVolume() const noexcept { return plan_.samplesPerVolume; }

    // Loads one volume into the regenerating AO buffer and starts the AO,
    // then the gate. Both wait for the start trigger. Assumes X already sits
    // at the first waveform sample; live acquisition calls startScanFromPark().
    void start();

    // Stops the gate, then the AO, and releases their reservation. Safe when
    // already stopped. Leaves the outputs where the scan left them.
    void stop();

    // Throws if the AO task has stopped with an error, for example an
    // underrun or a sample clock faster than the declared rate.
    NiDaqmxScanStatus status() const;

    // Normal startup, as MccScanController:
    //   X = 0 V, Y = 0 V
    //   smooth ramp of X: 0 V -> first waveform sample
    //   X written explicitly to the first waveform sample
    //   start the externally clocked scan
    void startScanFromPark();

    // Normal shutdown, after acquisition has stopped and the sample clock has
    // gone quiet:
    //   stop the scan
    //   X = 0 V, Y = 0 V, written directly
    void stopScanAndPark();
};

} // namespace oct
