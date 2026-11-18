#pragma once

// The vendor-free half of the Windows NI-DAQmx galvo output: configuration
// checks and the scan plan the controller hands to DAQmx. No NI header is
// included, so this builds and is tested on every platform; the DAQmx calls
// live in nidaqmx_scan_controller.cpp.

#include "oct/processing_error.hpp"
#include "oct/scan_waveform.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace oct {

// Device, channel, and terminal names exactly as NI-DAQmx spells them. None is
// assumed: the workstation configuration file supplies every one.
struct NiDaqmxScanConfig {
    // Analog output channels, for example "Dev1/ao0" and "Dev1/ao1".
    std::string aoXChannel;
    std::string aoYChannel;

    // The output range declared to DAQmx for both channels. The waveform must
    // also stay inside the engine's tested galvo limits, which are narrower.
    double aoMinVolts = 0.0;
    double aoMaxVolts = 0.0;

    // Terminal carrying the camera line clock: one AO update per A-line.
    std::string sampleClockSource;

    // Terminal whose first rising edge starts the AO and the gate counter
    // together.
    std::string startTriggerSource;

    // Counter that generates the frame-grabber gate, and the terminal that
    // clocks it, for example "/Dev1/ctr0" and "/Dev1/ao/SampleClock".
    std::string counterChannel;
    std::string counterSource;

    // Ticks the gate waits after the start trigger before its first pulse.
    std::uint32_t counterInitialDelayTicks = 0;
};

void validateNiDaqmxScanConfig(const NiDaqmxScanConfig& config);

// Shortest high or low gate phase the controller asks the counter for. A
// conservative minimum for NI counter pulse generation; the device may
// accept less, but the engine's flyback is far longer in practice.
constexpr std::uint32_t kNiDaqmxMinimumPulseTicks = 2;

// Everything the controller needs, worked out and validated before any DAQmx
// call.
struct NiDaqmxScanPlan {
    // One volume: the AO buffer DAQmx regenerates continuously.
    std::size_t samplesPerVolume = 0;

    // samplesPerVolume (X, Y) pairs, X first, built by the engine's
    // buildInterleavedScanBuffer() for DAQmx_Val_GroupByScanNumber.
    std::vector<double> interleaved;

    // Waveform sample 0. X is ramped here from park before the scan starts.
    double xStartVolts = 0.0;

    // Gate high: the lead-in and active lines the frame grabber acquires.
    // Gate low: the flyback lines it skips. high + low = one B-scan cycle.
    std::uint32_t gateHighTicks = 0;
    std::uint32_t gateLowTicks = 0;
    std::uint32_t gateInitialDelayTicks = 0;

    // Fastest external sample clock DAQmx is told to expect: the session's
    // A-line rate, the same value programmed as the Sapera internal
    // line-trigger frequency that drives the clock through the strobe.
    double maximumClockRateHz = 0.0;
};

// Rejects, before any hardware is touched, any waveform sample outside the
// declared channel range or the engine's tested galvo limits, a gate phase
// shorter than kNiDaqmxMinimumPulseTicks, and any count DAQmx's int32
// parameters cannot carry.
NiDaqmxScanPlan makeNiDaqmxScanPlan(const NiDaqmxScanConfig& config, const GalvoScanParameters& scan,
    const std::vector<double>& xWaveform, const std::vector<double>& yWaveform, double maximumClockRateHz);

// A single static (on-demand) command: tested galvo limit for the axis, then
// the declared channel range. Used for the ramp and for parking.
void validateNiDaqmxCommandVolts(const NiDaqmxScanConfig& config, double xVolts, double yVolts);

} // namespace oct
