#pragma once

// The live hardware OctSession drives, chosen at compile time. Private to
// oct_session.cpp.
//
// Jetson (default): BitFlow Axion acquisition and MCC USB-2627 galvo output.
//   This branch reproduces exactly the construction OctSession always used.
// Windows (OCT_LIVE_WINDOWS, set by CMake when OCT_ENABLE_SAPERA and
//   OCT_ENABLE_NIDAQMX are both ON): Sapera LT acquisition and NI-DAQmx galvo
//   output, configured from the workstation hardware file.
//
// Both provide the same operations under the same names, so the session's
// acquisition loop, processing, preview, raw capture, diagnostics, and
// shutdown order are one implementation:
//   source:  start(), stop(), nextFrame(), bufferCount(), frameBytes(), dimensions()
//   scan:    startScanFromPark(), stopScanAndPark(), status()
//   frame:   frameId, frame (CUDA-readable view), liveHostSamples() (host-readable),
//            frameReadyAt, stagingMs, uploadMs

#include "oct/oct_session.hpp"
#include "oct/raw_frame.hpp"
#include "oct/scan_waveform.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(OCT_LIVE_WINDOWS)

#include "oct/nidaqmx_scan_controller.hpp"
#include "oct/sapera_frame_source.hpp"
#include "oct/windows_hardware_config.hpp"

#include <cstdlib>

#ifndef OCT_WINDOWS_HARDWARE_CONFIG_DEFAULT
#error "OCT_WINDOWS_HARDWARE_CONFIG_DEFAULT must be defined by the build"
#endif

namespace oct {

using LiveFrameSource = SaperaFrameSource;
using LiveAcquiredFrame = SaperaAcquiredFrame;
using LiveScanController = NiDaqmxScanController;
using LiveScanStatus = NiDaqmxScanStatus;

// The NI gate starts with the AO on the same clock edge, so the first Sapera
// frame is already B-scan 0 of the volume. There is no line-clock gate to
// release and no frame to discard.
constexpr bool kLiveDiscardsSynchronizationFrame = false;
constexpr std::uint32_t kLiveFirstFrameId = kSaperaFirstFrameId;

constexpr const char* kLiveAcquisitionName = "Sapera";

constexpr const char* kLiveHardwareConfigVariable = "OCT_HARDWARE_CONFIG";

struct LiveHardwareSettings {
    std::string path;
    WindowsHardwareConfig config;
};

// The workstation file named by OCT_HARDWARE_CONFIG, or the one the build
// compiled in. Read and validated before any hardware is touched.
inline LiveHardwareSettings loadLiveHardwareSettings() {
    LiveHardwareSettings settings;
    const char* const fromEnvironment = std::getenv(kLiveHardwareConfigVariable);
    settings.path = (fromEnvironment != nullptr && fromEnvironment[0] != '\0')
        ? std::string(fromEnvironment)
        : std::string(OCT_WINDOWS_HARDWARE_CONFIG_DEFAULT);
    settings.config = loadWindowsHardwareConfig(settings.path);
    return settings;
}

inline std::string describeLiveHardware(const LiveHardwareSettings& settings) {
    const WindowsHardwareConfig& c = settings.config;
    return "hardware: " + settings.path + "; Sapera " + c.sapera.serverName + " resource " +
        std::to_string(c.sapera.resourceIndex) + ", camera file " + c.sapera.cameraFile + "; NI-DAQmx X " +
        c.daqmx.aoXChannel + ", Y " + c.daqmx.aoYChannel + ", clock " + c.daqmx.sampleClockSource +
        ", trigger " + c.daqmx.startTriggerSource + ", gate " + c.daqmx.counterChannel + " on " +
        c.daqmx.counterSource;
}

inline LiveScanController makeLiveScanController(const LiveHardwareSettings& settings,
    const OctSessionConfig& config, const GalvoScanParameters& scan, std::size_t /*samplesPerVolume*/,
    const std::vector<double>& xWaveform, const std::vector<double>& yWaveform) {
    // DAQmx is told to expect edges no faster than the declared camera rate.
    return NiDaqmxScanController(settings.config.daqmx, scan, xWaveform, yWaveform, config.aLineRateHz);
}

inline LiveFrameSource makeLiveFrameSource(const LiveHardwareSettings& settings,
    const OctSessionConfig& config, const GalvoScanParameters& scan, FrameDimensions /*acquisitionDims*/) {
    // Gated lines only: lead-in + active. The active view still starts at
    // row leadInSamples.
    return SaperaFrameSource(settings.config.sapera, saperaFrameDimensions(scan, config.spectralSamples));
}

// The Sapera buffer the engine holds; `frame` is the GPU copy of it.
inline const std::uint16_t* liveHostSamples(const LiveAcquiredFrame& acquired) {
    return acquired.hostSamples;
}

} // namespace oct

#else

#include "oct/bitflow_frame_source.hpp"
#include "oct/mcc_scan_controller.hpp"

namespace oct {

using LiveFrameSource = BitFlowFrameSource;
using LiveAcquiredFrame = AcquiredFrame;
using LiveScanController = MccScanController;
using LiveScanStatus = MccScanStatus;

// The first BitFlow frame's EOF releases the Axion line-clock gate, so it is
// discarded and its ID becomes the gap-detection baseline.
constexpr bool kLiveDiscardsSynchronizationFrame = true;
// Used only without a synchronization frame; the Jetson baseline is the
// synchronization frame's own ID.
constexpr std::uint32_t kLiveFirstFrameId = 0;

constexpr const char* kLiveAcquisitionName = "BitFlow";

// Nothing to load: the Jetson hardware is found by the drivers.
struct LiveHardwareSettings {};

inline LiveHardwareSettings loadLiveHardwareSettings() {
    return LiveHardwareSettings{};
}

inline std::string describeLiveHardware(const LiveHardwareSettings&) {
    return std::string();
}

inline LiveScanController makeLiveScanController(const LiveHardwareSettings&, const OctSessionConfig&,
    const GalvoScanParameters&, std::size_t samplesPerVolume, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform) {
    return MccScanController(samplesPerVolume, xWaveform, yWaveform);
}

inline LiveFrameSource makeLiveFrameSource(const LiveHardwareSettings&, const OctSessionConfig&,
    const GalvoScanParameters&, FrameDimensions acquisitionDims) {
    return BitFlowFrameSource(0, acquisitionDims);
}

// The BitFlow DMA buffer is cudaHostAlloc memory shared by the Orin's CPU and
// integrated GPU: the pointer the pipeline reads is the host pointer.
inline const std::uint16_t* liveHostSamples(const LiveAcquiredFrame& acquired) {
    return acquired.frame.data();
}

} // namespace oct

#endif
