#pragma once

// Writing a completed raw capture and its JSON metadata.

#include "oct/processing_error.hpp"
#include "oct/raw_capture.hpp"

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <string>
#include <vector>

namespace oct {

// Filled from the runtime values actually used for the capture, never from defaults or constants.
struct RawCaptureMetadata {
    std::string rawFilename;
    std::string timestampUtc;

    std::size_t volumes = 0;

    std::size_t yStepsPerVolume = 0;
    std::size_t bScansPerYStep = 0;
    std::size_t bScansPerVolume = 0;

    std::size_t totalBScans = 0;

    std::size_t spectralSamplesPerALine = 0;
    std::size_t activeALinesPerBScan = 0;
    std::size_t leadInALines = 0;
    std::size_t flybackALines = 0;
    std::size_t physicalALinesPerCameraFrame = 0;

    unsigned int cameraBitDepth = 0;

    double cameraALineRateHz = -1.0;

    double xMinVolts = 0.0;
    double xMaxVolts = 0.0;
    double yAmplitudeVolts = 0.0;
    double xOffsetVolts = 0.0;
    double yOffsetVolts = 0.0;

    double dispersionC2 = 0.0;
    double dispersionC3 = 0.0;

    std::string calibrationPath;
    std::string engineName;
    std::string engineVersion;

    std::uint32_t firstFrameId = 0;
    bool firstFrameIdValid = false;

    // The volume-interval schedule the capture used (all 0 for a capture
    // written without one).
    double volumeIntervalRequestedSeconds = 0.0;
    double volumeIntervalActualSeconds = 0.0;
    std::size_t skippedVolumesPerInterval = 0;
    double volumeDurationSeconds = 0.0;
    double bScanDurationSeconds = 0.0;
    double estimatedTotalSeconds = 0.0;

    // Where each saved volume started, in saved order.
    std::vector<CapturedVolumeStart> volumeStarts;
};

// oct_capture_YYYYMMDD_HHMMSS, from UTC.
std::string makeCaptureBasename(std::time_t when);

// ISO-8601 UTC, for the sidecar's timestamp field.
std::string formatTimestampUtc(std::time_t when);

// Returns `directory/<basename>` with a numeric suffix appended when either
// the .raw or the .json already exists.
std::filesystem::path reserveCapturePath(const std::filesystem::path& directory,
    const std::string& basename);

// Writes count * sizeof(uint16_t) bytes in buffer order, which is 
// volume -> B-scan -> active A-line -> spectral sample.
void writeRawCapture(const std::filesystem::path& path, const std::uint16_t* data, std::size_t count);

std::string buildCaptureMetadataJson(const RawCaptureMetadata& metadata);

void writeCaptureMetadata(const std::filesystem::path& path, const RawCaptureMetadata& metadata);

} // namespace oct
