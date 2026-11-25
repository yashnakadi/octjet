// The hardware-free half of the session

#include "oct/oct_session.hpp"

#include "oct/bitflow_geometry.hpp"
#include "oct/dispersion.hpp"
#include "oct/preview_scheduler.hpp"
#include "oct/raw_capture.hpp"
#include "oct/scan_waveform.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <system_error>

namespace oct {

void PendingDispersionRequest::request(float c2, float c3) {
    // Validated before the lock
    const DispersionCoefficients requested(c2, c3);

    std::lock_guard<std::mutex> lock(mutex_);
    c2_ = requested.c2();
    c3_ = requested.c3();
    // Overwrites an unconsumed request, so only the latest value is considered.
    pending_ = true;
}

bool PendingDispersionRequest::take(float& c2, float& c3) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pending_) {
        return false;
    }

    c2 = c2_;
    c3 = c3_;
    pending_ = false;
    return true;
}

bool PendingDispersionRequest::hasPending() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_;
}

void OctSession::requestDispersion(float c2, float c3) {
    pendingDispersion_.request(c2, c3);
}

bool OctSession::takePendingDispersion(float& c2, float& c3) {
    return pendingDispersion_.take(c2, c3);
}

void OctSession::requestEnFace(bool enabled, std::size_t excludedDepthSamples) {
    validateEnFaceExcludedDepthSamples(excludedDepthSamples, config_.spectralSamples / 2);

    EnFaceControl control;
    control.enabled = enabled;
    control.excludedDepthSamples = excludedDepthSamples;
    enFaceControl_.store(packEnFaceControl(control), std::memory_order_release);
}

EnFaceControl OctSession::enFaceControl() const {
    return unpackEnFaceControl(enFaceControl_.load(std::memory_order_acquire));
}

GalvoScanParameters galvoScanFor(const OctSessionConfig& config) {
    GalvoScanParameters scan;
    scan.activeLines = config.activeLines;
    scan.leadInSamples = config.leadInSamples;
    scan.flybackSamples = config.flybackSamples;
    scan.xMinVolts = config.xMinVolts;
    scan.xMaxVolts = config.xMaxVolts;
    scan.yAmplitudeVolts = config.yAmplitudeVolts;
    scan.xOffsetVolts = config.xOffsetVolts;
    scan.yOffsetVolts = config.yOffsetVolts;
    scan.yStepsPerVolume = config.yStepsPerVolume;
    scan.bScansPerYStep = config.bScansPerYStep;
    return scan;
}

std::size_t totalBScansPerVolume(const OctSessionConfig& config) {
    return totalBScansPerVolume(galvoScanFor(config));
}

double nominalBScanRateHz(const OctSessionConfig& config) {
    return nominalBScanRateHz(config.aLineRateHz, scanCycleSamples(galvoScanFor(config)));
}

void validateOctSessionConfig(const OctSessionConfig& config) {
    if (config.calibrationPath.empty()) {
        throw ProcessingError("a calibration file path is required");
    }

    if (!std::isfinite(config.c2) || !std::isfinite(config.c3)) {
        throw ProcessingError("dispersion coefficients must be finite");
    }

    validatePreviewRateHz(config.previewRateHz);
    validateVolumeIntervalSeconds(config.volumeIntervalSeconds);
    const GalvoScanParameters scan = galvoScanFor(config);

    // Rejects yStepsPerVolume == 0, bScansPerYStep == 0, repeats at a single
    // Y step, and either product overflowing.
    const std::size_t cycleSamples = scanCycleSamples(scan);
    (void)volumeSampleCount(scan);
    (void)nominalBScanRateHz(config);

    const FrameDimensions acquisitionDims{config.spectralSamples, cycleSamples};
    validateBitFlowDimensions(acquisitionDims);

    if (config.spectralSamples % 2 != 0) {
        throw ProcessingError("spectralSamples must be even, got " +
            std::to_string(config.spectralSamples));
    }

    validateEnFaceExcludedDepthSamples(config.enFaceExcludedDepthSamples, config.spectralSamples / 2);
    (void)validateEnFaceGeometry(enFaceGeometryFor(config));

    if (rawCaptureEnabled(config)) {
        (void)capturePlanFor(config);

        if (config.outputDirectory.empty()) {
            throw ProcessingError("an output directory is required for raw capture");
        }

        std::error_code directoryError;
        const std::filesystem::path outputPath(config.outputDirectory);
        if (!std::filesystem::is_directory(outputPath, directoryError)) {
            throw ProcessingError("the output directory is not an existing directory: " + config.outputDirectory);
        }
    }
}

EnFaceGeometry enFaceGeometryFor(const OctSessionConfig& config) {
    EnFaceGeometry geometry;
    geometry.width = config.activeLines;
    geometry.yStepsPerVolume = config.yStepsPerVolume;
    geometry.bScansPerYStep = config.bScansPerYStep;
    geometry.depthBins = config.spectralSamples / 2;
    return geometry;
}

bool rawCaptureEnabled(const OctSessionConfig& config) {
    return config.volumesToSave > 0;
}

// Defined here rather than in oct_session.cpp so a frontend can size the capture
RawCapturePlan capturePlanFor(const OctSessionConfig& config) {
    const VolumeIntervalSchedule schedule = volumeIntervalScheduleFor(config);
    return makeRawCapturePlan(config.volumesToSave, schedule.bScansPerVolume,
        config.activeLines, config.spectralSamples, schedule.skippedVolumesPerInterval);
}

VolumeIntervalSchedule volumeIntervalScheduleFor(const OctSessionConfig& config) {
    const GalvoScanParameters scan = galvoScanFor(config);
    // Validates the rate and the geometry the waveform is built from.
    (void)nominalBScanRateHz(config);
    const double bScanDurationSeconds =
        static_cast<double>(scanCycleSamples(scan)) / config.aLineRateHz;
    return makeVolumeIntervalSchedule(config.volumeIntervalSeconds, config.volumesToSave,
        totalBScansPerVolume(scan), bScanDurationSeconds);
}

double amortizedPreviewConversionMeanMs(double totalPreviewConversionMs,
    std::uint64_t processedBScans) {
    if (processedBScans == 0) {
        return 0.0;
    }

    // The measured total over the B-scans actually processed.
    return totalPreviewConversionMs / static_cast<double>(processedBScans);
}

double previewRateHzOver(std::uint64_t previews, double elapsedSeconds) {
    if (previews == 0 || !(elapsedSeconds > 0.0)) {
        return 0.0;
    }

    return static_cast<double>(previews) / elapsedSeconds;
}

double percentileMs(const std::vector<double>& sortedSamples, double fraction) {
    if (sortedSamples.empty()) {
        return 0.0;
    }

    // Nearest rank: the smallest sample at or above the requested fraction.
    std::size_t rank = static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(sortedSamples.size())));
    if (rank == 0) {
        rank = 1;
    }

    if (rank > sortedSamples.size()) {
        rank = sortedSamples.size();
    }
    
    return sortedSamples[rank - 1];
}

} // namespace oct
