#pragma once

// Deterministic live preview frame selection.

#include "oct/processing_error.hpp"

#include <cstddef>

namespace oct {

// The live preview target. 60 Hz is a display rate, not an acquisition rate.
constexpr double kDefaultPreviewRateHz = 60.0;

void validatePreviewRateHz(double previewRateHz);
void validateBScanRateHz(double bScanRateHz);

// aLineRateHz / (leadInSamples + activeLines + flybackSamples)
double nominalBScanRateHz(double aLineRateHz, std::size_t physicalALinesPerBScan);

// Owned by the thread running the acquisition loop, for the length of one run.
// Holds no static state, so every run starts a fresh phase.
class PreviewScheduler {
private:
    double bScanRateHz_;
    double previewRateHz_;
    double effectiveRateHz_;

    // Previews owed in units of B-scans, always in [0, bScanRateHz_).
    double accumulator_;
    bool previewed_;

public:
    PreviewScheduler(double bScanRateHz, double previewRateHz = kDefaultPreviewRateHz);

    double bScanRateHz() const noexcept { return bScanRateHz_; }

    // The configured target.
    double previewRateHz() const noexcept { return previewRateHz_; }

    // min(target, B-scan rate)
    double effectivePreviewRateHz() const noexcept { return effectiveRateHz_; }

    // Call exactly once per acquired B-scan. True for the first B-scan of a
    // run, and afterwards whenever the fractional accumulator reaches one
    // whole B-scan period, which spreads previews across the frames rather
    // than rounding the ratio to an integer.
    bool due();
};

} // namespace oct
