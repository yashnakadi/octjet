#include "oct/preview_scheduler.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace oct {

namespace {

std::string toString(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%g", value);
    return std::string(text);
}

void validateRate(double rateHz, const char* name) {
    if (!std::isfinite(rateHz)) {
        throw ProcessingError(std::string(name) + " must be finite");
    }

    if (rateHz <= 0.0) {
        throw ProcessingError(std::string(name) + " must be greater than zero, got " +
            toString(rateHz));
    }
}

} // namespace

void validatePreviewRateHz(double previewRateHz) {
    validateRate(previewRateHz, "previewRateHz");
}

void validateBScanRateHz(double bScanRateHz) {
    validateRate(bScanRateHz, "the physical B-scan rate");
}

double nominalBScanRateHz(double aLineRateHz, std::size_t physicalALinesPerBScan) {
    validateRate(aLineRateHz, "aLineRateHz");

    if (physicalALinesPerBScan == 0) {
        throw ProcessingError("a B-scan must contain at least one physical A-line");
    }

    const double rate = aLineRateHz / static_cast<double>(physicalALinesPerBScan);

    validateBScanRateHz(rate);
    return rate;
}

PreviewScheduler::PreviewScheduler(double bScanRateHz, double previewRateHz)
    : bScanRateHz_(bScanRateHz),
    previewRateHz_(previewRateHz),
    effectiveRateHz_(0.0),
    accumulator_(0.0),
    previewed_(false) {
    validateBScanRateHz(bScanRateHz_);
    validatePreviewRateHz(previewRateHz_);

    effectiveRateHz_ = (previewRateHz_ < bScanRateHz_) ? previewRateHz_ : bScanRateHz_;
}

bool PreviewScheduler::due() {
    if (!previewed_) {
        // The first B-scan of a run is always a preview frame.
        previewed_ = true;
        return true;
    }

    accumulator_ += effectiveRateHz_;
    if (accumulator_ >= bScanRateHz_) {
        // One whole B-scan period's worth of previews is owed. Subtracting
        // rather than clearing keeps the fraction, so a non-integer ratio
        // averages out instead of drifting.
        accumulator_ -= bScanRateHz_;
        return true;
    }

    return false;
}

} // namespace oct
