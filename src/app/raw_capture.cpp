#include "oct/raw_capture.hpp"

#include <limits>
#include <new>
#include <string>

namespace oct {

namespace {

constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

// Checked before it is formed rather than after it has already wrapped.
std::size_t checkedMultiply(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > kMaxSize / a) {
        throw ProcessingError(std::string(what) + " overflows: " + std::to_string(a) +
            " * " + std::to_string(b));
    }

    return a * b;
}

} // namespace

// bScansPerVolume = yStepsPerVolume * bScansPerYStep
RawCapturePlan makeRawCapturePlan(std::size_t volumes, std::size_t bScansPerVolume,
    std::size_t activeLines, std::size_t spectralSamples) {
    if (volumes == 0) {
        throw ProcessingError("volumes to save must be at least 1");
    }
    if (bScansPerVolume == 0) {
        throw ProcessingError("B-scans per volume must be at least 1");
    }
    if (activeLines == 0) {
        throw ProcessingError("active A-lines must be at least 1");
    }
    if (spectralSamples == 0) {
        throw ProcessingError("spectral samples must be at least 1");
    }

    RawCapturePlan plan;
    plan.volumes = volumes;
    plan.bScansPerVolume = bScansPerVolume;
    plan.activeLines = activeLines;
    plan.spectralSamples = spectralSamples;

    plan.targetFrames = checkedMultiply(volumes, bScansPerVolume, "capture B-scan count");

    // Flyback A-lines are not included
    plan.samplesPerBScan = checkedMultiply(activeLines, spectralSamples, "capture samples per B-scan");
    plan.bytesPerBScan = checkedMultiply(plan.samplesPerBScan, sizeof(std::uint16_t), "capture bytes per B-scan");
    plan.totalCaptureBytes = checkedMultiply(plan.targetFrames, plan.bytesPerBScan, "total capture bytes");

    return plan;
}

const char* captureStateName(CaptureState state) {
    switch (state) {
    case CaptureState::Inactive:
        return "inactive";
    case CaptureState::Armed:
        return "armed";
    case CaptureState::Capturing:
        return "capturing";
    case CaptureState::Complete:
        return "complete";
    }
    return "unknown";
}

RawCaptureController::RawCaptureController(const RawCapturePlan& plan)
    : plan_(plan),
    state_(CaptureState::Inactive),
    bScanIndexInVolume_(0),
    capturedBScans_(0),
    currentFrameCaptured_(false) {
    const std::size_t totalSamples = checkedMultiply(plan_.targetFrames, plan_.samplesPerBScan,
        "total capture samples");

    try {
        storage_.assign(totalSamples, 0);
    } catch (const std::bad_alloc&) {
        throw ProcessingError("could not reserve " + std::to_string(plan_.totalCaptureBytes) +
            " bytes of raw capture memory");
    }
}

bool RawCaptureController::arm() {
    if (state_ != CaptureState::Inactive) {
        return false;
    }

    state_ = CaptureState::Armed;
    return true;
}

void RawCaptureController::skipMissedFrames(std::size_t missed) {
    if (state_ == CaptureState::Capturing) {
        throw ProcessingError("a missed frame during capture cannot be skipped");
    }

    if (missed == 0) {
        return;
    }

    bScanIndexInVolume_ = (bScanIndexInVolume_ + (missed % plan_.bScansPerVolume)) % plan_.bScansPerVolume;
}

std::uint16_t* RawCaptureController::destinationForCurrentFrame() {
    currentFrameCaptured_ = false;

    if (state_ == CaptureState::Armed && bScanIndexInVolume_ == 0) {
        state_ = CaptureState::Capturing;
    }

    if (state_ != CaptureState::Capturing) {
        return nullptr;
    }

    currentFrameCaptured_ = true;
    return storage_.data() + capturedBScans_ * plan_.samplesPerBScan;
}

void RawCaptureController::completeCurrentFrame() {
    if (currentFrameCaptured_) {
        currentFrameCaptured_ = false;
        capturedBScans_++;
        if (capturedBScans_ >= plan_.targetFrames) {
            state_ = CaptureState::Complete;
        }
    }

    bScanIndexInVolume_ = (bScanIndexInVolume_ + 1) % plan_.bScansPerVolume;
}

void RawCaptureController::release() {
    // swap with an empty vector, because clear() would keep the reservation.
    std::vector<std::uint16_t>().swap(storage_);
}

OctControlEnables controlEnablesFor(OctControlState state, bool captureAvailable) {
    OctControlEnables enables;

    switch (state) {
    case OctControlState::Idle:
        enables.start = true;
        enables.configuration = true;
        break;
    case OctControlState::Starting:
        // Stop already works, but there is no Free Run to capture from yet.
        enables.stop = true;
        break;
    case OctControlState::FreeRun:
        enables.save = captureAvailable;
        enables.stop = true;
        break;
    case OctControlState::Armed:
    case OctControlState::Capturing:
        enables.stop = true;
        break;
    case OctControlState::Writing:
        // Acquisition has already stopped and the write is not cancellable.
        break;
    }

    return enables;
}

} // namespace oct
