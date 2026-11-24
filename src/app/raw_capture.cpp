#include "oct/raw_capture.hpp"

#include <cmath>
#include <cstdio>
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
    std::size_t activeLines, std::size_t spectralSamples, std::size_t skippedVolumesPerInterval) {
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

    // Only counted, never stored: the skipped volumes take no memory.
    plan.skippedVolumesPerInterval = skippedVolumesPerInterval;
    plan.skippedBScansPerInterval = checkedMultiply(skippedVolumesPerInterval, bScansPerVolume,
        "skipped B-scans per volume interval");

    return plan;
}

namespace {

std::string secondsText(double seconds) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.10g", seconds);
    return std::string(text);
}

} // namespace

void validateVolumeIntervalSeconds(double seconds) {
    if (!std::isfinite(seconds)) {
        throw ProcessingError("volume interval must be a finite number of seconds, got " + secondsText(seconds));
    }
    if (seconds < 0.0) {
        throw ProcessingError("volume interval must not be negative, got " + secondsText(seconds) + " s");
    }
    if (seconds > kMaximumVolumeIntervalSeconds) {
        throw ProcessingError("volume interval must be at most " + secondsText(kMaximumVolumeIntervalSeconds) +
            " s, got " + secondsText(seconds) + " s");
    }
}

VolumeIntervalSchedule makeVolumeIntervalSchedule(double requestedIntervalSeconds, std::size_t volumes,
    std::size_t bScansPerVolume, double bScanDurationSeconds) {
    validateVolumeIntervalSeconds(requestedIntervalSeconds);
    if (bScansPerVolume == 0) {
        throw ProcessingError("B-scans per volume must be at least 1");
    }
    if (!std::isfinite(bScanDurationSeconds) || !(bScanDurationSeconds > 0.0)) {
        throw ProcessingError("the physical B-scan duration must be a positive, finite number of seconds");
    }

    VolumeIntervalSchedule schedule;
    schedule.requestedIntervalSeconds = requestedIntervalSeconds;
    schedule.bScanDurationSeconds = bScanDurationSeconds;
    schedule.bScansPerVolume = bScansPerVolume;
    schedule.volumeDurationSeconds = bScanDurationSeconds * static_cast<double>(bScansPerVolume);
    schedule.volumes = volumes;

    // Rounded up, so the actual interval is never shorter than requested,
    // except that a ratio within the tolerance of a whole number counts as
    // that number.
    const double ratio = requestedIntervalSeconds / schedule.volumeDurationSeconds;
    if (!std::isfinite(ratio) || ratio > static_cast<double>(std::numeric_limits<std::size_t>::max() / 2)) {
        throw ProcessingError("volume interval " + secondsText(requestedIntervalSeconds) +
            " s needs too many skipped volumes");
    }
    double skipped = std::ceil(ratio);
    if (skipped >= 1.0 && (ratio - (skipped - 1.0)) <= kVolumeIntervalWholeVolumeTolerance * std::fmax(1.0, ratio)) {
        skipped -= 1.0;
    }
    schedule.skippedVolumesPerInterval = static_cast<std::size_t>(skipped);
    schedule.actualIntervalSeconds =
        static_cast<double>(schedule.skippedVolumesPerInterval) * schedule.volumeDurationSeconds;

    if (volumes > 0) {
        schedule.estimatedTotalSeconds = static_cast<double>(volumes) * schedule.volumeDurationSeconds +
            static_cast<double>(volumes - 1) * schedule.actualIntervalSeconds;
    }

    return schedule;
}

const char* captureStateName(CaptureState state) {
    switch (state) {
    case CaptureState::Inactive:
        return "inactive";
    case CaptureState::Armed:
        return "armed";
    case CaptureState::Capturing:
        return "capturing";
    case CaptureState::Waiting:
        return "waiting for the volume interval";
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
    currentFrameCaptured_(false),
    currentFrameStartsVolume_(false),
    waitRemaining_(0) {
    const std::size_t totalSamples = checkedMultiply(plan_.targetFrames, plan_.samplesPerBScan,
        "total capture samples");

    try {
        storage_.assign(totalSamples, 0);
        volumeStarts_.reserve(plan_.volumes);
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

    if (state_ == CaptureState::Waiting) {
        if (missed >= waitRemaining_) {
            // The wait is over. If the missed frames went past its end, the
            // new index is mid-volume and Armed waits for the next boundary.
            waitRemaining_ = 0;
            state_ = CaptureState::Armed;
        } else {
            waitRemaining_ -= missed;
        }
    }

    bScanIndexInVolume_ = (bScanIndexInVolume_ + (missed % plan_.bScansPerVolume)) % plan_.bScansPerVolume;
}

std::uint16_t* RawCaptureController::destinationForCurrentFrame() {
    currentFrameCaptured_ = false;
    currentFrameStartsVolume_ = false;

    if (state_ == CaptureState::Armed && bScanIndexInVolume_ == 0) {
        state_ = CaptureState::Capturing;
    }

    if (state_ != CaptureState::Capturing) {
        return nullptr;
    }

    // Every captured volume starts on index 0, consecutive or not.
    currentFrameStartsVolume_ = (bScanIndexInVolume_ == 0);
    currentFrameCaptured_ = true;
    return storage_.data() + capturedBScans_ * plan_.samplesPerBScan;
}

void RawCaptureController::recordVolumeStart(const CapturedVolumeStart& start) {
    // Reserved for plan_.volumes entries, so this never reallocates.
    if (volumeStarts_.size() < volumeStarts_.capacity()) {
        volumeStarts_.push_back(start);
    }
}

void RawCaptureController::completeCurrentFrame() {
    if (currentFrameCaptured_) {
        currentFrameCaptured_ = false;
        capturedBScans_++;
        if (capturedBScans_ >= plan_.targetFrames) {
            state_ = CaptureState::Complete;
        } else if ((capturedBScans_ % plan_.bScansPerVolume) == 0 && plan_.skippedBScansPerInterval > 0) {
            // A volume has just ended and another is still to come.
            state_ = CaptureState::Waiting;
            waitRemaining_ = plan_.skippedBScansPerInterval;
        }
    } else if (state_ == CaptureState::Waiting) {
        // One skipped volume's B-scan has passed. The wait ends on a volume
        // boundary because it is a whole number of volumes long.
        waitRemaining_--;
        if (waitRemaining_ == 0) {
            state_ = CaptureState::Armed;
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
