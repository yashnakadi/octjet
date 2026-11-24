#pragma once

#include "oct/processing_error.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace oct {

// Sizes of one capture, all overflow-checked at construction.
struct RawCapturePlan {
    std::size_t volumes = 0;
    // Every B-scan in one volume, repeats at a Y step included. This is the
    // volume boundary the capture aligns to, never the Y-step count.
    std::size_t bScansPerVolume = 0;
    std::size_t activeLines = 0;
    std::size_t spectralSamples = 0;

    // volumes * bScansPerVolume
    std::size_t targetFrames = 0;
    // activeLines * spectralSamples
    std::size_t samplesPerBScan = 0;
    std::size_t bytesPerBScan = 0;
    // targetFrames * bytesPerBScan
    std::size_t totalCaptureBytes = 0;

    // Whole volumes left out between two captured volumes (0: consecutive).
    // Skipped volumes are scanned, reconstructed, and previewed as usual but
    // never copied, so they take no capture memory.
    std::size_t skippedVolumesPerInterval = 0;
    // skippedVolumesPerInterval * bScansPerVolume
    std::size_t skippedBScansPerInterval = 0;
};

// `skippedVolumesPerInterval` comes from makeVolumeIntervalSchedule(); 0 is
// the consecutive capture.
RawCapturePlan makeRawCapturePlan(std::size_t volumes, std::size_t bScansPerVolume,
    std::size_t activeLines, std::size_t spectralSamples, std::size_t skippedVolumesPerInterval = 0);

// --- Volume interval ---------------------------------------------------------
//
// The requested interval is the minimum time from the end of one captured
// volume to the start of the next. It is realized by counting physical
// B-scans, never with a clock: whole volumes are skipped, so every captured
// volume still starts at the first Y step and the first repeated B-scan.
//
//   physical B-scan duration = physical A-lines per B-scan / A-line rate
//                              (lead-in + active + flyback)
//   volume duration          = B-scan duration * B-scans per volume
//   skipped volumes          = ceil(requested interval / volume duration)
//   actual interval          = skipped volumes * volume duration
//   estimated total          = volumes * volume duration
//                              + (volumes - 1) * actual interval
//
// The scan repeats one volume with no extra samples between volumes
// (volumeSampleCount = B-scans per volume * physical A-lines per B-scan), so
// these hold for the engine's waveform without correction.

// Longer intervals are refused as almost certainly a unit mistake.
constexpr double kMaximumVolumeIntervalSeconds = 86400.0;

// A ratio within this relative distance of a whole number of volumes counts
// as that number, so an interval typed equal to one volume (decimal entry,
// binary arithmetic) is not rounded up to two.
constexpr double kVolumeIntervalWholeVolumeTolerance = 1e-9;

// Throws ProcessingError unless finite, >= 0, and <= kMaximumVolumeIntervalSeconds.
void validateVolumeIntervalSeconds(double seconds);

struct VolumeIntervalSchedule {
    double requestedIntervalSeconds = 0.0;
    double bScanDurationSeconds = 0.0;
    std::size_t bScansPerVolume = 0;
    double volumeDurationSeconds = 0.0;
    std::size_t skippedVolumesPerInterval = 0;
    double actualIntervalSeconds = 0.0;
    std::size_t volumes = 0;
    // From the start of the first captured volume to the end of the last;
    // excludes the wait for the first volume boundary and file writing. 0
    // when no volumes are requested.
    double estimatedTotalSeconds = 0.0;
};

VolumeIntervalSchedule makeVolumeIntervalSchedule(double requestedIntervalSeconds, std::size_t volumes,
    std::size_t bScansPerVolume, double bScanDurationSeconds);

// Where one captured volume started, for time-course analysis.
struct CapturedVolumeStart {
    // The acquisition layer's frame ID of the volume's first B-scan.
    std::uint32_t frameId = 0;
    // Physical B-scans since acquisition started, dropped frames included,
    // so differences between volumes are exact scan-pattern distances.
    std::uint64_t physicalBScanIndex = 0;
    // Host frame-ready time of that B-scan, seconds since acquisition started.
    double hostTimeSeconds = 0.0;
};

// Where a capture is within one Free Run.
//   Inactive  -> no Save has been requested; no raw copying happens
//   Armed     -> Save requested, or an interval has elapsed: waiting for the
//                next volume boundary
//   Capturing -> copying active A-lines into the reserved buffer
//   Waiting   -> between two captured volumes, counting the skipped
//                volumes' physical B-scans; nothing is copied
//   Complete  -> the requested volumes are all in memory
enum class CaptureState {
    Inactive,
    Armed,
    Capturing,
    Waiting,
    Complete
};

const char* captureStateName(CaptureState state);

// The B-scan-in-volume counter and the capture buffer.
// Exactly one call sequence per acquired camera frame, in this order:
//   1. skipMissedFrames(n)             only when the acquisition layer reported a frame-ID gap
//   2. destinationForCurrentFrame()    nullptr when this frame is not saved
//   3. completeCurrentFrame()          advances the counters
class RawCaptureController {
private:
    RawCapturePlan plan_;

    // Sized once in the constructo.
    std::vector<std::uint16_t> storage_;

    CaptureState state_;
    // The index of the frame currently in hand.
    std::size_t bScanIndexInVolume_;
    std::size_t capturedBScans_;

    bool currentFrameCaptured_;
    bool currentFrameStartsVolume_;

    // Physical B-scans still to pass before the next volume may start.
    std::size_t waitRemaining_;

    // One entry per captured volume, reserved in the constructor.
    std::vector<CapturedVolumeStart> volumeStarts_;

public:
    explicit RawCaptureController(const RawCapturePlan& plan);

    RawCaptureController(const RawCaptureController&) = delete;
    RawCaptureController& operator=(const RawCaptureController&) = delete;

    const RawCapturePlan& plan() const noexcept { return plan_; }
    CaptureState state() const noexcept { return state_; }
    std::size_t bScanIndexInVolume() const noexcept { return bScanIndexInVolume_; }

    // Capture progress in saved B-scans.
    std::size_t capturedBScans() const noexcept { return capturedBScans_; }

    // Captured volumes, the one in progress excluded.
    std::size_t completedVolumes() const noexcept { return capturedBScans_ / plan_.bScansPerVolume; }

    // Physical B-scans left in the current wait; 0 outside Waiting.
    std::size_t waitRemaining() const noexcept { return waitRemaining_; }

    bool isWaiting() const noexcept { return state_ == CaptureState::Waiting; }

    bool isCapturing() const noexcept { return state_ == CaptureState::Capturing; }
    bool isComplete() const noexcept { return state_ == CaptureState::Complete; }

    bool arm();

    // Accounts for frames the camera produced but the engine never received.
    // Throws while Capturing. While Waiting, the missed frames count toward
    // the wait; if they pass its end, the capture waits for the next volume
    // boundary, so a volume never starts mid-scan and the interval is only
    // ever lengthened.
    void skipMissedFrames(std::size_t missed);

    // Destination for this frame's active A-lines, or nullptr when the frame
    // is not part of the dataset. An Armed capture becomes Capturing here,
    // and only on a frame whose bScanIndexInVolume() is 0.
    std::uint16_t* destinationForCurrentFrame();

    // True after destinationForCurrentFrame() when this frame is the first
    // B-scan of a captured volume.
    bool currentFrameStartsVolume() const noexcept { return currentFrameStartsVolume_; }

    // Records where the volume begun by this frame started. Never allocates:
    // there is room for every requested volume.
    void recordVolumeStart(const CapturedVolumeStart& start);
    const std::vector<CapturedVolumeStart>& volumeStarts() const noexcept { return volumeStarts_; }

    // Advances the volume index, and the capture count when this frame was
    // saved. After a captured volume that is not the last, an interval
    // capture moves to Waiting; when the wait has passed, to Armed. Moves to
    // Complete on the final requested B-scan.
    void completeCurrentFrame();

    const std::uint16_t* data() const noexcept { return storage_.data(); }
    std::size_t sampleCount() const noexcept { return storage_.size(); }

    // Drops the capture buffer without waiting for destruction.
    void release();
};

enum class OctControlState {
    Idle,
    // Building the pipeline, reserving capture memory, and starting hardware.
    Starting,
    FreeRun,
    Armed,
    Capturing,
    Writing
};

struct OctControlEnables {
    bool start = false;
    bool save = false;
    bool stop = false;
    // Every acquisition and capture configuration field, including geometry.
    bool configuration = false;
};

// 'captureAvailable' is false for a Free Run started with volumesToSave == 0.
OctControlEnables controlEnablesFor(OctControlState state, bool captureAvailable);

} // namespace oct
