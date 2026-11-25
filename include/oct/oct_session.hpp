#pragma once

// The live OCT runtime, shared by every frontend.

#include "oct/en_face.hpp"
#include "oct/oct_preview.hpp"
#include "oct/preview_scheduler.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_capture.hpp"
#include "oct/raw_frame.hpp"
#include "oct/scan_waveform.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace oct {

// The default A-line rate, in Hz. On the Jetson the camera rate is configured
// externally and this only declares it; on the Windows workstation the
// session programs it as the Sapera internal line-trigger frequency.
constexpr double kDefaultALineRateHz = 250000.0;

// Successfully processed B-scans per diagnostics report. Every complete
// report covers exactly this many frames, and every timing figure in it is
// computed from those frames alone.
constexpr std::uint64_t kDiagnosticsEveryNthFrame = 10'000;

struct OctSessionConfig {
    std::string calibrationPath;
    std::size_t spectralSamples = 2048;
    std::size_t activeLines = 1024;

    // Camera lines acquired ahead of the active sweep so X is already moving
    // at the imaging velocity at xMin. Never reconstructed or saved.
    std::size_t leadInSamples = 0;
    float c2 = 0.0f;
    float c3 = 0.0f;
    double xMinVolts = -1.5;
    double xMaxVolts = 1.5;
    double yAmplitudeVolts = 1.0;

    // Translate the scan without changing its span. 0 V is not assumed to be
    // the optical centre. Parking still goes to 0 V on both axes.
    double xOffsetVolts = 0.0;
    double yOffsetVolts = 0.0;

    std::size_t flybackSamples = 150;

    // Unique Y positions in one volume. 1 is the non-volumetric case.
    std::size_t yStepsPerVolume = 1;

    // Consecutive B-scans acquired at each Y position.
    // Must be 1 when yStepsPerVolume is 1.
    std::size_t bScansPerYStep = 1;

    std::size_t volumesToSave = 1;

    // Minimum time, in seconds, from the end of one saved volume to the start
    // of the next. 0 saves consecutive volumes.
    double volumeIntervalSeconds = 0.0;

    // Only required when volumesToSave > 0.
    std::string outputDirectory;

    double aLineRateHz = kDefaultALineRateHz;

    // Target live preview rate. The rate actually achieved is additionally
    // bounded by the physical B-scan rate and by the display path.
    double previewRateHz = kDefaultPreviewRateHz;

    bool enFaceEnabled = false;
    std::size_t enFaceExcludedDepthSamples = kDefaultEnFaceExcludedDepthSamples;
};

class PendingDispersionRequest {
private:
    mutable std::mutex mutex_;
    float c2_ = 0.0f;
    float c3_ = 0.0f;
    bool pending_ = false;

public:
    PendingDispersionRequest() = default;
    PendingDispersionRequest(const PendingDispersionRequest&) = delete;
    PendingDispersionRequest& operator=(const PendingDispersionRequest&) = delete;

    void request(float c2, float c3);
    bool take(float& c2, float& c3);
    bool hasPending() const;
};

void validateOctSessionConfig(const OctSessionConfig& config);

GalvoScanParameters galvoScanFor(const OctSessionConfig& config);

std::size_t totalBScansPerVolume(const OctSessionConfig& config);

RawCapturePlan capturePlanFor(const OctSessionConfig& config);

// Active A-lines x Y steps, repeats per Y step, and reconstructed depth.
EnFaceGeometry enFaceGeometryFor(const OctSessionConfig& config);

// The volume-interval schedule from the configured scan geometry (lead-in +
// active + flyback lines at aLineRateHz, Y steps x repeated B-scans) and
// volumesToSave.
VolumeIntervalSchedule volumeIntervalScheduleFor(const OctSessionConfig& config);

double amortizedPreviewConversionMeanMs(double totalPreviewConversionMs, std::uint64_t processedBScans);

// Previews per second over a measured interval. Zero for an interval with no
// previews or no elapsed time, rather than dividing by zero.
double previewRateHzOver(std::uint64_t previews, double elapsedSeconds);

// The implied B-scan rate from the configuration.
double nominalBScanRateHz(const OctSessionConfig& config);

// False when volumesToSave == 0.
bool rawCaptureEnabled(const OctSessionConfig& config);

// Where a run currently is. Reported through the state callback.
enum class OctSessionState {
    Starting,   // building the pipeline, reserving capture memory, opening hardware, warming up
    Running,    // acquiring and processing live frames
    Stopping,   // left the loop, shutting hardware down safely
    Writing,    // hardware is stopped and a completed capture is going to disk
    Stopped     // hardware is stopped and the galvos are parked
};

enum class OctLogLevel { Info, Warning };

// Low-frequency diagnostics
struct OctSessionStats {
    // Whole run.
    std::uint64_t processedFrames = 0;
    // Frames missed, from frame-ID gaps
    std::uint64_t droppedFrames = 0;
    double runProcessingMeanMs = 0.0;
    double runProcessingMaxMs = 0.0;
    // Whole-run count of deadline exceedances; never reset by a report.
    std::uint64_t runDeadlineExceedances = 0;

    // Frames this report covers. kDiagnosticsEveryNthFrame for a normal
    // report, fewer for the partial one at shutdown.
    std::uint64_t intervalFrames = 0;
    // False for the partial final interval, so a reader never mistakes it for
    // a full kDiagnosticsEveryNthFrame result.
    bool intervalComplete = false;

    double processingMeanMs = 0.0;
    double processingMaxMs = 0.0;
    double processingP95Ms = 0.0;
    double processingP99Ms = 0.0;

    // Frame-ready timestamp to CUDA-input readiness. On Windows this includes
    // waiting in the filled-buffer queue, the 10-bit sample check, any pinned
    // staging copy, and the host-to-device transfer. On the Jetson it is the
    // zero-copy handoff, and a frame that was already queued is timestamped
    // only when the worker first looks, so its queueing time is not included.
    double stagingMeanMs = 0.0;
    double stagingMaxMs = 0.0;
    double stagingP95Ms = 0.0;
    double stagingP99Ms = 0.0;

    // Host staging copy (when required) plus host-to-device cudaMemcpy. Not
    // applicable on the Jetson zero-copy path, where it is always reported as
    // 0: that is not a measured transfer.
    double uploadMeanMs = 0.0;
    double uploadMaxMs = 0.0;
    double uploadP95Ms = 0.0;
    double uploadP99Ms = 0.0;

    // Post-acquisition reconstruction service latency: the frame-ready
    // timestamp to the return of the synchronized full-resolution
    // reconstruction. Excludes waiting for the camera, exposure and readout,
    // and the preview download; it is not optical-sample-to-image latency.
    double serviceLatencyMeanMs = 0.0;
    double serviceLatencyMaxMs = 0.0;
    double serviceLatencyP95Ms = 0.0;
    double serviceLatencyP99Ms = 0.0;

    // One physical B-scan period (lead-in + active + flyback lines at the
    // declared A-line rate). A frame whose service latency is strictly greater
    // is a deadline exceedance; buffering means it is not necessarily a lost
    // frame, which only a frame-ID gap reports.
    double deadlineMs = 0.0;
    std::uint64_t intervalDeadlineExceedances = 0;
    // Successfully processed frames divided by this interval's wall time.
    // Interval-only, like every percentile in this struct: interval P95/P99
    // cannot be combined into a whole-run percentile.
    double achievedBScanRateHz = 0.0;

    double backgroundMeanMs = 0.0;
    double spectralPreprocessingMeanMs = 0.0;
    double fftMeanMs = 0.0;
    double imageFormationMeanMs = 0.0;
    // The total of the four stages above.
    // Excludes preview conversion and the preview download.
    double gpuPipelineMeanMs = 0.0;

    double previewConversionAmortizedMeanMs = 0.0;

    std::uint64_t previewsGenerated = 0;
    std::uint64_t intervalPreviews = 0;

    double nominalBScanRateHz = 0.0;
    // The configured target rate.
    double previewTargetRateHz = 0.0;
    // The rate actually achieved, measured from the wall clock.
    double previewRateHz = 0.0;

    // The device-to-host transfer.
    double previewDownloadMeanMs = 0.0;
    double previewDownloadMaxMs = 0.0;

    double previewHostFrameMeanMs = 0.0;
    double previewHostFrameMaxMs = 0.0;

    // GPU preview conversion.
    double previewConversionMeanMs = 0.0;

    std::uint64_t intervalEnFaceBScans = 0;
    double enFaceMeanMs = 0.0;
    double enFaceAmortizedMeanMs = 0.0;
    bool enFaceEnabled = false;
    std::uint64_t enFaceProjections = 0;
    std::uint64_t enFaceDiscarded = 0;

    // Total GPU time per B-scan: the reconstruction stages plus the amortized
    // display work (preview conversion and, when on, en face projection).
    double gpuProcessingMeanMs() const noexcept {
        return gpuPipelineMeanMs + previewConversionAmortizedMeanMs + enFaceAmortizedMeanMs;
    }

    // Processing CAPACITY implied by the mean worker-thread wall-clock
    // latency, in B-scans per second. NOT the camera acquisition rate, and
    // not a display frame rate.
    double cpuProcessingRateBScansPerSecond() const noexcept {
        return (processingMeanMs > 0.0) ? (1000.0 / processingMeanMs) : 0.0;
    }

    // Processing capacity implied by GPU computation alone. Same caveat: a
    // capacity, not a measured throughput.
    double gpuProcessingRateBScansPerSecond() const noexcept {
        const double meanMs = gpuProcessingMeanMs();
        return (meanMs > 0.0) ? (1000.0 / meanMs) : 0.0;
    }

    // Only populated while the scan is running.
    bool mccStatusValid = false;
    bool mccRunning = false;
    unsigned long long mccCurrentScanCount = 0;
    unsigned long long mccCurrentTotalCount = 0;
    long long mccCurrentIndex = 0;
};

double percentileMs(const std::vector<double>& sortedSamples, double fraction);

class DiagnosticsAccumulator {
private:
    // Worker-thread wall-clock latency of every processed B-scan in the
    // interval. Its size is the interval's sample count: the CPU figures and
    // the GPU stage means are divided by the same number of frames.
    std::vector<double> processingSamplesMs_;
    std::vector<double> stagingSamplesMs_;
    std::vector<double> uploadSamplesMs_;
    std::vector<double> serviceLatencySamplesMs_;
    std::uint64_t deadlineExceedances_;

    double backgroundSumMs_;
    double spectralPreprocessingSumMs_;
    double fftSumMs_;
    double imageFormationSumMs_;

    // Preview conversion has its own count, because only previewed B-scans
    // run the conversion.
    double previewConversionSumMs_;
    std::uint64_t convertedPreviews_;

    std::uint64_t previews_;
    double previewDownloadSumMs_;
    double previewDownloadMaxMs_;

    // En face GPU time and the B-scans it was measured on.
    double enFaceSumMs_;
    std::uint64_t enFaceBScans_;

    // Host frame preparation happens only when a frontend is listening, so it
    // is counted separately from the previews themselves.
    std::uint64_t hostFrames_;
    double previewHostFrameSumMs_;
    double previewHostFrameMaxMs_;

public:
    // Reserves room for a whole interval, so the live loop never reallocates.
    DiagnosticsAccumulator();

    // One processed B-scan: service latencies, deadline result, and GPU stage
    // times. Every sample vector therefore has exactly the same frame count.
    void addFrame(double processingMs, double stagingMs, double uploadMs, double serviceLatencyMs,
        bool deadlineExceeded, double backgroundMs, double spectralPreprocessingMs,
        double fftMs, double imageFormationMs);

    // The GPU preview conversion of one previewed B-scan.
    void addPreviewConversion(double conversionMs);

    // One generated preview and its device-to-host download.
    void addPreview(double downloadMs);

    // The host-side preview frame built for a frontend.
    void addPreviewHostFrame(double hostFrameMs);

    // The en face stage of one projected B-scan.
    void addEnFace(double enFaceMs);

    std::uint64_t frameCount() const noexcept {
        return static_cast<std::uint64_t>(processingSamplesMs_.size());
    }
    bool empty() const noexcept { return processingSamplesMs_.empty(); }
    std::uint64_t previews() const noexcept { return previews_; }
    // Reserved sample room, in frames.
    std::size_t sampleCapacity() const noexcept { return processingSamplesMs_.capacity(); }

    // Fills every interval field of `stats` from this interval alone, and
    // marks the interval complete only at exactly kDiagnosticsEveryNthFrame
    // frames. `elapsedSeconds` is the interval's wall-clock length and is used
    // for achieved B-scan and preview rates. Whole-run fields are left alone:
    // they belong to the caller.
    void summarize(OctSessionStats& stats, double elapsedSeconds);

    // Clears every accumulator while keeping the reserved sample room.
    void reset() noexcept;
};

// One live acquisition run.
// A session runs once. To acquire again, construct a new one.
class OctSession {
public:
    using StateCallback = std::function<void(OctSessionState)>;
    using StatsCallback = std::function<void(const OctSessionStats&)>;
    using LogCallback = std::function<void(OctLogLevel, const std::string&)>;

    using PreviewFramePtr = std::shared_ptr<const OctPreviewFrame>;
    using PreviewCallback = std::function<void(PreviewFramePtr)>;

private:
    OctSessionConfig config_;

    // Derived once at construction so frontends can report geometry before any hardware exists.
    std::size_t scanCycleSamples_;
    std::size_t volumeSampleCount_;
    std::size_t depthBins_;
    double nominalBScanRateHz_;
    FrameDimensions processingDims_;
    FrameDimensions acquisitionDims_;

    std::atomic<bool> stopRequested_;
    std::atomic<bool> saveRequested_;

    // packEnFaceControl(): the switch and the excluded depth in one word, so
    // the acquisition thread reads a consistent pair without a lock.
    std::atomic<std::uint64_t> enFaceControl_;

    PendingDispersionRequest pendingDispersion_;

    StateCallback stateCallback_;
    StatsCallback statsCallback_;
    PreviewCallback previewCallback_;
    LogCallback logCallback_;

    // Diagnostics, owned entirely by the thread running run().
    // Whole-run totals, which no report resets.
    std::uint64_t processedFrames_;
    std::uint64_t droppedFrames_;
    double runProcessingSumMs_;
    double runProcessingMaxMs_;
    std::uint64_t runDeadlineExceedances_;
    std::uint64_t previewsGenerated_;

    // The current interval. Reset after every report.
    DiagnosticsAccumulator diagnostics_;

    // Wall-clock start of the current diagnostics interval. Used only to
    // measure the preview rate actually achieved, never to select previews.
    std::chrono::steady_clock::time_point intervalStart_;

    void setState(OctSessionState state);
    void log(OctLogLevel level, const std::string& message);

public:
    explicit OctSession(const OctSessionConfig& config);
    ~OctSession();
    OctSession(const OctSession&) = delete;
    OctSession& operator=(const OctSession&) = delete;
    OctSession(OctSession&&) = delete;
    OctSession& operator=(OctSession&&) = delete;

    // Callbacks must be installed before run() and not changed during it.
    void setStateCallback(StateCallback callback) { stateCallback_ = std::move(callback); }
    void setStatsCallback(StatsCallback callback) { statsCallback_ = std::move(callback); }
    void setLogCallback(LogCallback callback) { logCallback_ = std::move(callback); }
    void setPreviewCallback(PreviewCallback callback) { previewCallback_ = std::move(callback); }

    const OctSessionConfig& config() const noexcept { return config_; }
    // leadInSamples + activeLines + flybackSamples: one B-scan, and
    // therefore one physical camera frame.
    std::size_t scanCycleSamples() const noexcept { return scanCycleSamples_; }

    double nominalBScanRateHz() const noexcept { return nominalBScanRateHz_; }

    // Physical row the reconstructed A-lines start at.
    std::size_t activeStartRow() const noexcept { return config_.leadInSamples; }
    // Samples for whole volume, the length of the AO waveform the MCC repeats.
    std::size_t volumeSampleCount() const noexcept { return volumeSampleCount_; }
    std::size_t depthBins() const noexcept { return depthBins_; }
    FrameDimensions processingDimensions() const noexcept { return processingDims_; }
    FrameDimensions acquisitionDimensions() const noexcept { return acquisitionDims_; }

    // Blocks until stop is requested or an error occurs. Throws on failure,
    // having already stopped BitFlow, stopped the MCC scan, and parked the
    // galvos in that order.
    void run();

    // Safe to call from any thread, including while run() is executing and
    // before it starts. The live loop notices at the next frame boundary.
    void requestStop() { stopRequested_.store(true); }
    bool stopRequested() const { return stopRequested_.load(); }

    // Arms the finite raw capture.
    void requestSave() { saveRequested_.store(true); }
    bool saveRequested() const { return saveRequested_.load(); }

    // Turns the live en face projection on or off and sets the excluded depth.
    void requestEnFace(bool enabled, std::size_t excludedDepthSamples);
    EnFaceControl enFaceControl() const;

    // Asks for a new dispersion pair to be used from the next B-scan on.
    void requestDispersion(float c2, float c3);

    // Takes the pending pair, if there is one, and clears it. Called by the
    // worker thread between B-scans.
    bool takePendingDispersion(float& c2, float& c3);
};

} // namespace oct
