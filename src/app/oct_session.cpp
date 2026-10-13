// The live OCT runtime. Built only when both BitFlow and MCC support are
// enabled, because it drives both.

#include "oct/oct_session.hpp"

#include "oct/bitflow_frame_source.hpp"
#include "oct/bitflow_geometry.hpp"
#include "oct/calibration_csv.hpp"
#include "oct/dispersion.hpp"
#include "oct/k_linearization.hpp"
#include "oct/mcc_scan_controller.hpp"
#include "oct/oct_pipeline.hpp"
#include "oct/oct_preview.hpp"
#include "oct/raw_capture.hpp"
#include "oct/raw_capture_writer.hpp"
#include "oct/scan_waveform.hpp"
#include "oct/spectral_window.hpp"
#include "oct/version.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <string>

namespace oct {

namespace {

constexpr std::uint64_t kDiagnosticsEveryNthFrame = 1000;

std::string toString(double value, int decimals = 3) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", decimals, value);
    return std::string(text);
}

std::string describeBytes(std::size_t bytes) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    return toString(static_cast<double>(bytes) / kGiB, 2) + " GB";
}

// Stops the hardware:
// BitFlow stops first so the line clock goes quiet, then the MCC scan, then the galvos are parked at 0 V.
class HardwareStopper {
private:
    BitFlowFrameSource& source_;
    MccScanController& scanController_;
    bool alreadyStopped_;

public:
    HardwareStopper(BitFlowFrameSource& source, MccScanController& scanController)
        : source_(source), scanController_(scanController), alreadyStopped_(false) {}

    ~HardwareStopper() {
        if (alreadyStopped_) {
            return;
        }

        try {
            source_.stop();
        } catch (...) {
        }

        try {
            scanController_.stopScanAndPark();
        } catch (...) {
        }
    }

    HardwareStopper(const HardwareStopper&) = delete;
    HardwareStopper& operator=(const HardwareStopper&) = delete;

    // The normal path, where a failure is worth reporting.
    void stopNow() {
        alreadyStopped_ = true;
        source_.stop();
        scanController_.stopScanAndPark();
    }
};

} // namespace

OctSession::OctSession(const OctSessionConfig& config)
    : config_(config),
    scanCycleSamples_(0),
    volumeSampleCount_(0),
    depthBins_(0),
    nominalBScanRateHz_(0.0),
    processingDims_{0, 0},
    acquisitionDims_{0, 0},
    stopRequested_(false),
    saveRequested_(false),
    processedFrames_(0),
    droppedFrames_(0),
    runProcessingSumMs_(0.0),
    runProcessingMaxMs_(0.0),
    previewsGenerated_(0),
    intervalPreviews_(0),
    intervalPreviewSumMs_(0.0),
    intervalPreviewMaxMs_(0.0),
    intervalHostFrameSumMs_(0.0),
    intervalHostFrameMaxMs_(0.0),
    intervalBackgroundSumMs_(0.0),
    intervalPreprocessingSumMs_(0.0),
    intervalFftSumMs_(0.0),
    intervalImageFormationSumMs_(0.0),
    intervalTimedFrames_(0),
    intervalPreviewConversionSumMs_(0.0),
    intervalTimedPreviews_(0),
    intervalStart_() {
    // Rejects an unusable configuration before anything else exists.
    validateOctSessionConfig(config_);

    const GalvoScanParameters scan = galvoScanFor(config_);

    scanCycleSamples_ = oct::scanCycleSamples(scan);
    volumeSampleCount_ = oct::volumeSampleCount(scan);
    depthBins_ = config_.spectralSamples / 2;
    nominalBScanRateHz_ = oct::nominalBScanRateHz(config_);
    processingDims_ = FrameDimensions{config_.spectralSamples, config_.activeLines};
    acquisitionDims_ = FrameDimensions{config_.spectralSamples, scanCycleSamples_};

    processingSamples_.reserve(kDiagnosticsEveryNthFrame);
}

OctSession::~OctSession() = default;

void OctSession::resetStageTiming() {
    intervalBackgroundSumMs_ = 0.0;
    intervalPreprocessingSumMs_ = 0.0;
    intervalFftSumMs_ = 0.0;
    intervalImageFormationSumMs_ = 0.0;
    intervalTimedFrames_ = 0;
    intervalPreviewConversionSumMs_ = 0.0;
    intervalTimedPreviews_ = 0;
}

void OctSession::setState(OctSessionState state) {
    if (stateCallback_) {
        stateCallback_(state);
    }
}

void OctSession::log(OctLogLevel level, const std::string& message) {
    if (logCallback_) {
        logCallback_(level, message);
    }
}

void OctSession::run() {
    setState(OctSessionState::Starting);

    const GalvoScanParameters scan = galvoScanFor(config_);

    // --- Capture memory ---------------------------------------------------
    std::unique_ptr<RawCaptureController> capture;

    if (rawCaptureEnabled(config_)) {
        const RawCapturePlan capturePlan = capturePlanFor(config_);

        if (capturePlan.samplesPerBScan != processingDims_.sampleCount()) {
            throw ProcessingError("capture B-scan size does not match the processing dimensions");
        }

        capture.reset(new RawCaptureController(capturePlan));

        log(OctLogLevel::Info, "capture configured for " + std::to_string(capturePlan.volumes) +
            " volume(s) x " + std::to_string(capturePlan.bScansPerVolume) + " B-scan(s) = " +
            std::to_string(capturePlan.targetFrames) + " B-scans; reserved " +
            describeBytes(capturePlan.totalCaptureBytes));
    } else {
        log(OctLogLevel::Info, "raw capture disabled for this Free Run");
    }

    // --- One-time initialization ------------------------------------------
    const std::vector<double> phase = readCalibrationCsv(config_.calibrationPath.c_str(), config_.spectralSamples);
    const InterpolationMap interpolationMap = buildInterpolationMap(phase);
    const SpectralWindow window = SpectralWindow::hann(config_.spectralSamples);
    const DispersionCoefficients dispersion(config_.c2, config_.c3);

    CudaOctPipeline pipeline(processingDims_, interpolationMap, window, dispersion);

    // The one reusable transfer destination for the preview download. Purely
    // a CUDA staging buffer owned by this thread: it is never handed to a
    // frontend, so it needs no mutex, no state, and no shared ownership. As a
    // local, its lifetime is exactly this run.
    cuda_helpers::PinnedHostBuffer previewDownloadBuffer("OCT preview download", pipeline.previewSampleCount());
    std::uint8_t* const previewDownloadPixels = static_cast<std::uint8_t*>(previewDownloadBuffer.get());

    log(OctLogLevel::Info, "preview: " + std::to_string(pipeline.previewWidth()) + " x " +
        std::to_string(pipeline.previewHeight()) + " 8-bit");

    // Per-run, so a stop and start always begins a fresh phase. Built from
    // the derived B-scan rate, which needs the validated scan geometry.
    PreviewScheduler previewScheduler(nominalBScanRateHz_, config_.previewRateHz);

    const std::vector<double> xWaveform = buildGalvoXWaveform(scan);
    const std::vector<double> yWaveform = buildGalvoYWaveform(scan);

    // Declaration order is the shutdown order: source is destroyed before
    // scanController, so BitFlow always stops before the MCC is torn down.
    // The MCC repeats one whole volume.
    MccScanController scanController(volumeSampleCount_, xWaveform, yWaveform);
    BitFlowFrameSource source(0, acquisitionDims_);

    log(OctLogLevel::Info, "scan: " + std::to_string(config_.yStepsPerVolume) +
        " Y step(s) x " + std::to_string(config_.bScansPerYStep) + " B-scan(s) per step = " +
        std::to_string(totalBScansPerVolume(config_)) + " B-scan(s) per volume, " +
        std::to_string(scanCycleSamples_) + " samples per B-scan (" +
        std::to_string(config_.leadInSamples) + " lead-in + " +
        std::to_string(config_.activeLines) + " active + " +
        std::to_string(config_.flybackSamples) + " flyback), " +
        std::to_string(volumeSampleCount_) + " per volume");

    log(OctLogLevel::Info, "galvo X: " +
        toString(config_.xMinVolts + config_.xOffsetVolts) + " .. " +
        toString(config_.xMaxVolts + config_.xOffsetVolts) + " V active, from " +
        toString(galvoXLeadInStartVolts(scan)) + " V at the lead-in start (offset " +
        toString(config_.xOffsetVolts) + " V)");
    log(OctLogLevel::Info, "galvo Y: " +
        toString(galvoYPosition(scan, 0)) + " .. " +
        toString(galvoYPosition(scan, config_.yStepsPerVolume - 1)) + " V (offset " +
        toString(config_.yOffsetVolts) + " V)");

    // The engine does not program the camera: this rate is what the operator
    // says the camera was set to with SimpleCom (w tper / w tint). If the two
    // disagree, every rate derived below is wrong by the same factor.
    log(OctLogLevel::Info, "camera A-line rate: " + toString(config_.aLineRateHz / 1000.0, 1) +
        " kHz (declared; configure camera externally)");
    // The physical frame height is already in the scan line above.
    log(OctLogLevel::Info, "physical B-scan rate: " + toString(nominalBScanRateHz_, 1) + " Hz");
    // A target, not a guarantee: the achieved rate cannot exceed the B-scan
    // rate, and a busy display path lowers it further.
    log(OctLogLevel::Info, "preview target: " + toString(config_.previewRateHz, 1) + " Hz (" +
        toString(previewScheduler.effectivePreviewRateHz(), 1) + " Hz effective)");

    log(OctLogLevel::Info, "dma buffers: " + std::to_string(source.bufferCount()));
    log(OctLogLevel::Info, "frame bytes: " + std::to_string(source.frameBytes()));

    log(OctLogLevel::Info, "warming up the CUDA pipeline");
    pipeline.warmUp();

    // --- Start ------------------------------------------------------------
    // The AO engine arms and then waits at waveform sample 0, because XDPCR
    // receives no pulses until the Axion releases the gate.
    HardwareStopper stopper(source, scanController);

    scanController.startScanFromPark();

    log(OctLogLevel::Info, "starting BitFlow acquisition");
    source.start();

    // The first acquired frame is intentionally discarded. Its EOF releases
    // the Axion line-clock gate so the next frame's first LVAL clocks MCC AO
    // sample 0. It is dropped before frame-ID bookkeeping begins, so its ID
    // becomes the baseline for gap detection rather than being reported as a
    // gap. It is also dropped before the capture controller sees anything.
    std::uint32_t lastFrameId = 0;
    bool haveLastFrameId = false;
    {
        const AcquiredFrame syncFrame = source.nextFrame();
        lastFrameId = syncFrame.frameId;
        haveLastFrameId = true;
        log(OctLogLevel::Info, "discarded synchronization frame " + std::to_string(syncFrame.frameId) +
            " (its EOF releases the line-clock gate)");
    }

    setState(OctSessionState::Running);

    // Only the diagnostics interval is wall-clock based. Preview selection is
    // not: the scheduler counts B-scans.
    intervalStart_ = std::chrono::steady_clock::now();

    // Drains one reporting interval. Runs on this thread only.
    auto reportDiagnostics = [&](bool includeMcc) {
        if (!statsCallback_ || processingSamples_.empty()) {
            processingSamples_.clear();
            intervalPreviews_ = 0;
            intervalPreviewSumMs_ = 0.0;
            intervalPreviewMaxMs_ = 0.0;
            intervalStart_ = std::chrono::steady_clock::now();
            return;
        }

        // Closes the interval before any sorting or reporting work, so the
        // measured preview rate covers acquisition only.
        const std::chrono::steady_clock::time_point intervalEnd =
            std::chrono::steady_clock::now();

        // Sorted in place
        std::sort(processingSamples_.begin(), processingSamples_.end());

        double intervalSumMs = 0.0;
        for (std::size_t i = 0; i < processingSamples_.size(); i++) {
            intervalSumMs += processingSamples_[i];
        }

        OctSessionStats stats;
        stats.processedFrames = processedFrames_;
        stats.droppedFrames = droppedFrames_;
        stats.runProcessingMeanMs = (processedFrames_ == 0) ? 0.0 : runProcessingSumMs_ / static_cast<double>(processedFrames_);
        stats.runProcessingMaxMs = runProcessingMaxMs_;

        stats.intervalFrames = static_cast<std::uint64_t>(processingSamples_.size());
        stats.processingMeanMs = intervalSumMs / static_cast<double>(processingSamples_.size());
        stats.processingMaxMs = processingSamples_.back();
        stats.processingP95Ms = percentileMs(processingSamples_, 0.95);
        stats.processingP99Ms = percentileMs(processingSamples_, 0.99);

        if (intervalTimedFrames_ > 0) {
            const double frames = static_cast<double>(intervalTimedFrames_);
            stats.backgroundMeanMs = intervalBackgroundSumMs_ / frames;
            stats.spectralPreprocessingMeanMs = intervalPreprocessingSumMs_ / frames;
            stats.fftMeanMs = intervalFftSumMs_ / frames;
            stats.imageFormationMeanMs = intervalImageFormationSumMs_ / frames;
            stats.gpuPipelineMeanMs = stats.backgroundMeanMs + stats.spectralPreprocessingMeanMs +
                stats.fftMeanMs + stats.imageFormationMeanMs;
        }

        // Divided by the previews actually generated, never by the frame count.
        if (intervalTimedPreviews_ > 0) {
            stats.previewConversionMeanMs =
                intervalPreviewConversionSumMs_ / static_cast<double>(intervalTimedPreviews_);
        }

        stats.previewConversionAmortizedMeanMs =
            amortizedPreviewConversionMeanMs(intervalPreviewConversionSumMs_, intervalTimedFrames_);

        stats.previewsGenerated = previewsGenerated_;
        stats.intervalPreviews = intervalPreviews_;
        stats.nominalBScanRateHz = nominalBScanRateHz_;
        stats.previewTargetRateHz = config_.previewRateHz;

        const double intervalSeconds =
            std::chrono::duration<double>(intervalEnd - intervalStart_).count();
        stats.previewRateHz = previewRateHzOver(intervalPreviews_, intervalSeconds);

        if (intervalPreviews_ > 0) {
            stats.previewDownloadMeanMs = intervalPreviewSumMs_ / static_cast<double>(intervalPreviews_);
            stats.previewDownloadMaxMs = intervalPreviewMaxMs_;
            stats.previewHostFrameMeanMs = intervalHostFrameSumMs_ / static_cast<double>(intervalPreviews_);
            stats.previewHostFrameMaxMs = intervalHostFrameMaxMs_;
        }

        if (includeMcc) {
            const MccScanStatus mccStatus = scanController.status();
            stats.mccStatusValid = true;
            stats.mccRunning = mccStatus.running;
            stats.mccCurrentScanCount = mccStatus.currentScanCount;
            stats.mccCurrentTotalCount = mccStatus.currentTotalCount;
            stats.mccCurrentIndex = mccStatus.currentIndex;
        }

        statsCallback_(stats);

        // clear() keeps the reserved capacity, so no reallocation happens.
        processingSamples_.clear();
        intervalPreviews_ = 0;
        intervalPreviewSumMs_ = 0.0;
        intervalPreviewMaxMs_ = 0.0;
        intervalHostFrameSumMs_ = 0.0;
        intervalHostFrameMaxMs_ = 0.0;
        intervalStart_ = intervalEnd;
        resetStageTiming();
    };

    // --- Live loop --------------------------------------------------------
    bool captureAborted = false;
    std::string captureAbortReason;
    std::uint32_t captureFirstFrameId = 0;
    bool captureFirstFrameIdValid = false;

    while (!stopRequested_.load()) {
        // --- Live dispersion ----------------------------------------------
        float requestedC2 = 0.0f;
        float requestedC3 = 0.0f;
        if (takePendingDispersion(requestedC2, requestedC3)) {
            // Rebuilds and re-uploads one coefficient array.
            if (pipeline.setDispersion(DispersionCoefficients(requestedC2, requestedC3))) {
                log(OctLogLevel::Info, "dispersion updated: c2=" + toString(requestedC2, 3) +
                    ", c3=" + toString(requestedC3, 3));
            }
        }

        const AcquiredFrame acquired = source.nextFrame();

        std::uint32_t missed = 0;
        if (haveLastFrameId) {
            const std::uint32_t gap = frameIdGap(lastFrameId, acquired.frameId);
            if (gap != 1) {
                missed = (gap == 0) ? 0 : gap - 1;
                droppedFrames_ += missed;
                log(OctLogLevel::Warning, "expected frame " + std::to_string(lastFrameId + 1) +
                    ", received frame " + std::to_string(acquired.frameId));
            }
        }

        lastFrameId = acquired.frameId;
        haveLastFrameId = true;

        if (capture) {
            // A gap while capturing is not allowed.
            if (missed != 0 && capture->isCapturing()) {
                captureAborted = true;
                captureAbortReason = "missed " + std::to_string(missed) + " frame(s) after " +
                    std::to_string(capture->capturedBScans()) + " of " +
                    std::to_string(capture->plan().targetFrames) + " B-scans";
                break;
            }

            if (missed != 0) {
                capture->skipMissedFrames(static_cast<std::size_t>(missed));
            }

            if (saveRequested_.load() && capture->arm()) {
                log(OctLogLevel::Info, "capture armed, waiting for the next complete volume");
            }
        }

        // Decided before processing, and asked exactly once per acquired
        // B-scan: this frame either is a preview frame or is not. No clock is
        // read, so CPU jitter cannot move the selection.
        const bool generatePreview = previewScheduler.due();

        // The reconstructed window: activeLines rows starting after the
        // lead-in. Raw capture saves exactly these rows, so it is derived
        // from the same view rather than from the frame's base pointer.
        const CudaRawFrameView activeFrame =
            activeView(acquired.frame, config_.leadInSamples, processingDims_);

        // --- Raw capture copy ---------------------------------------------
        if (capture) {
            std::uint16_t* const captureDestination = capture->destinationForCurrentFrame();
            if (captureDestination != nullptr) {
                if (!captureFirstFrameIdValid) {
                    captureFirstFrameIdValid = true;
                    captureFirstFrameId = acquired.frameId;
                    log(OctLogLevel::Info, "capturing " + std::to_string(capture->plan().volumes) +
                        " volume(s) (" + std::to_string(capture->plan().targetFrames) + " B-scans)");
                }

                std::memcpy(captureDestination, activeFrame.data(), capture->plan().bytesPerBScan);
            }
        }

        const auto processingStart = std::chrono::steady_clock::now();
        pipeline.processToDevice(activeFrame, generatePreview);

        double previewDownloadMs = 0.0;
        if (generatePreview) {
            const auto previewStart = std::chrono::steady_clock::now();
            pipeline.downloadPreview(previewDownloadPixels, pipeline.previewSampleCount());
            const auto previewEnd = std::chrono::steady_clock::now();

            previewDownloadMs =
                std::chrono::duration<double, std::milli>(previewEnd - previewStart).count();
        }

        const auto processingEnd = std::chrono::steady_clock::now();
        const double processingMs =
            std::chrono::duration<double, std::milli>(processingEnd - processingStart).count();

        processedFrames_++;

        processingSamples_.push_back(processingMs);
        runProcessingSumMs_ += processingMs;
        if (processingMs > runProcessingMaxMs_) {
            runProcessingMaxMs_ = processingMs;
        }

        // GPU stage times for this frame.
        const OctPipelineTiming& timing = pipeline.lastTiming();
        intervalBackgroundSumMs_ += timing.backgroundMs;
        intervalPreprocessingSumMs_ += timing.spectralPreprocessingMs;
        intervalFftSumMs_ += timing.fftMs;
        intervalImageFormationSumMs_ += timing.imageFormationMs;
        intervalTimedFrames_++;

        if (timing.previewGenerated) {
            intervalPreviewConversionSumMs_ += timing.previewConversionMs;
            intervalTimedPreviews_++;
        }

        if (generatePreview) {
            previewsGenerated_++;
            intervalPreviews_++;
            intervalPreviewSumMs_ += previewDownloadMs;
            if (previewDownloadMs > intervalPreviewMaxMs_) {
                intervalPreviewMaxMs_ = previewDownloadMs;
            }

            if (previewCallback_) {
                const std::size_t spectrumALine = config_.activeLines / 2;
                const std::uint16_t* const spectrumSource =
                    activeFrame.data() + spectrumALine * config_.spectralSamples;

                const auto copyStart = std::chrono::steady_clock::now();
                const PreviewFramePtr frame = makeOctPreviewFrame(previewDownloadPixels,
                    pipeline.previewWidth(), pipeline.previewHeight(),
                    spectrumSource, config_.spectralSamples, spectrumALine);
                const auto copyEnd = std::chrono::steady_clock::now();

                const double hostFrameMs =
                    std::chrono::duration<double, std::milli>(copyEnd - copyStart).count();
                intervalHostFrameSumMs_ += hostFrameMs;
                if (hostFrameMs > intervalHostFrameMaxMs_) {
                    intervalHostFrameMaxMs_ = hostFrameMs;
                }

                previewCallback_(frame);
            }
            // With no callback installed nothing more happens; the frame was
            // still converted and downloaded.
        }

        if ((processedFrames_ % kDiagnosticsEveryNthFrame) == 0) {
            reportDiagnostics(true);
        }

        if (capture) {
            capture->completeCurrentFrame();

            if (capture->isComplete()) {
                log(OctLogLevel::Info, "capture complete, stopping acquisition");
                break;
            }
        }
    }

    // --- Shutdown ---------------------------------------------------------
    setState(OctSessionState::Stopping);

    // Pin 50 is forced LOW by source.stop() before the MCC AO stream is
    // stopped, so XDPCR cannot consume samples during MCC teardown and the
    // parking writes drive a channel nothing else is writing.
    stopper.stopNow();

    // Whatever accumulated since the last full interval. The MCC block is
    // omitted because the scan has already been stopped.
    reportDiagnostics(false);

    // --- Capture outcome --------------------------------------------------
    if (!capture) {
        // Nothing was reserved, therefore nothing to release or write.
    } else if (captureAborted) {
        log(OctLogLevel::Warning, "capture aborted after " + std::to_string(capture->capturedBScans()) +
            " / " + std::to_string(capture->plan().targetFrames) + " B-scans (" + captureAbortReason +
            "). No data was saved.");

        capture->release();
    } else if (capture->isComplete()) {
        setState(OctSessionState::Writing);
        log(OctLogLevel::Info, "writing raw dataset");

        // Releases the capture buffer however the write ends.
        struct CaptureRelease {
            RawCaptureController& capture;
            ~CaptureRelease() { capture.release(); }
        } captureRelease{*capture};

        const std::time_t now = std::time(nullptr);
        const std::filesystem::path outputDirectory(config_.outputDirectory);
        const std::filesystem::path stem = reserveCapturePath(outputDirectory, makeCaptureBasename(now));
        const std::filesystem::path rawPath = std::filesystem::path(stem).concat(".raw");
        const std::filesystem::path jsonPath = std::filesystem::path(stem).concat(".json");

        writeRawCapture(rawPath, capture->data(), capture->sampleCount());

        RawCaptureMetadata metadata;
        metadata.rawFilename = rawPath.filename().string();
        metadata.timestampUtc = formatTimestampUtc(now);
        metadata.volumes = capture->plan().volumes;
        metadata.yStepsPerVolume = config_.yStepsPerVolume;
        metadata.bScansPerYStep = config_.bScansPerYStep;
        metadata.bScansPerVolume = capture->plan().bScansPerVolume;
        metadata.totalBScans = capture->plan().targetFrames;
        metadata.spectralSamplesPerALine = capture->plan().spectralSamples;
        metadata.activeALinesPerBScan = capture->plan().activeLines;
        metadata.leadInALines = config_.leadInSamples;
        metadata.flybackALines = config_.flybackSamples;
        metadata.physicalALinesPerCameraFrame = scanCycleSamples_;
        metadata.cameraBitDepth = kBitFlowBitsPerPixel;
        metadata.xMinVolts = config_.xMinVolts;
        metadata.xMaxVolts = config_.xMaxVolts;
        metadata.yAmplitudeVolts = config_.yAmplitudeVolts;
        metadata.xOffsetVolts = config_.xOffsetVolts;
        metadata.yOffsetVolts = config_.yOffsetVolts;
        metadata.dispersionC2 = config_.c2;
        metadata.dispersionC3 = config_.c3;
        metadata.calibrationPath = config_.calibrationPath;
        metadata.engineName = kEngineName;
        metadata.engineVersion = kEngineVersion;
        metadata.firstFrameId = captureFirstFrameId;
        metadata.firstFrameIdValid = captureFirstFrameIdValid;

        writeCaptureMetadata(jsonPath, metadata);

        log(OctLogLevel::Info, "saved " + rawPath.string() + " and " + jsonPath.string());
    } else {
        // If stopped before the capture finished, whether it was Inactive or
        // still Armed. Reserved memory is handed back and nothing is written.
        if (capture->state() != CaptureState::Inactive) {
            log(OctLogLevel::Info, "stopped while the capture was " +
                std::string(captureStateName(capture->state())) + ". No data was saved.");
        }

        capture->release();
    }

    setState(OctSessionState::Stopped);
    const double runMeanMs =
        (processedFrames_ == 0) ? 0.0 : runProcessingSumMs_ / static_cast<double>(processedFrames_);
    // A processing capacity implied by the mean latency, not the camera rate.
    const double runRate = (runMeanMs > 0.0) ? (1000.0 / runMeanMs) : 0.0;

    log(OctLogLevel::Info, "stopped after " + std::to_string(processedFrames_) + " frames (" +
        std::to_string(droppedFrames_) + " missed), processing mean " +
        toString(runMeanMs, 2) + " ms (" + toString(runRate, 0) + " B-scans/s), max " +
        toString(runProcessingMaxMs_, 2) + " ms");
}

} // namespace oct
