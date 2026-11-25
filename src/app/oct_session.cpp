// The live OCT runtime. Built only when a complete live hardware pair is
// enabled: BitFlow and MCC on the Jetson, or Sapera and NI-DAQmx on the
// Windows workstation (see live_hardware.hpp).

#include "oct/oct_session.hpp"

#include "live_hardware.hpp"

#include "oct/bitflow_geometry.hpp"
#include "oct/calibration_csv.hpp"
#include "oct/dispersion.hpp"
#include "oct/en_face.hpp"
#include "oct/k_linearization.hpp"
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
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

namespace oct {

namespace {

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
// acquisition stops first so the line clock goes quiet, then the scan output, then the galvos are parked at 0 V.
class HardwareStopper {
private:
    LiveFrameSource& source_;
    LiveScanController& scanController_;
    bool alreadyStopped_;

public:
    HardwareStopper(LiveFrameSource& source, LiveScanController& scanController)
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
        std::exception_ptr firstFailure;

        try {
            source_.stop();
        } catch (...) {
            firstFailure = std::current_exception();
        }

        // Parking is still attempted when acquisition shutdown reports
        // an error. This is especially important for unattended runs.
        try {
            scanController_.stopScanAndPark();
        } catch (...) {
            if (!firstFailure) {
                firstFailure = std::current_exception();
            }
        }

        alreadyStopped_ = true;
        if (firstFailure) {
            std::rethrow_exception(firstFailure);
        }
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
    enFaceControl_(0),
    processedFrames_(0),
    droppedFrames_(0),
    runProcessingSumMs_(0.0),
    runProcessingMaxMs_(0.0),
    runDeadlineExceedances_(0),
    previewsGenerated_(0),
    diagnostics_(),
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

    EnFaceControl enFace;
    enFace.enabled = config_.enFaceEnabled;
    enFace.excludedDepthSamples = config_.enFaceExcludedDepthSamples;
    enFaceControl_.store(packEnFaceControl(enFace), std::memory_order_release);

    // The accumulator reserved a whole interval in its own constructor.
}

OctSession::~OctSession() = default;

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

    // Platform hardware settings, validated before anything is reserved or
    // opened. Empty on the Jetson.
    const LiveHardwareSettings hardware = loadLiveHardwareSettings();
    const std::string hardwareDescription = describeLiveHardware(hardware);
    if (!hardwareDescription.empty()) {
        log(OctLogLevel::Info, hardwareDescription);
    }

    // --- Capture memory ---------------------------------------------------
    std::unique_ptr<RawCaptureController> capture;
    VolumeIntervalSchedule captureSchedule;

    if (rawCaptureEnabled(config_)) {
        captureSchedule = volumeIntervalScheduleFor(config_);
        const RawCapturePlan capturePlan = capturePlanFor(config_);

        if (capturePlan.samplesPerBScan != processingDims_.sampleCount()) {
            throw ProcessingError("capture B-scan size does not match the processing dimensions");
        }

        capture.reset(new RawCaptureController(capturePlan));

        log(OctLogLevel::Info, "capture configured for " + std::to_string(capturePlan.volumes) +
            " volume(s) x " + std::to_string(capturePlan.bScansPerVolume) + " B-scan(s) = " +
            std::to_string(capturePlan.targetFrames) + " B-scans; reserved " +
            describeBytes(capturePlan.totalCaptureBytes));

        // Only saved volumes take memory: the skipped ones are counted.
        log(OctLogLevel::Info, "volume interval: requested " +
            toString(captureSchedule.requestedIntervalSeconds, 6) + " s, actual " +
            toString(captureSchedule.actualIntervalSeconds, 6) + " s (" +
            std::to_string(captureSchedule.skippedVolumesPerInterval) + " skipped volume(s) of " +
            toString(captureSchedule.volumeDurationSeconds, 6) + " s); estimated acquisition " +
            toString(captureSchedule.estimatedTotalSeconds, 3) + " s from the first saved volume");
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

    // --- En face ------------------------------------------------------------
    // A visualization feature: it exists only when a frontend displays
    // images. Its few buffers are allocated here, before the warm-up, whether
    // or not it starts enabled, so turning it on mid-run allocates nothing.
    // A display-free run never allocates, launches, or downloads anything
    // for it.
    const bool enFaceAvailable = static_cast<bool>(previewCallback_);
    EnFaceAssembler enFaceAssembler(enFaceGeometryFor(config_));
    if (enFaceAvailable) {
        pipeline.enableEnFaceProjection(config_.yStepsPerVolume, config_.bScansPerYStep);
        log(OctLogLevel::Info, "en face: " + std::to_string(pipeline.enFaceWidth()) + " x " +
            std::to_string(pipeline.enFaceHeight()) + " 8-bit (active A-lines x Y steps, " +
            std::to_string(config_.bScansPerYStep) + " repeat(s) averaged per row)");
    } else {
        log(OctLogLevel::Info, "en face unavailable: no preview callback, so no en face projection");
    }

    // Per-run, so a stop and start always begins a fresh phase. Built from
    // the derived B-scan rate, which needs the validated scan geometry.
    PreviewScheduler previewScheduler(nominalBScanRateHz_, config_.previewRateHz);

    const std::vector<double> xWaveform = buildGalvoXWaveform(scan);
    const std::vector<double> yWaveform = buildGalvoYWaveform(scan);

    // Declaration order is the shutdown order: source is destroyed before
    // scanController, so acquisition always stops before the scan output is
    // torn down. The scan output repeats one whole volume.
    LiveScanController scanController =
        makeLiveScanController(hardware, config_, scan, volumeSampleCount_, xWaveform, yWaveform);
    LiveFrameSource source = makeLiveFrameSource(hardware, config_, scan, acquisitionDims_);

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

    // On the Jetson the engine does not program the camera: this rate is what
    // the operator says the camera was set to with SimpleCom (w tper / w tint).
    // On the Windows workstation it has just been programmed as the Sapera
    // internal line-trigger frequency (see live_hardware.hpp). Either way, if
    // it disagrees with the physical clock, every rate derived below is wrong
    // by the same factor.
    log(OctLogLevel::Info, "camera A-line rate: " + toString(config_.aLineRateHz / 1000.0, 1) +
        " kHz (" + std::string(kLiveALineRateNote) + ")");
    {
        bool lineTriggerWarning = false;
        const std::string lineTrigger = describeLiveFrameSource(source, lineTriggerWarning);
        if (!lineTrigger.empty()) {
            log(lineTriggerWarning ? OctLogLevel::Warning : OctLogLevel::Info, lineTrigger);
        }
    }
    // The physical frame height is already in the scan line above.
    log(OctLogLevel::Info, "physical B-scan rate: " + toString(nominalBScanRateHz_, 1) + " Hz");
    // A target, not a guarantee: the achieved rate cannot exceed the B-scan
    // rate, and a busy display path lowers it further.
    if (previewCallback_) {
        log(OctLogLevel::Info, "preview target: " + toString(config_.previewRateHz, 1) + " Hz (" +
            toString(previewScheduler.effectivePreviewRateHz(), 1) + " Hz effective)");
    } else {
        log(OctLogLevel::Info, "preview disabled: no preview callback, so no preview conversion or download");
    }

    log(OctLogLevel::Info, "dma buffers: " + std::to_string(source.bufferCount()));
    log(OctLogLevel::Info, "frame bytes: " + std::to_string(source.frameBytes()));

    log(OctLogLevel::Info, "warming up the CUDA pipeline");
    pipeline.warmUp();

    // --- Start ------------------------------------------------------------
    // The AO engine arms and then waits at waveform sample 0, because XDPCR
    // receives no pulses until the Axion releases the gate.
    HardwareStopper stopper(source, scanController);

    scanController.startScanFromPark();

    log(OctLogLevel::Info, std::string("starting ") + kLiveAcquisitionName + " acquisition");
    // The origin of the captured volumes' host timestamps: before the first
    // frame can complete.
    const std::chrono::steady_clock::time_point acquisitionStart = std::chrono::steady_clock::now();
    source.start();

    // On the Jetson the first acquired frame is intentionally discarded. Its EOF releases
    // the Axion line-clock gate so the next frame's first LVAL clocks MCC AO
    // sample 0. It is dropped before frame-ID bookkeeping begins, so its ID
    // becomes the baseline for gap detection rather than being reported as a
    // gap. It is also dropped before the capture controller sees anything.
    std::uint32_t lastFrameId = 0;
    bool haveLastFrameId = false;
    if constexpr (kLiveDiscardsSynchronizationFrame) {
        const LiveAcquiredFrame syncFrame = source.nextFrame();
        lastFrameId = syncFrame.frameId;
        haveLastFrameId = true;
        log(OctLogLevel::Info, "discarded synchronization frame " + std::to_string(syncFrame.frameId) +
            " (its EOF releases the line-clock gate)");
    } else {
        // No synchronization frame: the first frame is B-scan 0 of the
        // volume. The baseline sits one ID before it, so a frame lost ahead
        // of the first delivered one is still a counted gap and raw capture
        // stays aligned to the volume.
        lastFrameId = kLiveFirstFrameId - 1u;
        haveLastFrameId = true;
    }

    setState(OctSessionState::Running);

    // Physical B-scans since acquisition started, dropped frames included:
    // the hardware-derived position of each captured volume in the scan.
    std::uint64_t physicalBScans = 0;

    // The newest finished projection, attached to every preview until the
    // next one completes. Reset whenever it no longer matches what the
    // operator asked for, so a stale image is never shown.
    std::shared_ptr<const OctEnFaceFrame> latestEnFace;
    bool enFacePending = false;
    std::size_t pendingEnFaceExcluded = 0;
    EnFaceControl lastEnFaceControl;
    bool haveEnFaceControl = false;

    // Only the diagnostics interval is wall-clock based. Preview selection is
    // not: the scheduler counts B-scans.
    intervalStart_ = std::chrono::steady_clock::now();

    // Drains one reporting interval. Runs on this thread only.
    // `complete` reports are the ones triggered every
    // kDiagnosticsEveryNthFrame frames; the one at shutdown covers whatever
    // has accumulated since and says so through stats.intervalComplete.
    auto reportDiagnostics = [&](bool includeMcc,
                                 std::chrono::steady_clock::time_point intervalEnd) {
        // The caller closes the interval before sorting, reporting, or
        // hardware shutdown. This keeps achieved acquisition rate free of
        // shutdown time while normal reporting overhead remains part of the
        // following interval's sustained wall-clock rate.
        const double intervalSeconds = std::chrono::duration<double>(intervalEnd - intervalStart_).count();

        if (statsCallback_ && !diagnostics_.empty()) {
            OctSessionStats stats;

            // Whole-run figures, which no report resets.
            stats.processedFrames = processedFrames_;
            stats.droppedFrames = droppedFrames_;
            stats.runProcessingMeanMs = (processedFrames_ == 0)
                ? 0.0
                : runProcessingSumMs_ / static_cast<double>(processedFrames_);
            stats.runProcessingMaxMs = runProcessingMaxMs_;
            stats.runDeadlineExceedances = runDeadlineExceedances_;
            stats.previewsGenerated = previewsGenerated_;
            stats.nominalBScanRateHz = nominalBScanRateHz_;
            stats.deadlineMs = 1000.0 / nominalBScanRateHz_;
            stats.previewTargetRateHz = config_.previewRateHz;
            stats.enFaceEnabled = enFaceAvailable && enFaceControl().enabled;
            stats.enFaceProjections = enFaceAssembler.completedProjections();
            stats.enFaceDiscarded = enFaceAssembler.discardedProjections();

            // Everything else comes from this interval's samples alone.
            diagnostics_.summarize(stats, intervalSeconds);

            if (includeMcc) {
                const LiveScanStatus mccStatus = scanController.status();
                stats.mccStatusValid = true;
                stats.mccRunning = mccStatus.running;
                stats.mccCurrentScanCount = mccStatus.currentScanCount;
                stats.mccCurrentTotalCount = mccStatus.currentTotalCount;
                stats.mccCurrentIndex = mccStatus.currentIndex;
            }

            statsCallback_(stats);
        }

        // Reset whether or not anything was reported.
        diagnostics_.reset();
        intervalStart_ = intervalEnd;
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

        const LiveAcquiredFrame acquired = source.nextFrame();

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
        physicalBScans += static_cast<std::uint64_t>(missed) + 1u;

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

        // --- En face position ----------------------------------------------
        // Every reconstructed B-scan is considered, not only the previewed
        // ones, and raw capture does not influence it: it keeps assembling
        // while capture is off, armed, capturing, or waiting out an interval.
        EnFaceFrameStep enFaceStep;
        if (enFaceAvailable) {
            const EnFaceControl control = enFaceControl();
            if (!haveEnFaceControl || control.enabled != lastEnFaceControl.enabled ||
                control.excludedDepthSamples != lastEnFaceControl.excludedDepthSamples) {
                if (control.enabled) {
                    log(OctLogLevel::Info, "en face on, excluding the first " +
                        std::to_string(control.excludedDepthSamples) +
                        " depth sample(s); the first projection starts at the next volume boundary");
                } else if (haveEnFaceControl) {
                    log(OctLogLevel::Info, "en face off");
                }
                lastEnFaceControl = control;
                haveEnFaceControl = true;
            }

            if (latestEnFace && (!control.enabled ||
                    latestEnFace->excludedDepthSamples != control.excludedDepthSamples)) {
                latestEnFace.reset();
            }
            if (enFacePending && (!control.enabled || pendingEnFaceExcluded != control.excludedDepthSamples)) {
                enFacePending = false;
            }

            // Discards an incomplete projection after a gap; the gap itself
            // was logged above.
            enFaceStep = enFaceAssembler.next(physicalBScans - 1u, control);
        }

        // Decided before processing, and asked exactly once per acquired
        // B-scan: this frame either is a preview frame or is not. No clock is
        // read, so CPU jitter cannot move the selection.
        // A frontend that does not install a preview callback is genuinely
        // display-free: it does not run preview conversion or download a
        // preview. GUI and web frontends install the callback before run(),
        // so their existing scheduling and behavior are unchanged.
        const bool generatePreview = previewCallback_ && previewScheduler.due();

        // The reconstructed window: activeLines rows starting after the
        // lead-in. Raw capture saves exactly these rows, so it is derived
        // from the same view rather than from the frame's base pointer.
        const CudaRawFrameView activeFrame =
            activeView(acquired.frame, config_.leadInSamples, processingDims_);

        // The same active rows, for reads on the host. On the Jetson this is
        // activeFrame.data() itself; on Windows activeFrame is the GPU copy
        // and this is the grabber buffer it was copied from.
        const std::uint16_t* const activeHostSamples =
            liveHostSamples(acquired) + config_.leadInSamples * config_.spectralSamples;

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

                if (capture->currentFrameStartsVolume()) {
                    CapturedVolumeStart start;
                    start.frameId = acquired.frameId;
                    start.physicalBScanIndex = physicalBScans - 1u;
                    start.hostTimeSeconds = std::chrono::duration<double>(
                        acquired.frameReadyAt - acquisitionStart).count();
                    capture->recordVolumeStart(start);
                }

                std::memcpy(captureDestination, activeHostSamples, capture->plan().bytesPerBScan);
            }
        }

        const auto processingStart = std::chrono::steady_clock::now();
        pipeline.processToDevice(activeFrame, generatePreview, enFaceStep);
        // processToDevice synchronizes the GPU. Reconstruction completion is
        // taken before any optional preview download, so the service latency
        // is frame-ready to reconstructed B-scan whatever the frontend.
        const auto reconstructionEnd = std::chrono::steady_clock::now();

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
        const double serviceLatencyMs = std::chrono::duration<double, std::milli>(
            reconstructionEnd - acquired.frameReadyAt).count();
        const double deadlineMs = 1000.0 / nominalBScanRateHz_;
        const bool deadlineExceeded = serviceLatencyMs > deadlineMs;

        processedFrames_++;
        if (deadlineExceeded) {
            runDeadlineExceedances_++;
        }

        runProcessingSumMs_ += processingMs;
        if (processingMs > runProcessingMaxMs_) {
            runProcessingMaxMs_ = processingMs;
        }

        // The wall-clock latency and the GPU stage times of this frame enter
        // the interval together, so every mean in a report divides by the
        // same frame count.
        const OctPipelineTiming& timing = pipeline.lastTiming();
        diagnostics_.addFrame(processingMs, acquired.stagingMs, acquired.uploadMs,
            serviceLatencyMs, deadlineExceeded, timing.backgroundMs, timing.spectralPreprocessingMs,
            timing.fftMs, timing.imageFormationMs);

        if (timing.previewGenerated) {
            diagnostics_.addPreviewConversion(timing.previewConversionMs);
        }

        if (timing.enFaceProjected) {
            diagnostics_.addEnFace(timing.enFaceMs);
        }

        // Once per volume: the finished image is already in pinned memory,
        // copied by processToDevice() under its own synchronization.
        if (enFaceStep.completesVolume) {
            enFacePending = true;
            pendingEnFaceExcluded = enFaceStep.excludedDepthSamples;
        }

        if (generatePreview) {
            previewsGenerated_++;
            diagnostics_.addPreview(previewDownloadMs);

            if (previewCallback_) {
                const std::size_t spectrumALine = config_.activeLines / 2;
                const std::uint16_t* const spectrumSource =
                    activeHostSamples + spectrumALine * config_.spectralSamples;

                const auto copyStart = std::chrono::steady_clock::now();
                // At most once per preview, and only when a newer volume
                // has completed since the last one went out.
                if (enFacePending) {
                    latestEnFace = makeOctEnFaceFrame(pipeline.enFaceHostPixels(), pipeline.enFaceWidth(),
                        pipeline.enFaceHeight(), enFaceAssembler.completedProjections(),
                        enFaceAssembler.lastCompletedStartIndex(), pendingEnFaceExcluded,
                        config_.bScansPerYStep);
                    enFacePending = false;
                }
                const PreviewFramePtr frame = makeOctPreviewFrame(previewDownloadPixels,
                    pipeline.previewWidth(), pipeline.previewHeight(),
                    spectrumSource, config_.spectralSamples, spectrumALine, latestEnFace);
                const auto copyEnd = std::chrono::steady_clock::now();

                diagnostics_.addPreviewHostFrame(
                    std::chrono::duration<double, std::milli>(copyEnd - copyStart).count());

                previewCallback_(frame);
            }
        }

        if ((processedFrames_ % kDiagnosticsEveryNthFrame) == 0) {
            reportDiagnostics(true, std::chrono::steady_clock::now());
        }

        if (capture) {
            const bool wasWaiting = capture->isWaiting();
            capture->completeCurrentFrame();

            // Once per saved volume of an interval capture, never per frame.
            if (!wasWaiting && capture->isWaiting()) {
                log(OctLogLevel::Info, "saved volume " + std::to_string(capture->completedVolumes()) +
                    " of " + std::to_string(capture->plan().volumes) + "; skipping " +
                    std::to_string(capture->plan().skippedVolumesPerInterval) + " volume(s) (" +
                    toString(captureSchedule.actualIntervalSeconds, 3) + " s)");
            }

            if (capture->isComplete()) {
                log(OctLogLevel::Info, "capture complete, stopping acquisition");
                break;
            }
        }
    }

    // --- Shutdown ---------------------------------------------------------
    const std::chrono::steady_clock::time_point measurementEnd =
        std::chrono::steady_clock::now();
    setState(OctSessionState::Stopping);

    // Pin 50 is forced LOW by source.stop() before the MCC AO stream is
    // stopped, so XDPCR cannot consume samples during MCC teardown and the
    // parking writes drive a channel nothing else is writing.
    stopper.stopNow();

    // Whatever accumulated since the last full interval, reported as a
    // partial interval with its own sample count. The MCC block is omitted
    // because the scan has already been stopped.
    reportDiagnostics(false, measurementEnd);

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
        // The frame the camera actually delivered: the whole scan cycle from
        // BitFlow, the gated lead-in + active lines from Sapera.
        metadata.physicalALinesPerCameraFrame = source.dimensions().aLines;
        metadata.cameraBitDepth = kBitFlowBitsPerPixel;
        // The programmed line-trigger frequency on Windows; unknown (null) on
        // the Jetson, where the camera rate is configured outside the engine.
        metadata.cameraALineRateHz = liveRecordedALineRateHz(source);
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
        metadata.volumeIntervalRequestedSeconds = captureSchedule.requestedIntervalSeconds;
        metadata.volumeIntervalActualSeconds = captureSchedule.actualIntervalSeconds;
        metadata.skippedVolumesPerInterval = captureSchedule.skippedVolumesPerInterval;
        metadata.volumeDurationSeconds = captureSchedule.volumeDurationSeconds;
        metadata.bScanDurationSeconds = captureSchedule.bScanDurationSeconds;
        metadata.estimatedTotalSeconds = captureSchedule.estimatedTotalSeconds;
        metadata.volumeStarts = capture->volumeStarts();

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

    if (enFaceAvailable && (enFaceAssembler.completedProjections() != 0 ||
            enFaceAssembler.discardedProjections() != 0)) {
        log(OctLogLevel::Info, "en face: " + std::to_string(enFaceAssembler.completedProjections()) +
            " projection(s) completed, " + std::to_string(enFaceAssembler.discardedProjections()) +
            " incomplete projection(s) discarded");
    }

    log(OctLogLevel::Info, "stopped after " + std::to_string(processedFrames_) + " frames (" +
        std::to_string(droppedFrames_) + " missed), processing mean " +
        toString(runMeanMs, 2) + " ms (" + toString(runRate, 0) + " B-scans/s), max " +
        toString(runProcessingMaxMs_, 2) + " ms");
}

} // namespace oct
