// oct_cli: live BitFlow Axion acquisition with CUDA OCT processing.
// Cobra-S -> Camera Link -> BitFlow Axion -> BitFlowFrameSource
//           -> CudaRawFrameView -> CudaOctPipeline -> DeviceImageBuffer
//           -> OpenCV grayscale B-scan window

#include "oct/bitflow_frame_source.hpp"
#include "oct/bitflow_geometry.hpp"
#include "oct/calibration_csv.hpp"
#include "oct/dispersion.hpp"
#include "oct/k_linearization.hpp"

#include "oct/mcc_scan_controller.hpp"

#include "oct/oct_pipeline.hpp"
#include "oct/raw_frame.hpp"
#include "oct/scan_waveform.hpp"
#include "oct/spectral_window.hpp"
#include "oct/version.hpp"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stopRequested(false);

// A lock-free atomic store is async-signal-safe; a locking one would not be.
static_assert(std::atomic<bool>::is_always_lock_free,
    "the stop flag must be lock-free to be safe to set from a signal handler");

extern "C" void handleInterrupt(int) {
    g_stopRequested.store(true);
}

// Fixed display range in dB. Deliberately not auto-normalized per frame so
// brightness stays comparable between frames and between runs.
constexpr float kDisplayMinDb = 35.0f;
constexpr float kDisplayMaxDb = 70.0f;
const char* const kWindowName = "OCT B-scan";

constexpr std::uint64_t kDisplayEveryNthFrame = 10;

constexpr std::uint64_t kDiagnosticsEveryNthFrame = 1000;

struct DisplayRenderStats {
    std::uint64_t count = 0;
    double sumMs = 0.0;
    double maxMs = 0.0;
};

// Nearest-rank percentile over an ascending-sorted sample vector.
double percentileMs(const std::vector<double>& sortedSamples, double fraction) {
    if (sortedSamples.empty()) {
        return 0.0;
    }

    std::size_t rank = static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(sortedSamples.size())));
    if (rank == 0) {
        rank = 1;
    }

    if (rank > sortedSamples.size()) {
        rank = sortedSamples.size();
    }

    return sortedSamples[rank - 1];
}

// Ownership of the single pinned host display buffer.
//
//   Free       nobody is reading it; the processing thread may overwrite it
//   Ready      it holds a fresh image the display thread has not taken yet
//   Displaying the display thread is rendering it
//
// Only the processing thread performs Free -> Ready, and only the display
// thread performs Ready -> Displaying -> Free.
enum class DisplayState { Free, Ready, Displaying };

void printUsage(std::FILE* out) {
    std::fprintf(out,
                 "usage:\n"
                 "  oct_cli --calibration <calibration.csv> \\\n"
                 "          --spectral-samples 2048 --a-lines <N> --c2 <value> --c3 <value> \\\n"
                 "          --x-min <volts> --x-max <volts> --y-amplitude <volts> \\\n"
                 "          --flyback-samples <N>\n"
                 "\n"
                 "  Runs live BitFlow Axion acquisition with CUDA OCT processing until\n"
                 "  Ctrl+C. Arguments must appear in exactly this order.\n"
                 "\n"
                 "  --spectral-samples must be 2048 for this camera.\n"
                 "  --a-lines must match the frame height BitFlow reports (for example\n"
                 "  1024 or 2048). The height comes from the board's camera configuration\n"
                 "  file, so a mismatch is reported and rejected rather than adapted.\n"
                 "\n"
                 "  --a-lines is the useful B-scan A-line count. --flyback-samples adds the\n"
                 "  camera lines used to return X to its start, so the camera frame must be\n"
                 "  --a-lines plus --flyback-samples lines tall.\n"
                 "  X must stay within [-1.5, +1.5] V and Y amplitude within [0, 1.0] V:\n"
                 "  the currently tested galvo envelope.\n");
}

bool parseSize(const char* text, std::size_t& out) {
    if (text == nullptr || *text == '\0' || *text == '-' || *text == '+') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        return false;
    }
    out = static_cast<std::size_t>(value);
    return true;
}

// Parses a finite double; rejects null, empty, trailing junk, NaN, infinity,
// and range errors. Negative values such as -1.5 are accepted.
bool parseFiniteDouble(const char* text, double& out) {
    if (text == nullptr || *text == '\0') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0') {
        return false;
    }
    if (!std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

// Parses a finite float; rejects NaN, infinity, and trailing junk.
bool parseFiniteFloat(const char* text, float& out) {
    if (text == nullptr || *text == '\0') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0') {
        return false;
    }
    if (!std::isfinite(value)) {
        return false;
    }
    out = static_cast<float>(value);
    return std::isfinite(out);
}

} // namespace

int main(int argc, char** argv) {
    /*
    argv[1]  = "--calibration"      argv[2]  = calibration.csv
    argv[3]  = "--spectral-samples" argv[4]  = 2048
    argv[5]  = "--a-lines"          argv[6]  = 1024
    argv[7]  = "--c2"               argv[8]  = 0
    argv[9]  = "--c3"               argv[10] = 0
    argv[11] = "--x-min"            argv[12] = -1.5
    argv[13] = "--x-max"            argv[14] = 1.5
    argv[15] = "--y-amplitude"      argv[16] = 1.0
    argv[17] = "--flyback-samples"  argv[18] = 150
    */

    if (argc == 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        printUsage(stdout);
        return 0;
    }

    if (argc != 19) {
        std::fprintf(stderr, "error: invalid arguments\n");
        printUsage(stderr);
        return 2;
    }

    if (std::strcmp(argv[1], "--calibration") != 0) {
        std::fprintf(stderr, "error: expected --calibration\n");
        return 2;
    }
    const char* calibrationPath = argv[2];

    if (std::strcmp(argv[3], "--spectral-samples") != 0) {
        std::fprintf(stderr, "error: expected --spectral-samples\n");
        return 2;
    }
    std::size_t spectralSamples = 0;
    if (!parseSize(argv[4], spectralSamples)) {
        std::fprintf(stderr, "error: invalid --spectral-samples value '%s'\n", argv[4]);
        return 2;
    }

    if (std::strcmp(argv[5], "--a-lines") != 0) {
        std::fprintf(stderr, "error: expected --a-lines\n");
        return 2;
    }
    std::size_t aLines = 0;
    if (!parseSize(argv[6], aLines)) {
        std::fprintf(stderr, "error: invalid --a-lines value '%s'\n", argv[6]);
        return 2;
    }

    if (std::strcmp(argv[7], "--c2") != 0) {
        std::fprintf(stderr, "error: expected --c2\n");
        return 2;
    }
    float c2 = 0.0f;
    if (!parseFiniteFloat(argv[8], c2)) {
        std::fprintf(stderr, "error: invalid --c2 value '%s'\n", argv[8]);
        return 2;
    }

    if (std::strcmp(argv[9], "--c3") != 0) {
        std::fprintf(stderr, "error: expected --c3\n");
        return 2;
    }
    float c3 = 0.0f;
    if (!parseFiniteFloat(argv[10], c3)) {
        std::fprintf(stderr, "error: invalid --c3 value '%s'\n", argv[10]);
        return 2;
    }

    if (std::strcmp(argv[11], "--x-min") != 0) {
        std::fprintf(stderr, "error: expected --x-min\n");
        return 2;
    }
    double xMinVolts = 0.0;
    if (!parseFiniteDouble(argv[12], xMinVolts)) {
        std::fprintf(stderr, "error: invalid --x-min value '%s'\n", argv[12]);
        return 2;
    }

    if (std::strcmp(argv[13], "--x-max") != 0) {
        std::fprintf(stderr, "error: expected --x-max\n");
        return 2;
    }
    double xMaxVolts = 0.0;
    if (!parseFiniteDouble(argv[14], xMaxVolts)) {
        std::fprintf(stderr, "error: invalid --x-max value '%s'\n", argv[14]);
        return 2;
    }

    if (std::strcmp(argv[15], "--y-amplitude") != 0) {
        std::fprintf(stderr, "error: expected --y-amplitude\n");
        return 2;
    }
    double yAmplitudeVolts = 0.0;
    if (!parseFiniteDouble(argv[16], yAmplitudeVolts)) {
        std::fprintf(stderr, "error: invalid --y-amplitude value '%s'\n", argv[16]);
        return 2;
    }

    if (std::strcmp(argv[17], "--flyback-samples") != 0) {
        std::fprintf(stderr, "error: expected --flyback-samples\n");
        return 2;
    }
    std::size_t flybackSamples = 0;
    if (!parseSize(argv[18], flybackSamples)) {
        std::fprintf(stderr, "error: invalid --flyback-samples value '%s'\n", argv[18]);
        return 2;
    }

    try {
        // --a-lines is the ACTIVE B-scan line count.
        const std::size_t activeLines = aLines;

        oct::GalvoScanParameters scan;
        scan.activeLines = activeLines;
        scan.flybackSamples = flybackSamples;
        scan.xMinVolts = xMinVolts;
        scan.xMaxVolts = xMaxVolts;
        scan.yAmplitudeVolts = yAmplitudeVolts;

        // Rejects anything outside the tested envelope, and overflow.
        const std::size_t cycleSamples = oct::scanCycleSamples(scan);

        const oct::FrameDimensions processingDims{spectralSamples, activeLines};
        const oct::FrameDimensions acquisitionDims{spectralSamples, cycleSamples};

        // Reject an unusable geometry before opening the camera.
        oct::validateBitFlowDimensions(acquisitionDims);

        // --- One-time initialization -------------------------------------
        // Calibration, window, dispersion, the pipeline, and the
        // acquisition buffers are all built exactly once, before the loop.
        const std::vector<double> phase = oct::readCalibrationCsv(calibrationPath, spectralSamples);
        const oct::InterpolationMap interpolationMap = oct::buildInterpolationMap(phase);
        const oct::SpectralWindow window = oct::SpectralWindow::hann(spectralSamples);
        const oct::DispersionCoefficients dispersion(c2, c3);

        oct::CudaOctPipeline pipeline = oct::CudaOctPipeline(processingDims, interpolationMap, window, dispersion);

        const std::vector<double> xWaveform = oct::buildGalvoXWaveform(scan);
        const std::vector<double> yWaveform = oct::buildGalvoYWaveform(scan);
        oct::MccScanController scanController(cycleSamples, xWaveform, yWaveform);

        oct::BitFlowFrameSource source(0, acquisitionDims);

        std::printf("%s %s\n", oct::kEngineName, oct::kEngineVersion);
        std::printf("calibration: %s\n", calibrationPath);
        std::printf("background: per-frame mean spectrum\n");
        std::printf("camera format: %u-bit, 8-tap 1X8 (set on the camera and in the BFML)\n",
            static_cast<unsigned>(oct::kBitFlowBitsPerPixel));
        std::printf("camera pixel range: 0 .. %u, stored one per uint16\n",
            static_cast<unsigned>(oct::kCameraRawPixelMax));
        std::printf("spectral samples: %zu\n", spectralSamples);
        std::printf("a-lines: %zu\n", aLines);
        std::printf("depth bins: %zu\n", pipeline.depthBins());
        std::printf("Galvo scan:\n");
        std::printf("  active A-lines: %zu\n", scan.activeLines);
        std::printf("  flyback samples: %zu\n", scan.flybackSamples);
        std::printf("  total acquisition lines: %zu\n", cycleSamples);
        std::printf("  X minimum: %.3f V\n", scan.xMinVolts);
        std::printf("  X maximum: %.3f V\n", scan.xMaxVolts);
        std::printf("  Y position: 0.000 V\n");
        std::printf("  Y amplitude limit: %.3f V\n", scan.yAmplitudeVolts);
        std::printf("  volume Y stepping: not enabled\n");
        std::printf("  scan mode: repeated B-scan\n");
        std::printf("OCT processing:\n");
        std::printf("  acquired lines/frame: %zu\n", cycleSamples);
        std::printf("  processed lines/frame: %zu\n", scan.activeLines);
        std::printf("  ignored flyback lines: %zu\n", scan.flybackSamples);
        std::printf("dispersion c2: %.6g\n", static_cast<double>(dispersion.c2()));
        std::printf("dispersion c3: %.6g\n", static_cast<double>(dispersion.c3()));
        std::printf("dma buffers: %zu\n", source.bufferCount());
        std::printf("frame bytes: %zu\n", source.frameBytes());

        std::printf("MCC:\n");
        std::printf("  AO0: X\n");
        std::printf("  AO1: Y\n");
        std::printf("  scan cycle samples: %zu\n", scanController.scanCycleSamples());
        std::printf("  buffered frames: %zu\n", scanController.bufferedFrames());
        std::printf("  clock: external XDPCR\n");
        std::printf("  transfer: block I/O\n");
        std::printf("  park voltage: AO0 0.000 V, AO1 0.000 V\n");
        std::printf("  parking ramp: %zu steps over %lld ms",
            oct::kParkingRampSteps, static_cast<long long>(oct::kParkingRampDuration.count()));

        std::printf("acquiring; press Ctrl+C to stop\n");

        // Installed only once everything is ready, so an earlier failure
        // still unwinds normally.
        std::signal(SIGINT, handleInterrupt);
        std::signal(SIGTERM, handleInterrupt);

        // --- Display setup (once, before the loop) -------------------------
        // 35 dB -> 0 and 70 dB -> 255, linear in between; convertTo saturates
        // outside that range for us.
        const double displayScale = 255.0 / static_cast<double>(kDisplayMaxDb - kDisplayMinDb);
        const double displayOffset = -static_cast<double>(kDisplayMinDb) * displayScale;

        const std::size_t displayImageCount = pipeline.imageSampleCount();
        oct::cuda_helpers::PinnedHostBuffer displayHostBuffer("OCT display buffer", displayImageCount * sizeof(float));
        float* const displayHostImage = static_cast<float*>(displayHostBuffer.get());

        std::mutex displayMutex;
        std::condition_variable displayCondition;
        DisplayState displayState = DisplayState::Free;

        std::string displayThreadError;

        // Shared: written by the display thread, drained by the processing thread at report time.
        DisplayRenderStats displayRenderStats;

        // Processing thread only, so no synchronization is needed.
        std::vector<double> processingSamples;
        processingSamples.reserve(kDiagnosticsEveryNthFrame);
        std::uint64_t intervalSkipped = 0;
        std::uint64_t intervalDownloads = 0;
        double intervalDownloadSumMs = 0.0;
        double intervalDownloadMaxMs = 0.0;

        double intervalProcessingSumMs = 0.0;

        // Whole-run totals, kept as running values so no per-frame history is retained.
        double runProcessingSumMs = 0.0;
        double runProcessingMaxMs = 0.0;
        std::uint64_t totalDisplayedUpdates = 0;
        std::uint64_t totalSkippedUpdates = 0;

        std::printf("display range: %.1f to %.1f dB\n", static_cast<double>(kDisplayMinDb),
            static_cast<double>(kDisplayMaxDb));
        std::printf("display cadence: every %llu processed frames, best effort\n",
            static_cast<unsigned long long>(kDisplayEveryNthFrame));

        // --- Display thread ------------------------------------------------
        std::thread displayThread([&]() {
            try {
                cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);

                cv::Mat sourceImage(static_cast<int>(processingDims.aLines),
                    static_cast<int>(pipeline.depthBins()), CV_32F, displayHostImage);
                cv::Mat bscan;
                cv::Mat displayImage;

                while (true) {
                    {
                        std::unique_lock<std::mutex> lock(displayMutex);
                        displayCondition.wait(lock, [&]() {
                            return displayState == DisplayState::Ready || g_stopRequested.load();
                        });

                        // Shutdown wins over a pending image
                        if (g_stopRequested.load()) {
                            break;
                        }

                        displayState = DisplayState::Displaying;
                    }

                    // The mutex is released for all of the work below.
                    const auto renderStart = std::chrono::steady_clock::now();
                    cv::transpose(sourceImage, bscan);
                    bscan.convertTo(displayImage, CV_8U, displayScale, displayOffset);
                    cv::imshow(kWindowName, displayImage);
                    const int key = cv::waitKey(1);
                    const auto renderEnd = std::chrono::steady_clock::now();

                    if (key == 27) {
                        g_stopRequested.store(true);
                    }

                    const double renderMs =
                        std::chrono::duration<double, std::milli>(renderEnd - renderStart).count();

                    {
                        std::lock_guard<std::mutex> lock(displayMutex);
                        displayState = DisplayState::Free;
                        displayRenderStats.count++;
                        displayRenderStats.sumMs += renderMs;
                        if (renderMs > displayRenderStats.maxMs) {
                            displayRenderStats.maxMs = renderMs;
                        }
                    }
                }

                cv::destroyAllWindows();
            } catch (const std::exception& e) {
                {
                    std::lock_guard<std::mutex> lock(displayMutex);
                    displayThreadError = e.what();
                    displayState = DisplayState::Free;
                }
                g_stopRequested.store(true);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(displayMutex);
                    displayThreadError = "unknown display thread failure";
                    displayState = DisplayState::Free;
                }
                g_stopRequested.store(true);
            }
        });

        struct DisplayThreadGuard {
            std::thread& thread;
            std::condition_variable& condition;

            ~DisplayThreadGuard() {
                g_stopRequested.store(true);
                condition.notify_all();
                if (thread.joinable()) {
                    thread.join();
                }
            }
        } displayThreadGuard{displayThread, displayCondition};

        // --- Warm-up ------------------------------------------------------
        // Runs the full pipeline on a zero frame a few times so CUDA and
        // cuFFT first-use costs and the GPU clock ramp are paid here, not on
        // the first live frames. Nothing is acquiring or scanning yet.
        std::printf("Warming up CUDA pipeline...\n");
        pipeline.warmUp();
        std::printf("CUDA pipeline warm-up complete.\n");

        // --- Live loop ----------------------------------------------------
        bool haveLastFrameId = false;
        std::uint32_t lastFrameId = 0;
        std::uint64_t processedFrames = 0;
        std::uint64_t droppedFrames = 0;

        auto reportDiagnostics = [&](const char* heading, bool includeMcc) {
            if (processingSamples.empty()) {
                return;
            }

            // Sorted in place
            std::sort(processingSamples.begin(), processingSamples.end());
            const double intervalMeanMs = intervalProcessingSumMs / static_cast<double>(processingSamples.size());

            // Save and reset the display thread's numbers.
            DisplayRenderStats renderStats;
            {
                std::lock_guard<std::mutex> lock(displayMutex);
                renderStats = displayRenderStats;
                displayRenderStats = DisplayRenderStats();
            }
            totalDisplayedUpdates += renderStats.count;
            totalSkippedUpdates += intervalSkipped;

            std::printf("%s after %llu frames:\n", heading, static_cast<unsigned long long>(processedFrames));
            std::printf("  processing:\n");
            std::printf("    mean: %.2f ms\n", intervalMeanMs);
            std::printf("    max:  %.2f ms\n", processingSamples.back());
            std::printf("    p95:  %.2f ms\n", percentileMs(processingSamples, 0.95));
            std::printf("    p99:  %.2f ms\n", percentileMs(processingSamples, 0.99));
            std::printf("  display:\n");
            std::printf("    shown: %llu\n", static_cast<unsigned long long>(renderStats.count));
            std::printf("    skipped: %llu\n", static_cast<unsigned long long>(intervalSkipped));
            if (intervalDownloads > 0) {
                std::printf("    download mean: %.2f ms\n",
                    intervalDownloadSumMs / static_cast<double>(intervalDownloads));
                std::printf("    download max:  %.2f ms\n", intervalDownloadMaxMs);
            }

            if (renderStats.count > 0) {
                std::printf("    display mean: %.2f ms\n",
                    renderStats.sumMs / static_cast<double>(renderStats.count));
                std::printf("    display max:  %.2f ms\n", renderStats.maxMs);
            }

            if (includeMcc) {
                const oct::MccScanStatus mccStatus = scanController.status();
                std::printf("  MCC:\n");
                std::printf("    running: %s\n", mccStatus.running ? "yes" : "no");
                std::printf("    currentScanCount: %llu\n", mccStatus.currentScanCount);
                std::printf("    currentTotalCount: %llu\n", mccStatus.currentTotalCount);
                std::printf("    currentIndex: %lld\n", mccStatus.currentIndex);
            }

            // clear() keeps the reserved capacity, so no reallocation happens.
            processingSamples.clear();
            intervalSkipped = 0;
            intervalDownloads = 0;
            intervalDownloadSumMs = 0.0;
            intervalDownloadMaxMs = 0.0;
            intervalProcessingSumMs = 0.0;
        };

        // The AO engine arms and then waits at waveform sample 0,
        // because XDPCR receives no pulses until the Axion releases the gate.
        // startScanFromPark() parks both outputs at 0 V, smoothly ramps X up
        // to the waveform's first sample, and only then arms the scan, so the
        // first XDPCR edge does not command a step.
        scanController.startScanFromPark();

        std::printf("Starting BitFlow acquisition...\n");
        source.start();

        std::printf("Waiting for synchronization frame...\n");

        // The first acquired frame is intentionally discarded. Its EOF
        // releases the Axion line-clock gate so that the next frame's first
        // LVAL clocks MCC AO sample 0.
        //
        // It is dropped before the frame-ID bookkeeping begins, so its ID
        // becomes the baseline for gap detection rather than being reported
        // as a gap.
        {
            const oct::AcquiredFrame syncFrame = source.nextFrame();
            lastFrameId = syncFrame.frameId;
            haveLastFrameId = true;
            std::printf("discarded synchronization frame %u (its EOF releases the line-clock gate)\n",
                static_cast<unsigned>(syncFrame.frameId));
        }

        while (!g_stopRequested.load()) {
            const oct::AcquiredFrame acquired = source.nextFrame();

            // Frame-ID continuity. frameIdGap handles the 32-bit wraparound,
            // so a gap of 1 always means nothing was missed.
            if (haveLastFrameId) {
                const std::uint32_t gap = oct::frameIdGap(lastFrameId, acquired.frameId);
                if (gap != 1) {
                    const std::uint32_t missed = (gap == 0) ? 0 : gap - 1;
                    droppedFrames += missed;
                    std::printf("warning: expected frame %u, received frame %u\n", 
                        static_cast<unsigned>(lastFrameId + 1), static_cast<unsigned>(acquired.frameId));
                }
            }

            lastFrameId = acquired.frameId;
            haveLastFrameId = true;

            const auto startTime = std::chrono::steady_clock::now();

            // Each acquired frame holds the whole scan cycle, but only the
            // first activeLines rows are the B-scan.
            const oct::CudaRawFrameView activeFrame = oct::activePrefixView(acquired.frame, processingDims);

            pipeline.processToDevice(activeFrame);

            const auto endTime = std::chrono::steady_clock::now();
            const double milliseconds = std::chrono::duration<double, std::milli>(endTime - startTime).count();

            processedFrames++;

            // Recorded, not printed. The vector was reserved for a whole
            // interval, so this never allocates.
            processingSamples.push_back(milliseconds);
            runProcessingSumMs += milliseconds;
            intervalProcessingSumMs += milliseconds;
            if (milliseconds > runProcessingMaxMs) {
                runProcessingMaxMs = milliseconds;
            }

            if ((processedFrames % kDisplayEveryNthFrame) == 0) {
                bool bufferFree = false;
                {
                    std::lock_guard<std::mutex> lock(displayMutex);
                    bufferFree = (displayState == DisplayState::Free);
                }

                if (!bufferFree) {
                    intervalSkipped++;
                } else {
                    const auto downloadStart = std::chrono::steady_clock::now();
                    pipeline.imageBuffer().download(displayHostImage, displayImageCount);
                    const auto downloadEnd = std::chrono::steady_clock::now();

                    const double downloadMs =
                        std::chrono::duration<double, std::milli>(downloadEnd - downloadStart).count();
                    intervalDownloads++;
                    intervalDownloadSumMs += downloadMs;
                    if (downloadMs > intervalDownloadMaxMs) {
                        intervalDownloadMaxMs = downloadMs;
                    }

                    {
                        std::lock_guard<std::mutex> lock(displayMutex);
                        displayState = DisplayState::Ready;
                    }

                    displayCondition.notify_one();
                }
            }

            if ((processedFrames % kDiagnosticsEveryNthFrame) == 0) {
                reportDiagnostics("OCT status", true);
            }
        }

        // Normal control flow: stop acquisition, then RAII tears down the
        // BitFlow buffers, the VFG, and the CUDA pipeline.
        // Pin 50 is forced LOW by source.stop() before the MCC AO stream is
        // stopped, so XDPCR cannot consume samples during MCC teardown, and
        // so the parking ramp below drives a channel nothing else is writing.
        std::printf("Stopping synchronized scan...\n");
        source.stop();
        scanController.stopScanAndPark();

        g_stopRequested.store(true);
        displayCondition.notify_all();
        if (displayThread.joinable()) {
            displayThread.join();
        }

        // Safe to read unlocked: the only other writer has been joined.
        if (!displayThreadError.empty()) {
            std::fprintf(stderr, "error: display thread failed: %s\n", displayThreadError.c_str());
        }

        reportDiagnostics("final partial interval", false);

        std::printf("stopped after %llu frames (%llu missed)\n",
            static_cast<unsigned long long>(processedFrames), static_cast<unsigned long long>(droppedFrames));
        if (processedFrames > 0) {
            std::printf("processing over the whole run: mean %.2f ms, max %.2f ms\n",
                runProcessingSumMs / static_cast<double>(processedFrames), runProcessingMaxMs);
        }

        std::printf("display updates: %llu shown, %llu skipped\n",
            static_cast<unsigned long long>(totalDisplayedUpdates),
            static_cast<unsigned long long>(totalSkippedUpdates));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
