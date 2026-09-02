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

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>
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

// Every acquired frame is processed; only every Nth processed frame is
// downloaded and drawn.
constexpr std::uint64_t kDisplayEveryNthFrame = 5;

constexpr std::uint64_t kMccStatusEveryNthFrame = 100;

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
        // One reusable host buffer for the downloaded image; never resized or
        // reallocated inside the loop.
        std::vector<float> displayBuffer(processingDims.aLines * pipeline.depthBins());

        cv::Mat sourceImage(static_cast<int>(processingDims.aLines), static_cast<int>(pipeline.depthBins()), 
            CV_32F, displayBuffer.data());

        cv::Mat bscan;
        cv::Mat displayImage;

        // 35 dB -> 0 and 70 dB -> 255, linear in between; convertTo saturates
        // outside that range for us.
        const double displayScale = 255.0 / static_cast<double>(kDisplayMaxDb - kDisplayMinDb);
        const double displayOffset = -static_cast<double>(kDisplayMinDb) * displayScale;

        try {
            cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);
        } catch (const cv::Exception& e) {
            throw std::runtime_error(
                std::string("cannot create the OpenCV display window: ") + e.what() +
                " (is a desktop session available, and is DISPLAY set?)");
        }

        std::printf("display range: %.1f to %.1f dB\n", static_cast<double>(kDisplayMinDb), 
            static_cast<double>(kDisplayMaxDb));

        // --- Live loop ----------------------------------------------------
        bool haveLastFrameId = false;
        std::uint32_t lastFrameId = 0;
        std::uint64_t processedFrames = 0;
        std::uint64_t droppedFrames = 0;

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

            // processToDevice() is fully synchronous. The background
            // subtraction kernel reads the CUDA-accessible BitFlow
            // acquisition buffer directly, with no host-to-device copy, and
            // every stage ends with cudaDeviceSynchronize(). By the time this
            // returns, that read has completed, so BitFlow may safely reuse
            // the ring slot on a later pass. Nothing retains the
            // CudaRawFrameView beyond this call.
            // Each acquired frame holds the whole scan cycle, but only the
            // first activeLines rows are the B-scan.
            const oct::CudaRawFrameView activeFrame = oct::activePrefixView(acquired.frame, processingDims);

            pipeline.processToDevice(activeFrame);

            const auto endTime = std::chrono::steady_clock::now();
            const double milliseconds = std::chrono::duration<double, std::milli>(endTime - startTime).count();

            processedFrames++;
            std::printf("frame %u processed in %.2f ms\n", static_cast<unsigned>(acquired.frameId), milliseconds);

            if ((processedFrames % kMccStatusEveryNthFrame) == 0) {
                const oct::MccScanStatus mccStatus = scanController.status();
                std::printf("MCC status:\n");
                std::printf("  running: %s\n", mccStatus.running ? "yes" : "no");
                std::printf("  currentScanCount: %llu\n", mccStatus.currentScanCount);
                std::printf("  currentTotalCount: %llu\n", mccStatus.currentTotalCount);
                std::printf("  currentIndex: %lld\n", mccStatus.currentIndex);
            }

            if ((processedFrames % kDisplayEveryNthFrame) != 0) {
                continue;
            }

            const oct::DeviceImageBuffer& image = pipeline.imageBuffer();
            image.download(displayBuffer.data(), displayBuffer.size());

            cv::transpose(sourceImage, bscan);
            bscan.convertTo(displayImage, CV_8U, displayScale, displayOffset);

            cv::imshow(kWindowName, displayImage);

            if (cv::waitKey(1) == 27) {
                g_stopRequested.store(true);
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

        // Display teardown must never interfere with BitFlow/CUDA cleanup.
        try {
            cv::destroyAllWindows();
        } catch (const cv::Exception&) {
            // Ignored: the window is cosmetic and the process is exiting.
        }

        std::printf("stopped after %llu frames (%llu missed)\n",
            static_cast<unsigned long long>(processedFrames), static_cast<unsigned long long>(droppedFrames));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
