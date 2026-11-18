// oct_headless: dependency-free live frontend for sustained measurements.
// It drives the same OctSession as oct_gui and oct_web, but installs no
// preview callback and therefore performs no preview conversion or download.

#include "oct/oct_session.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

volatile std::sig_atomic_t gStopSignal = 0;

// One year
constexpr std::uint64_t kMaximumDurationSeconds = 365ull * 24ull * 3600ull;

void onSignal(int) {
    gStopSignal = 1;
}

struct Options {
    oct::OctSessionConfig session;
    std::uint64_t durationSeconds = 3600;
    std::string statsPath = "oct_headless_stats.csv";
    bool help = false;
};

[[noreturn]] void argumentError(const std::string& message) {
    throw std::runtime_error("argument error: " + message);
}

const char* requireValue(int& index, int argc, char** argv) {
    if (index + 1 >= argc) {
        argumentError(std::string(argv[index]) + " requires a value");
    }
    return argv[++index];
}

std::uint64_t parseUnsigned(const char* text, const char* name) {
    const std::string value(text);
    if (value.empty() || value.front() == '-') {
        argumentError(std::string(name) + " must be a non-negative integer");
    }

    std::size_t consumed = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(value, &consumed, 10);
    } catch (const std::exception&) {
        argumentError(std::string(name) + " must be a non-negative integer, got '" + value + "'");
    }
    if (consumed != value.size()) {
        argumentError(std::string(name) + " must be a non-negative integer, got '" + value + "'");
    }
    return static_cast<std::uint64_t>(parsed);
}

std::size_t parseSize(const char* text, const char* name) {
    const std::uint64_t parsed = parseUnsigned(text, name);
    if (parsed > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        argumentError(std::string(name) + " is too large");
    }
    return static_cast<std::size_t>(parsed);
}

double parseDouble(const char* text, const char* name) {
    const std::string value(text);
    std::size_t consumed = 0;
    double parsed = 0.0;
    try {
        parsed = std::stod(value, &consumed);
    } catch (const std::exception&) {
        argumentError(std::string(name) + " must be a number, got '" + value + "'");
    }
    if (consumed != value.size()) {
        argumentError(std::string(name) + " must be a number, got '" + value + "'");
    }
    return parsed;
}

Options parseOptions(int argc, char** argv) {
    Options options;
    options.session.volumesToSave = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else if (argument == "--calibration") {
            options.session.calibrationPath = requireValue(i, argc, argv);
        } else if (argument == "--duration-seconds") {
            options.durationSeconds = parseUnsigned(requireValue(i, argc, argv), "duration-seconds");
            if (options.durationSeconds == 0) {
                argumentError("duration-seconds must be greater than zero");
            }
            if (options.durationSeconds > kMaximumDurationSeconds) {
                argumentError("duration-seconds must be at most " +
                    std::to_string(kMaximumDurationSeconds));
            }
        } else if (argument == "--stats") {
            options.statsPath = requireValue(i, argc, argv);
        } else if (argument == "--spectral-samples") {
            options.session.spectralSamples = parseSize(requireValue(i, argc, argv), "spectral-samples");
        } else if (argument == "--active-lines") {
            options.session.activeLines = parseSize(requireValue(i, argc, argv), "active-lines");
        } else if (argument == "--a-line-rate-khz") {
            options.session.aLineRateHz =
                parseDouble(requireValue(i, argc, argv), "a-line-rate-khz") * 1000.0;
        } else if (argument == "--c2") {
            options.session.c2 = static_cast<float>(parseDouble(requireValue(i, argc, argv), "c2"));
        } else if (argument == "--c3") {
            options.session.c3 = static_cast<float>(parseDouble(requireValue(i, argc, argv), "c3"));
        } else if (argument == "--x-min") {
            options.session.xMinVolts = parseDouble(requireValue(i, argc, argv), "x-min");
        } else if (argument == "--x-max") {
            options.session.xMaxVolts = parseDouble(requireValue(i, argc, argv), "x-max");
        } else if (argument == "--x-offset") {
            options.session.xOffsetVolts = parseDouble(requireValue(i, argc, argv), "x-offset");
        } else if (argument == "--y-amplitude") {
            options.session.yAmplitudeVolts = parseDouble(requireValue(i, argc, argv), "y-amplitude");
        } else if (argument == "--y-offset") {
            options.session.yOffsetVolts = parseDouble(requireValue(i, argc, argv), "y-offset");
        } else if (argument == "--y-steps") {
            options.session.yStepsPerVolume = parseSize(requireValue(i, argc, argv), "y-steps");
        } else if (argument == "--b-scans-per-y-step") {
            options.session.bScansPerYStep =
                parseSize(requireValue(i, argc, argv), "b-scans-per-y-step");
        } else if (argument == "--lead-in") {
            options.session.leadInSamples = parseSize(requireValue(i, argc, argv), "lead-in");
        } else if (argument == "--flyback") {
            options.session.flybackSamples = parseSize(requireValue(i, argc, argv), "flyback");
        } else {
            argumentError("unknown option '" + argument + "'");
        }
    }

    if (!options.help && options.session.calibrationPath.empty()) {
        argumentError("--calibration is required");
    }
    if (!options.help && options.statsPath.empty()) {
        argumentError("--stats must not be empty");
    }
    return options;
}

// How the A-line rate reaches the hardware differs by platform.
#if defined(_WIN32)
constexpr const char* kALineRateHelp =
    "--a-line-rate-khz programs the Sapera internal line-trigger frequency,\n"
    "which the strobe carries to the NI sample clock, so it sets the galvo\n"
    "output rate. The same value is used for the B-scan rate, the deadline,\n"
    "the expected NI clock rate, and the reported figures. It must be a whole\n"
    "number of hertz; verify the clock on /Dev1/PFI8.\n";
constexpr const char* kALineRateOption = "  --a-line-rate-khz VALUE    A-line rate to program; default 250\n";
#else
constexpr const char* kALineRateHelp =
    "The camera A-line rate is set on the camera, not by this program.\n"
    "--a-line-rate-khz declares it, for the B-scan rate, the deadline, the\n"
    "scan output timing, and the reported figures; it must match the camera.\n";
constexpr const char* kALineRateOption = "  --a-line-rate-khz VALUE    Declared camera A-line rate; default 250\n";
#endif

void printUsage(const char* executable) {
    std::printf(
        "Usage: %s --calibration PATH [options]\n"
        "\n"
        "Sustained, display-free OCT run. Raw capture and preview are disabled.\n"
        "One CSV row is written per 10,000 processed B-scans, plus a final row\n"
        "marked interval_complete=0 for any remainder. Every percentile in a row\n"
        "covers that row's frames only. Press Ctrl+C for an orderly early stop.\n"
        "\n"
        "%s"
        "\n"
        "Options:\n"
        "  --calibration PATH         Required: the calibration CSV\n"
        "  --duration-seconds N       Measured duration from Running; default 3600,\n"
        "                             at most 31536000\n"
        "  --stats PATH               Interval statistics CSV; default\n"
        "                             oct_headless_stats.csv. Must not already exist\n"
        "  --spectral-samples N       Default 2048\n"
        "  --active-lines N           Default 1024\n"
        "%s"
        "  --c2 VALUE                 Default 0\n"
        "  --c3 VALUE                 Default 0\n"
        "  --x-min VALUE              Default -1.5 V\n"
        "  --x-max VALUE              Default 1.5 V\n"
        "  --x-offset VALUE           Default 0 V\n"
        "  --y-amplitude VALUE        Default 1 V\n"
        "  --y-offset VALUE           Default 0 V\n"
        "  --y-steps N                Default 1\n"
        "  --b-scans-per-y-step N     Default 1\n"
        "  --lead-in N                Default 0\n"
        "  --flyback N                Default 150\n"
        "  --help                     Show this message\n",
        executable, kALineRateHelp, kALineRateOption);
}

const char* stateName(oct::OctSessionState state) {
    switch (state) {
    case oct::OctSessionState::Starting:
        return "Starting";
    case oct::OctSessionState::Running:
        return "Running";
    case oct::OctSessionState::Stopping:
        return "Stopping";
    case oct::OctSessionState::Writing:
        return "Writing";
    case oct::OctSessionState::Stopped:
        return "Stopped";
    }
    return "Unknown";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        if (options.help) {
            printUsage(argv[0]);
            return 0;
        }

        // Validates the configuration before any file is created.
        oct::OctSession session(options.session);

        // An earlier measurement is never overwritten.
        std::error_code existsError;
        if (std::filesystem::exists(options.statsPath, existsError) || existsError) {
            throw std::runtime_error("statistics file already exists (or cannot be checked): " +
                options.statsPath + "; choose another --stats path");
        }

        std::ofstream stats(options.statsPath, std::ios::out | std::ios::trunc);
        if (!stats) {
            throw std::runtime_error("cannot open statistics file: " + options.statsPath);
        }
        // elapsed_s is the time from Running to when the row was written; the
        // final partial row is written after hardware shutdown, so it includes
        // that shutdown (achieved_bscan_rate_hz does not).
        stats << "elapsed_s,interval_frames,interval_complete,processed_frames,dropped_frames,"
                 "deadline_ms,achieved_bscan_rate_hz,interval_deadline_exceedances,"
                 "run_deadline_exceedances,"
                 "processing_mean_ms,processing_max_ms,processing_p95_ms,processing_p99_ms,"
                 "staging_mean_ms,staging_max_ms,staging_p95_ms,staging_p99_ms,"
                 "upload_mean_ms,upload_max_ms,upload_p95_ms,upload_p99_ms,"
                 "service_latency_mean_ms,service_latency_max_ms,service_latency_p95_ms,"
                 "service_latency_p99_ms,"
                 "background_mean_ms,preprocessing_mean_ms,fft_mean_ms,image_mean_ms,"
                 "gpu_pipeline_mean_ms,run_processing_mean_ms,run_processing_max_ms\n";
        stats << std::fixed << std::setprecision(6);
        stats.flush();
        if (!stats) {
            throw std::runtime_error("cannot write statistics file: " + options.statsPath);
        }

        std::atomic<bool> running(false);
        std::atomic<bool> finished(false);
        std::chrono::steady_clock::time_point runStart;
        bool haveRunStart = false;

        session.setStateCallback([&](oct::OctSessionState state) {
            std::printf("state: %s\n", stateName(state));
            std::fflush(stdout);
            if (state == oct::OctSessionState::Running) {
                runStart = std::chrono::steady_clock::now();
                haveRunStart = true;
                running.store(true);
            }
        });

        session.setLogCallback([](oct::OctLogLevel level, const std::string& message) {
            FILE* const stream = (level == oct::OctLogLevel::Warning) ? stderr : stdout;
            std::fprintf(stream, "%s%s\n",
                (level == oct::OctLogLevel::Warning) ? "warning: " : "", message.c_str());
            std::fflush(stream);
        });

        session.setStatsCallback([&](const oct::OctSessionStats& value) {
            const double elapsed = haveRunStart
                ? std::chrono::duration<double>(std::chrono::steady_clock::now() - runStart).count()
                : 0.0;
            stats << elapsed << ','
                  << value.intervalFrames << ','
                  << (value.intervalComplete ? 1 : 0) << ','
                  << value.processedFrames << ','
                  << value.droppedFrames << ','
                  << value.deadlineMs << ','
                  << value.achievedBScanRateHz << ','
                  << value.intervalDeadlineExceedances << ','
                  << value.runDeadlineExceedances << ','
                  << value.processingMeanMs << ','
                  << value.processingMaxMs << ','
                  << value.processingP95Ms << ','
                  << value.processingP99Ms << ','
                  << value.stagingMeanMs << ','
                  << value.stagingMaxMs << ','
                  << value.stagingP95Ms << ','
                  << value.stagingP99Ms << ','
                  << value.uploadMeanMs << ','
                  << value.uploadMaxMs << ','
                  << value.uploadP95Ms << ','
                  << value.uploadP99Ms << ','
                  << value.serviceLatencyMeanMs << ','
                  << value.serviceLatencyMaxMs << ','
                  << value.serviceLatencyP95Ms << ','
                  << value.serviceLatencyP99Ms << ','
                  << value.backgroundMeanMs << ','
                  << value.spectralPreprocessingMeanMs << ','
                  << value.fftMeanMs << ','
                  << value.imageFormationMeanMs << ','
                  << value.gpuPipelineMeanMs << ','
                  << value.runProcessingMeanMs << ','
                  << value.runProcessingMaxMs << '\n';
            stats.flush();

            std::printf("frames=%llu dropped=%llu run_deadline_exceedances=%llu "
                        "processing_p99=%.3f ms service_latency_p99=%.3f ms "
                        "service_latency_max=%.3f ms rate=%.3f B-scans/s\n",
                static_cast<unsigned long long>(value.processedFrames),
                static_cast<unsigned long long>(value.droppedFrames),
                static_cast<unsigned long long>(value.runDeadlineExceedances),
                value.processingP99Ms, value.serviceLatencyP99Ms,
                value.serviceLatencyMaxMs, value.achievedBScanRateHz);
            std::fflush(stdout);
        });

        // Intentionally no preview callback: OctSession therefore performs
        // no preview conversion, download, host copy, rendering, or network work.

        std::signal(SIGINT, onSignal);
        std::signal(SIGTERM, onSignal);

        std::exception_ptr workerFailure;
        std::thread worker([&]() {
            try {
                session.run();
            } catch (...) {
                workerFailure = std::current_exception();
            }
            finished.store(true);
        });

        bool timerStarted = false;
        std::chrono::steady_clock::time_point deadline;
        while (!finished.load()) {
            const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
            if (!timerStarted && running.load()) {
                // runStart was written before `running` was set, so reading
                // it here is ordered. Timing from it rather than from this
                // poll keeps the duration from starting up to one poll late.
                deadline = runStart + std::chrono::seconds(
                    static_cast<std::chrono::seconds::rep>(options.durationSeconds));
                timerStarted = true;
                std::printf("headless measurement started for %llu second(s)\n",
                    static_cast<unsigned long long>(options.durationSeconds));
                std::fflush(stdout);
            }

            if (gStopSignal != 0 || (timerStarted && now >= deadline)) {
                session.requestStop();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }

        worker.join();
        if (workerFailure) {
            std::rethrow_exception(workerFailure);
        }

        // A failed write (a full disk, for example) is reported rather than
        // leaving a silently truncated measurement.
        stats.flush();
        if (!stats) {
            throw std::runtime_error("writing the statistics file failed: " + options.statsPath);
        }

        std::printf("statistics written to %s\n", options.statsPath.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
