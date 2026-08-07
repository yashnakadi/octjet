#include "oct/background_subtraction.hpp"
#include "oct/dispersion.hpp"
#include "oct/k_linearization.hpp"
#include "oct/oct_pipeline.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/spectral_window.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef OCT_CLI_PATH
#error "OCT_CLI_PATH must be defined by the build"
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                  \
        }                                                                  \
    } while (0)

void checkExit(int actual, int expected, const char* what, int line) {
    if (actual != expected) {
        std::printf("FAIL %s:%d: %s exited %d, expected %d\n",
                    __FILE__, line, what, actual, expected);
        ++g_failures;
    }
}

// The deterministic case used throughout: 8 spectral samples, 2 A-lines.
constexpr std::size_t kSpectralSamples = 8;
constexpr std::size_t kDepthBins = kSpectralSamples / 2;
constexpr std::size_t kALines = 2;

const std::vector<std::uint16_t>& rawSamples() {
    static const std::vector<std::uint16_t> samples = {
        100, 220, 340, 460, 580, 700, 820, 940,
        50, 90, 130, 170, 210, 250, 290, 330};
    return samples;
}

const std::vector<double>& calibrationPhase() {
    // Linear phase: the fit is the identity, so the interpolation map is
    // well behaved and the case stays deterministic.
    static const std::vector<double> phase = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    return phase;
}

const std::vector<float>& backgroundValues() {
    static const std::vector<float> values = {10.0f, 20.0f, 30.0f, 40.0f,
                                              50.0f, 60.0f, 70.0f, 80.0f};
    return values;
}

void writeRawFrame(const fs::path& path, const std::vector<std::uint16_t>& samples) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(samples.data()),
              static_cast<std::streamsize>(samples.size() * sizeof(std::uint16_t)));
}

void writeNumberLines(const fs::path& path, const std::vector<double>& values) {
    std::ofstream out(path, std::ios::trunc);
    for (const double value : values) {
        out << value << "\n";
    }
}

void writeNumberLines(const fs::path& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::trunc);
    for (const float value : values) {
        out << value << "\n";
    }
}

// Runs oct_cli with the given argument string, discarding its output.
int runCli(const std::string& arguments) {
    const std::string command =
        std::string("\"") + OCT_CLI_PATH + "\" " + arguments + " > /dev/null 2>&1";
    const int status = std::system(command.c_str());
    if (status == -1) {
        return -1;
    }
    // Extract the child's exit code from the wait status.
    return (status & 0x7F) == 0 ? ((status >> 8) & 0xFF) : -1;
}

std::string quoted(const fs::path& path) {
    return "\"" + path.string() + "\"";
}

// Builds the full valid command with each piece substitutable.
std::string processCommand(const fs::path& raw, const fs::path& calibration,
                           const fs::path& background, std::size_t spectralSamples,
                           std::size_t aLines, const fs::path& output,
                           const std::string& c2 = "0", const std::string& c3 = "0") {
    return "process " + quoted(raw) +
           " --calibration " + quoted(calibration) +
           " --background " + quoted(background) +
           " --spectral-samples " + std::to_string(spectralSamples) +
           " --a-lines " + std::to_string(aLines) +
           " --c2 " + c2 +
           " --c3 " + c3 +
           " --output " + quoted(output);
}

bool cudaDeviceUsable() {
    try {
        const oct::CudaOctPipeline probe(
            {kSpectralSamples, kALines},
            oct::BackgroundSpectrum(backgroundValues()),
            oct::buildInterpolationMap(calibrationPhase()),
            oct::SpectralWindow::hann(kSpectralSamples),
            oct::DispersionCoefficients::none());
        (void)probe.imageSampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

// --- Argument validation: no GPU needed, the CLI fails before any CUDA use
// only for argument-shape errors, so these run unconditionally. ---

void testArgumentValidation(const fs::path& dir) {
    const fs::path raw = dir / "frame.raw";
    const fs::path calibration = dir / "calibration.csv";
    const fs::path background = dir / "background.txt";
    const fs::path output = dir / "out.f32";

    // Missing arguments.
    checkExit(runCli("process"), 2, "no arguments", __LINE__);
    checkExit(runCli("process " + quoted(raw)), 2, "raw only", __LINE__);

    // One extra argument.
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output) + " --extra"),
              2, "extra argument", __LINE__);

    // Changed argument order: --background before --calibration.
    const std::string swapped =
        "process " + quoted(raw) +
        " --background " + quoted(background) +
        " --calibration " + quoted(calibration) +
        " --spectral-samples " + std::to_string(kSpectralSamples) +
        " --a-lines " + std::to_string(kALines) +
        " --c2 0 --c3 0"
        " --output " + quoted(output);
    checkExit(runCli(swapped), 2, "swapped flags", __LINE__);

    // --c3 before --c2 is also rejected: the order is fixed.
    const std::string swappedCoefficients =
        "process " + quoted(raw) +
        " --calibration " + quoted(calibration) +
        " --background " + quoted(background) +
        " --spectral-samples " + std::to_string(kSpectralSamples) +
        " --a-lines " + std::to_string(kALines) +
        " --c3 0 --c2 0"
        " --output " + quoted(output);
    checkExit(runCli(swappedCoefficients), 2, "swapped c2/c3", __LINE__);

    // Missing --c2 and --c3 entirely (the old pre-dispersion syntax).
    const std::string noCoefficients =
        "process " + quoted(raw) +
        " --calibration " + quoted(calibration) +
        " --background " + quoted(background) +
        " --spectral-samples " + std::to_string(kSpectralSamples) +
        " --a-lines " + std::to_string(kALines) +
        " --output " + quoted(output);
    checkExit(runCli(noCoefficients), 2, "missing c2 and c3", __LINE__);

    // Non-numeric and non-finite coefficients.
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output, "abc", "0")),
              2, "non-numeric c2", __LINE__);
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output, "0", "xyz")),
              2, "non-numeric c3", __LINE__);
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output, "nan", "0")),
              2, "NaN c2", __LINE__);
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output, "0", "nan")),
              2, "NaN c3", __LINE__);
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output, "inf", "0")),
              2, "infinite c2", __LINE__);
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output, "0", "-inf")),
              2, "negative infinite c3", __LINE__);

    // Invalid numeric values.
    const std::string badSpectral =
        "process " + quoted(raw) +
        " --calibration " + quoted(calibration) +
        " --background " + quoted(background) +
        " --spectral-samples abc"
        " --a-lines " + std::to_string(kALines) +
        " --output " + quoted(output);
    checkExit(runCli(badSpectral), 2, "non-numeric spectral samples", __LINE__);

    const std::string negativeALines =
        "process " + quoted(raw) +
        " --calibration " + quoted(calibration) +
        " --background " + quoted(background) +
        " --spectral-samples " + std::to_string(kSpectralSamples) +
        " --a-lines -4"
        " --output " + quoted(output);
    checkExit(runCli(negativeALines), 2, "negative a-lines", __LINE__);
}

// --- Everything below needs a working pipeline (and therefore a GPU). ---

void testValidRun(const fs::path& dir) {
    const fs::path raw = dir / "frame.raw";
    const fs::path calibration = dir / "calibration.csv";
    const fs::path background = dir / "background.txt";
    const fs::path output = dir / "out.f32";

    writeRawFrame(raw, rawSamples());
    writeNumberLines(calibration, calibrationPhase());
    writeNumberLines(background, backgroundValues());

    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    output)),
              0, "valid run", __LINE__);

    // The file must be exactly aLines * depthBins float32 values, no header.
    CHECK(fs::exists(output));
    const std::uintmax_t expectedBytes = kALines * kDepthBins * sizeof(float);
    CHECK(fs::file_size(output) == expectedBytes);

    // Its contents must match what the pipeline produces in process.
    std::vector<float> fromFile(kALines * kDepthBins, 0.0f);
    std::ifstream in(output, std::ios::binary);
    in.read(reinterpret_cast<char*>(fromFile.data()),
            static_cast<std::streamsize>(expectedBytes));
    CHECK(static_cast<std::uintmax_t>(in.gcount()) == expectedBytes);

    const oct::FrameDimensions dims{kSpectralSamples, kALines};
    const oct::RawFrame frame(dims, rawSamples());
    oct::CudaOctPipeline pipeline(dims, oct::BackgroundSpectrum(backgroundValues()),
                                  oct::buildInterpolationMap(calibrationPhase()),
                                  oct::SpectralWindow::hann(kSpectralSamples),
            oct::DispersionCoefficients::none());
    std::vector<float> expected(pipeline.imageSampleCount(), 0.0f);
    pipeline.process(frame.view(), expected.data(), expected.size());

    CHECK(fromFile.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); i++) {
        if (fromFile[i] != expected[i]) {
            std::printf("FAIL %s:%d: output[%zu] = %f, expected %f\n",
                        __FILE__, __LINE__, i, static_cast<double>(fromFile[i]),
                        static_cast<double>(expected[i]));
            ++g_failures;
            break;
        }
    }
}

void testNonzeroDispersionRun(const fs::path& dir) {
    const fs::path raw = dir / "frame.raw";
    const fs::path calibration = dir / "calibration.csv";
    const fs::path background = dir / "background.txt";
    const fs::path zeroOutput = dir / "disp_zero.f32";
    const fs::path dispOutput = dir / "disp_nonzero.f32";

    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    zeroOutput, "0", "0")),
              0, "zero dispersion run", __LINE__);
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    dispOutput, "2.5", "-1.25")),
              0, "nonzero dispersion run", __LINE__);

    const std::uintmax_t expectedBytes = kALines * kDepthBins * sizeof(float);
    CHECK(fs::file_size(zeroOutput) == expectedBytes);
    CHECK(fs::file_size(dispOutput) == expectedBytes);

    const auto readImage = [&](const fs::path& path) {
        std::vector<float> values(kALines * kDepthBins, 0.0f);
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(expectedBytes));
        return values;
    };

    const std::vector<float> zeroImage = readImage(zeroOutput);
    const std::vector<float> dispImage = readImage(dispOutput);

    // Dispersion must actually change the image.
    bool anyDifference = false;
    for (std::size_t i = 0; i < zeroImage.size(); i++) {
        if (zeroImage[i] != dispImage[i]) {
            anyDifference = true;
        }
    }
    CHECK(anyDifference);

    // And the nonzero run must match the pipeline run with the same
    // coefficients.
    const oct::FrameDimensions dims{kSpectralSamples, kALines};
    const oct::RawFrame frame(dims, rawSamples());
    oct::CudaOctPipeline pipeline(dims, oct::BackgroundSpectrum(backgroundValues()),
                                  oct::buildInterpolationMap(calibrationPhase()),
                                  oct::SpectralWindow::hann(kSpectralSamples),
                                  oct::DispersionCoefficients(2.5f, -1.25f));
    std::vector<float> expected(pipeline.imageSampleCount(), 0.0f);
    pipeline.process(frame.view(), expected.data(), expected.size());

    for (std::size_t i = 0; i < expected.size(); i++) {
        if (dispImage[i] != expected[i]) {
            std::printf("FAIL %s:%d: dispersion output[%zu] = %f, expected %f\n",
                        __FILE__, __LINE__, i, static_cast<double>(dispImage[i]),
                        static_cast<double>(expected[i]));
            ++g_failures;
            break;
        }
    }
}

void testFileErrors(const fs::path& dir) {
    const fs::path raw = dir / "frame.raw";
    const fs::path calibration = dir / "calibration.csv";
    const fs::path background = dir / "background.txt";
    const fs::path output = dir / "out2.f32";

    // Missing raw file.
    checkExit(runCli(processCommand(dir / "missing.raw", calibration, background,
                                    kSpectralSamples, kALines, output)),
              1, "missing raw file", __LINE__);

    // Wrong raw byte count: the frame is declared larger than it is.
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples,
                                    kALines + 1, output)),
              1, "wrong raw byte count", __LINE__);

    // Missing calibration file.
    checkExit(runCli(processCommand(raw, dir / "missing.csv", background, kSpectralSamples,
                                    kALines, output)),
              1, "missing calibration", __LINE__);

    // Missing background file.
    checkExit(runCli(processCommand(raw, calibration, dir / "missing.txt", kSpectralSamples,
                                    kALines, output)),
              1, "missing background", __LINE__);

    // Wrong calibration value count.
    const fs::path shortCalibration = dir / "short_calibration.csv";
    writeNumberLines(shortCalibration, std::vector<double>{1.0, 2.0, 3.0, 4.0});
    checkExit(runCli(processCommand(raw, shortCalibration, background, kSpectralSamples,
                                    kALines, output)),
              1, "wrong calibration count", __LINE__);

    // Wrong background value count.
    const fs::path shortBackground = dir / "short_background.txt";
    writeNumberLines(shortBackground, std::vector<float>{1.0f, 2.0f, 3.0f});
    checkExit(runCli(processCommand(raw, calibration, shortBackground, kSpectralSamples,
                                    kALines, output)),
              1, "wrong background count", __LINE__);

    // Output path inside a directory that does not exist.
    checkExit(runCli(processCommand(raw, calibration, background, kSpectralSamples, kALines,
                                    dir / "no_such_dir" / "out.f32")),
              1, "invalid output path", __LINE__);
}

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "oct-engine-cli-tests";
    fs::remove_all(dir);
    fs::create_directories(dir);

    // The argument-shape checks need the input files to exist so that only
    // the argument handling is under test.
    writeRawFrame(dir / "frame.raw", rawSamples());
    writeNumberLines(dir / "calibration.csv", calibrationPhase());
    writeNumberLines(dir / "background.txt", backgroundValues());

    testArgumentValidation(dir);

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU CLI tests skipped "
                    "(argument validation tests ran)\n");
        fs::remove_all(dir);
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all CLI process checks passed\n");
        return 0;
    }

    testValidRun(dir);
    testNonzeroDispersionRun(dir);
    testFileErrors(dir);

    fs::remove_all(dir);

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all CLI process checks passed\n");
    return 0;
}
