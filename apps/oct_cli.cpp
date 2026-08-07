#include "oct/background_file.hpp"
#include "oct/calibration_csv.hpp"
#include "oct/dispersion.hpp"
#include "oct/file_frame_source.hpp"
#include "oct/gpu_smoke.hpp"
#include "oct/image_writer.hpp"
#include "oct/k_linearization.hpp"
#include "oct/oct_pipeline.hpp"
#include "oct/raw_frame.hpp"
#include "oct/spectral_window.hpp"
#include "oct/version.hpp"

#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

void printUsage(std::FILE* out) {
    std::fprintf(out,
                 "usage:\n"
                 "  oct_cli\n"
                 "      Print build info and run the toolchain smoke test.\n"
                 "  oct_cli inspect <file> --spectral-samples <N> --a-lines <N>\n"
                 "      Load and validate a headerless uint16_t raw frame\n"
                 "      (layout raw[aLine * spectralSamples + k]) and print statistics.\n"
                 "  oct_cli process <raw-file> --calibration <calibration.csv>"
                 " --background <background.txt> \\\n"
                 "      --spectral-samples <N> --a-lines <N> --c2 <value> --c3 <value>"
                 " --output <image.f32>\n"
                 "      Process one raw frame into a headerless float32 B-scan\n"
                 "      (layout image[aLine * depthBins + depth],"
                 " depthBins = spectralSamples / 2).\n"
                 "      Arguments must appear in exactly this order.\n");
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

int runSmoke() {
    std::printf("%s %s\n", oct::kEngineName, oct::kEngineVersion);

    const oct::SmokeResult result = oct::run_smoke_test();
    std::printf("smoke test: %s (%s)\n",
                result.ok ? "PASS" : "FAIL",
                result.detail.c_str());
    return result.ok ? 0 : 1;
}

int runInspect(int argc, char** argv) {
    /*
    argv[0] = "oct_cli"
    argv[1] = "inspect"
    argv[2] = "frame.raw"
    argv[3] = "--spectral-samples"
    argv[4] = "2048"
    argv[5] = "--a-lines"
    argv[6] = "1024"
    */

    if (argc != 7) {
        std::fprintf(stderr, "error: invalid arguments\n");
        printUsage(stderr);
        return 2;
    }

    const char* file = argv[2];
    std::size_t spectralSamples = 0;
    std::size_t aLines = 0;

    if (std::strcmp(argv[3], "--spectral-samples") != 0) {
        std::fprintf(stderr, "error: expected --spectral-samples\n");
        return 2;
    }

    if (!parseSize(argv[4], spectralSamples)) {
        std::fprintf(
            stderr,
            "error: invalid --spectral-samples value '%s'\n",
            argv[4]
        );
        return 2;
    }

    if (std::strcmp(argv[5], "--a-lines") != 0) {
        std::fprintf(stderr, "error: expected --a-lines\n");
        return 2;
    }

    if (!parseSize(argv[6], aLines)) {
        std::fprintf(
            stderr,
            "error: invalid --a-lines value '%s'\n",
            argv[6]
        );
        return 2;
    }

    try {
        const oct::FileFrameSource source(file, {spectralSamples, aLines});
        const oct::RawFrame frame = source.readFrame();
        const oct::FrameStats stats = oct::computeStats(frame.view());

        std::printf("file: %s\n", file);
        std::printf("spectral samples: %zu\n", source.dimensions().spectralSamples);
        std::printf("a-lines: %zu\n", source.dimensions().aLines);
        std::printf("sample count: %zu\n", frame.sampleCount());
        std::printf("expected bytes: %zu\n", source.expectedByteCount());
        std::printf("actual bytes: %" PRIuMAX "\n",
                    static_cast<std::uintmax_t>(source.fileSizeBytes()));
        std::printf("min: %u\n", static_cast<unsigned>(stats.min));
        std::printf("max: %u\n", static_cast<unsigned>(stats.max));
        std::printf("mean: %.3f\n", stats.mean);
        return 0;
    } catch (const oct::FrameError& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

int runProcess(int argc, char** argv) {
    /*
    argv[0]  = "oct_cli"
    argv[1]  = "process"
    argv[2]  = "frame.raw"
    argv[3]  = "--calibration"
    argv[4]  = "calibration.csv"
    argv[5]  = "--background"
    argv[6]  = "background.txt"
    argv[7]  = "--spectral-samples"
    argv[8]  = "2048"
    argv[9]  = "--a-lines"
    argv[10] = "1024"
    argv[11] = "--c2"
    argv[12] = "0"
    argv[13] = "--c3"
    argv[14] = "0"
    argv[15] = "--output"
    argv[16] = "image.f32"
    */

    if (argc != 17) {
        std::fprintf(stderr, "error: invalid arguments\n");
        printUsage(stderr);
        return 2;
    }

    const char* rawPath = argv[2];

    if (std::strcmp(argv[3], "--calibration") != 0) {
        std::fprintf(stderr, "error: expected --calibration\n");
        return 2;
    }
    const char* calibrationPath = argv[4];

    if (std::strcmp(argv[5], "--background") != 0) {
        std::fprintf(stderr, "error: expected --background\n");
        return 2;
    }
    const char* backgroundPath = argv[6];

    if (std::strcmp(argv[7], "--spectral-samples") != 0) {
        std::fprintf(stderr, "error: expected --spectral-samples\n");
        return 2;
    }
    std::size_t spectralSamples = 0;
    if (!parseSize(argv[8], spectralSamples)) {
        std::fprintf(stderr, "error: invalid --spectral-samples value '%s'\n", argv[8]);
        return 2;
    }

    if (std::strcmp(argv[9], "--a-lines") != 0) {
        std::fprintf(stderr, "error: expected --a-lines\n");
        return 2;
    }
    std::size_t aLines = 0;
    if (!parseSize(argv[10], aLines)) {
        std::fprintf(stderr, "error: invalid --a-lines value '%s'\n", argv[10]);
        return 2;
    }

    if (std::strcmp(argv[11], "--c2") != 0) {
        std::fprintf(stderr, "error: expected --c2\n");
        return 2;
    }

    float c2 = 0.0f;
    if (!parseFiniteFloat(argv[12], c2)) {
        std::fprintf(stderr, "error: invalid --c2 value '%s'\n", argv[12]);
        return 2;
    }

    if (std::strcmp(argv[13], "--c3") != 0) {
        std::fprintf(stderr, "error: expected --c3\n");
        return 2;
    }
    
    float c3 = 0.0f;
    if (!parseFiniteFloat(argv[14], c3)) {
        std::fprintf(stderr, "error: invalid --c3 value '%s'\n", argv[14]);
        return 2;
    }

    if (std::strcmp(argv[15], "--output") != 0) {
        std::fprintf(stderr, "error: expected --output\n");
        return 2;
    }
    const char* outputPath = argv[16];

    try {
        const oct::FrameDimensions dims{spectralSamples, aLines};

        // Initialization happens once, before any frame is processed.
        const oct::FileFrameSource source(rawPath, dims);
        const oct::RawFrame frame = source.readFrame();

        const std::vector<double> phase = oct::readCalibrationCsv(calibrationPath, spectralSamples);
        const oct::InterpolationMap interpolationMap = oct::buildInterpolationMap(phase);

        const oct::BackgroundSpectrum background = oct::readBackgroundFile(backgroundPath, spectralSamples);

        const oct::SpectralWindow window = oct::SpectralWindow::hann(spectralSamples);

        const oct::DispersionCoefficients dispersion(c2, c3);

        oct::CudaOctPipeline pipeline(dims, background, interpolationMap, window, dispersion);

        std::vector<float> image(pipeline.imageSampleCount(), 0.0f);
        pipeline.process(frame.view(), image.data(), image.size());

        oct::writeFloatImage(outputPath, image.data(), image.size());

        // Summary statistics come from the downloaded image.
        float minimumDb = image[0];
        float maximumDb = image[0];
        double sumDb = 0.0;
        for (std::size_t i = 0; i < image.size(); i++) {
            if (image[i] < minimumDb) {
                minimumDb = image[i];
            }
            if (image[i] > maximumDb) {
                maximumDb = image[i];
            }
            sumDb += static_cast<double>(image[i]);
        }
        const double meanDb = sumDb / static_cast<double>(image.size());

        std::printf("input: %s\n", rawPath);
        std::printf("calibration: %s\n", calibrationPath);
        std::printf("background: %s\n", backgroundPath);
        std::printf("output: %s\n", outputPath);
        std::printf("spectral samples: %zu\n", spectralSamples);
        std::printf("a-lines: %zu\n", aLines);
        std::printf("depth bins: %zu\n", pipeline.depthBins());
        std::printf("dispersion c2: %.6g\n", static_cast<double>(dispersion.c2()));
        std::printf("dispersion c3: %.6g\n", static_cast<double>(dispersion.c3()));
        std::printf("input bytes: %zu\n", source.expectedByteCount());
        std::printf("output floats: %zu\n", image.size());
        std::printf("output bytes: %zu\n", image.size() * sizeof(float));
        std::printf("min dB: %.3f\n", static_cast<double>(minimumDb));
        std::printf("max dB: %.3f\n", static_cast<double>(maximumDb));
        std::printf("mean dB: %.3f\n", meanDb);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc <= 1) {
        return runSmoke();
    }
    if (std::strcmp(argv[1], "inspect") == 0) {
        return runInspect(argc, argv);
    }
    if (std::strcmp(argv[1], "process") == 0) {
        return runProcess(argc, argv);
    }
    if (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        printUsage(stdout);
        return 0;
    }
    std::fprintf(stderr, "error: unknown command '%s'\n", argv[1]);
    printUsage(stderr);
    return 2;
}
