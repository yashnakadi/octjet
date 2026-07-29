#include "oct/file_frame_source.hpp"
#include "oct/gpu_smoke.hpp"
#include "oct/raw_frame.hpp"
#include "oct/version.hpp"

#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void printUsage(std::FILE* out) {
    std::fprintf(out,
                 "usage:\n"
                 "  oct_cli\n"
                 "      Print build info and run the toolchain smoke test.\n"
                 "  oct_cli inspect <file> --spectral-samples <N> --a-lines <N>\n"
                 "      Load and validate a headerless uint16_t raw frame\n"
                 "      (layout raw[aLine * spectralSamples + k]) and print statistics.\n");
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
    std::printf("built with CUDA: %s\n", oct::built_with_cuda() ? "yes" : "no");

    const oct::SmokeResult result = oct::run_smoke_test();
    std::printf("smoke test: %s (%s, %s)\n",
                result.ok ? "PASS" : "FAIL",
                result.used_cuda ? "GPU" : "CPU",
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

} // namespace

int main(int argc, char** argv) {
    if (argc <= 1) {
        return runSmoke();
    }
    if (std::strcmp(argv[1], "inspect") == 0) {
        return runInspect(argc, argv);
    }
    if (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        printUsage(stdout);
        return 0;
    }
    std::fprintf(stderr, "error: unknown command '%s'\n", argv[1]);
    printUsage(stderr);
    return 2;
}
