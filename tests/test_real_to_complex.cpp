#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/dispersion.hpp"
#include "oct/processing_error.hpp"
#include "oct/real_to_complex.hpp"

#include <cufft.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// Both classes directly own their resources (or none) and are intentionally
// non-copyable and non-movable.
static_assert(!std::is_copy_constructible_v<oct::DeviceComplexFrameBuffer>,
              "DeviceComplexFrameBuffer must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::DeviceComplexFrameBuffer>,
              "DeviceComplexFrameBuffer must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::DeviceComplexFrameBuffer>,
              "DeviceComplexFrameBuffer must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::DeviceComplexFrameBuffer>,
              "DeviceComplexFrameBuffer must not be move-assignable");

static_assert(!std::is_copy_constructible_v<oct::CudaRealToComplexConverter>,
              "CudaRealToComplexConverter must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaRealToComplexConverter>,
              "CudaRealToComplexConverter must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaRealToComplexConverter>,
              "CudaRealToComplexConverter must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaRealToComplexConverter>,
              "CudaRealToComplexConverter must not be move-assignable");

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                  \
        }                                                                  \
    } while (0)

template <typename Fn>
void checkThrowsContaining(Fn&& fn, const char* needle, int line) {
    try {
        fn();
        std::printf("FAIL %s:%d: expected exception containing '%s', nothing thrown\n",
                    __FILE__, line, needle);
        ++g_failures;
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(needle) == std::string::npos) {
            std::printf("FAIL %s:%d: message '%s' does not contain '%s'\n",
                        __FILE__, line, e.what(), needle);
            ++g_failures;
        }
    }
}

#define CHECK_THROWS(expr, needle) \
    checkThrowsContaining([&] { (void)(expr); }, needle, __LINE__)

// GPU-dependent tests are skipped cleanly when no device is usable.
bool cudaDeviceUsable() {
    try {
        const oct::DeviceComplexFrameBuffer probe({4, 1});
        (void)probe.complexSampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

// --- Validation tests that need no device -------------------------------

void testInvalidDimensions() {
    CHECK_THROWS(oct::DeviceComplexFrameBuffer({0, 4}), "non-zero");
    CHECK_THROWS(oct::DeviceComplexFrameBuffer({4, 0}), "non-zero");
    CHECK_THROWS(oct::CudaRealToComplexConverter({0, 4}, oct::DispersionCoefficients::none()),
                 "non-zero");
}

// --- Complex buffer -----------------------------------------------------

void testComplexBufferShape() {
    const oct::FrameDimensions dims{8, 3};
    oct::DeviceComplexFrameBuffer buffer(dims);

    CHECK(buffer.dimensions().spectralSamples == 8);
    CHECK(buffer.dimensions().aLines == 3);
    // One cufftComplex per spectral sample of every A-line: full length, not
    // the spectralSamples / 2 + 1 real-to-complex layout.
    CHECK(buffer.complexSampleCount() == 24);
    CHECK(buffer.deviceData() != nullptr);
}

void testComplexBufferDownloadValidation() {
    const oct::FrameDimensions dims{4, 2};
    oct::DeviceComplexFrameBuffer buffer(dims);
    std::vector<cufftComplex> host(buffer.complexSampleCount());

    CHECK_THROWS(buffer.download(nullptr, host.size()), "null");
    CHECK_THROWS(buffer.download(host.data(), host.size() - 1), "does not match complex frame");
    CHECK_THROWS(buffer.download(host.data(), host.size() + 1), "does not match complex frame");
}

// --- Real-to-complex conversion -----------------------------------------

void testConversionCopiesRealValues() {
    // Two A-lines with positive, negative and zero values.
    const oct::FrameDimensions dims{4, 2};
    const std::vector<float> input = {1.0f, -2.5f, 0.0f, 4.25f,
                                      -10.0f, 20.0f, 30.5f, -40.0f};

    oct::DeviceFrameBuffer realBuffer(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    realBuffer.upload(input.data(), input.size());

    oct::CudaRealToComplexConverter converter(dims, oct::DispersionCoefficients::none());
    converter.convert(realBuffer, complexBuffer);

    std::vector<cufftComplex> output(complexBuffer.complexSampleCount());
    complexBuffer.download(output.data(), output.size());

    for (std::size_t i = 0; i < input.size(); i++) {
        CHECK(output[i].x == input[i]);
        CHECK(output[i].y == 0.0f);
    }

    // The real input must be untouched by the conversion.
    std::vector<float> realAfter(input.size(), 0.0f);
    realBuffer.download(realAfter.data(), realAfter.size());
    for (std::size_t i = 0; i < input.size(); i++) {
        CHECK(realAfter[i] == input[i]);
    }
}

void testConversionDimensionMismatch() {
    const oct::FrameDimensions dims{4, 2};
    oct::CudaRealToComplexConverter converter(dims, oct::DispersionCoefficients::none());

    oct::DeviceFrameBuffer realBuffer(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    oct::DeviceFrameBuffer wrongReal({4, 3});
    oct::DeviceComplexFrameBuffer wrongComplex({4, 3});

    CHECK_THROWS(converter.convert(wrongReal, complexBuffer),
                 "input frame dimensions do not match");
    CHECK_THROWS(converter.convert(realBuffer, wrongComplex),
                 "output frame dimensions do not match");
}

void testConversionReuseAcrossFrames() {
    // One converter, several frames: no per-frame allocation, correct data
    // every time.
    const oct::FrameDimensions dims{4, 1};
    oct::CudaRealToComplexConverter converter(dims, oct::DispersionCoefficients::none());
    oct::DeviceFrameBuffer realBuffer(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);

    for (int frame = 0; frame < 3; frame++) {
        std::vector<float> input(4, 0.0f);
        for (std::size_t k = 0; k < input.size(); k++) {
            input[k] = static_cast<float>(frame * 10 + static_cast<int>(k));
        }
        realBuffer.upload(input.data(), input.size());
        converter.convert(realBuffer, complexBuffer);

        std::vector<cufftComplex> output(complexBuffer.complexSampleCount());
        complexBuffer.download(output.data(), output.size());
        for (std::size_t k = 0; k < input.size(); k++) {
            CHECK(output[k].x == input[k]);
            CHECK(output[k].y == 0.0f);
        }
    }
}

} // namespace

int main() {
    testInvalidDimensions();

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU tests skipped "
                    "(dimension validation tests ran)\n");
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all real-to-complex checks passed\n");
        return 0;
    }

    testComplexBufferShape();
    testComplexBufferDownloadValidation();
    testConversionCopiesRealValues();
    testConversionDimensionMismatch();
    testConversionReuseAcrossFrames();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all real-to-complex checks passed\n");
    return 0;
}
