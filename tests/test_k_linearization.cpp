#include "oct/background_subtraction.hpp"
#include "oct/calibration_csv.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/k_linearization.hpp"
#include "oct/raw_frame.hpp"
#include "oct/spectral_window.hpp"

#include "cuda_raw_test_frame.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#ifndef OCT_CALIBRATION_DIR
#error "OCT_CALIBRATION_DIR must be defined by the build"
#endif

// CudaKLinearizer directly owns its preallocated CUDA device buffers and is
// intentionally non-copyable and non-movable.
static_assert(!std::is_copy_constructible_v<oct::CudaKLinearizer>,
              "CudaKLinearizer must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaKLinearizer>,
              "CudaKLinearizer must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaKLinearizer>,
              "CudaKLinearizer must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaKLinearizer>,
              "CudaKLinearizer must not be move-assignable");

namespace fs = std::filesystem;

namespace {

int g_failures = 0;
// CPU reference for live DC removal: the mean of each spectral column across
// all A-lines of this same frame.
std::vector<float> referenceMeanSpectrum(const oct::RawFrame& frame) {
    const std::size_t n = frame.dimensions().spectralSamples;
    const std::size_t a = frame.dimensions().aLines;
    std::vector<float> mean(n, 0.0f);
    for (std::size_t k = 0; k < n; k++) {
        double sum = 0.0;
        for (std::size_t line = 0; line < a; line++) {
            sum += static_cast<double>(frame.sample(line, k));
        }
        mean[k] = static_cast<float>(sum / static_cast<double>(a));
    }
    return mean;
}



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

bool nearlyEqual(double a, double b, double tolerance) {
    return std::fabs(a - b) <= tolerance;
}

// --- Host-side calibration and map tests -------------------------------

void testCubicFit() {
    // Phase already spans [0, 1], so the normalized fit axis equals phase and
    // the recovered coefficients are directly comparable.
    constexpr std::size_t n = 64;
    std::vector<double> phase(n);
    std::vector<double> pixel(n);
    for (std::size_t i = 0; i < n; i++) {
        const double p = static_cast<double>(i) / static_cast<double>(n - 1);
        phase[i] = p;
        pixel[i] = 1.0 + 2.0 * p + 3.0 * p * p + 4.0 * p * p * p;
    }

    const std::vector<double> coefficients = oct::fitCubicPolynomial(phase, pixel);
    CHECK(coefficients.size() == 4);
    CHECK(nearlyEqual(coefficients[0], 1.0, 1e-8));
    CHECK(nearlyEqual(coefficients[1], 2.0, 1e-8));
    CHECK(nearlyEqual(coefficients[2], 3.0, 1e-8));
    CHECK(nearlyEqual(coefficients[3], 4.0, 1e-8));

    // Evaluation reproduces the sampled data.
    for (std::size_t i = 0; i < n; i++) {
        CHECK(nearlyEqual(oct::evaluatePolynomial(coefficients, phase[i]), pixel[i], 1e-8));
    }

    CHECK_THROWS(oct::fitCubicPolynomial({0.0, 1.0}, {1.0, 2.0}), "at least 4 points");
    CHECK_THROWS(oct::fitCubicPolynomial({0.0, 1.0, 2.0, 3.0}, {1.0, 2.0}), "matching input sizes");
    CHECK_THROWS(oct::fitCubicPolynomial({1.0, 1.0, 1.0, 1.0}, {1.0, 2.0, 3.0, 4.0}),
                 "non-zero phase span");
}

void testEvaluatePolynomial() {
    const std::vector<double> coefficients = {2.0, 0.0, 1.0}; // 2 + x^2
    CHECK(nearlyEqual(oct::evaluatePolynomial(coefficients, 0.0), 2.0, 1e-12));
    CHECK(nearlyEqual(oct::evaluatePolynomial(coefficients, 3.0), 11.0, 1e-12));
}

void testPhaseValidation() {
    CHECK_THROWS(oct::validateCalibrationPhase({1.0, 2.0, 3.0},
                                               oct::PhaseMonotonicity::RequireOverallIncreasing),
                 "at least 4 samples");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(oct::validateCalibrationPhase({1.0, nan, 3.0, 4.0},
                                               oct::PhaseMonotonicity::RequireOverallIncreasing),
                 "non-finite");

    // Flat and overall-decreasing data are rejected under both policies.
    CHECK_THROWS(oct::validateCalibrationPhase({5.0, 5.0, 5.0, 5.0},
                                               oct::PhaseMonotonicity::RequireOverallIncreasing),
                 "not increasing overall");
    CHECK_THROWS(oct::validateCalibrationPhase({4.0, 3.0, 2.0, 1.0},
                                               oct::PhaseMonotonicity::RequireOverallIncreasing),
                 "not increasing overall");

    // A local backward step is tolerated by default but rejected in strict
    // mode: this is exactly the shape of the shipped calibration data.
    const std::vector<double> noisy = {1.0, 3.0, 2.5, 6.0, 9.0};
    oct::validateCalibrationPhase(noisy, oct::PhaseMonotonicity::RequireOverallIncreasing);
    CHECK_THROWS(oct::validateCalibrationPhase(noisy,
                                               oct::PhaseMonotonicity::RequireStrictlyIncreasing),
                 "not strictly increasing");
}

void testInterpolationMapValidation() {
    // Valid map over a 4-sample spectrum.
    const oct::InterpolationMap map({0u, 0u, 1u, 2u}, {0.0f, 0.5f, 0.25f, 1.0f});
    CHECK(map.size() == 4);
    CHECK(map.leftIndex(2) == 1u);
    CHECK(map.weight(2) == 0.25f);
    CHECK_THROWS(map.leftIndex(4), "out of range");
    CHECK_THROWS(map.weight(4), "out of range");

    CHECK_THROWS(oct::InterpolationMap({}, {}), "must not be empty");
    CHECK_THROWS(oct::InterpolationMap({0u, 1u}, {0.0f}), "differ in size");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS(oct::InterpolationMap({0u, 0u, 1u, 2u}, {0.0f, nan, 0.0f, 1.0f}),
                 "non-finite");
    CHECK_THROWS(oct::InterpolationMap({0u, 0u, 1u, 2u}, {0.0f, 1.5f, 0.0f, 1.0f}),
                 "out of range");
    CHECK_THROWS(oct::InterpolationMap({0u, 0u, 1u, 2u}, {0.0f, -0.1f, 0.0f, 1.0f}),
                 "out of range");

    // leftIndex + 1 must stay inside a spectrum of size().
    CHECK_THROWS(oct::InterpolationMap({0u, 0u, 1u, 3u}, {0.0f, 0.0f, 0.0f, 0.0f}),
                 "interpolation index out of range");
}

void testFrameValidation() {
    const oct::InterpolationMap map({0u, 0u, 1u, 2u}, {0.0f, 0.5f, 0.25f, 1.0f});
    CHECK_THROWS(oct::validateKLinearization({0, 2}, map), "non-zero");
    CHECK_THROWS(oct::validateKLinearization({8, 2}, map),
                 "does not match spectral samples");
    oct::validateKLinearization({4, 2}, map); // must not throw
}

void testIdentityMapFromLinearPhase() {
    // Phase rising exactly one unit per pixel means the fitted polynomial is
    // the identity, so every uniformly spaced phase lands on an integer
    // pixel. This exercises the one-based to zero-based conversion.
    constexpr std::size_t n = 16;
    std::vector<double> phase(n);
    for (std::size_t i = 0; i < n; i++) {
        phase[i] = static_cast<double>(i) + 1.0;
    }

    const oct::InterpolationMap map = oct::buildInterpolationMap(phase);
    CHECK(map.size() == n);

    // One-based position i+1 must become zero-based position i. The map
    // stores that position split into an index and a weight, and a position
    // landing a rounding error below an integer is stored equivalently as
    // (index - 1, weight ~ 1). Reconstructing leftIndex + weight therefore
    // checks the one-based to zero-based conversion without depending on
    // which side of the integer the fit lands.
    for (std::size_t i = 0; i < n; i++) {
        const double position =
            static_cast<double>(map.leftIndex(i)) + static_cast<double>(map.weight(i));
        CHECK(nearlyEqual(position, static_cast<double>(i), 1e-3));
    }

    // Endpoint: the final sample has no right neighbour, so it is expressed
    // as the second-to-last index with full weight on the last sample.
    CHECK(map.leftIndex(n - 1) == static_cast<std::uint32_t>(n - 2));
    CHECK(nearlyEqual(map.weight(n - 1), 1.0, 1e-4));
}

// Every map must keep leftIndex + 1 inside the spectrum and weights in [0, 1].
void checkMapInvariants(const oct::InterpolationMap& map, int line) {
    const std::size_t size = map.size();
    for (std::size_t k = 0; k < size; k++) {
        const std::uint32_t left = map.leftIndex(k);
        const float weight = map.weight(k);
        if (static_cast<std::size_t>(left) + 1 >= size) {
            std::printf("FAIL %s:%d: leftIndex %u at k=%zu leaves no right neighbour (size %zu)\n",
                        __FILE__, line, left, k, size);
            ++g_failures;
            return;
        }
        if (!std::isfinite(weight) || weight < 0.0f || weight > 1.0f) {
            std::printf("FAIL %s:%d: weight %f at k=%zu out of range\n",
                        __FILE__, line, static_cast<double>(weight), k);
            ++g_failures;
            return;
        }
    }
}

void testEndpointClamping() {
    // Strongly curved phase makes the cubic fit extrapolate past both ends;
    // the map must still stay inside the spectrum.
    constexpr std::size_t n = 32;
    std::vector<double> phase(n);
    for (std::size_t i = 0; i < n; i++) {
        const double x = static_cast<double>(i);
        phase[i] = std::exp(x / 6.0);
    }

    const oct::InterpolationMap map = oct::buildInterpolationMap(phase);
    CHECK(map.size() == n);
    checkMapInvariants(map, __LINE__);
}

void testMapFromCalibrationFile() {
    // The calibration shipped in calibration/: one phase value per line.
    const fs::path file = fs::path(OCT_CALIBRATION_DIR) / "human_eye.csv";
    if (!fs::exists(file)) {
        std::printf("FAIL %s:%d: missing calibration file %s\n",
                    __FILE__, __LINE__, file.string().c_str());
        ++g_failures;
        return;
    }

    const std::vector<double> phase = oct::readCalibrationCsv(file, 2048);
    const oct::InterpolationMap map = oct::buildInterpolationMap(phase);
    CHECK(map.size() == 2048);
    checkMapInvariants(map, __LINE__);
}

// --- CUDA tests (require the Jetson/CUDA environment) -------------------

// Uploads `input`, runs k-linearization with `map`, and returns the result.
std::vector<float> runLinearizer(oct::FrameDimensions dims,
                                 const std::vector<float>& input,
                                 const oct::InterpolationMap& map) {
    oct::DeviceFrameBuffer source(dims);
    oct::DeviceFrameBuffer destination(dims);
    source.upload(input.data(), input.size());

    oct::CudaKLinearizer linearizer(dims, map);
    linearizer.linearize(source, destination);

    std::vector<float> output(input.size(), std::numeric_limits<float>::quiet_NaN());
    destination.download(output.data(), output.size());
    return output;
}

void testCudaIdentityInterpolation() {
    const oct::FrameDimensions dims{4, 1};
    // leftIndex = k with zero weight reproduces the input exactly; the last
    // sample uses the endpoint form (index n-2, weight 1), which also
    // resolves to the original value.
    const oct::InterpolationMap map({0u, 1u, 2u, 2u}, {0.0f, 0.0f, 0.0f, 1.0f});
    const std::vector<float> input = {10.0f, 20.0f, 30.0f, 40.0f};

    const std::vector<float> output = runLinearizer(dims, input, map);
    for (std::size_t i = 0; i < input.size(); i++) {
        CHECK(output[i] == input[i]);
    }
}

void testCudaFractionalInterpolation() {
    const oct::FrameDimensions dims{4, 1};
    const oct::InterpolationMap map({0u, 0u, 1u, 2u}, {0.0f, 0.5f, 0.25f, 1.0f});
    const std::vector<float> input = {10.0f, 20.0f, 30.0f, 40.0f};

    // Literal expected values:
    //   k=0: 10*1.00 + 20*0.00 = 10.0
    //   k=1: 10*0.50 + 20*0.50 = 15.0
    //   k=2: 20*0.75 + 30*0.25 = 22.5
    //   k=3: 30*0.00 + 40*1.00 = 40.0
    const std::vector<float> expected = {10.0f, 15.0f, 22.5f, 40.0f};

    const std::vector<float> output = runLinearizer(dims, input, map);
    for (std::size_t i = 0; i < expected.size(); i++) {
        CHECK(output[i] == expected[i]);
    }
}

void testCudaMultipleALines() {
    // Three A-lines resampled with one shared map; each A-line must be
    // interpolated only from its own samples.
    const oct::FrameDimensions dims{4, 3};
    const oct::InterpolationMap map({0u, 0u, 1u, 2u}, {0.0f, 0.5f, 0.25f, 1.0f});
    const std::vector<float> input = {10.0f, 20.0f, 30.0f, 40.0f,
                                      -4.0f, -8.0f, 0.0f, 4.0f,
                                      100.0f, 100.0f, 200.0f, 300.0f};
    const std::vector<float> expected = {10.0f, 15.0f, 22.5f, 40.0f,
                                         -4.0f, -6.0f, -6.0f, 4.0f,
                                         100.0f, 100.0f, 125.0f, 300.0f};

    const std::vector<float> output = runLinearizer(dims, input, map);
    for (std::size_t i = 0; i < expected.size(); i++) {
        CHECK(output[i] == expected[i]);
    }
}

void testCudaErrorPaths() {
    const oct::FrameDimensions dims{4, 2};
    const oct::InterpolationMap map({0u, 0u, 1u, 2u}, {0.0f, 0.5f, 0.25f, 1.0f});

    // A map that does not match the frame is rejected at construction.
    const oct::InterpolationMap wrongSizeMap({0u, 1u, 1u, 1u, 2u, 3u},
                                             {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    CHECK_THROWS(oct::CudaKLinearizer(dims, wrongSizeMap), "does not match spectral samples");
    CHECK_THROWS(oct::CudaKLinearizer({0, 2}, map), "non-zero");

    oct::CudaKLinearizer linearizer(dims, map);
    oct::DeviceFrameBuffer source(dims);
    oct::DeviceFrameBuffer destination(dims);

    // Input and output dimension mismatches.
    oct::DeviceFrameBuffer wrongInput({4, 3});
    oct::DeviceFrameBuffer wrongOutput({4, 3});
    CHECK_THROWS(linearizer.linearize(wrongInput, destination),
                 "input frame dimensions do not match");
    CHECK_THROWS(linearizer.linearize(source, wrongOutput),
                 "output frame dimensions do not match");

    // In-place resampling must be rejected.
    CHECK_THROWS(linearizer.linearize(source, source), "cannot run in place");

    // The linearizer still works after the rejected calls.
    const std::vector<float> input(source.sampleCount(), 1.0f);
    source.upload(input.data(), input.size());
    linearizer.linearize(source, destination);
}

void testCudaFullPipeline() {
    // background subtraction -> k-linearization -> spectral windowing
    const oct::FrameDimensions dims{4, 2};
    const oct::RawFrame frame(dims, {100, 200, 300, 400,
                                     40, 60, 80, 120});
    const oct::InterpolationMap map({0u, 0u, 1u, 2u}, {0.0f, 0.5f, 0.25f, 1.0f});
    const oct::SpectralWindow window = oct::SpectralWindow::hann(4);

    oct::DeviceFrameBuffer subtracted(dims);
    oct::DeviceFrameBuffer linearized(dims);

    oct::CudaMeanSpectrumSubtractor subtractor(dims);
    oct::CudaKLinearizer linearizer(dims, map);
    oct::CudaSpectralWindower windower(dims, window);

    oct_test::CudaRawTestFrame rawFrame(frame);
    subtractor.subtract(rawFrame.view(), subtracted);
    linearizer.linearize(subtracted, linearized);
    windower.apply(linearized);

    std::vector<float> output(linearized.sampleCount(),
                              std::numeric_limits<float>::quiet_NaN());
    linearized.download(output.data(), output.size());

    // Host mimic using identical single-precision operations.
    const std::vector<float> meanSpectrum = referenceMeanSpectrum(frame);
    for (std::size_t aLine = 0; aLine < dims.aLines; aLine++) {
        std::vector<float> stage(dims.spectralSamples, 0.0f);
        for (std::size_t k = 0; k < dims.spectralSamples; k++) {
            stage[k] = static_cast<float>(frame.sample(aLine, k)) - meanSpectrum[k];
        }
        for (std::size_t k = 0; k < dims.spectralSamples; k++) {
            const std::size_t left = map.leftIndex(k);
            const float weight = map.weight(k);
            const float resampled = stage[left] * (1.0f - weight) + stage[left + 1] * weight;
            const float expected = resampled * window.value(k);

            const std::size_t i = aLine * dims.spectralSamples + k;
            if (output[i] != expected) {
                std::printf("FAIL %s:%d: output[%zu] = %f, expected %f\n",
                            __FILE__, __LINE__, i, static_cast<double>(output[i]),
                            static_cast<double>(expected));
                ++g_failures;
            }
        }
    }
}

} // namespace

int main() {
    testCubicFit();
    testEvaluatePolynomial();
    testPhaseValidation();
    testInterpolationMapValidation();
    testFrameValidation();
    testIdentityMapFromLinearPhase();
    testEndpointClamping();
    testMapFromCalibrationFile();

    testCudaIdentityInterpolation();
    testCudaFractionalInterpolation();
    testCudaMultipleALines();
    testCudaErrorPaths();
    testCudaFullPipeline();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all k-linearization checks passed\n");
    return 0;
}
