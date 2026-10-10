#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/dispersion.hpp"
#include "oct/processing_error.hpp"
#include "oct/real_to_complex.hpp"
#include "oct/spectral_preprocessing.hpp"
#include "oct/spectral_window.hpp"

#include <cufft.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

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

void checkClose(double actual, double expected, double tolerance,
                const char* what, std::size_t index, int line) {
    if (!(std::fabs(actual - expected) <= tolerance)) {
        std::printf("FAIL %s:%d: %s[%zu] = %.8f, expected %.8f (tolerance %.8f)\n",
                    __FILE__, line, what, index, actual, expected, tolerance);
        ++g_failures;
    }
}

bool cudaDeviceUsable() {
    try {
        const oct::DeviceComplexFrameBuffer probe({4, 1});
        (void)probe.complexSampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

// --- Host-side convention tests: no device needed ------------------------

void testCoordinateRange() {
    // x(k) = k / (N - 1) - 0.5, so the first sample is exactly -0.5 and the
    // last is exactly +0.5.
    constexpr std::size_t n = 9;
    checkClose(oct::dispersionCoordinate(0, n), -0.5, 1e-7, "x", 0, __LINE__);
    checkClose(oct::dispersionCoordinate(n - 1, n), 0.5, 1e-7, "x", n - 1, __LINE__);

    // With an odd sample count the exact centre sample sits at zero.
    checkClose(oct::dispersionCoordinate(4, n), 0.0, 1e-7, "x", 4, __LINE__);

    // Evenly spaced in between.
    checkClose(oct::dispersionCoordinate(2, n), -0.25, 1e-7, "x", 2, __LINE__);
    checkClose(oct::dispersionCoordinate(6, n), 0.25, 1e-7, "x", 6, __LINE__);

    // With an even sample count the two central samples straddle zero.
    constexpr std::size_t even = 8;
    checkClose(oct::dispersionCoordinate(0, even), -0.5, 1e-7, "xe", 0, __LINE__);
    checkClose(oct::dispersionCoordinate(even - 1, even), 0.5, 1e-7, "xe", even - 1, __LINE__);
    CHECK(oct::dispersionCoordinate(3, even) < 0.0f);
    CHECK(oct::dispersionCoordinate(4, even) > 0.0f);

    // Smallest legal size.
    checkClose(oct::dispersionCoordinate(0, 2), -0.5, 1e-7, "x2", 0, __LINE__);
    checkClose(oct::dispersionCoordinate(1, 2), 0.5, 1e-7, "x2", 1, __LINE__);
}

void testInvalidCoefficients() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    CHECK_THROWS(oct::DispersionCoefficients(nan, 0.0f), "c2 must be finite");
    CHECK_THROWS(oct::DispersionCoefficients(0.0f, nan), "c3 must be finite");
    CHECK_THROWS(oct::DispersionCoefficients(inf, 0.0f), "c2 must be finite");
    CHECK_THROWS(oct::DispersionCoefficients(-inf, 0.0f), "c2 must be finite");
    CHECK_THROWS(oct::DispersionCoefficients(0.0f, inf), "c3 must be finite");
    CHECK_THROWS(oct::DispersionCoefficients(0.0f, -inf), "c3 must be finite");

    // Zero and ordinary finite values are accepted.
    const oct::DispersionCoefficients zero(0.0f, 0.0f);
    CHECK(zero.c2() == 0.0f);
    CHECK(zero.c3() == 0.0f);
    const oct::DispersionCoefficients some(-3.25f, 7.5f);
    CHECK(some.c2() == -3.25f);
    CHECK(some.c3() == 7.5f);
}

void testSpectralSizeValidation() {
    const oct::DispersionCoefficients zero = oct::DispersionCoefficients::none();
    CHECK_THROWS(oct::buildDispersionCorrection(0, zero), "at least 2 spectral samples");
    CHECK_THROWS(oct::buildDispersionCorrection(1, zero), "at least 2 spectral samples");
    CHECK_THROWS(oct::dispersionCoordinate(0, 1), "at least 2 spectral samples");
    CHECK_THROWS(oct::dispersionCoordinate(5, 4), "out of range");

    // Two samples is the smallest legal size.
    const std::vector<cufftComplex> correction = oct::buildDispersionCorrection(2, zero);
    CHECK(correction.size() == 2);
}

void testZeroCoefficientsGiveIdentity() {
    constexpr std::size_t n = 16;
    const std::vector<cufftComplex> correction =
        oct::buildDispersionCorrection(n, oct::DispersionCoefficients::none());

    CHECK(correction.size() == n);
    for (std::size_t k = 0; k < n; k++) {
        checkClose(correction[k].x, 1.0, 1e-6, "identity.re", k, __LINE__);
        checkClose(correction[k].y, 0.0, 1e-6, "identity.im", k, __LINE__);
    }
}

void testKnownPhase() {
    // Small size and small coefficients so the expected values are easy to
    // state: N = 5 gives x = -0.5, -0.25, 0, 0.25, 0.5.
    constexpr std::size_t n = 5;
    const oct::DispersionCoefficients coefficients(2.0f, 4.0f);
    const std::vector<cufftComplex> correction = oct::buildDispersionCorrection(n, coefficients);
    CHECK(correction.size() == n);

    const double x[n] = {-0.5, -0.25, 0.0, 0.25, 0.5};
    for (std::size_t k = 0; k < n; k++) {
        const double phase = 2.0 * x[k] * x[k] + 4.0 * x[k] * x[k] * x[k];
        checkClose(correction[k].x, std::cos(phase), 1e-6, "known.re", k, __LINE__);
        checkClose(correction[k].y, -std::sin(phase), 1e-6, "known.im", k, __LINE__);

        // The helper must agree with the generated array.
        const float helperPhase =
            oct::dispersionPhase(coefficients, oct::dispersionCoordinate(k, n));
        checkClose(helperPhase, phase, 1e-6, "known.phase", k, __LINE__);
    }

    // Spot check one value literally: at k = 0, x = -0.5,
    // phase = 2*0.25 + 4*(-0.125) = 0.5 - 0.5 = 0, so correction = (1, 0).
    checkClose(correction[0].x, 1.0, 1e-6, "literal.re", 0, __LINE__);
    checkClose(correction[0].y, 0.0, 1e-6, "literal.im", 0, __LINE__);
}

void testC2OnlyIsSymmetric() {
    // x^2 is even, so phase(+x) == phase(-x) and the correction is mirrored
    // about the centre.
    constexpr std::size_t n = 9;
    const oct::DispersionCoefficients coefficients(3.0f, 0.0f);
    const std::vector<cufftComplex> correction = oct::buildDispersionCorrection(n, coefficients);

    for (std::size_t k = 0; k < n; k++) {
        const std::size_t mirrored = n - 1 - k;
        const float phaseHere =
            oct::dispersionPhase(coefficients, oct::dispersionCoordinate(k, n));
        const float phaseMirrored =
            oct::dispersionPhase(coefficients, oct::dispersionCoordinate(mirrored, n));
        checkClose(phaseHere, phaseMirrored, 1e-6, "c2.phase", k, __LINE__);

        checkClose(correction[k].x, correction[mirrored].x, 1e-6, "c2.re", k, __LINE__);
        checkClose(correction[k].y, correction[mirrored].y, 1e-6, "c2.im", k, __LINE__);
    }

    // The centre sample has x = 0 and therefore no phase at all.
    checkClose(correction[4].x, 1.0, 1e-6, "c2.centre.re", 4, __LINE__);
    checkClose(correction[4].y, 0.0, 1e-6, "c2.centre.im", 4, __LINE__);
}

void testC3OnlyIsAntisymmetric() {
    // x^3 is odd, so phase(+x) == -phase(-x).
    constexpr std::size_t n = 9;
    const oct::DispersionCoefficients coefficients(0.0f, 5.0f);
    const std::vector<cufftComplex> correction = oct::buildDispersionCorrection(n, coefficients);

    for (std::size_t k = 0; k < n; k++) {
        const std::size_t mirrored = n - 1 - k;
        const float phaseHere =
            oct::dispersionPhase(coefficients, oct::dispersionCoordinate(k, n));
        const float phaseMirrored =
            oct::dispersionPhase(coefficients, oct::dispersionCoordinate(mirrored, n));
        checkClose(phaseHere, -phaseMirrored, 1e-6, "c3.phase", k, __LINE__);

        // cos is even and sin is odd, so the real parts match and the
        // imaginary parts are negated.
        checkClose(correction[k].x, correction[mirrored].x, 1e-6, "c3.re", k, __LINE__);
        checkClose(correction[k].y, -correction[mirrored].y, 1e-6, "c3.im", k, __LINE__);
    }

    checkClose(correction[4].x, 1.0, 1e-6, "c3.centre.re", 4, __LINE__);
    checkClose(correction[4].y, 0.0, 1e-6, "c3.centre.im", 4, __LINE__);
}

// --- CUDA tests ----------------------------------------------------------

// Uploads `input` and runs the fused conversion with the given coefficients.
std::vector<cufftComplex> runConverter(oct::FrameDimensions dims,
                                       const std::vector<float>& input,
                                       const oct::DispersionCoefficients& dispersion) {
    oct::DeviceFrameBuffer realBuffer(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    realBuffer.upload(input.data(), input.size());

    oct::CudaRealToComplexConverter converter(dims, dispersion);
    converter.convert(realBuffer, complexBuffer);

    std::vector<cufftComplex> output(complexBuffer.complexSampleCount());
    complexBuffer.download(output.data(), output.size());
    return output;
}

void testCudaZeroDispersionMatchesPlainConversion() {
    const oct::FrameDimensions dims{8, 2};
    const std::vector<float> input = {1.0f, -2.5f, 0.0f, 4.25f, 7.0f, -8.5f, 9.0f, -10.0f,
                                      -1.0f, 2.0f, -3.0f, 4.0f, -5.0f, 6.0f, -7.0f, 8.0f};

    const std::vector<cufftComplex> output =
        runConverter(dims, input, oct::DispersionCoefficients::none());

    for (std::size_t i = 0; i < input.size(); i++) {
        CHECK(output[i].x == input[i]);
        CHECK(output[i].y == 0.0f);
    }
}

void testCudaAppliesKnownPhasor() {
    const oct::FrameDimensions dims{8, 1};
    const oct::DispersionCoefficients coefficients(2.0f, -3.0f);
    const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

    const std::vector<cufftComplex> output = runConverter(dims, input, coefficients);
    const std::vector<cufftComplex> correction =
        oct::buildDispersionCorrection(dims.spectralSamples, coefficients);

    for (std::size_t k = 0; k < input.size(); k++) {
        checkClose(output[k].x, static_cast<double>(input[k] * correction[k].x), 1e-4,
                   "phasor.re", k, __LINE__);
        checkClose(output[k].y, static_cast<double>(input[k] * correction[k].y), 1e-4,
                   "phasor.im", k, __LINE__);
    }
}

void testCudaMultipleALinesShareCorrection() {
    // Three A-lines with different data: each spectral index must use the
    // same correction coefficient, and no index may cross an A-line.
    constexpr std::size_t spectralSamples = 8;
    constexpr std::size_t aLines = 3;
    const oct::FrameDimensions dims{spectralSamples, aLines};
    const oct::DispersionCoefficients coefficients(1.5f, 2.5f);

    std::vector<float> input(spectralSamples * aLines, 0.0f);
    for (std::size_t a = 0; a < aLines; a++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            input[a * spectralSamples + k] =
                static_cast<float>((a + 1) * 10 + static_cast<int>(k));
        }
    }

    const std::vector<cufftComplex> output = runConverter(dims, input, coefficients);
    const std::vector<cufftComplex> correction =
        oct::buildDispersionCorrection(spectralSamples, coefficients);

    for (std::size_t a = 0; a < aLines; a++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            const std::size_t i = a * spectralSamples + k;
            checkClose(output[i].x, static_cast<double>(input[i] * correction[k].x), 1e-3,
                       "multi.re", i, __LINE__);
            checkClose(output[i].y, static_cast<double>(input[i] * correction[k].y), 1e-3,
                       "multi.im", i, __LINE__);
        }
    }
}

// E, F and J. setDispersion() on the live preprocessor: the same pair is a
// no-op, a new pair is applied, and the object is never rebuilt.
void testCudaSetDispersionUpdatesInPlace() {
    constexpr std::size_t kSpectralSamples = 16;
    constexpr std::size_t kALines = 4;
    const oct::FrameDimensions dims{kSpectralSamples, kALines};

    // Identity resample, so only dispersion varies.
    std::vector<double> phase(kSpectralSamples);
    for (std::size_t k = 0; k < kSpectralSamples; k++) {
        phase[k] = static_cast<double>(k);
    }

    oct::CudaSpectralPreprocessor preprocessor(dims, oct::buildInterpolationMap(phase),
        oct::SpectralWindow::hann(kSpectralSamples), oct::DispersionCoefficients::none());

    // H. It starts on the pair it was constructed with.
    CHECK(preprocessor.dispersion().c2() == 0.0f);
    CHECK(preprocessor.dispersion().c3() == 0.0f);

    // E. Requesting the pair already in use rebuilds and uploads nothing.
    CHECK(!preprocessor.setDispersion(oct::DispersionCoefficients::none()));
    CHECK(!preprocessor.setDispersion(oct::DispersionCoefficients(0.0f, 0.0f)));

    // A new pair is applied and recorded.
    CHECK(preprocessor.setDispersion(oct::DispersionCoefficients(8.5f, -2.1f)));
    CHECK(preprocessor.dispersion().c2() == 8.5f);
    CHECK(preprocessor.dispersion().c3() == -2.1f);

    // Now that pair is the current one, so it is a no-op in turn.
    CHECK(!preprocessor.setDispersion(oct::DispersionCoefficients(8.5f, -2.1f)));

    // Changing one coefficient alone still counts as a change.
    CHECK(preprocessor.setDispersion(oct::DispersionCoefficients(8.5f, 0.0f)));
    CHECK(preprocessor.setDispersion(oct::DispersionCoefficients(0.0f, 0.0f)));

    // J. The same object keeps working afterwards: no reconstruction, and
    // its buffers are the ones it was built with.
    oct::DeviceFrameBuffer input(dims);
    oct::DeviceComplexFrameBuffer output(dims);
    const std::vector<float> samples(dims.sampleCount(), 1.0f);
    input.upload(samples.data(), samples.size());

    preprocessor.process(input, output);
    CHECK(preprocessor.setDispersion(oct::DispersionCoefficients(1.0f, 2.0f)));
    preprocessor.process(input, output);

    // A non-finite pair never reaches the device: DispersionCoefficients
    // refuses to exist.
    CHECK_THROWS(oct::DispersionCoefficients(std::numeric_limits<float>::quiet_NaN(), 0.0f),
                 "c2 must be finite");
}

void testCudaConverterReuse() {
    // One converter, several frames: the correction is uploaded once at
    // construction and reused, and each frame gets its own correct result.
    const oct::FrameDimensions dims{8, 1};
    const oct::DispersionCoefficients coefficients(4.0f, 1.0f);
    const std::vector<cufftComplex> correction =
        oct::buildDispersionCorrection(dims.spectralSamples, coefficients);

    oct::CudaRealToComplexConverter converter(dims, coefficients);
    oct::DeviceFrameBuffer realBuffer(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);

    for (int frame = 0; frame < 3; frame++) {
        std::vector<float> input(dims.spectralSamples, 0.0f);
        for (std::size_t k = 0; k < input.size(); k++) {
            input[k] = static_cast<float>(frame * 100 + static_cast<int>(k) + 1);
        }
        realBuffer.upload(input.data(), input.size());
        converter.convert(realBuffer, complexBuffer);

        std::vector<cufftComplex> output(complexBuffer.complexSampleCount());
        complexBuffer.download(output.data(), output.size());

        for (std::size_t k = 0; k < input.size(); k++) {
            checkClose(output[k].x, static_cast<double>(input[k] * correction[k].x), 1e-3,
                       "reuse.re", k, __LINE__);
            checkClose(output[k].y, static_cast<double>(input[k] * correction[k].y), 1e-3,
                       "reuse.im", k, __LINE__);
        }
    }
}

// --- Live dispersion updates --------------------------------------------

// F and G. The combined window x dispersion coefficient the fused
// preprocessor uploads. Computed here the same way the kernel's input is
// built, so this checks the formula rather than the .cu code itself.
void testCombinedCoefficientFormula() {
    constexpr std::size_t n = 32;
    const oct::SpectralWindow window = oct::SpectralWindow::hann(n);

    // G. Zero dispersion leaves the window untouched: correction is (1, 0),
    // so the combined coefficient is exactly the Hann value with no
    // imaginary part.
    const std::vector<cufftComplex> none =
        oct::buildDispersionCorrection(n, oct::DispersionCoefficients::none());
    for (std::size_t k = 0; k < n; k++) {
        checkClose(window.value(k) * none[k].x, window.value(k), 1e-6, "zero.re", k, __LINE__);
        checkClose(window.value(k) * none[k].y, 0.0, 1e-6, "zero.im", k, __LINE__);
    }

    // F. A new pair changes the coefficients, following the existing
    // formula: phase = c2*x^2 + c3*x^3 and correction = exp(-i*phase).
    const oct::DispersionCoefficients tuned(8.5f, -2.1f);
    const std::vector<cufftComplex> changed = oct::buildDispersionCorrection(n, tuned);

    bool differsSomewhere = false;
    for (std::size_t k = 0; k < n; k++) {
        const float x = oct::dispersionCoordinate(k, n);
        const float phase = oct::dispersionPhase(tuned, x);

        const double expectedRe = window.value(k) * std::cos(phase);
        const double expectedIm = window.value(k) * -std::sin(phase);

        checkClose(window.value(k) * changed[k].x, expectedRe, 1e-6, "tuned.re", k, __LINE__);
        checkClose(window.value(k) * changed[k].y, expectedIm, 1e-6, "tuned.im", k, __LINE__);

        // The window itself is not rebuilt by a dispersion change: the
        // magnitude of the combined coefficient is still the Hann value.
        const double magnitude = std::sqrt(
            static_cast<double>(changed[k].x) * changed[k].x +
            static_cast<double>(changed[k].y) * changed[k].y);
        checkClose(window.value(k) * magnitude, window.value(k), 1e-5, "tuned.magnitude", k, __LINE__);

        if (std::fabs(changed[k].x - none[k].x) > 1e-6 ||
            std::fabs(changed[k].y - none[k].y) > 1e-6) {
            differsSomewhere = true;
        }
    }
    CHECK(differsSomewhere);
}

void testCudaConverterRejectsTinySpectrum() {
    // The dispersion coordinate divides by spectralSamples - 1.
    CHECK_THROWS(oct::CudaRealToComplexConverter({1, 4}, oct::DispersionCoefficients::none()),
                 "at least 2 spectral samples");
}

} // namespace

int main() {
    testCoordinateRange();
    testInvalidCoefficients();
    testSpectralSizeValidation();
    testZeroCoefficientsGiveIdentity();
    testKnownPhase();
    testC2OnlyIsSymmetric();
    testC3OnlyIsAntisymmetric();
    testCudaConverterRejectsTinySpectrum();
    testCombinedCoefficientFormula();

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU tests skipped "
                    "(dispersion convention tests ran)\n");
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all dispersion checks passed\n");
        return 0;
    }

    testCudaZeroDispersionMatchesPlainConversion();
    testCudaAppliesKnownPhasor();
    testCudaMultipleALinesShareCorrection();
    testCudaConverterReuse();
    testCudaSetDispersionUpdatesInPlace();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all dispersion checks passed\n");
    return 0;
}
