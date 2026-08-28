// Host-testable scan waveform rules. Deliberately free of any MCC, uldaq,
// USB, BitFlow, or CUDA dependency so it runs anywhere.
#include "oct/processing_error.hpp"
#include "oct/scan_waveform.hpp"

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

// A simple ramp / constant pair of the requested length.
std::vector<double> ramp(std::size_t count) {
    std::vector<double> values(count, 0.0);
    for (std::size_t i = 0; i < count; i++) {
        values[i] = static_cast<double>(i) * 0.01;
    }
    return values;
}

void testZeroALinesRejected() {
    CHECK_THROWS(oct::validateScanWaveforms(0, {}, {}, 10), "cannot be 0");
    CHECK_THROWS(oct::buildInterleavedScanBuffer(0, {}, {}, 10), "cannot be 0");
}

void testWaveformLengthMismatch() {
    const std::vector<double> four = ramp(4);
    const std::vector<double> five = ramp(5);

    CHECK_THROWS(oct::validateScanWaveforms(4, five, four, 1), "X waveform length");
    CHECK_THROWS(oct::validateScanWaveforms(4, four, five, 1), "Y waveform length");
    CHECK_THROWS(oct::validateScanWaveforms(4, {}, four, 1), "X waveform length");
    CHECK_THROWS(oct::validateScanWaveforms(4, four, {}, 1), "Y waveform length");

    // Matching lengths are accepted.
    oct::validateScanWaveforms(4, four, four, 1);
}

void testNonFiniteRejected() {
    std::vector<double> bad = ramp(4);
    bad[2] = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> good = ramp(4);

    CHECK_THROWS(oct::validateScanWaveforms(4, bad, good, 1), "X waveform contains a non-finite");
    CHECK_THROWS(oct::validateScanWaveforms(4, good, bad, 1), "Y waveform contains a non-finite");

    std::vector<double> infinite = ramp(4);
    infinite[0] = std::numeric_limits<double>::infinity();
    CHECK_THROWS(oct::validateScanWaveforms(4, infinite, good, 1), "non-finite");
}

void testBufferedFramesValidation() {
    const std::vector<double> four = ramp(4);
    CHECK_THROWS(oct::validateScanWaveforms(4, four, four, 0), "at least one buffered frame");

    // A buffer size that would overflow is rejected.
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS(oct::validateScanWaveforms(4, four, four, kMax), "overflows");
}

void testInterleavedLayout() {
    // Four A-lines, three buffered frames.
    const std::vector<double> x = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> y = {-1.0, -2.0, -3.0, -4.0};

    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(4, x, y, 3);

    // 4 lines * 3 frames * 2 channels.
    CHECK(buffer.size() == 24);

    for (std::size_t i = 0; i < 12; i++) {
        const std::size_t line = i % 4;
        CHECK(buffer[i * 2] == x[line]);
        CHECK(buffer[i * 2 + 1] == y[line]);
    }
}

void testBufferIsFramePeriodic() {
    // The buffer must be repetitions of one frame waveform, never one long
    // stretched scan. Every frame block must be byte-identical to the first.
    constexpr std::size_t aLines = 1024;
    constexpr std::size_t frames = 10;

    std::vector<double> x(aLines, 0.0);
    std::vector<double> y(aLines, 0.0);
    for (std::size_t i = 0; i < aLines; i++) {
        // A sawtooth in X and a constant in Y, the usual B-scan shape.
        x[i] = -5.0 + 10.0 * (static_cast<double>(i) / static_cast<double>(aLines - 1));
        y[i] = 1.25;
    }

    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(aLines, x, y, frames);
    CHECK(buffer.size() == aLines * frames * 2);

    // Every repetition matches frame 0 exactly.
    bool allFramesIdentical = true;
    for (std::size_t frame = 1; frame < frames; frame++) {
        for (std::size_t line = 0; line < aLines; line++) {
            const std::size_t base = (frame * aLines + line) * 2;
            if (buffer[base] != buffer[line * 2] ||
                buffer[base + 1] != buffer[line * 2 + 1]) {
                allFramesIdentical = false;
            }
        }
    }
    CHECK(allFramesIdentical);

    // The waveform must actually restart, not continue rising: the first
    // sample of frame 1 equals the first sample of frame 0, and is lower than
    // the last sample of frame 0.
    CHECK(buffer[aLines * 2] == buffer[0]);
    CHECK(buffer[(aLines - 1) * 2] > buffer[aLines * 2]);

    // The period is exactly aLines: sample i and sample i + aLines match for
    // every line.
    bool periodHolds = true;
    for (std::size_t i = 0; i + aLines < aLines * frames; i++) {
        if (buffer[i * 2] != buffer[(i + aLines) * 2] ||
            buffer[i * 2 + 1] != buffer[(i + aLines) * 2 + 1]) {
            periodHolds = false;
        }
    }
    CHECK(periodHolds);
}

void testSingleBufferedFrame() {
    const std::vector<double> x = {0.5, 1.5};
    const std::vector<double> y = {2.5, 3.5};
    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(2, x, y, 1);

    CHECK(buffer.size() == 4);
    CHECK(buffer[0] == 0.5);
    CHECK(buffer[1] == 2.5);
    CHECK(buffer[2] == 1.5);
    CHECK(buffer[3] == 3.5);
}


// --- Galvo scan cycle -------------------------------------------------

oct::GalvoScanParameters testedScan() {
    oct::GalvoScanParameters scan;
    scan.activeLines = 1024;
    scan.flybackSamples = 150;
    scan.xMinVolts = -1.5;
    scan.xMaxVolts = 1.5;
    scan.yAmplitudeVolts = 1.0;
    return scan;
}

void testTestedConfiguration() {
    const oct::GalvoScanParameters scan = testedScan();
    CHECK(oct::scanCycleSamples(scan) == 1174);

    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);

    CHECK(x.size() == 1174);
    CHECK(y.size() == 1174);

    // Endpoints are exact.
    CHECK(x[0] == -1.5);
    CHECK(x[1023] == 1.5);
    CHECK(x[1173] == -1.5);

    // Y is parked at 0 V everywhere in repeated B-scan mode.
    bool allZero = true;
    for (std::size_t i = 0; i < y.size(); i++) {
        if (y[i] != 0.0) {
            allZero = false;
        }
    }
    CHECK(allZero);
}

void testForwardScanMonotonic() {
    const std::vector<double> x = oct::buildGalvoXWaveform(testedScan());
    bool rising = true;
    for (std::size_t i = 0; i + 1 < 1024; i++) {
        if (!(x[i + 1] > x[i])) {
            rising = false;
        }
    }
    CHECK(rising);
}

void testFlybackMonotonic() {
    const std::vector<double> x = oct::buildGalvoXWaveform(testedScan());
    // Strictly falling from the last active sample through the whole flyback.
    bool falling = true;
    for (std::size_t i = 1023; i + 1 < 1174; i++) {
        if (!(x[i + 1] < x[i])) {
            falling = false;
        }
    }
    CHECK(falling);
}

void testNoWrapDiscontinuity() {
    const std::vector<double> x = oct::buildGalvoXWaveform(testedScan());
    // The cycle ends exactly where the next one begins, so repeating the
    // buffer produces no jump.
    CHECK(x[x.size() - 1] == x[0]);
}

void testFlybackDoesNotDuplicateMax() {
    const std::vector<double> x = oct::buildGalvoXWaveform(testedScan());
    // Sample 1024 is the first flyback point and must already be below xMax.
    CHECK(x[1024] < x[1023]);
    CHECK(x[1024] < 1.5);
}

void testGalvoParameterValidation() {
    oct::GalvoScanParameters scan = testedScan();

    // Too few active lines for a ramp.
    scan = testedScan(); scan.activeLines = 1;
    CHECK_THROWS(oct::scanCycleSamples(scan), "at least 2 active");

    // No flyback would mean an instantaneous xMax -> xMin jump.
    scan = testedScan(); scan.flybackSamples = 0;
    CHECK_THROWS(oct::scanCycleSamples(scan), "at least one flyback");

    // Inverted or degenerate X range.
    scan = testedScan(); scan.xMinVolts = 1.5; scan.xMaxVolts = -1.5;
    CHECK_THROWS(oct::scanCycleSamples(scan), "less than X maximum");
    scan = testedScan(); scan.xMinVolts = 0.5; scan.xMaxVolts = 0.5;
    CHECK_THROWS(oct::scanCycleSamples(scan), "less than X maximum");

    // Outside the tested envelope.
    scan = testedScan(); scan.xMinVolts = -1.6;
    CHECK_THROWS(oct::scanCycleSamples(scan), "X minimum is outside the tested envelope");
    scan = testedScan(); scan.xMaxVolts = 1.6;
    CHECK_THROWS(oct::scanCycleSamples(scan), "X maximum is outside the tested envelope");

    // Y amplitude bounds.
    scan = testedScan(); scan.yAmplitudeVolts = -0.1;
    CHECK_THROWS(oct::scanCycleSamples(scan), "must not be negative");
    scan = testedScan(); scan.yAmplitudeVolts = 1.1;
    CHECK_THROWS(oct::scanCycleSamples(scan), "Y amplitude is outside the tested envelope");

    // Non-finite voltages.
    scan = testedScan(); scan.xMinVolts = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(oct::scanCycleSamples(scan), "must be finite");
    scan = testedScan(); scan.xMaxVolts = std::numeric_limits<double>::infinity();
    CHECK_THROWS(oct::scanCycleSamples(scan), "must be finite");

    // activeLines + flybackSamples overflow.
    scan = testedScan();
    scan.activeLines = std::numeric_limits<std::size_t>::max();
    scan.flybackSamples = 150;
    CHECK_THROWS(oct::scanCycleSamples(scan), "overflows");

    // A smaller-than-tested scan is explicitly allowed.
    scan = testedScan(); scan.xMinVolts = -0.5; scan.xMaxVolts = 0.5;
    CHECK(oct::scanCycleSamples(scan) == 1174);
}

void testSmallCycleExactValues() {
    // 4 active + 2 flyback over -1 .. +1 gives values that can be checked by
    // hand: active 0, 1/3, 2/3, 1 of the span; flyback halfway then home.
    oct::GalvoScanParameters scan;
    scan.activeLines = 4;
    scan.flybackSamples = 2;
    scan.xMinVolts = -1.0;
    scan.xMaxVolts = 1.0;
    scan.yAmplitudeVolts = 0.0;

    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    CHECK(x.size() == 6);
    CHECK(std::fabs(x[0] - (-1.0)) < 1e-12);
    CHECK(std::fabs(x[1] - (-1.0 / 3.0)) < 1e-12);
    CHECK(std::fabs(x[2] - (1.0 / 3.0)) < 1e-12);
    CHECK(std::fabs(x[3] - 1.0) < 1e-12);
    CHECK(std::fabs(x[4] - 0.0) < 1e-12);   // halfway back
    CHECK(std::fabs(x[5] - (-1.0)) < 1e-12); // home
}

} // namespace

int main() {
    testZeroALinesRejected();
    testWaveformLengthMismatch();
    testNonFiniteRejected();
    testBufferedFramesValidation();
    testInterleavedLayout();
    testBufferIsFramePeriodic();
    testSingleBufferedFrame();
    testTestedConfiguration();
    testForwardScanMonotonic();
    testFlybackMonotonic();
    testNoWrapDiscontinuity();
    testFlybackDoesNotDuplicateMax();
    testGalvoParameterValidation();
    testSmallCycleExactValues();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all scan waveform checks passed\n");
    return 0;
}
