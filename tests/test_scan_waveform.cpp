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
    CHECK_THROWS(oct::scanCycleSamples(scan), "X minimum is outside the tested range");
    scan = testedScan(); scan.xMaxVolts = 1.6;
    CHECK_THROWS(oct::scanCycleSamples(scan), "X maximum is outside the tested range");

    // Y amplitude bounds.
    scan = testedScan(); scan.yAmplitudeVolts = -0.1;
    CHECK_THROWS(oct::scanCycleSamples(scan), "must not be negative");
    scan = testedScan(); scan.yAmplitudeVolts = 1.1;
    CHECK_THROWS(oct::scanCycleSamples(scan), "Y amplitude is outside the tested range");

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

// --- Parking ramp math -------------------------------------------------

void testRampEndpoints() {
    // The final step lands exactly on the end voltage, so the explicit write
    // that follows the loop in MccScanController never has to correct it.
    // Both directions are checked because the helper is reusable, not because
    // shutdown ramps: shutdown parks directly at 0 V.
    CHECK(oct::rampVoltageAt(0.0, -1.5, 199, 200) == -1.5);
    CHECK(oct::rampVoltageAt(-1.5, 0.0, 199, 200) == 0.0);
    CHECK(oct::rampVoltageAt(0.0, -1.5, 1, 2) == -1.5);

    // The first step has already moved, but nowhere near the end: a raised
    // cosine starts with zero slope, so step 0 of 200 covers well under 1%.
    const double first = oct::rampVoltageAt(0.0, -1.5, 0, 200);
    CHECK(first < 0.0);
    CHECK(first > -1.5);
    CHECK(std::fabs(first) < 0.015);

    // Half way through the ramp is exactly half way in voltage, because
    // s(0.5) = 0.5 * (1 - cos(pi/2)) = 0.5.
    CHECK(std::fabs(oct::rampVoltageAt(0.0, -1.5, 99, 200) - (-0.75)) < 1e-12);
}

void testRampMonotonicDownAndUp() {
    constexpr std::size_t steps = 200;

    // 0 V -> -1.5 V, the startup move.
    bool fallingStaysInRange = true;
    double previous = 0.0;
    for (std::size_t i = 0; i < steps; i++) {
        const double volts = oct::rampVoltageAt(0.0, -1.5, i, steps);
        if (!(volts < previous) || volts < -1.5 || volts > 0.0) {
            fallingStaysInRange = false;
        }
        previous = volts;
    }
    CHECK(fallingStaysInRange);
    CHECK(previous == -1.5);

    // -1.5 V -> 0 V. The reusable helper must work in both directions; no
    // runtime path currently ramps this way, since shutdown parks directly.
    bool risingStaysInRange = true;
    previous = -1.5;
    for (std::size_t i = 0; i < steps; i++) {
        const double volts = oct::rampVoltageAt(-1.5, 0.0, i, steps);
        if (!(volts > previous) || volts < -1.5 || volts > 0.0) {
            risingStaysInRange = false;
        }
        previous = volts;
    }
    CHECK(risingStaysInRange);
    CHECK(previous == 0.0);
}

void testRampIsSmoothStepNotLinear() {
    // The defining difference from a linear ramp: the raised cosine moves
    // slowly at both ends and fastest in the middle. Compare the first step
    // against the middle step of the same ramp.
    constexpr std::size_t steps = 200;

    const double firstStep = std::fabs(oct::rampVoltageAt(0.0, -1.5, 0, steps) - 0.0);
    const double middleStep = std::fabs(oct::rampVoltageAt(0.0, -1.5, 100, steps) -
        oct::rampVoltageAt(0.0, -1.5, 99, steps));
    const double lastStep = std::fabs(oct::rampVoltageAt(0.0, -1.5, 199, steps) -
        oct::rampVoltageAt(0.0, -1.5, 198, steps));

    CHECK(middleStep > firstStep * 10.0);
    CHECK(middleStep > lastStep * 10.0);

    // A linear ramp of the same length would step by 7.5 mV throughout; the
    // largest raised-cosine step is only about pi/2 times that.
    CHECK(middleStep < 0.0075 * 1.6);
}

void testRampParameterValidation() {
    // Fewer than 2 steps is the hard jump the ramp exists to avoid.
    CHECK_THROWS(oct::validateRampParameters(0.0, -1.5, 0), "at least 2 steps");
    CHECK_THROWS(oct::validateRampParameters(0.0, -1.5, 1), "at least 2 steps");
    CHECK_THROWS(oct::rampVoltageAt(0.0, -1.5, 0, 1), "at least 2 steps");

    // Non-finite endpoints.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    CHECK_THROWS(oct::validateRampParameters(nan, -1.5, 200), "must be finite");
    CHECK_THROWS(oct::validateRampParameters(0.0, nan, 200), "must be finite");
    CHECK_THROWS(oct::validateRampParameters(-infinity, 0.0, 200), "must be finite");
    CHECK_THROWS(oct::rampVoltageAt(0.0, infinity, 0, 200), "must be finite");

    // A step index past the end of the ramp.
    CHECK_THROWS(oct::rampVoltageAt(0.0, -1.5, 200, 200), "outside the ramp length");

    // Two steps is the minimum accepted.
    oct::validateRampParameters(0.0, -1.5, 2);
}

void testDirectCommandEnvelope() {
    // Parking and ramp writes are held to the same tested limits as the scan.
    oct::validateGalvoXCommandVolts(0.0);
    oct::validateGalvoXCommandVolts(-1.5);
    oct::validateGalvoXCommandVolts(1.5);
    CHECK_THROWS(oct::validateGalvoXCommandVolts(-1.6), "X command voltage is outside the tested range");
    CHECK_THROWS(oct::validateGalvoXCommandVolts(1.6), "X command voltage is outside the tested range");
    CHECK_THROWS(oct::validateGalvoXCommandVolts(std::numeric_limits<double>::quiet_NaN()),
        "X command voltage must be finite");

    // Y is parked at 0 V, and its envelope is symmetric about that.
    oct::validateGalvoYCommandVolts(0.0);
    oct::validateGalvoYCommandVolts(1.0);
    oct::validateGalvoYCommandVolts(-1.0);
    CHECK_THROWS(oct::validateGalvoYCommandVolts(1.1), "Y command voltage is outside the tested range");
    CHECK_THROWS(oct::validateGalvoYCommandVolts(-1.1), "Y command voltage is outside the tested range");
    CHECK_THROWS(oct::validateGalvoYCommandVolts(std::numeric_limits<double>::infinity()),
        "Y command voltage must be finite");
}

void testParkTargetIsZeroForBothAxes() {
    // Shutdown writes kParkedGalvoVolts to AO0 and AO1 directly. The value
    // itself is the policy, so it is asserted rather than assumed.
    CHECK(oct::kParkedGalvoVolts == 0.0);

    // Both parking writes go through the envelope validation, so 0 V has to
    // pass it on both channels.
    oct::validateGalvoXCommandVolts(oct::kParkedGalvoVolts);
    oct::validateGalvoYCommandVolts(oct::kParkedGalvoVolts);

    // The park position must be independent of the scan range: it is the same
    // 0 V whatever xMin happens to be, which is what makes a direct park safe
    // when the DAC position is unknown.
    oct::GalvoScanParameters narrow = testedScan();
    narrow.xMinVolts = -0.5;
    narrow.xMaxVolts = 0.5;

    const std::vector<double> wide = oct::buildGalvoXWaveform(testedScan());
    const std::vector<double> tight = oct::buildGalvoXWaveform(narrow);
    CHECK(wide.front() != tight.front());
    CHECK(oct::kParkedGalvoVolts == 0.0);

    // The DAC could be holding any sample in the cycle when the scan stops,
    // so the direct park step is bounded by the largest of them. It stays
    // inside the tested X envelope, which is the point of parking directly
    // instead of ramping from an assumed position.
    double worstCaseStep = 0.0;
    for (std::size_t i = 0; i < wide.size(); i++) {
        const double step = std::fabs(wide[i] - oct::kParkedGalvoVolts);
        if (step > worstCaseStep) {
            worstCaseStep = step;
        }
    }
    CHECK(worstCaseStep <= oct::kTestedXMaxVolts - oct::kTestedXMinVolts);
    CHECK(std::fabs(worstCaseStep - 1.5) < 1e-12);
}

void testRampReachesTheScanStart() {
    // The startup ramp must end exactly where the scan waveform begins,
    // otherwise the first externally clocked sample is a step.
    const std::vector<double> x = oct::buildGalvoXWaveform(testedScan());
    const double scanStart = x.front();

    CHECK(scanStart == -1.5);
    CHECK(oct::rampVoltageAt(0.0, scanStart, oct::kParkingRampSteps - 1, oct::kParkingRampSteps) == scanStart);

    // The bring-up defaults are usable: at least 2 steps, and a positive
    // duration so the ramp is actually spread out in time.
    oct::validateRampParameters(0.0, scanStart, oct::kParkingRampSteps);
    CHECK(oct::kParkingRampDuration.count() > 0);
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
    testRampEndpoints();
    testRampMonotonicDownAndUp();
    testRampIsSmoothStepNotLinear();
    testRampParameterValidation();
    testDirectCommandEnvelope();
    testParkTargetIsZeroForBothAxes();
    testRampReachesTheScanStart();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all scan waveform checks passed\n");
    return 0;
}
