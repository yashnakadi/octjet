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
    // Strictly falling from the last active sample through the return part.
    // flyback 150 -> return 105, so the last return sample is 1024+104=1128.
    bool falling = true;
    for (std::size_t i = 1023; i < 1128; i++) {
        if (!(x[i + 1] < x[i])) {
            falling = false;
        }
    }
    CHECK(falling);

    // The hold that follows never moves.
    bool held = true;
    for (std::size_t i = 1128; i < 1174; i++) {
        if (x[i] != -1.5) {
            held = false;
        }
    }
    CHECK(held);
}

// The flyback splits 70% return / 30% hold, by integer arithmetic.
void testFlybackSplitCounts() {
    CHECK(oct::kFlybackHoldPercent == 30);

    CHECK(oct::flybackReturnSamples(150) == 105);
    CHECK(oct::flybackHoldSamples(150) == 45);
    CHECK(oct::flybackReturnSamples(150) + oct::flybackHoldSamples(150) == 150);

    CHECK(oct::flybackReturnSamples(300) == 210);
    CHECK(oct::flybackHoldSamples(300) == 90);
    CHECK(oct::flybackReturnSamples(300) + oct::flybackHoldSamples(300) == 300);

    // floor(), and the two parts always add back up to the whole flyback.
    bool exact = true;
    for (std::size_t flyback = 1; flyback <= 1000; flyback++) {
        const std::size_t hold = oct::flybackHoldSamples(flyback);
        const std::size_t ret = oct::flybackReturnSamples(flyback);
        if (hold != (flyback * 30) / 100) { exact = false; }
        if (hold + ret != flyback) { exact = false; }
        if (ret < 1) { exact = false; }
    }
    CHECK(exact);

    // The split is computed without forming flybackSamples * 30, so a value
    // that would overflow that product still splits correctly.
    const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2;
    CHECK(oct::flybackHoldSamples(huge) + oct::flybackReturnSamples(huge) == huge);
    CHECK(oct::flybackHoldSamples(huge) < huge);
}

// The hold is the tail of the flyback, at exactly xMin, and costs no samples.
void testFlybackHoldWaveform() {
    const oct::GalvoScanParameters scan = testedScan();
    const std::vector<double> x = oct::buildGalvoXWaveform(scan);

    const std::size_t returnSamples = oct::flybackReturnSamples(scan.flybackSamples);
    const std::size_t holdSamples = oct::flybackHoldSamples(scan.flybackSamples);
    CHECK(returnSamples == 105);
    CHECK(holdSamples == 45);

    // No samples were added anywhere.
    CHECK(x.size() == 1174);
    CHECK(x.size() == scan.activeLines + scan.flybackSamples);
    CHECK(oct::scanCycleSamples(scan) == 1174);

    // The active sweep is untouched: both endpoints and a midpoint.
    CHECK(x[0] == -1.5);
    CHECK(x[1023] == 1.5);
    CHECK(std::fabs(x[512] - (-1.5 + 3.0 * 512.0 / 1023.0)) < 1e-12);

    // The return ends exactly at xMin, and only at its last sample.
    CHECK(x[1024 + returnSamples - 1] == -1.5);
    CHECK(x[1024 + returnSamples - 2] > -1.5);

    // Every hold sample is exactly xMin, including the final one.
    bool allMin = true;
    for (std::size_t j = 0; j < holdSamples; j++) {
        if (x[1024 + returnSamples + j] != -1.5) {
            allMin = false;
        }
    }
    CHECK(allMin);
    CHECK(x[1173] == -1.5);

    // No step between the return and the hold, and none at the wrap.
    CHECK(x[1024 + returnSamples] == x[1024 + returnSamples - 1]);
    CHECK(x[1173] == x[0]);
}

// flyback = 300 splits 210/90 on a waveform, not just in the helper.
void testFlybackHoldAtThreeHundred() {
    oct::GalvoScanParameters scan = testedScan();
    scan.flybackSamples = 300;

    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    CHECK(oct::scanCycleSamples(scan) == 1324);
    CHECK(x.size() == 1324);
    CHECK(oct::flybackReturnSamples(300) == 210);
    CHECK(oct::flybackHoldSamples(300) == 90);

    CHECK(x[1023] == 1.5);              // active sweep unchanged
    CHECK(x[1024 + 209] == -1.5);       // last return sample
    CHECK(x[1024 + 208] > -1.5);

    bool allMin = true;
    for (std::size_t j = 210; j < 300; j++) {
        if (x[1024 + j] != -1.5) {
            allMin = false;
        }
    }
    CHECK(allMin);
    CHECK(x[1323] == -1.5);
}

// Small flyback values: no division by zero, no out-of-bounds write, and the
// hold only appears once there are enough samples for one.
void testSmallFlybackHold() {
    oct::GalvoScanParameters scan = testedScan();
    scan.activeLines = 4;
    scan.xMinVolts = -1.0;
    scan.xMaxVolts = 1.0;

    // 1, 2 and 3 flyback samples all round the 30% hold down to zero, so the
    // flyback is still pure return and the last sample is still xMin.
    for (std::size_t flyback = 1; flyback <= 3; flyback++) {
        scan.flybackSamples = flyback;
        CHECK(oct::flybackHoldSamples(flyback) == 0);
        CHECK(oct::flybackReturnSamples(flyback) == flyback);

        const std::vector<double> x = oct::buildGalvoXWaveform(scan);
        CHECK(x.size() == 4 + flyback);
        CHECK(x[3] == 1.0);                 // active sweep still reaches xMax
        CHECK(x[x.size() - 1] == -1.0);     // and the cycle still ends home
    }

    // 4 is the first flyback with a hold: 3 return + 1 hold.
    scan.flybackSamples = 4;
    CHECK(oct::flybackReturnSamples(4) == 3);
    CHECK(oct::flybackHoldSamples(4) == 1);

    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    CHECK(x.size() == 8);
    CHECK(x[3] == 1.0);
    CHECK(std::fabs(x[4] - (1.0 / 3.0)) < 1e-12);    // return, 2/3 of the span left
    CHECK(std::fabs(x[5] - (-1.0 / 3.0)) < 1e-12);
    CHECK(x[6] == -1.0);                              // return lands home
    CHECK(x[7] == -1.0);                              // the single hold sample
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

// --- Volumetric Y stepping ----------------------------------------------

// N unique Y steps with one B-scan each, which is what "N B-scans per
// volume" used to mean. The assertions below are therefore unchanged, and
// they double as the backward-equivalence check.
oct::GalvoScanParameters volumeScan(std::size_t yStepsPerVolume) {
    oct::GalvoScanParameters scan = testedScan();
    scan.yStepsPerVolume = yStepsPerVolume;
    scan.bScansPerYStep = 1;
    return scan;
}

// N Y steps with R repeated B-scans at each.
oct::GalvoScanParameters repeatedScan(std::size_t yStepsPerVolume, std::size_t bScansPerYStep) {
    oct::GalvoScanParameters scan = testedScan();
    scan.yStepsPerVolume = yStepsPerVolume;
    scan.bScansPerYStep = bScansPerYStep;
    return scan;
}

// A. The default must reproduce the pre-volumetric waveform exactly.
void testSingleBScanIsLegacy() {
    const oct::GalvoScanParameters scan = testedScan();
    CHECK(scan.yStepsPerVolume == 1);                    // default
    CHECK(scan.bScansPerYStep == 1);                     // default
    CHECK(oct::totalBScansPerVolume(scan) == 1);
    CHECK(oct::scanCycleSamples(scan) == 1174);
    CHECK(oct::volumeSampleCount(scan) == 1174);         // one B-scan is the whole waveform

    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);
    CHECK(x.size() == 1174);
    CHECK(y.size() == 1174);

    // Y is 0 V everywhere, not -yAmplitude, even though yAmplitude is 1.0.
    CHECK(scan.yAmplitudeVolts == 1.0);
    CHECK(oct::galvoYPosition(scan, 0) == 0.0);
    bool allZero = true;
    for (std::size_t i = 0; i < y.size(); i++) {
        if (y[i] != 0.0) {
            allZero = false;
        }
    }
    CHECK(allZero);

    // X is untouched: same endpoints as before volumetric scanning existed.
    CHECK(x[0] == -1.5);
    CHECK(x[1023] == 1.5);
    CHECK(x[1173] == -1.5);
}

// B. Zero is rejected; there is no separate enable flag.
void testZeroBScansRejected() {
    CHECK_THROWS(oct::scanCycleSamples(volumeScan(0)), "at least 1 Y step per volume");
    CHECK_THROWS(oct::volumeSampleCount(volumeScan(0)), "at least 1 Y step per volume");
    CHECK_THROWS(oct::buildGalvoYWaveform(volumeScan(0)), "at least 1 Y step per volume");
    CHECK_THROWS(oct::galvoYPosition(volumeScan(0), 0), "at least 1 Y step per volume");

    // F. Zero repeats is equally invalid.
    CHECK_THROWS(oct::scanCycleSamples(repeatedScan(4, 0)), "at least 1 B-scan per Y step");
    CHECK_THROWS(oct::totalBScansPerVolume(repeatedScan(4, 0)), "at least 1 B-scan per Y step");
    CHECK_THROWS(oct::buildGalvoYWaveform(repeatedScan(4, 0)), "at least 1 B-scan per Y step");

    // E. A single Y step cannot repeat: there is nothing to repeat at.
    CHECK_THROWS(oct::totalBScansPerVolume(repeatedScan(1, 2)), "single Y step cannot repeat");
    CHECK_THROWS(oct::buildGalvoYWaveform(repeatedScan(1, 3)), "single Y step cannot repeat");
}

// C and D. Position spacing, endpoints included.
void testYPositions() {
    const oct::GalvoScanParameters two = volumeScan(2);
    CHECK(oct::galvoYPosition(two, 0) == -1.0);
    CHECK(oct::galvoYPosition(two, 1) == 1.0);

    const oct::GalvoScanParameters five = volumeScan(5);
    CHECK(oct::galvoYPosition(five, 0) == -1.0);
    CHECK(oct::galvoYPosition(five, 1) == -0.5);
    CHECK(oct::galvoYPosition(five, 2) == 0.0);
    CHECK(oct::galvoYPosition(five, 3) == 0.5);
    CHECK(oct::galvoYPosition(five, 4) == 1.0);

    // Every position stays inside the tested Y command envelope.
    for (std::size_t b = 0; b < 5; b++) {
        oct::validateGalvoYCommandVolts(oct::galvoYPosition(five, b));
    }

    CHECK_THROWS(oct::galvoYPosition(five, 5), "outside the volume");
}

// A. The new model reproduces the old one exactly when there are no repeats.
// "B-scans per volume = 4" becomes "4 Y steps x 1 B-scan per step".
void testBackwardEquivalence() {
    const oct::GalvoScanParameters scan = repeatedScan(4, 1);
    CHECK(oct::totalBScansPerVolume(scan) == 4);
    CHECK(oct::volumeSampleCount(scan) == 4 * 1174);

    // One Y step per B-scan, so the index mapping is the identity.
    for (std::size_t b = 0; b < 4; b++) {
        CHECK(oct::yStepForBScan(scan, b) == b);
        CHECK(oct::repeatForBScan(scan, b) == 0);
    }

    // Same Y sequence the pre-refactor waveform produced.
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);
    CHECK(y[0] == -1.0);
    CHECK(y[1 * 1174] == -1.0 + 2.0 / 3.0);
    CHECK(y[2 * 1174] == -1.0 + 4.0 / 3.0);
    CHECK(y[3 * 1174] == 1.0);
}

// B and C. The index mapping for repeated steps.
void testYStepIndexMapping() {
    // Y steps = 3, B-scans per Y step = 2 -> 0,0,1,1,2,2
    const oct::GalvoScanParameters threeByTwo = repeatedScan(3, 2);
    CHECK(oct::totalBScansPerVolume(threeByTwo) == 6);

    const std::size_t expectedStep[] = {0, 0, 1, 1, 2, 2};
    const std::size_t expectedRepeat[] = {0, 1, 0, 1, 0, 1};
    bool mappingCorrect = true;
    for (std::size_t b = 0; b < 6; b++) {
        if (oct::yStepForBScan(threeByTwo, b) != expectedStep[b]) { mappingCorrect = false; }
        if (oct::repeatForBScan(threeByTwo, b) != expectedRepeat[b]) { mappingCorrect = false; }
    }
    CHECK(mappingCorrect);
    CHECK_THROWS(oct::yStepForBScan(threeByTwo, 6), "outside the volume");

    // Y steps = 4, B-scans per Y step = 3 -> 0,0,0,1,1,1,2,2,2,3,3,3
    const oct::GalvoScanParameters fourByThree = repeatedScan(4, 3);
    CHECK(oct::totalBScansPerVolume(fourByThree) == 12);
    bool grouped = true;
    for (std::size_t b = 0; b < 12; b++) {
        if (oct::yStepForBScan(fourByThree, b) != b / 3) { grouped = false; }
        if (oct::repeatForBScan(fourByThree, b) != b % 3) { grouped = false; }
    }
    CHECK(grouped);
}

// B. Repeated B-scans share one Y command, for active samples AND flyback.
void testRepeatedBScansShareOneY() {
    const oct::GalvoScanParameters scan = repeatedScan(3, 2);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);
    CHECK(y.size() == 6 * 1174);

    const double yStep[] = {
        oct::galvoYPosition(scan, 0),
        oct::galvoYPosition(scan, 1),
        oct::galvoYPosition(scan, 2),
    };
    CHECK(yStep[0] == -1.0);
    CHECK(yStep[1] == 0.0);
    CHECK(yStep[2] == 1.0);

    // Y0 Y0 Y1 Y1 Y2 Y2 across the active sweeps.
    bool activeHeld = true;
    for (std::size_t b = 0; b < 6; b++) {
        const double expected = yStep[b / 2];
        for (std::size_t i = 0; i < 1024; i++) {
            if (y[b * 1174 + i] != expected) { activeHeld = false; }
        }
    }
    CHECK(activeHeld);

    // The first repeat of each step must not move Y at all, flyback
    // included: the whole physical B-scan stays on the plane.
    bool firstRepeatFlat = true;
    for (std::size_t step = 0; step < 3; step++) {
        const std::size_t base = (step * 2) * 1174;
        for (std::size_t i = 0; i < 1174; i++) {
            if (y[base + i] != yStep[step]) { firstRepeatFlat = false; }
        }
    }
    CHECK(firstRepeatFlat);

    // Y moves only on the last repeat of a step.
    CHECK(y[1 * 1174 + 1023] == yStep[0]);   // held through the active sweep
    CHECK(y[1 * 1174 + 1173] == yStep[1]);   // lands on the next step
    CHECK(y[3 * 1174 + 1173] == yStep[2]);
    // The final flyback wraps back to the first step.
    CHECK(y[5 * 1174 + 1173] == yStep[0]);
}

// D. Two buffered volumes restart at Y step 0 with repeat 0.
void testVolumeRestart() {
    const oct::GalvoScanParameters scan = repeatedScan(3, 2);
    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);
    const std::size_t samples = oct::volumeSampleCount(scan);

    // The MCC repeats the volume buffer, so two volumes are the buffer twice.
    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(samples, x, y, 2);

    const double expectedY[] = {-1.0, -1.0, 0.0, 0.0, 1.0, 1.0};
    bool bothVolumes = true;
    for (std::size_t volume = 0; volume < 2; volume++) {
        for (std::size_t b = 0; b < 6; b++) {
            // First active sample of this B-scan, AO channel 1.
            const std::size_t sample = volume * samples + b * 1174;
            if (buffer[sample * 2 + 1] != expectedY[b]) { bothVolumes = false; }
        }
    }
    CHECK(bothVolumes);
}

// G. Either product overflowing is refused before anything is sized from it.
void testRepeatOverflowRejected() {
    const std::size_t half = std::numeric_limits<std::size_t>::max() / 2 + 1;
    CHECK_THROWS(oct::totalBScansPerVolume(repeatedScan(half, 2)), "B-scans per volume overflows");
    CHECK_THROWS(oct::buildGalvoYWaveform(repeatedScan(half, 2)), "B-scans per volume overflows");

    // The product fits, but multiplying by the cycle length does not.
    CHECK_THROWS(oct::volumeSampleCount(repeatedScan(half / 1174 + 1, 2)),
                 "volume sample count overflows");
}

// I. Waveform size is one whole volume.
void testVolumeSize() {
    const oct::GalvoScanParameters scan = volumeScan(100);
    CHECK(oct::scanCycleSamples(scan) == 1174);                 // still one B-scan
    CHECK(oct::volumeSampleCount(scan) == 100 * 1174);
    CHECK(oct::buildGalvoXWaveform(scan).size() == 117400);
    CHECK(oct::buildGalvoYWaveform(scan).size() == 117400);

    // Interleaved AO storage: two channels, N buffered volumes.
    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(
        oct::volumeSampleCount(scan), oct::buildGalvoXWaveform(scan),
        oct::buildGalvoYWaveform(scan), 3);
    CHECK(buffer.size() == 117400 * 3 * 2);
}

// E. Y is perfectly still for every active sweep, at the expected plane.
void testYHeldDuringActiveScans() {
    const oct::GalvoScanParameters scan = volumeScan(5);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);

    bool allHeld = true;
    for (std::size_t b = 0; b < 5; b++) {
        const double expected = oct::galvoYPosition(scan, b);
        const std::size_t base = b * 1174;
        for (std::size_t i = 0; i < 1024; i++) {
            if (y[base + i] != expected) {
                allHeld = false;
            }
        }
    }
    CHECK(allHeld);
}

// F and G. Y moves only during flyback, lands exactly on the next position,
// and the last flyback returns to the first position.
void testYStepsDuringFlyback() {
    const oct::GalvoScanParameters scan = volumeScan(5);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);

    bool transitionsCorrect = true;
    for (std::size_t b = 0; b < 5; b++) {
        const std::size_t base = b * 1174;
        const double currentY = oct::galvoYPosition(scan, b);
        const double nextY = oct::galvoYPosition(scan, (b + 1) % 5);

        // Last active sample still holds this B-scan's plane.
        if (y[base + 1023] != currentY) {
            transitionsCorrect = false;
        }
        // Last flyback sample is exactly the next plane.
        if (y[base + 1173] != nextY) {
            transitionsCorrect = false;
        }
        // Monotonic across the flyback, and strictly moving.
        for (std::size_t j = 1; j < 150; j++) {
            const double previous = y[base + 1024 + j - 1];
            const double current = y[base + 1024 + j];
            if (!((nextY > currentY) ? (current > previous) : (current < previous))) {
                transitionsCorrect = false;
            }
        }
    }
    CHECK(transitionsCorrect);

    // The first flyback runs -1.0 -> -0.5 and the final one +1.0 -> -1.0.
    CHECK(y[1173] == -0.5);
    CHECK(y[4 * 1174 + 1023] == 1.0);
    CHECK(y[4 * 1174 + 1173] == -1.0);

    // Repeating the buffer is continuous: the wrap lands on the first plane.
    CHECK(y[0] == -1.0);
    CHECK(y[4 * 1174 + 1173] == y[0]);
}

// C. Two B-scans: the simplest real volume.
void testTwoBScanVolume() {
    const oct::GalvoScanParameters scan = volumeScan(2);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);
    CHECK(y.size() == 2 * 1174);

    CHECK(y[0] == -1.0);
    CHECK(y[1023] == -1.0);          // held across B-scan 0
    CHECK(y[1173] == 1.0);           // first flyback -1 -> +1
    CHECK(y[1174] == 1.0);           // B-scan 1 starts there
    CHECK(y[1174 + 1023] == 1.0);    // held across B-scan 1
    CHECK(y[1174 + 1173] == -1.0);   // final flyback +1 -> -1
}

// The X hold does not reach Y: Y still steps across the whole flyback.
void testYUnaffectedByXHold() {
    const oct::GalvoScanParameters scan = volumeScan(5);
    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);

    // B-scan 0 runs Y from -1.0 to -0.5 over all 150 flyback samples, so at
    // the end of X's 105-sample return Y is only 105/150 of the way there.
    CHECK(oct::galvoYPosition(scan, 0) == -1.0);
    CHECK(oct::galvoYPosition(scan, 1) == -0.5);
    CHECK(std::fabs(y[1128] - (-1.0 + 0.5 * 105.0 / 150.0)) < 1e-12);
    CHECK(y[1173] == -0.5);

    // X is already parked at that point: the two axes do different things
    // during the hold, which is the whole point of the change.
    CHECK(x[1128] == -1.5);
    CHECK(x[1173] == -1.5);

    // Y is still perfectly still for the active sweep.
    bool stillDuringActive = true;
    for (std::size_t i = 0; i < 1024; i++) {
        if (y[i] != -1.0) {
            stillDuringActive = false;
        }
    }
    CHECK(stillDuringActive);
}

// H. Every B-scan repeats the original single-B-scan X trajectory exactly.
void testXRepeatsPerBScan() {
    const std::vector<double> single = oct::buildGalvoXWaveform(testedScan());
    const std::vector<double> volume = oct::buildGalvoXWaveform(volumeScan(5));

    CHECK(single.size() == 1174);
    CHECK(volume.size() == 5 * 1174);

    bool identical = true;
    for (std::size_t b = 0; b < 5; b++) {
        for (std::size_t i = 0; i < 1174; i++) {
            if (volume[b * 1174 + i] != single[i]) {
                identical = false;
            }
        }
    }
    CHECK(identical);
}

// The interleaved buffer keeps AO0 = X and AO1 = Y across a whole volume.
void testVolumeInterleaving() {
    const oct::GalvoScanParameters scan = volumeScan(3);
    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    const std::vector<double> y = oct::buildGalvoYWaveform(scan);
    const std::size_t samples = oct::volumeSampleCount(scan);

    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(samples, x, y, 2);
    CHECK(buffer.size() == samples * 2 * 2);

    bool layoutCorrect = true;
    for (std::size_t i = 0; i < samples * 2; i++) {
        const std::size_t sample = i % samples;
        if (buffer[i * 2] != x[sample] || buffer[i * 2 + 1] != y[sample]) {
            layoutCorrect = false;
        }
    }
    CHECK(layoutCorrect);

    // The repetition period is the whole volume, not one B-scan: Y at the
    // same offset one volume later matches, but one B-scan later does not.
    CHECK(buffer[samples * 2 + 1] == buffer[1]);
    CHECK(buffer[1174 * 2 + 1] != buffer[1]);
}

// A volume so large the sample count would overflow is refused.
void testVolumeOverflowRejected() {
    oct::GalvoScanParameters scan = testedScan();
    scan.yStepsPerVolume = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS(oct::volumeSampleCount(scan), "volume sample count overflows");
    CHECK_THROWS(oct::buildGalvoXWaveform(scan), "volume sample count overflows");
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
    testFlybackSplitCounts();
    testFlybackHoldWaveform();
    testFlybackHoldAtThreeHundred();
    testSmallFlybackHold();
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
    testSingleBScanIsLegacy();
    testZeroBScansRejected();
    testYPositions();
    testBackwardEquivalence();
    testYStepIndexMapping();
    testRepeatedBScansShareOneY();
    testVolumeRestart();
    testRepeatOverflowRejected();
    testVolumeSize();
    testYHeldDuringActiveScans();
    testYStepsDuringFlyback();
    testTwoBScanVolume();
    testYUnaffectedByXHold();
    testXRepeatsPerBScan();
    testVolumeInterleaving();
    testVolumeOverflowRejected();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all scan waveform checks passed\n");
    return 0;
}
