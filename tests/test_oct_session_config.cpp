// Host-testable session configuration and diagnostic arithmetic.
// Deliberately free of any BitFlow, uldaq, CUDA, or Qt dependency so it runs
// anywhere.
#include "oct/oct_session.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/scan_waveform.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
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

// Derived timing values are doubles, so exact equality is only safe where a
// value is a literal that was stored and read back unchanged.
bool nearlyEqual(double a, double b, double tolerance = 1e-9) {
    return std::fabs(a - b) <= tolerance;
}

// A real directory, because the configuration now requires one that exists.
const std::filesystem::path& outputDirectory() {
    static const std::filesystem::path directory = [] {
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() / "oct_session_config_test_output";
        std::filesystem::create_directories(path);
        return path;
    }();
    return directory;
}

// The tested 250 kHz repeated B-scan configuration.
oct::OctSessionConfig testedConfig() {
    oct::OctSessionConfig config;
    config.calibrationPath = "calibration/phase.csv";
    config.spectralSamples = 2048;
    config.activeLines = 1024;
    config.c2 = 0.0f;
    config.c3 = 0.0f;
    config.xMinVolts = -1.5;
    config.xMaxVolts = 1.5;
    config.yAmplitudeVolts = 1.0;
    config.flybackSamples = 150;
    config.volumesToSave = 1;
    config.outputDirectory = outputDirectory().string();
    return config;
}

void testTestedConfigurationAccepted() {
    // The known-good setup must validate: 1024 active + 150 flyback = 1174
    // acquisition lines at 2048 spectral samples.
    oct::validateOctSessionConfig(testedConfig());

    // A smaller-than-tested scan range is explicitly allowed.
    oct::OctSessionConfig narrow = testedConfig();
    narrow.xMinVolts = -0.5;
    narrow.xMaxVolts = 0.5;
    oct::validateOctSessionConfig(narrow);
}

void testCalibrationPathRequired() {
    oct::OctSessionConfig config = testedConfig();
    config.calibrationPath.clear();
    CHECK_THROWS(oct::validateOctSessionConfig(config), "calibration file path is required");
}

void testDispersionMustBeFinite() {
    oct::OctSessionConfig config = testedConfig();
    config.c2 = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS(oct::validateOctSessionConfig(config), "dispersion coefficients must be finite");

    config = testedConfig();
    config.c3 = std::numeric_limits<float>::infinity();
    CHECK_THROWS(oct::validateOctSessionConfig(config), "dispersion coefficients must be finite");
}

// The galvo envelope and acquisition geometry are enforced by the engine's
// existing rules rather than reimplemented, so these check that the session
// actually delegates to them.
void testGalvoEnvelopeEnforced() {
    oct::OctSessionConfig config = testedConfig();
    config.xMinVolts = -2.1;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "X minimum is outside the tested range");

    config = testedConfig();
    config.xMaxVolts = 2.1;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "X maximum is outside the tested range");

    config = testedConfig();
    config.yAmplitudeVolts = 2.1;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "Y amplitude is outside the tested range");

    // The offsets are part of the command, so the session enforces them too.
    config = testedConfig();
    config.xOffsetVolts = 0.6;                   // 1.5 + 0.6 = 2.1 V
    CHECK_THROWS(oct::validateOctSessionConfig(config), "X maximum is outside the tested range");

    config = testedConfig();
    config.xOffsetVolts = -0.6;                  // -1.5 - 0.6 = -2.1 V
    CHECK_THROWS(oct::validateOctSessionConfig(config), "X minimum is outside the tested range");

    config = testedConfig();
    config.yAmplitudeVolts = 2.0;
    config.yOffsetVolts = 0.1;                   // 2.1 V at the top
    CHECK_THROWS(oct::validateOctSessionConfig(config), "Y range is outside the tested range");

    config = testedConfig();
    config.xOffsetVolts = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(oct::validateOctSessionConfig(config), "voltage offsets must be finite");

    config = testedConfig();
    config.yOffsetVolts = std::numeric_limits<double>::infinity();
    CHECK_THROWS(oct::validateOctSessionConfig(config), "voltage offsets must be finite");

    config = testedConfig();
    config.xMinVolts = 1.5;
    config.xMaxVolts = -1.5;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "less than X maximum");

    config = testedConfig();
    config.xMinVolts = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(oct::validateOctSessionConfig(config), "must be finite");
}

void testScanGeometryEnforced() {
    // Flyback is required: without it X would jump from xMax to xMin in one
    // camera line.
    oct::OctSessionConfig config = testedConfig();
    config.flybackSamples = 0;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "at least one flyback sample");

    // A forward ramp needs at least two points.
    config = testedConfig();
    config.activeLines = 1;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "at least 2 active");

    config = testedConfig();
    config.activeLines = 0;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "at least 2 active");
}

void testAcquisitionGeometryEnforced() {
    // spectralSamples is fixed by the camera.
    oct::OctSessionConfig config = testedConfig();
    config.spectralSamples = 1024;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "only 2048 spectral samples");

    config = testedConfig();
    config.spectralSamples = 4096;
    CHECK_THROWS(oct::validateOctSessionConfig(config), "only 2048 spectral samples");
}

// The volume geometry reaches the galvo rules through the session config.
void testVolumeConfiguration() {
    // E. The default is the non-volumetric single B-scan.
    CHECK(testedConfig().yStepsPerVolume == 1);
    CHECK(testedConfig().bScansPerYStep == 1);
    CHECK(oct::totalBScansPerVolume(testedConfig()) == 1);
    oct::validateOctSessionConfig(testedConfig());

    // A. 100 Y steps with no repeats is the old "100 B-scans per volume".
    oct::OctSessionConfig volume = testedConfig();
    volume.yStepsPerVolume = 100;
    oct::validateOctSessionConfig(volume);
    CHECK(oct::totalBScansPerVolume(volume) == 100);

    // B. Repeats multiply the total.
    oct::OctSessionConfig repeated = testedConfig();
    repeated.yStepsPerVolume = 20;
    repeated.bScansPerYStep = 5;
    oct::validateOctSessionConfig(repeated);
    CHECK(oct::totalBScansPerVolume(repeated) == 100);

    // No divisibility requirement: the total is a product, not a quotient.
    oct::OctSessionConfig odd = testedConfig();
    odd.yStepsPerVolume = 7;
    odd.bScansPerYStep = 3;
    oct::validateOctSessionConfig(odd);
    CHECK(oct::totalBScansPerVolume(odd) == 21);

    // F. Zero is refused for either field; there is no separate enable flag.
    oct::OctSessionConfig noSteps = testedConfig();
    noSteps.yStepsPerVolume = 0;
    CHECK_THROWS(oct::validateOctSessionConfig(noSteps), "at least 1 Y step per volume");

    oct::OctSessionConfig noRepeats = testedConfig();
    noRepeats.yStepsPerVolume = 4;
    noRepeats.bScansPerYStep = 0;
    CHECK_THROWS(oct::validateOctSessionConfig(noRepeats), "at least 1 B-scan per Y step");

    // E. A single Y step cannot repeat. The GUI forces this to 1, so this
    // only fires for a programmatic caller.
    oct::OctSessionConfig singleStepRepeat = testedConfig();
    singleStepRepeat.yStepsPerVolume = 1;
    singleStepRepeat.bScansPerYStep = 4;
    CHECK_THROWS(oct::validateOctSessionConfig(singleStepRepeat), "single Y step cannot repeat");

    // G. Overflow in either product is refused before anything is allocated.
    oct::OctSessionConfig hugeSteps = testedConfig();
    hugeSteps.yStepsPerVolume = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS(oct::validateOctSessionConfig(hugeSteps), "volume sample count overflows");

    oct::OctSessionConfig hugeProduct = testedConfig();
    hugeProduct.yStepsPerVolume = std::numeric_limits<std::size_t>::max() / 2 + 1;
    hugeProduct.bScansPerYStep = 2;
    CHECK_THROWS(oct::validateOctSessionConfig(hugeProduct), "B-scans per volume overflows");
}

// Stage-timing fields must start at a safe zero and never be published as a
// divide-by-zero before any frame has been processed.
// The capture sizing and output location are validated before Free Run, so
// a bad value keeps the session in Idle instead of failing after the camera
// has started.
void testCaptureConfiguration() {
    // volumesToSave == 0 disables raw capture for the run, and is valid.
    oct::OctSessionConfig noCapture = testedConfig();
    noCapture.volumesToSave = 0;
    noCapture.outputDirectory.clear();
    oct::validateOctSessionConfig(noCapture);
    CHECK(!oct::rawCaptureEnabled(noCapture));

    // Not even a nonexistent directory matters when nothing will be written.
    oct::OctSessionConfig noCaptureBadPath = noCapture;
    noCaptureBadPath.outputDirectory = "/no/such/directory/anywhere";
    oct::validateOctSessionConfig(noCaptureBadPath);

    // A capture size that would overflow is also irrelevant, because no plan
    // is formed. The scan geometry is still validated.
    oct::OctSessionConfig noCaptureHuge = noCapture;
    noCaptureHuge.yStepsPerVolume = 4;
    oct::validateOctSessionConfig(noCaptureHuge);

    // One volume is the smallest real capture, and it does enable capture.
    oct::OctSessionConfig oneVolume = testedConfig();
    oneVolume.volumesToSave = 1;
    oct::validateOctSessionConfig(oneVolume);
    CHECK(oct::rawCaptureEnabled(oneVolume));

    // So is a capture whose size overflows.
    oct::OctSessionConfig huge = testedConfig();
    huge.volumesToSave = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS(oct::validateOctSessionConfig(huge), "overflows");

    // With capture enabled the directory requirement is unchanged.
    oct::OctSessionConfig noDirectory = testedConfig();
    noDirectory.volumesToSave = 2;
    noDirectory.outputDirectory.clear();
    CHECK_THROWS(oct::validateOctSessionConfig(noDirectory), "output directory is required");

    oct::OctSessionConfig missingDirectory = testedConfig();
    missingDirectory.outputDirectory =
        (outputDirectory() / "does_not_exist").string();
    CHECK_THROWS(oct::validateOctSessionConfig(missingDirectory),
                 "not an existing directory");

    // A file is not a directory.
    const std::filesystem::path file = outputDirectory() / "a_file.txt";
    { std::ofstream(file) << "x"; }
    oct::OctSessionConfig fileDirectory = testedConfig();
    fileDirectory.outputDirectory = file.string();
    CHECK_THROWS(oct::validateOctSessionConfig(fileDirectory), "not an existing directory");
    std::filesystem::remove(file);

    // capturePlanFor() reports the sizes without allocating anything.
    oct::OctSessionConfig volumetric = testedConfig();
    volumetric.yStepsPerVolume = 100;
    volumetric.volumesToSave = 5;
    oct::validateOctSessionConfig(volumetric);
    const oct::RawCapturePlan plan = oct::capturePlanFor(volumetric);

    CHECK(plan.targetFrames == 500);
    CHECK(plan.activeLines == 1024);
    CHECK(plan.totalCaptureBytes == 500ull * 1024ull * 2048ull * sizeof(std::uint16_t));

    // H. Repeats count towards the capture: 20 Y steps x 5 B-scans x 3
    // volumes = 300 B-scans, and the volume boundary is the 100-B-scan total.
    oct::OctSessionConfig repeated = testedConfig();
    repeated.yStepsPerVolume = 20;
    repeated.bScansPerYStep = 5;
    repeated.volumesToSave = 3;
    oct::validateOctSessionConfig(repeated);
    const oct::RawCapturePlan repeatedPlan = oct::capturePlanFor(repeated);
    CHECK(repeatedPlan.bScansPerVolume == 100);
    CHECK(repeatedPlan.targetFrames == 300);

    // Flyback is excluded. The camera frame is 1024 + 150 = 1174 A-lines,
    // but the capture records only the 1024 active ones.
    const oct::GalvoScanParameters scan = oct::galvoScanFor(volumetric);
    CHECK(oct::scanCycleSamples(scan) == 1174);
    CHECK(plan.activeLines < oct::scanCycleSamples(scan));
}

// The diagnostics deadline is one physical B-scan period: OctSession uses
// 1000 / nominalBScanRateHz(config), and that rate counts lead-in, active,
// and flyback lines at the declared A-line rate.
void testBScanDeadline() {
    oct::OctSessionConfig config = testedConfig();
    CHECK(config.aLineRateHz == 250000.0);
    CHECK(config.leadInSamples == 0);

    // 1024 active + 0 lead-in + 150 flyback = 1174 lines at 250 kHz.
    CHECK(std::fabs(1000.0 / oct::nominalBScanRateHz(config) - 4.696) < 1e-9);

    // Lead-in lengthens the period too: 40 + 1024 + 150 = 1214 lines.
    config.leadInSamples = 40;
    CHECK(std::fabs(1000.0 / oct::nominalBScanRateHz(config) - 4.856) < 1e-9);

    // Halving the declared A-line rate doubles the deadline.
    config.leadInSamples = 0;
    config.aLineRateHz = 125000.0;
    CHECK(std::fabs(1000.0 / oct::nominalBScanRateHz(config) - 9.392) < 1e-9);
}

// The volume-interval schedule comes from the configured geometry: lead-in +
// active + flyback lines at the A-line rate, and Y steps x repeated B-scans.
void testVolumeIntervalSchedule() {
    oct::OctSessionConfig config = testedConfig();
    CHECK(config.volumeIntervalSeconds == 0.0);
    config.volumesToSave = 3;

    oct::VolumeIntervalSchedule schedule = oct::volumeIntervalScheduleFor(config);
    CHECK(std::fabs(schedule.bScanDurationSeconds - 0.004696) < 1e-12);
    CHECK(schedule.bScansPerVolume == 1);
    CHECK(schedule.skippedVolumesPerInterval == 0);
    CHECK(std::fabs(schedule.estimatedTotalSeconds - 3.0 * 0.004696) < 1e-12);
    // 0 s keeps the consecutive capture.
    CHECK(oct::capturePlanFor(config).skippedBScansPerInterval == 0);

    // 10 Y steps x 4 repeats, with a 40-line lead-in, at 125 kHz:
    // B-scan = 1214 / 125000 s, volume = 40 B-scans.
    config.yStepsPerVolume = 10;
    config.bScansPerYStep = 4;
    config.leadInSamples = 40;
    config.xMinVolts = -1.3;
    config.xMaxVolts = 1.3;
    config.aLineRateHz = 125000.0;
    config.volumeIntervalSeconds = 1.0;
    oct::validateOctSessionConfig(config);
    schedule = oct::volumeIntervalScheduleFor(config);
    const double bScan = 1214.0 / 125000.0;
    const double volume = 40.0 * bScan;   // 0.38848 s
    CHECK(std::fabs(schedule.bScanDurationSeconds - bScan) < 1e-12);
    CHECK(schedule.bScansPerVolume == 40);
    CHECK(std::fabs(schedule.volumeDurationSeconds - volume) < 1e-12);
    CHECK(schedule.skippedVolumesPerInterval == 3);   // 1.0 / 0.38848 = 2.57
    CHECK(std::fabs(schedule.actualIntervalSeconds - 3.0 * volume) < 1e-12);
    CHECK(std::fabs(schedule.estimatedTotalSeconds - (3.0 * volume + 2.0 * 3.0 * volume)) < 1e-9);

    // The capture plan reserves the saved volumes only and counts the rest.
    const oct::RawCapturePlan plan = oct::capturePlanFor(config);
    CHECK(plan.targetFrames == 3 * 40);
    CHECK(plan.skippedVolumesPerInterval == 3);
    CHECK(plan.skippedBScansPerInterval == 3 * 40);

    // Invalid intervals are refused with the rest of the configuration.
    for (const double bad : {-1.0, std::numeric_limits<double>::quiet_NaN(),
             std::numeric_limits<double>::infinity(), 1.0e6}) {
        oct::OctSessionConfig invalid = testedConfig();
        invalid.volumeIntervalSeconds = bad;
        CHECK_THROWS(oct::validateOctSessionConfig(invalid), "volume interval");
    }
}

// The lead-in reaches acquisition geometry, the processing view and the raw
// capture, without touching what is reconstructed.
void testLeadInConfiguration() {
    // Default: no lead-in, and the physical frame is what it always was.
    oct::OctSessionConfig config = testedConfig();
    CHECK(config.leadInSamples == 0);
    oct::validateOctSessionConfig(config);
    CHECK(oct::scanCycleSamples(oct::galvoScanFor(config)) == 1174);

    // 40 lead-in + 1024 active + 150 flyback = 1214 physical camera lines,
    // but still 1024 reconstructed A-lines. The lead-in needs headroom below
    // xMin, so this uses a narrower sweep than the full tested envelope.
    config.leadInSamples = 40;
    config.xMinVolts = -1.3;
    config.xMaxVolts = 1.3;
    oct::validateOctSessionConfig(config);

    const oct::GalvoScanParameters scan = oct::galvoScanFor(config);
    CHECK(scan.leadInSamples == 40);
    CHECK(oct::scanCycleSamples(scan) == 1214);
    CHECK(oct::activeStartRow(scan) == 40);
    CHECK(oct::volumeSampleCount(scan) == 1214);

    // Reconstruction width is untouched by the lead-in.
    const oct::RawCapturePlan plan = oct::capturePlanFor(config);
    CHECK(plan.activeLines == 1024);
    CHECK(plan.spectralSamples == 2048);
    CHECK(plan.samplesPerBScan == 2048u * 1024u);
    CHECK(plan.bytesPerBScan == 2048u * 1024u * 2u);   // not 1214 lines

    // The physical frame is taller than both the capture and the processing.
    CHECK(plan.activeLines + config.leadInSamples + config.flybackSamples ==
          oct::scanCycleSamples(scan));

    // A lead-in that would drive X below the tested envelope is refused by the
    // session, not just by the waveform builder.
    oct::OctSessionConfig tooFar = testedConfig();
    tooFar.xMinVolts = oct::kTestedXMinVolts;       // no headroom left below xMin
    tooFar.xMaxVolts = oct::kTestedXMaxVolts;
    tooFar.leadInSamples = 1;
    CHECK_THROWS(oct::validateOctSessionConfig(tooFar), "outside the tested galvo X range");

    // The X offset moves the lead-in start with the rest of the cycle, so an
    // otherwise valid lead-in can be pushed out of the envelope by it.
    oct::OctSessionConfig offsetTooFar = testedConfig();
    offsetTooFar.leadInSamples = 40;
    offsetTooFar.xMinVolts = -1.3;
    offsetTooFar.xMaxVolts = 1.3;
    oct::validateOctSessionConfig(offsetTooFar);
    offsetTooFar.xOffsetVolts =
        oct::kTestedXMinVolts - oct::galvoXLeadInStartVolts(oct::galvoScanFor(offsetTooFar)) - 0.01;
    CHECK_THROWS(oct::validateOctSessionConfig(offsetTooFar), "outside the tested galvo X range");

    oct::OctSessionConfig overflow = testedConfig();
    overflow.leadInSamples = std::numeric_limits<std::size_t>::max() - 1000;
    CHECK_THROWS(oct::validateOctSessionConfig(overflow), "scan cycle length overflows");
}

// C and D. The processing view and the raw capture copy both start at the
// lead-in offset and cover exactly the active rows.
// The offsets travel from the session configuration into the scan the
// hardware is handed, and nowhere else.
void testScanOffsetConfiguration() {
    const oct::OctSessionConfig defaults;
    CHECK(defaults.xOffsetVolts == 0.0);
    CHECK(defaults.yOffsetVolts == 0.0);

    oct::OctSessionConfig config = testedConfig();     // -1.5 .. 1.5 V, 1 Y step
    config.xOffsetVolts = 0.25;
    config.yOffsetVolts = -0.4;
    config.yAmplitudeVolts = 1.5;
    oct::validateOctSessionConfig(config);

    const oct::GalvoScanParameters scan = oct::galvoScanFor(config);
    CHECK(scan.xOffsetVolts == 0.25);
    CHECK(scan.yOffsetVolts == -0.4);

    // The commanded X endpoints move with the offset; the span does not.
    const std::vector<double> x = oct::buildGalvoXWaveform(scan);
    CHECK(x[0] == -1.25);
    CHECK(x[1023] == 1.75);
    CHECK(nearlyEqual((x[1023] - x[0]), config.xMaxVolts - config.xMinVolts));

    // One Y step sits at the offset rather than at 0 V.
    CHECK(oct::galvoYPosition(scan, 0) == -0.4);

    // Geometry is untouched by either offset.
    CHECK(oct::scanCycleSamples(scan) == 1174);
    CHECK(oct::volumeSampleCount(scan) == 1174);

    // A volume is centred on the Y offset.
    oct::OctSessionConfig volume = testedConfig();
    volume.yStepsPerVolume = 5;
    volume.yAmplitudeVolts = 1.5;
    volume.yOffsetVolts = 0.25;
    oct::validateOctSessionConfig(volume);
    const oct::GalvoScanParameters volumeScan = oct::galvoScanFor(volume);
    CHECK(oct::galvoYPosition(volumeScan, 0) == -1.25);
    CHECK(oct::galvoYPosition(volumeScan, 4) == 1.75);

    // The widened Y envelope: 2.0 V of amplitude is accepted at zero offset.
    oct::OctSessionConfig wide = testedConfig();
    wide.yStepsPerVolume = 5;
    wide.yAmplitudeVolts = 2.0;
    oct::validateOctSessionConfig(wide);
    CHECK(oct::galvoYPosition(oct::galvoScanFor(wide), 4) == 2.0);
}

void testActiveViewAndCaptureOffset() {
    const std::size_t spectralSamples = 8;      // small enough to check by hand
    const std::size_t leadIn = 3;
    const std::size_t activeLines = 4;
    const std::size_t flyback = 2;
    const std::size_t physicalLines = leadIn + activeLines + flyback;

    // Every row is stamped with its own physical row index.
    std::vector<std::uint16_t> frame(physicalLines * spectralSamples, 0);
    for (std::size_t row = 0; row < physicalLines; row++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            frame[row * spectralSamples + k] = static_cast<std::uint16_t>(row);
        }
    }

    const oct::FrameDimensions acquisitionDims{spectralSamples, physicalLines};
    const oct::FrameDimensions processingDims{spectralSamples, activeLines};
    const oct::CudaRawFrameView acquired(frame.data(), acquisitionDims);
    const oct::CudaRawFrameView active = oct::activeView(acquired, leadIn, processingDims);

    // C. The view starts at physical row leadIn and holds exactly activeLines.
    CHECK(active.data() == frame.data() + leadIn * spectralSamples);
    CHECK(active.dimensions().aLines == activeLines);
    CHECK(active.dimensions().spectralSamples == spectralSamples);
    CHECK(active.sampleCount() == activeLines * spectralSamples);
    CHECK(active.data()[0] == leadIn);                       // first row is row 3
    CHECK(active.data()[active.sampleCount() - 1] == leadIn + activeLines - 1);

    // D. The capture copies that same span, byte for byte.
    const std::size_t bytesPerBScan = processingDims.byteCount();
    std::vector<std::uint16_t> saved(activeLines * spectralSamples, 0xFFFF);
    std::memcpy(saved.data(), active.data(), bytesPerBScan);

    bool savedRowsAreActive = true;
    for (std::size_t row = 0; row < activeLines; row++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            if (saved[row * spectralSamples + k] != leadIn + row) { savedRowsAreActive = false; }
        }
    }
    CHECK(savedRowsAreActive);

    // No lead-in row and no flyback row made it into the capture.
    bool noDiscardedRows = true;
    for (std::uint16_t value : saved) {
        if (value < leadIn || value >= leadIn + activeLines) { noDiscardedRows = false; }
    }
    CHECK(noDiscardedRows);
    CHECK(saved.size() * sizeof(std::uint16_t) == bytesPerBScan);

    // The raw spectrum shown next to the preview is taken from the middle
    // A-line of the active region, so it must be indexed from the active view
    // and not from the physical frame: with a lead-in those differ by
    // leadIn rows, and the physical index would be a lead-in or early active
    // line rather than the middle of the B-scan.
    const std::size_t spectrumALine = activeLines / 2;
    const std::uint16_t* const spectrumSource =
        active.data() + spectrumALine * spectralSamples;
    CHECK(spectrumSource == frame.data() + (leadIn + spectrumALine) * spectralSamples);
    CHECK(spectrumSource[0] == leadIn + spectrumALine);

    // What the old frame-based pointer would have read, for contrast: a row
    // inside the lead-in.
    const std::uint16_t* const physicalSource =
        acquired.data() + spectrumALine * spectralSamples;
    CHECK(physicalSource[0] == spectrumALine);
    CHECK(physicalSource[0] < leadIn);
    CHECK(spectrumSource != physicalSource);

    // The whole spectrum sits inside the active region.
    bool spectrumInsideActive = true;
    for (std::size_t k = 0; k < spectralSamples; k++) {
        if (spectrumSource[k] < leadIn || spectrumSource[k] >= leadIn + activeLines) {
            spectrumInsideActive = false;
        }
    }
    CHECK(spectrumInsideActive);
}

// GPU processing, its amortized preview share, and the two derived rates.
// All pure arithmetic on OctSessionStats, so it runs anywhere.
// Live dispersion requests travelling from a frontend to the worker.
// PendingDispersionRequest holds no CUDA state, so this runs anywhere.
void testPendingDispersionRequest() {
    oct::PendingDispersionRequest pending;

    // C. Nothing pending until something is requested.
    CHECK(!pending.hasPending());
    float c2 = -1.0f;
    float c3 = -1.0f;
    CHECK(!pending.take(c2, c3));
    // A failed take must not write either output.
    CHECK(c2 == -1.0f);
    CHECK(c3 == -1.0f);

    // A. The pair arrives together, exactly as requested.
    pending.request(4.0f, -2.0f);
    CHECK(pending.hasPending());
    CHECK(pending.take(c2, c3));
    CHECK(c2 == 4.0f);
    CHECK(c3 == -2.0f);

    // C. Consumed, so there is nothing left to take.
    CHECK(!pending.hasPending());
    CHECK(!pending.take(c2, c3));

    // B. Latest wins: three requests before any consumption yield only the
    // last pair, never an intermediate one and never a mixed pair.
    pending.request(1.0f, 1.0f);
    pending.request(2.0f, 2.0f);
    pending.request(3.0f, 3.0f);
    CHECK(pending.take(c2, c3));
    CHECK(c2 == 3.0f);
    CHECK(c3 == 3.0f);
    CHECK(!pending.hasPending());

    // A. A changed c2 can never be paired with a stale c3.
    pending.request(10.0f, 20.0f);
    pending.request(30.0f, 40.0f);
    CHECK(pending.take(c2, c3));
    CHECK(c2 == 30.0f);
    CHECK(c3 == 40.0f);

    // D. Non-finite values are refused, and leave nothing pending.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    CHECK_THROWS(pending.request(nan, 0.0f), "c2 must be finite");
    CHECK_THROWS(pending.request(0.0f, nan), "c3 must be finite");
    CHECK_THROWS(pending.request(inf, 0.0f), "c2 must be finite");
    CHECK_THROWS(pending.request(0.0f, -inf), "c3 must be finite");
    CHECK(!pending.hasPending());

    // A rejected request must not disturb one already waiting.
    pending.request(7.0f, 8.0f);
    CHECK_THROWS(pending.request(nan, nan), "must be finite");
    CHECK(pending.take(c2, c3));
    CHECK(c2 == 7.0f);
    CHECK(c3 == 8.0f);

    // Zero is a normal value, not "no request".
    pending.request(0.0f, 0.0f);
    CHECK(pending.hasPending());
    CHECK(pending.take(c2, c3));
    CHECK(c2 == 0.0f);
    CHECK(c3 == 0.0f);
}

// H. The session config still carries the starting pair.
void testInitialDispersionComesFromConfig() {
    oct::OctSessionConfig config = testedConfig();
    CHECK(config.c2 == 0.0f);
    CHECK(config.c3 == 0.0f);

    config.c2 = 8.5f;
    config.c3 = -2.1f;
    oct::validateOctSessionConfig(config);

    // Still rejected at startup, exactly as before: the live path does not
    // loosen the configuration rules.
    oct::OctSessionConfig bad = testedConfig();
    bad.c2 = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS(oct::validateOctSessionConfig(bad), "dispersion coefficients must be finite");
}

void testDerivedProcessingMetrics() {
    // The amortized share uses the real counts, never an assumed 1-in-10.
    // 0.232 ms/preview x 100 previews = 23.2 ms over 1000 B-scans.
    CHECK(nearlyEqual(oct::amortizedPreviewConversionMeanMs(0.232 * 100.0, 1000), 0.0232));

    // A different cadence must give a different answer from the same mean.
    CHECK(nearlyEqual(oct::amortizedPreviewConversionMeanMs(0.232 * 25.0, 1000), 0.0058));
    CHECK(nearlyEqual(oct::amortizedPreviewConversionMeanMs(0.232 * 500.0, 1000), 0.116));

    // No frames processed: no division.
    CHECK(oct::amortizedPreviewConversionMeanMs(12.5, 0) == 0.0);
    CHECK(oct::amortizedPreviewConversionMeanMs(0.0, 1000) == 0.0);

    oct::OctSessionStats stats;
    stats.processingMeanMs = 0.930;
    stats.gpuPipelineMeanMs = 0.483;
    stats.previewConversionMeanMs = 0.232;
    stats.previewConversionAmortizedMeanMs =
        oct::amortizedPreviewConversionMeanMs(0.232 * 100.0, 1000);
    // Present, and must not influence GPU processing.
    stats.previewDownloadMeanMs = 0.110;
    stats.previewDownloadMaxMs = 0.180;
    stats.previewHostFrameMeanMs = 0.210;

    // GPU processing = reconstruction + amortized preview conversion.
    CHECK(nearlyEqual(stats.gpuProcessingMeanMs(), 0.5062));

    // The D2H figure is excluded: changing it changes nothing.
    const double before = stats.gpuProcessingMeanMs();
    stats.previewDownloadMeanMs = 99.0;
    stats.previewDownloadMaxMs = 120.0;
    stats.previewHostFrameMeanMs = 50.0;
    CHECK(stats.gpuProcessingMeanMs() == before);

    // Rates: 1000 / mean, in B-scans per second.
    CHECK(std::fabs(stats.cpuProcessingRateBScansPerSecond() - 1075.2688) < 0.001);
    CHECK(std::fabs(stats.gpuProcessingRateBScansPerSecond() - 1975.5038) < 0.001);

    // The stage breakdown is untouched by any of this.
    CHECK(stats.gpuPipelineMeanMs == 0.483);
    CHECK(stats.previewConversionMeanMs == 0.232);
}

void testDerivedMetricsHandleZero() {
    // Before any frame has been processed nothing may divide by zero or
    // produce an infinity.
    const oct::OctSessionStats empty;
    CHECK(empty.previewConversionAmortizedMeanMs == 0.0);
    CHECK(empty.gpuProcessingMeanMs() == 0.0);
    CHECK(empty.cpuProcessingRateBScansPerSecond() == 0.0);
    CHECK(empty.gpuProcessingRateBScansPerSecond() == 0.0);
    CHECK(std::isfinite(empty.cpuProcessingRateBScansPerSecond()));
    CHECK(std::isfinite(empty.gpuProcessingRateBScansPerSecond()));

    // Reconstruction timed but no preview yet: GPU processing is just
    // reconstruction, and the rate follows from it.
    oct::OctSessionStats noPreview;
    noPreview.gpuPipelineMeanMs = 0.5;
    CHECK(noPreview.gpuProcessingMeanMs() == 0.5);
    CHECK(nearlyEqual(noPreview.gpuProcessingRateBScansPerSecond(), 2000.0));

    // Wall-clock not yet measured, GPU measured: each rate is independent.
    oct::OctSessionStats gpuOnly;
    gpuOnly.gpuPipelineMeanMs = 0.25;
    CHECK(gpuOnly.cpuProcessingRateBScansPerSecond() == 0.0);
    CHECK(nearlyEqual(gpuOnly.gpuProcessingRateBScansPerSecond(), 4000.0));
}

void testStageTimingDefaults() {
    const oct::OctSessionStats stats;

    CHECK(stats.backgroundMeanMs == 0.0);
    CHECK(stats.spectralPreprocessingMeanMs == 0.0);
    CHECK(stats.fftMeanMs == 0.0);
    CHECK(stats.imageFormationMeanMs == 0.0);
    CHECK(stats.gpuPipelineMeanMs == 0.0);
    CHECK(stats.previewConversionMeanMs == 0.0);

    // The pre-existing CPU statistics are unchanged.
    CHECK(stats.processingMeanMs == 0.0);
    CHECK(stats.processingMaxMs == 0.0);
    CHECK(stats.processingP95Ms == 0.0);
    CHECK(stats.processingP99Ms == 0.0);
    CHECK(stats.processedFrames == 0);
    CHECK(stats.droppedFrames == 0);

    // Every field survives a copy, which is how stats reach the Qt thread.
    oct::OctSessionStats filled;
    filled.backgroundMeanMs = 0.35;
    filled.spectralPreprocessingMeanMs = 0.18;
    filled.fftMeanMs = 0.61;
    filled.imageFormationMeanMs = 0.33;
    filled.gpuPipelineMeanMs = 1.47;
    filled.previewConversionMeanMs = 0.09;

    const oct::OctSessionStats copy = filled;
    CHECK(copy.backgroundMeanMs == 0.35);
    CHECK(copy.spectralPreprocessingMeanMs == 0.18);
    CHECK(copy.fftMeanMs == 0.61);
    CHECK(copy.imageFormationMeanMs == 0.33);
    CHECK(copy.gpuPipelineMeanMs == 1.47);
    CHECK(copy.previewConversionMeanMs == 0.09);
}

void testPercentiles() {
    // 1..1000 ascending: nearest rank puts p95 at 950 and p99 at 990.
    std::vector<double> samples;
    for (int i = 1; i <= 1000; i++) {
        samples.push_back(static_cast<double>(i));
    }
    CHECK(oct::percentileMs(samples, 0.95) == 950.0);
    CHECK(oct::percentileMs(samples, 0.99) == 990.0);
    CHECK(oct::percentileMs(samples, 1.0) == 1000.0);

    // A single sample is its own percentile.
    const std::vector<double> one{4.2};
    CHECK(oct::percentileMs(one, 0.95) == 4.2);
    CHECK(oct::percentileMs(one, 0.99) == 4.2);

    // Small counts round up to the last sample rather than indexing past it.
    std::vector<double> ten;
    for (int i = 1; i <= 10; i++) {
        ten.push_back(static_cast<double>(i));
    }
    CHECK(oct::percentileMs(ten, 0.95) == 10.0);
    CHECK(oct::percentileMs(ten, 0.99) == 10.0);
    CHECK(oct::percentileMs(ten, 0.5) == 5.0);

    // An empty interval reports zero instead of reading out of bounds.
    const std::vector<double> empty;
    CHECK(oct::percentileMs(empty, 0.95) == 0.0);
    CHECK(oct::percentileMs(empty, 0.0) == 0.0);

    // A zero fraction still lands on a real sample.
    CHECK(oct::percentileMs(ten, 0.0) == 1.0);
}

} // namespace

int main() {
    testTestedConfigurationAccepted();
    testCalibrationPathRequired();
    testDispersionMustBeFinite();
    testGalvoEnvelopeEnforced();
    testScanGeometryEnforced();
    testAcquisitionGeometryEnforced();
    testVolumeConfiguration();
    testCaptureConfiguration();
    testBScanDeadline();
    testVolumeIntervalSchedule();
    testLeadInConfiguration();
    testScanOffsetConfiguration();
    testActiveViewAndCaptureOffset();
    testPendingDispersionRequest();
    testInitialDispersionComesFromConfig();
    testDerivedProcessingMetrics();
    testDerivedMetricsHandleZero();
    testStageTimingDefaults();
    testPercentiles();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all session configuration checks passed\n");
    return 0;
}
