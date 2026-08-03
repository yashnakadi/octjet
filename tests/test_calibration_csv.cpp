#include "oct/calibration_csv.hpp"
#include "oct/k_linearization.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef OCT_CALIBRATION_DIR
#error "OCT_CALIBRATION_DIR must be defined by the build"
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

// The calibration shipped in calibration/: one phase value per line.
const char* const kCalibrationFile = "human_eye.csv";
constexpr std::size_t kSpectralSamples = 2048;

fs::path calibrationPath() {
    return fs::path(OCT_CALIBRATION_DIR) / kCalibrationFile;
}

void testLoadsCalibrationCsv() {
    const fs::path file = calibrationPath();
    if (!fs::exists(file)) {
        std::printf("FAIL %s:%d: missing calibration file %s\n",
                    __FILE__, __LINE__, file.string().c_str());
        ++g_failures;
        return;
    }

    const std::vector<double> phase = oct::readCalibrationCsv(file, kSpectralSamples);
    CHECK(phase.size() == kSpectralSamples);

    bool allFinite = true;
    for (const double value : phase) {
        if (!std::isfinite(value)) {
            allFinite = false;
        }
    }
    CHECK(allFinite);

    // Measured interferometric phase starts near pi/2 and rises overall.
    CHECK(std::fabs(phase[0] - 1.570796326794897) < 1e-9);
    CHECK(phase[kSpectralSamples - 1] > phase[0]);
}

void testWrongValueCount() {
    const fs::path file = calibrationPath();
    CHECK_THROWS(oct::readCalibrationCsv(file, kSpectralSamples - 1), "wrong value count");
    CHECK_THROWS(oct::readCalibrationCsv(file, kSpectralSamples + 1), "wrong value count");
}

void testMissingFile(const fs::path& dir) {
    CHECK_THROWS(oct::readCalibrationCsv(dir / "no_such_file.csv", 4), "cannot open");
}

void testInvalidValue(const fs::path& dir) {
    const fs::path file = dir / "invalid_value.csv";
    std::ofstream out(file, std::ios::trunc);
    out << "1.0\n2.0\nnot_a_number\n4.0\n";
    out.close();

    CHECK_THROWS(oct::readCalibrationCsv(file, 4), "invalid value");
}

void testBuildsInterpolationMap() {
    const fs::path file = calibrationPath();
    if (!fs::exists(file)) {
        return; // already reported by testLoadsCalibrationCsv
    }

    const std::vector<double> phase = oct::readCalibrationCsv(file, kSpectralSamples);
    const oct::InterpolationMap map = oct::buildInterpolationMap(phase);
    CHECK(map.size() == kSpectralSamples);

    // Every entry must leave a right neighbour inside the spectrum and carry
    // a weight in [0, 1].
    for (std::size_t k = 0; k < map.size(); k++) {
        const std::size_t left = map.leftIndex(k);
        const float weight = map.weight(k);
        if (left + 1 >= map.size()) {
            std::printf("FAIL %s:%d: leftIndex %zu at k=%zu leaves no right neighbour\n",
                        __FILE__, __LINE__, left, k);
            ++g_failures;
            return;
        }
        if (!std::isfinite(weight) || weight < 0.0f || weight > 1.0f) {
            std::printf("FAIL %s:%d: weight %f at k=%zu out of range\n",
                        __FILE__, __LINE__, static_cast<double>(weight), k);
            ++g_failures;
            return;
        }
    }
}

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "oct-engine-calibration-tests";
    fs::remove_all(dir);
    fs::create_directories(dir);

    testLoadsCalibrationCsv();
    testWrongValueCount();
    testMissingFile(dir);
    testInvalidValue(dir);
    testBuildsInterpolationMap();

    fs::remove_all(dir);

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all calibration CSV checks passed\n");
    return 0;
}
