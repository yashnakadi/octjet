#include "oct/calibration_csv.hpp"

#include <fstream>
#include <string>

namespace oct {

std::vector<double> readCalibrationCsv(const std::filesystem::path& path, std::size_t expectedCount) {
    std::ifstream input(path);
    if (!input) {
        throw ProcessingError("cannot open calibration file: " + path.string());
    }

    std::vector<double> values;
    double value = 0.0;

    while (input >> value) {
        values.push_back(value);
    }

    // Reading stops either at end of file or at text that is not a number.
    if (!input.eof()) {
        throw ProcessingError("calibration file contains an invalid value after " + std::to_string(values.size()) + " values: " + path.string());
    }

    if (values.size() != expectedCount) {
        throw ProcessingError("calibration file has the wrong value count: expected " +
                              std::to_string(expectedCount) + ", found " +
                              std::to_string(values.size()) + " in " + path.string());
    }

    return values;
}

} // namespace oct
