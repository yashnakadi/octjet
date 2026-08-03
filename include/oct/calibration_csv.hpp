#pragma once

#include "oct/processing_error.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace oct {

// Reads calibration data from the trusted CSV file stored in calibration/.
//
// Expected layout:
//   - UTF-8 text
//   - one numeric value per line
//   - exactly `expectedCount` values (2048 for the current calibration)
//
// The values are measured interferometric phase versus camera pixel.
//
// Throws ProcessingError when the file cannot be opened, a value cannot be
// read as a number, or the file does not hold exactly `expectedCount` values.
std::vector<double> readCalibrationCsv(const std::filesystem::path& path, std::size_t expectedCount);

} // namespace oct
