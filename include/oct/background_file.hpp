#pragma once

#include "oct/background_subtraction.hpp"
#include "oct/processing_error.hpp"

#include <cstddef>
#include <filesystem>

namespace oct {

// Reads a background spectrum from a trusted UTF-8 text file.
//
// Expected layout (the same simple shape as the calibration file):
//   - one numeric background value per line
//   - exactly `expectedCount` values (spectralSamples)
//   - no header, no quoting, a single column
//
// The values are the mean detector reading per camera pixel with no sample
// signal, in pixel order. The file is treated as trusted, so the parser is
// deliberately minimal.
//
// Throws ProcessingError when the file cannot be opened, a value cannot be
// read as a number, the file does not hold exactly `expectedCount` values,
// or a value is not finite (rejected by BackgroundSpectrum).
BackgroundSpectrum readBackgroundFile(const std::filesystem::path& path, std::size_t expectedCount);

} // namespace oct
