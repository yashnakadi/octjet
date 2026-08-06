#pragma once

#include "oct/processing_error.hpp"

#include <cstddef>
#include <filesystem>

namespace oct {

// Writes a formed B-scan as raw IEEE-754 float32 values.
//
// The file is headerless: exactly `count * sizeof(float)` bytes are written
// in the buffer's existing order, which is image[aLine * depthBins + depth].
// Nothing about display orientation is assumed or recorded, so the
// dimensions (aLines and depthBins) must be known separately to interpret
// the file.
//
// Throws ProcessingError when the pointer is null, the file cannot be
// created, or the write is incomplete.
void writeFloatImage(const std::filesystem::path& path, const float* data, std::size_t count);

} // namespace oct
