#pragma once

#include "oct/raw_frame.hpp"

#include <cstdint>
#include <filesystem>

namespace oct {

// Loads one headerless raw frame of uint16_t samples from a file, laid out
// as raw[aLine * spectralSamples + k]. The file size must match the frame
// dimensions exactly.
class FileFrameSource {
private:
    std::filesystem::path path_;
    FrameDimensions dims_;
    std::size_t expectedBytes_ = 0;
    
public:
    // Throws FrameError when the dimensions are invalid.
    FileFrameSource(std::filesystem::path path, FrameDimensions dims);

    // Validates the file and loads the frame. Throws FrameError when the
    // file is missing, empty, truncated, or larger than expected.
    RawFrame readFrame() const;

    const std::filesystem::path& path() const noexcept { return path_; }
    const FrameDimensions& dimensions() const noexcept { return dims_; }
    std::size_t expectedByteCount() const noexcept { return expectedBytes_; }

    // Actual on-disk size; throws FrameError when the file is inaccessible.
    std::uintmax_t fileSizeBytes() const;
};

} // namespace oct
