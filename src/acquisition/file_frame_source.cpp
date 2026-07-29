#include "oct/file_frame_source.hpp"

#include <fstream>
#include <system_error>

namespace oct {

namespace fs = std::filesystem;

FileFrameSource::FileFrameSource(fs::path path, FrameDimensions dims)
    : path_(std::move(path)), 
    dims_(dims), 
    expectedBytes_(dims.byteCount()) {}

std::uintmax_t FileFrameSource::fileSizeBytes() const {
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(path_, ec);
    if (ec) {
        throw FrameError("frame file not found or inaccessible: " + path_.string() +
                         " (" + ec.message() + ")");
    }
    return size;
}

RawFrame FileFrameSource::readFrame() const {
    std::error_code ec;
    if (!fs::exists(path_, ec) || ec) {
        throw FrameError("frame file not found: " + path_.string());
    }
    if (fs::is_directory(path_, ec)) {
        throw FrameError("frame path is a directory, not a file: " + path_.string());
    }

    const std::uintmax_t actualBytes = fileSizeBytes();
    if (actualBytes == 0) {
        throw FrameError("frame file is empty: " + path_.string());
    }
    if (actualBytes < expectedBytes_) {
        throw FrameError("frame file is truncated: " + path_.string() + " (expected " +
                         std::to_string(expectedBytes_) + " bytes, got " +
                         std::to_string(actualBytes) + ")");
    }
    if (actualBytes > expectedBytes_) {
        throw FrameError("frame file is larger than expected: " + path_.string() +
                         " (expected " + std::to_string(expectedBytes_) + " bytes, got " +
                         std::to_string(actualBytes) + ")");
    }

    std::ifstream in(path_, std::ios::binary);
    if (!in) {
        throw FrameError("cannot open frame file: " + path_.string());
    }

    // Headerless uint16_t samples read in native byte order; all target
    // platforms (Jetson AGX Orin, x86-64, Apple Silicon) are little-endian.
    std::vector<std::uint16_t> samples(dims_.sampleCount());
    in.read(reinterpret_cast<char*>(samples.data()),
            static_cast<std::streamsize>(expectedBytes_));
    if (!in || static_cast<std::size_t>(in.gcount()) != expectedBytes_) {
        throw FrameError("failed to read frame file: " + path_.string());
    }

    return RawFrame(dims_, std::move(samples));
}

} // namespace oct
