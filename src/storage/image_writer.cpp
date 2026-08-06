#include "oct/image_writer.hpp"

#include <fstream>
#include <string>

namespace oct {

void writeFloatImage(const std::filesystem::path& path, const float* data, std::size_t count) {
    if (data == nullptr) {
        throw ProcessingError("image data must not be null");
    }
    if (count == 0) {
        throw ProcessingError("image must contain at least one value");
    }

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw ProcessingError("cannot create output image file: " + path.string());
    }

    const std::size_t byteCount = count * sizeof(float);
    output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(byteCount));
    if (!output) {
        throw ProcessingError("failed to write output image file: " + path.string());
    }

    // Flush explicitly so a full-disk or I/O failure is reported here rather
    // than being swallowed by the destructor.
    output.flush();
    if (!output) {
        throw ProcessingError("failed to flush output image file: " + path.string());
    }
}

} // namespace oct
