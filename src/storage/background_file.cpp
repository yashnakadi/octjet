#include "oct/background_file.hpp"

#include <fstream>
#include <string>
#include <vector>

namespace oct {

BackgroundSpectrum readBackgroundFile(const std::filesystem::path& path, std::size_t expectedCount) {
    std::ifstream input(path);
    if (!input) {
        throw ProcessingError("cannot open background file: " + path.string());
    }

    std::vector<float> values;
    float value = 0.0f;

    while (input >> value) {
        values.push_back(value);
    }

    // Reading stops either at end of file or at text that is not a number.
    if (!input.eof()) {
        throw ProcessingError("background file contains an invalid value after " +
                              std::to_string(values.size()) + " values: " + path.string());
    }

    if (values.size() != expectedCount) {
        throw ProcessingError("background file has the wrong value count: expected " +
                              std::to_string(expectedCount) + ", found " +
                              std::to_string(values.size()) + " in " + path.string());
    }

    // BackgroundSpectrum rejects empty and non-finite data.
    return BackgroundSpectrum(std::move(values));
}

} // namespace oct
