#include "oct/windows_hardware_config.hpp"

#include "oct/processing_error.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>

namespace oct {

namespace {

const char* const kKeys[] = {
    "sapera.server",
    "sapera.resource_index",
    "sapera.camera_file",
    "sapera.buffer_count",
    "sapera.frame_timeout_ms",
    "daqmx.ao_x_channel",
    "daqmx.ao_y_channel",
    "daqmx.ao_min_volts",
    "daqmx.ao_max_volts",
    "daqmx.sample_clock_source",
    "daqmx.start_trigger_source",
    "daqmx.counter_channel",
    "daqmx.counter_source",
    "daqmx.counter_initial_delay_ticks",
};

bool isKnownKey(const std::string& key) {
    for (const char* known : kKeys) {
        if (key == known) {
            return true;
        }
    }
    return false;
}

std::string trim(const std::string& text) {
    const char* const whitespace = " \t\r\n";
    const std::size_t first = text.find_first_not_of(whitespace);
    if (first == std::string::npos) {
        return std::string();
    }
    const std::size_t last = text.find_last_not_of(whitespace);
    return text.substr(first, last - first + 1);
}

class Settings {
private:
    std::string origin_;
    std::map<std::string, std::pair<std::string, std::size_t>> values_;

    [[noreturn]] void fail(const std::string& key, const std::string& reason) const {
        const auto found = values_.find(key);
        const std::string where = (found == values_.end())
            ? origin_
            : origin_ + ":" + std::to_string(found->second.second);
        throw ProcessingError(where + ": " + key + " " + reason);
    }

public:
    explicit Settings(std::string origin) : origin_(std::move(origin)) {}

    void add(const std::string& key, const std::string& value, std::size_t line) {
        if (!isKnownKey(key)) {
            throw ProcessingError(origin_ + ":" + std::to_string(line) + ": unknown setting '" + key + "'");
        }
        const auto existing = values_.find(key);
        if (existing != values_.end()) {
            throw ProcessingError(origin_ + ":" + std::to_string(line) + ": " + key +
                " is set again (first set on line " + std::to_string(existing->second.second) + ")");
        }
        if (value.empty()) {
            throw ProcessingError(origin_ + ":" + std::to_string(line) + ": " + key + " has no value");
        }
        values_[key] = std::make_pair(value, line);
    }

    void requireAll() const {
        std::string missing;
        for (const char* key : kKeys) {
            if (values_.find(key) == values_.end()) {
                missing += missing.empty() ? key : std::string(", ") + key;
            }
        }
        if (!missing.empty()) {
            throw ProcessingError(origin_ + ": missing required setting(s): " + missing);
        }
    }

    const std::string& text(const std::string& key) const {
        return values_.at(key).first;
    }

    // Digits only: no sign, no spaces, no fraction, no exponent.
    unsigned long long unsignedInteger(const std::string& key, unsigned long long maximum) const {
        const std::string& value = text(key);
        unsigned long long result = 0;
        for (const char c : value) {
            if (c < '0' || c > '9') {
                fail(key, "must be a non-negative whole number, got '" + value + "'");
            }
            const unsigned long long digit = static_cast<unsigned long long>(c - '0');
            if (result > (maximum - digit) / 10) {
                fail(key, "is larger than " + std::to_string(maximum) + ": '" + value + "'");
            }
            result = result * 10 + digit;
        }
        return result;
    }

    double number(const std::string& key) const {
        const std::string& value = text(key);
        const char* const begin = value.c_str();
        char* end = nullptr;
        errno = 0;
        const double result = std::strtod(begin, &end);
        if (end == begin || *end != '\0' || errno == ERANGE || !std::isfinite(result)) {
            fail(key, "must be a finite number, got '" + value + "'");
        }
        // strtod also accepts "nan", "inf", and hexadecimal; only plain
        // decimal notation is allowed here.
        for (const char c : value) {
            const bool allowed = (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' ||
                c == 'e' || c == 'E';
            if (!allowed) {
                fail(key, "must be a plain decimal number, got '" + value + "'");
            }
        }
        return result;
    }
};

} // namespace

WindowsHardwareConfig parseWindowsHardwareConfig(const std::string& text, const std::string& origin) {
    Settings settings(origin);

    std::istringstream stream(text);
    std::string line;
    std::size_t lineNumber = 0;

    while (std::getline(stream, line)) {
        lineNumber++;

        // A UTF-8 byte-order mark, which Windows editors may add.
        if (lineNumber == 1 && line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB && static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }

        const std::string content = trim(line);
        if (content.empty() || content[0] == '#') {
            continue;
        }

        const std::size_t equals = content.find('=');
        if (equals == std::string::npos) {
            throw ProcessingError(origin + ":" + std::to_string(lineNumber) +
                ": expected 'key = value', got '" + content + "'");
        }

        settings.add(trim(content.substr(0, equals)), trim(content.substr(equals + 1)), lineNumber);
    }

    settings.requireAll();

    WindowsHardwareConfig config;

    config.sapera.serverName = settings.text("sapera.server");
    config.sapera.resourceIndex = static_cast<int>(settings.unsignedInteger("sapera.resource_index",
        static_cast<unsigned long long>(std::numeric_limits<int>::max())));
    config.sapera.cameraFile = settings.text("sapera.camera_file");
    config.sapera.bufferCount = static_cast<std::size_t>(settings.unsignedInteger("sapera.buffer_count",
        static_cast<unsigned long long>(kSaperaMaximumBufferCount)));
    config.sapera.frameTimeoutMs = static_cast<std::uint32_t>(settings.unsignedInteger(
        "sapera.frame_timeout_ms", std::numeric_limits<std::uint32_t>::max()));

    config.daqmx.aoXChannel = settings.text("daqmx.ao_x_channel");
    config.daqmx.aoYChannel = settings.text("daqmx.ao_y_channel");
    config.daqmx.aoMinVolts = settings.number("daqmx.ao_min_volts");
    config.daqmx.aoMaxVolts = settings.number("daqmx.ao_max_volts");
    config.daqmx.sampleClockSource = settings.text("daqmx.sample_clock_source");
    config.daqmx.startTriggerSource = settings.text("daqmx.start_trigger_source");
    config.daqmx.counterChannel = settings.text("daqmx.counter_channel");
    config.daqmx.counterSource = settings.text("daqmx.counter_source");
    config.daqmx.counterInitialDelayTicks = static_cast<std::uint32_t>(settings.unsignedInteger(
        "daqmx.counter_initial_delay_ticks",
        static_cast<unsigned long long>(std::numeric_limits<std::int32_t>::max())));

    try {
        validateSaperaSourceConfig(config.sapera);
        validateNiDaqmxScanConfig(config.daqmx);
    } catch (const ProcessingError& e) {
        throw ProcessingError(origin + ": " + e.what());
    }

    return config;
}

WindowsHardwareConfig loadWindowsHardwareConfig(const std::string& path) {
    if (path.empty()) {
        throw ProcessingError("no Windows hardware configuration file was given");
    }

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw ProcessingError("cannot open the Windows hardware configuration file: " + path);
    }

    std::ostringstream contents;
    contents << file.rdbuf();
    if (file.bad()) {
        throw ProcessingError("cannot read the Windows hardware configuration file: " + path);
    }

    return parseWindowsHardwareConfig(contents.str(), path);
}

} // namespace oct
