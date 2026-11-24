#include "oct/raw_capture_writer.hpp"

#include <cstdio>
#include <fstream>
#include <limits>
#include <system_error>

namespace oct {

namespace {

// Enough collisions to mean something is wrong rather than merely busy.
constexpr int kMaximumSuffix = 1000;

std::string formatUtc(std::time_t when, const char* format) {
    std::tm parts{};
#if defined(_WIN32)
    gmtime_s(&parts, &when);
#else
    gmtime_r(&when, &parts);
#endif

    char text[64];
    const std::size_t written = std::strftime(text, sizeof(text), format, &parts);
    if (written == 0) {
        throw ProcessingError("could not format the capture timestamp");
    }

    return std::string(text, written);
}

std::string jsonString(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');

    for (std::size_t i = 0; i < value.size(); i++) {
        const char c = value[i];
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char escape[8];
                std::snprintf(escape, sizeof(escape), "\\u%04x", static_cast<unsigned int>(c));
                out += escape;
            } else {
                out.push_back(c);
            }
            break;
        }
    }

    out.push_back('"');
    return out;
}

std::string jsonNumber(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.10g", value);
    return std::string(text);
}

} // namespace

std::string makeCaptureBasename(std::time_t when) {
    return "oct_capture_" + formatUtc(when, "%Y%m%d_%H%M%S");
}

std::string formatTimestampUtc(std::time_t when) {
    return formatUtc(when, "%Y-%m-%dT%H:%M:%SZ");
}

std::filesystem::path reserveCapturePath(const std::filesystem::path& directory,
    const std::string& basename) {
    for (int suffix = 0; suffix < kMaximumSuffix; suffix++) {
        std::string candidate = basename;
        if (suffix != 0) {
            candidate += "_" + std::to_string(suffix);
        }

        const std::filesystem::path stem = directory / candidate;

        std::error_code rawError;
        std::error_code jsonError;
        const bool rawExists = std::filesystem::exists(
            std::filesystem::path(stem).concat(".raw"), rawError);
        const bool jsonExists = std::filesystem::exists(
            std::filesystem::path(stem).concat(".json"), jsonError);

        if (rawError || jsonError) {
            throw ProcessingError("could not inspect the output directory " + directory.string());
        }

        if (!rawExists && !jsonExists) {
            return stem;
        }
    }

    throw ProcessingError("could not find an unused capture name in " + directory.string());
}

void writeRawCapture(const std::filesystem::path& path, const std::uint16_t* data, std::size_t count) {
    if (data == nullptr) {
        throw ProcessingError("raw capture data must not be null");
    }

    if (count == 0) {
        throw ProcessingError("refusing to write an empty raw capture");
    }

    if (count > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        throw ProcessingError("raw capture byte count overflows");
    }

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw ProcessingError("could not create the raw capture file " + path.string());
    }

    file.write(reinterpret_cast<const char*>(data),
        static_cast<std::streamsize>(count * sizeof(std::uint16_t)));
    file.close();

    if (!file) {
        throw ProcessingError("could not write the raw capture file " + path.string());
    }
}

std::string buildCaptureMetadataJson(const RawCaptureMetadata& metadata) {
    std::string json;
    json += "{\n";
    json += "  \"format\": \"oct-engine-raw-capture\",\n";
    json += "  \"format_version\": 1,\n";
    json += "  \"timestamp\": " + jsonString(metadata.timestampUtc) + ",\n";
    json += "  \"raw_filename\": " + jsonString(metadata.rawFilename) + ",\n";

    json += "  \"volumes\": " + std::to_string(metadata.volumes) + ",\n";
    json += "  \"y_steps_per_volume\": " + std::to_string(metadata.yStepsPerVolume) + ",\n";
    json += "  \"b_scans_per_y_step\": " + std::to_string(metadata.bScansPerYStep) + ",\n";
    json += "  \"b_scans_per_volume\": " + std::to_string(metadata.bScansPerVolume) + ",\n";
    json += "  \"total_b_scans\": " + std::to_string(metadata.totalBScans) + ",\n";

    json += "  \"spectral_samples_per_a_line\": " +
        std::to_string(metadata.spectralSamplesPerALine) + ",\n";
    json += "  \"active_a_lines_per_b_scan\": " +
        std::to_string(metadata.activeALinesPerBScan) + ",\n";
    json += "  \"lead_in_samples\": " + std::to_string(metadata.leadInALines) + ",\n";
    json += "  \"flyback_a_lines\": " + std::to_string(metadata.flybackALines) + ",\n";
    json += "  \"physical_a_lines_per_camera_frame\": " +
        std::to_string(metadata.physicalALinesPerCameraFrame) + ",\n";
    json += "  \"saved_lead_in\": false,\n";
    json += "  \"saved_flyback\": false,\n";

    json += "  \"raw_storage_type\": \"uint16\",\n";
    json += "  \"camera_bit_depth\": " + std::to_string(metadata.cameraBitDepth) + ",\n";

    json += "  \"camera_a_line_rate_hz\": ";
    json += (metadata.cameraALineRateHz >= 0.0) ? jsonNumber(metadata.cameraALineRateHz) : "null";
    json += ",\n";

    json += "  \"x_min_volts\": " + jsonNumber(metadata.xMinVolts) + ",\n";
    json += "  \"x_max_volts\": " + jsonNumber(metadata.xMaxVolts) + ",\n";
    json += "  \"y_amplitude_volts\": " + jsonNumber(metadata.yAmplitudeVolts) + ",\n";
    json += "  \"x_offset_volts\": " + jsonNumber(metadata.xOffsetVolts) + ",\n";
    json += "  \"y_offset_volts\": " + jsonNumber(metadata.yOffsetVolts) + ",\n";

    json += "  \"dispersion_c2\": " + jsonNumber(metadata.dispersionC2) + ",\n";
    json += "  \"dispersion_c3\": " + jsonNumber(metadata.dispersionC3) + ",\n";

    json += "  \"calibration_path\": " + jsonString(metadata.calibrationPath) + ",\n";
    json += "  \"engine_name\": " + jsonString(metadata.engineName) + ",\n";
    json += "  \"engine_version\": " + jsonString(metadata.engineVersion) + ",\n";

    json += "  \"first_frame_id\": ";
    json += metadata.firstFrameIdValid ? std::to_string(metadata.firstFrameId) : "null";
    json += ",\n";

    // The volume interval. Durations use the declared (Jetson) or programmed
    // (Windows) A-line rate; skipped volumes were scanned but not saved.
    json += "  \"b_scan_duration_s\": " + jsonNumber(metadata.bScanDurationSeconds) + ",\n";
    json += "  \"volume_duration_s\": " + jsonNumber(metadata.volumeDurationSeconds) + ",\n";
    json += "  \"volume_interval_requested_s\": " + jsonNumber(metadata.volumeIntervalRequestedSeconds) + ",\n";
    json += "  \"volume_interval_actual_s\": " + jsonNumber(metadata.volumeIntervalActualSeconds) + ",\n";
    json += "  \"skipped_volumes_per_interval\": " + std::to_string(metadata.skippedVolumesPerInterval) + ",\n";
    json += "  \"estimated_total_duration_s\": " + jsonNumber(metadata.estimatedTotalSeconds) + ",\n";

    // One entry per saved volume. physical_b_scan_index counts every
    // physical B-scan from the first saved one, dropped frames included, so
    // nominal_time_s = physical_b_scan_index * b_scan_duration_s is exact in
    // scan time; host_time_s is the host frame-ready time from the same
    // origin, for comparison.
    json += "  \"volume_starts\": [";
    if (!metadata.volumeStarts.empty()) {
        const CapturedVolumeStart& first = metadata.volumeStarts.front();
        for (std::size_t i = 0; i < metadata.volumeStarts.size(); i++) {
            const CapturedVolumeStart& start = metadata.volumeStarts[i];
            const std::uint64_t offset = start.physicalBScanIndex - first.physicalBScanIndex;
            json += (i == 0) ? "\n" : ",\n";
            json += "    {\"volume\": " + std::to_string(i) +
                ", \"frame_id\": " + std::to_string(start.frameId) +
                ", \"physical_b_scan_index\": " + std::to_string(offset) +
                ", \"nominal_time_s\": " +
                jsonNumber(static_cast<double>(offset) * metadata.bScanDurationSeconds) +
                ", \"host_time_s\": " + jsonNumber(start.hostTimeSeconds - first.hostTimeSeconds) + "}";
        }
        json += "\n  ";
    }
    json += "],\n";

    json += "  \"layout\": \"volume, b_scan, active_a_line, spectral_sample\"\n";
    json += "}\n";

    return json;
}

void writeCaptureMetadata(const std::filesystem::path& path, const RawCaptureMetadata& metadata) {
    const std::string json = buildCaptureMetadataJson(metadata);

    std::ofstream file(path, std::ios::trunc);
    if (!file) {
        throw ProcessingError("could not create the capture metadata file " + path.string());
    }

    file.write(json.data(), static_cast<std::streamsize>(json.size()));
    file.close();

    if (!file) {
        throw ProcessingError("could not write the capture metadata file " + path.string());
    }
}

} // namespace oct
