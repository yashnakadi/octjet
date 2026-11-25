#pragma once

// The OCT Web wire protocol: the JSON the browser sends, and the JSON the
// server publishes.

#include "oct/en_face.hpp"
#include "oct/oct_session.hpp"
#include "oct/processing_error.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace oct {

class JsonValue {
public:
    enum class Type { Null, Boolean, Number, String, Array, Object };

private:
    Type type_;
    bool boolean_;
    double number_;
    std::string string_;
    std::vector<JsonValue> array_;
    std::vector<std::pair<std::string, JsonValue>> members_;

public:
    JsonValue() : type_(Type::Null), boolean_(false), number_(0.0) {}

    static JsonValue makeNull();
    static JsonValue makeBoolean(bool value);
    static JsonValue makeNumber(double value);
    static JsonValue makeString(std::string value);
    static JsonValue makeArray(std::vector<JsonValue> values);
    static JsonValue makeObject(std::vector<std::pair<std::string, JsonValue>> members);

    Type type() const noexcept { return type_; }
    bool isNull() const noexcept { return type_ == Type::Null; }
    bool isBoolean() const noexcept { return type_ == Type::Boolean; }
    bool isNumber() const noexcept { return type_ == Type::Number; }
    bool isString() const noexcept { return type_ == Type::String; }
    bool isArray() const noexcept { return type_ == Type::Array; }
    bool isObject() const noexcept { return type_ == Type::Object; }

    bool boolean() const;
    double number() const;
    const std::string& string() const;
    const std::vector<JsonValue>& array() const;

    const JsonValue* find(const std::string& key) const;

    std::size_t memberCount() const;
};

// Throws ProcessingError, naming the offset, for anything that is not one
// complete JSON value. Non-finite numbers (`1e999`) are refused here, as are
// duplicate object keys, raw control characters in strings, trailing content,
// and nesting beyond kJsonMaxDepth.
constexpr int kJsonMaxDepth = 32;
JsonValue parseJson(const std::string& text);

// Escapes a string for embedding in a published message.
std::string jsonEscaped(const std::string& text);

// A number for a published message. Non-finite values become `null` rather
// than invalid JSON; stats are finite by construction, so this is a guard
// against a future field, not an expected case.
std::string jsonNumber(double value, int decimals = 6);

// Estimate asks for the volume-interval schedule of the form's current
// configuration, so the browser displays the engine's own calculation.
// EnFace changes the live en face view of the running session:
//   {"command":"enFace","enabled":true,"excludedDepthSamples":30}
enum class WebCommandType { Start, Stop, Save, Estimate, EnFace };

struct WebCommand {
    WebCommandType type = WebCommandType::Stop;
    // Filled for Start (already validated) and for Estimate (converted only).
    OctSessionConfig config;
    // Estimate only: why the configuration could not be converted, for the
    // estimate reply rather than an error message.
    std::string configError;
    // EnFace only. The excluded depth is checked against the running
    // session's depth by OctSession::requestEnFace().
    bool enFaceEnabled = false;
    std::size_t enFaceExcludedDepthSamples = 0;
};

// The A-line rate travels in kHz, as its field is labelled, and is stored in
// Hz exactly as the desktop frontend stores it.
constexpr double kWebALineRateHzPerKHz = 1000.0;

// One text message from the browser. Throws ProcessingError whose message is
// meant to be shown in the browser; nothing is created and no hardware is
// touched on the way to a throw.
// A start command's configuration is converted field by field and then put
// through validateOctSessionConfig(), so the web and desktop frontends refuse
// exactly the same configurations.
WebCommand parseWebCommand(const std::string& message);

// The `config` object of a start command, field by field. Every listed field
// is required and strictly typed: a missing field, a field of the wrong JSON
// type, a non-finite number, a negative or fractional count, or a
// non-positive rate is refused rather than defaulted. Members that are not
// part of the configuration are ignored.
// This conversion does not apply the galvo envelope or geometry rules;
// validateOctSessionConfig() owns those, and parseWebCommand() calls it.
OctSessionConfig webSessionConfigFromJson(const JsonValue& config);

enum class OctWebAppState { Idle, Starting, Running, Stopping, Error };

const char* octWebAppStateName(OctWebAppState state);

// Configuration is editable only when no run owns the hardware.
bool webConfigurationEditable(OctWebAppState state);

// Empty when the command is acceptable in this state, otherwise the error to
// show. A rejected command must not create or modify a session.
std::string webCommandRejection(WebCommandType type, OctWebAppState state);

// Empty when a Save request is usable, otherwise the error to show: a run
// started with volumesToSave == 0 has no capture memory reserved, so there is
// nothing for requestSave() to arm.
std::string webSaveRejection(const OctSessionConfig& config);

std::string webStateMessage(OctWebAppState state);

// The server's own defaults and limits, so the browser form is initialized
// from the engine rather than from a second copy of the defaults in JavaScript.
std::string webConfigMessage(const OctSessionConfig& config, OctWebAppState state);

std::string webStatsMessage(const OctSessionStats& stats, OctWebAppState state);

std::string webCaptureEstimateMessage(const WebCommand& command);

// Binary en face packet. Byte 0..3 are zero, which a B-scan preview packet
// can never start with (its first field is a non-zero width), so the two
// share the socket unambiguously and an older page simply ignores it:
//   bytes  0..3    0                       uint32 little-endian (marker)
//   bytes  4..7    kWebEnFacePacketKind    uint32 little-endian
//   bytes  8..11   width   (active A-lines) uint32 little-endian
//   bytes 12..15   height  (Y steps)        uint32 little-endian
//   bytes 16..19   bytesPerLine             uint32 little-endian
//   bytes 20..27   sequence                 uint64 little-endian
//   bytes 28..31   excluded depth samples   uint32 little-endian
//   bytes 32..     grayscale pixels, height rows of bytesPerLine bytes
// Empty when the frame cannot be represented.
constexpr std::uint32_t kWebEnFacePacketKind = 1;
constexpr std::size_t kWebEnFaceHeaderBytes = 32;
std::vector<std::uint8_t> webEnFacePacket(const OctEnFaceFrame& frame);

std::string webErrorMessage(const std::string& text);

std::string webLogMessage(OctLogLevel level, const std::string& text);

} // namespace oct
