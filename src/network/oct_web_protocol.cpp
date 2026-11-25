#include "oct/oct_web_protocol.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace oct {

// --- JsonValue -----------------------------------------------------------

JsonValue JsonValue::makeNull() {
    return JsonValue();
}

JsonValue JsonValue::makeBoolean(bool value) {
    JsonValue result;
    result.type_ = Type::Boolean;
    result.boolean_ = value;
    return result;
}

JsonValue JsonValue::makeNumber(double value) {
    JsonValue result;
    result.type_ = Type::Number;
    result.number_ = value;
    return result;
}

JsonValue JsonValue::makeString(std::string value) {
    JsonValue result;
    result.type_ = Type::String;
    result.string_ = std::move(value);
    return result;
}

JsonValue JsonValue::makeArray(std::vector<JsonValue> values) {
    JsonValue result;
    result.type_ = Type::Array;
    result.array_ = std::move(values);
    return result;
}

JsonValue JsonValue::makeObject(std::vector<std::pair<std::string, JsonValue>> members) {
    JsonValue result;
    result.type_ = Type::Object;
    result.members_ = std::move(members);
    return result;
}

bool JsonValue::boolean() const {
    if (type_ != Type::Boolean) {
        throw ProcessingError("the JSON value is not a boolean");
    }
    return boolean_;
}

double JsonValue::number() const {
    if (type_ != Type::Number) {
        throw ProcessingError("the JSON value is not a number");
    }
    return number_;
}

const std::string& JsonValue::string() const {
    if (type_ != Type::String) {
        throw ProcessingError("the JSON value is not a string");
    }
    return string_;
}

const std::vector<JsonValue>& JsonValue::array() const {
    if (type_ != Type::Array) {
        throw ProcessingError("the JSON value is not an array");
    }
    return array_;
}

const JsonValue* JsonValue::find(const std::string& key) const {
    if (type_ != Type::Object) {
        throw ProcessingError("the JSON value is not an object");
    }

    for (const std::pair<std::string, JsonValue>& member : members_) {
        if (member.first == key) {
            return &member.second;
        }
    }

    return nullptr;
}

std::size_t JsonValue::memberCount() const {
    if (type_ != Type::Object) {
        throw ProcessingError("the JSON value is not an object");
    }
    return members_.size();
}

// --- Parsing -------------------------------------------------------------

namespace {

class JsonParser {
private:
    const std::string& text_;
    std::size_t at_;

public:
    explicit JsonParser(const std::string& text) : text_(text), at_(0) {}

    JsonValue parse() {
        skipWhitespace();
        if (atEnd()) {
            fail("the message is empty");
        }

        JsonValue value = parseValue(0);
        skipWhitespace();
        if (!atEnd()) {
            fail("unexpected trailing characters");
        }

        return value;
    }

private:
    [[noreturn]] void fail(const std::string& what) const {
        throw ProcessingError("invalid JSON: " + what + " at offset " + std::to_string(at_));
    }

    bool atEnd() const { return at_ >= text_.size(); }

    char peek() const {
        if (atEnd()) {
            // Callers check atEnd() first; this keeps indexing in bounds.
            return '\0';
        }
        return text_[at_];
    }

    void skipWhitespace() {
        while (!atEnd()) {
            const char c = text_[at_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                at_++;
            } else {
                return;
            }
        }
    }

    void expect(char c) {
        if (atEnd() || text_[at_] != c) {
            fail(std::string("expected '") + c + "'");
        }
        at_++;
    }

    bool literal(const char* word) {
        const std::size_t length = std::strlen(word);
        if (text_.compare(at_, length, word) != 0) {
            return false;
        }
        at_ += length;
        return true;
    }

    JsonValue parseValue(int depth) {
        if (depth > kJsonMaxDepth) {
            fail("nesting is too deep");
        }

        if (atEnd()) {
            fail("a value is missing");
        }

        switch (peek()) {
        case '{':
            return parseObject(depth);
        case '[':
            return parseArray(depth);
        case '"':
            return JsonValue::makeString(parseString());
        case 't':
            if (literal("true")) {
                return JsonValue::makeBoolean(true);
            }
            fail("expected 'true'");
        case 'f':
            if (literal("false")) {
                return JsonValue::makeBoolean(false);
            }
            fail("expected 'false'");
        case 'n':
            if (literal("null")) {
                return JsonValue::makeNull();
            }
            fail("expected 'null'");
        default:
            return parseNumber();
        }
    }

    JsonValue parseObject(int depth) {
        expect('{');
        std::vector<std::pair<std::string, JsonValue>> members;

        skipWhitespace();
        if (peek() == '}') {
            at_++;
            return JsonValue::makeObject(std::move(members));
        }

        for (;;) {
            skipWhitespace();
            if (peek() != '"') {
                fail("expected a member name");
            }

            const std::size_t keyOffset = at_;
            std::string key = parseString();

            for (const std::pair<std::string, JsonValue>& member : members) {
                if (member.first == key) {
                    at_ = keyOffset;
                    fail("duplicate member \"" + key + "\"");
                }
            }

            skipWhitespace();
            expect(':');
            skipWhitespace();

            members.emplace_back(std::move(key), parseValue(depth + 1));

            skipWhitespace();
            if (peek() == ',') {
                at_++;
                continue;
            }

            expect('}');
            return JsonValue::makeObject(std::move(members));
        }
    }

    JsonValue parseArray(int depth) {
        expect('[');
        std::vector<JsonValue> values;

        skipWhitespace();
        if (peek() == ']') {
            at_++;
            return JsonValue::makeArray(std::move(values));
        }

        for (;;) {
            skipWhitespace();
            values.push_back(parseValue(depth + 1));

            skipWhitespace();
            if (peek() == ',') {
                at_++;
                continue;
            }

            expect(']');
            return JsonValue::makeArray(std::move(values));
        }
    }

    // Appends one code point as UTF-8.
    void appendUtf8(std::string& out, unsigned long codePoint) {
        if (codePoint < 0x80u) {
            out.push_back(static_cast<char>(codePoint));
        } else if (codePoint < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (codePoint >> 6)));
            out.push_back(static_cast<char>(0x80u | (codePoint & 0x3Fu)));
        } else if (codePoint < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (codePoint >> 12)));
            out.push_back(static_cast<char>(0x80u | ((codePoint >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (codePoint & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (codePoint >> 18)));
            out.push_back(static_cast<char>(0x80u | ((codePoint >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((codePoint >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (codePoint & 0x3Fu)));
        }
    }

    unsigned long parseHex4() {
        if (at_ + 4 > text_.size()) {
            fail("an escape is truncated");
        }

        unsigned long value = 0;
        for (int i = 0; i < 4; i++) {
            const char c = text_[at_++];
            value <<= 4;
            if (c >= '0' && c <= '9') {
                value |= static_cast<unsigned long>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<unsigned long>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<unsigned long>(c - 'A' + 10);
            } else {
                fail("an escape is not hexadecimal");
            }
        }

        return value;
    }

    std::string parseString() {
        expect('"');
        std::string value;

        for (;;) {
            if (atEnd()) {
                fail("a string is unterminated");
            }

            const unsigned char c = static_cast<unsigned char>(text_[at_++]);
            if (c == '"') {
                return value;
            }

            if (c < 0x20u) {
                at_--;
                fail("a string contains a raw control character");
            }

            if (c != '\\') {
                value.push_back(static_cast<char>(c));
                continue;
            }

            if (atEnd()) {
                fail("a string ends in an escape");
            }

            const char escape = text_[at_++];
            switch (escape) {
            case '"':
                value.push_back('"');
                break;
            case '\\':
                value.push_back('\\');
                break;
            case '/':
                value.push_back('/');
                break;
            case 'b':
                value.push_back('\b');
                break;
            case 'f':
                value.push_back('\f');
                break;
            case 'n':
                value.push_back('\n');
                break;
            case 'r':
                value.push_back('\r');
                break;
            case 't':
                value.push_back('\t');
                break;
            case 'u': {
                unsigned long codePoint = parseHex4();
                // A high surrogate must be followed by its low surrogate.
                if (codePoint >= 0xD800u && codePoint <= 0xDBFFu) {
                    if (at_ + 1 >= text_.size() || text_[at_] != '\\' || text_[at_ + 1] != 'u') {
                        fail("a surrogate pair is incomplete");
                    }
                    at_ += 2;
                    const unsigned long low = parseHex4();
                    if (low < 0xDC00u || low > 0xDFFFu) {
                        fail("a surrogate pair is malformed");
                    }
                    codePoint = 0x10000u + ((codePoint - 0xD800u) << 10) + (low - 0xDC00u);
                } else if (codePoint >= 0xDC00u && codePoint <= 0xDFFFu) {
                    fail("a low surrogate has no high surrogate");
                }
                appendUtf8(value, codePoint);
                break;
            }
            default:
                at_--;
                fail("unknown string escape");
            }
        }
    }

    JsonValue parseNumber() {
        const std::size_t start = at_;

        if (peek() == '-') {
            at_++;
        }

        // An integer part is required, and a leading zero cannot be followed
        // by more digits.
        if (atEnd() || peek() < '0' || peek() > '9') {
            fail("a number has no digits");
        }

        if (peek() == '0') {
            at_++;
            if (!atEnd() && peek() >= '0' && peek() <= '9') {
                fail("a number has a leading zero");
            }
        } else {
            while (!atEnd() && peek() >= '0' && peek() <= '9') {
                at_++;
            }
        }

        if (!atEnd() && peek() == '.') {
            at_++;
            if (atEnd() || peek() < '0' || peek() > '9') {
                fail("a number has no digits after the decimal point");
            }
            while (!atEnd() && peek() >= '0' && peek() <= '9') {
                at_++;
            }
        }

        if (!atEnd() && (peek() == 'e' || peek() == 'E')) {
            at_++;
            if (!atEnd() && (peek() == '+' || peek() == '-')) {
                at_++;
            }
            if (atEnd() || peek() < '0' || peek() > '9') {
                fail("a number has no exponent digits");
            }
            while (!atEnd() && peek() >= '0' && peek() <= '9') {
                at_++;
            }
        }

        const std::string digits = text_.substr(start, at_ - start);
        const double value = std::strtod(digits.c_str(), nullptr);

        // 1e999 parses as infinity. Nothing downstream can use it, so it is
        // refused here rather than carried into a configuration field.
        if (!std::isfinite(value)) {
            at_ = start;
            fail("a number is not finite");
        }

        return JsonValue::makeNumber(value);
    }
};

} // namespace

JsonValue parseJson(const std::string& text) {
    return JsonParser(text).parse();
}

std::string jsonEscaped(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 2);

    for (std::size_t i = 0; i < text.size(); i++) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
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
            if (c < 0x20u) {
                char escape[8];
                std::snprintf(escape, sizeof(escape), "\\u%04x", static_cast<unsigned>(c));
                out += escape;
            } else {
                // Bytes at or above 0x20 pass through, so UTF-8 paths survive.
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }

    return out;
}

std::string jsonNumber(double value, int decimals) {
    if (!std::isfinite(value)) {
        return "null";
    }

    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", decimals, value);
    return std::string(text);
}

// --- Command parsing -----------------------------------------------------

namespace {

std::string quoted(const char* key) {
    return std::string("\"") + key + "\"";
}

const JsonValue& requiredMember(const JsonValue& config, const char* key) {
    const JsonValue* const value = config.find(key);
    if (value == nullptr) {
        throw ProcessingError("the configuration is missing " + quoted(key));
    }
    return *value;
}

double requiredNumber(const JsonValue& config, const char* key) {
    const JsonValue& value = requiredMember(config, key);
    if (!value.isNumber()) {
        throw ProcessingError(quoted(key) + " must be a number");
    }

    // parseJson() already refuses a non-finite literal; this also covers a
    // value built in code.
    if (!std::isfinite(value.number())) {
        throw ProcessingError(quoted(key) + " must be finite");
    }

    return value.number();
}

double requiredNonNegativeNumber(const JsonValue& config, const char* key) {
    const double value = requiredNumber(config, key);
    if (value < 0.0) {
        throw ProcessingError(quoted(key) + " must not be negative");
    }
    return value;
}

double requiredPositiveNumber(const JsonValue& config, const char* key) {
    const double value = requiredNumber(config, key);
    if (!(value > 0.0)) {
        throw ProcessingError(quoted(key) + " must be greater than zero");
    }
    return value;
}

// Counts are JSON numbers, so a fractional or negative one is a client bug
// rather than something to round.
std::size_t requiredCount(const JsonValue& config, const char* key) {
    const double value = requiredNumber(config, key);

    if (value < 0.0) {
        throw ProcessingError(quoted(key) + " must not be negative");
    }
    if (std::floor(value) != value) {
        throw ProcessingError(quoted(key) + " must be a whole number");
    }

    // Comfortably inside both size_t and the range where a double still
    // represents every integer exactly. Any real geometry is far below it.
    constexpr double kMaximumCount = 1e15;
    if (value > kMaximumCount) {
        throw ProcessingError(quoted(key) + " is out of range");
    }

    return static_cast<std::size_t>(value);
}

float requiredFloat(const JsonValue& config, const char* key) {
    const double value = requiredNumber(config, key);
    if (std::fabs(value) > static_cast<double>(std::numeric_limits<float>::max())) {
        throw ProcessingError(quoted(key) + " is out of range");
    }
    return static_cast<float>(value);
}

bool requiredBoolean(const JsonValue& config, const char* key) {
    const JsonValue& value = requiredMember(config, key);
    if (!value.isBoolean()) {
        throw ProcessingError(quoted(key) + " must be true or false");
    }
    return value.boolean();
}

std::string requiredString(const JsonValue& config, const char* key) {
    const JsonValue& value = requiredMember(config, key);
    if (!value.isString()) {
        throw ProcessingError(quoted(key) + " must be a string");
    }
    return value.string();
}

} // namespace

OctSessionConfig webSessionConfigFromJson(const JsonValue& config) {
    if (!config.isObject()) {
        throw ProcessingError("\"config\" must be an object");
    }

    OctSessionConfig parsed;

    // Paths are resolved on the machine running the engine, not in the
    // browser.
    parsed.calibrationPath = requiredString(config, "calibrationPath");
    parsed.outputDirectory = requiredString(config, "outputDirectory");

    parsed.spectralSamples = requiredCount(config, "spectralSamples");
    parsed.activeLines = requiredCount(config, "activeLines");
    parsed.leadInSamples = requiredCount(config, "leadInSamples");
    parsed.flybackSamples = requiredCount(config, "flybackSamples");
    parsed.yStepsPerVolume = requiredCount(config, "yStepsPerVolume");
    parsed.bScansPerYStep = requiredCount(config, "bScansPerYStep");
    parsed.volumesToSave = requiredCount(config, "volumesToSave");
    // Seconds; the upper limit is validateOctSessionConfig()'s.
    parsed.volumeIntervalSeconds = requiredNonNegativeNumber(config, "volumeIntervalSeconds");

    // Declared in kHz by the browser, stored in Hz. This describes the rate
    // the camera was configured to externally; it does not program anything.
    parsed.aLineRateHz = requiredPositiveNumber(config, "aLineRateKHz") * kWebALineRateHzPerKHz;
    parsed.previewRateHz = requiredPositiveNumber(config, "previewRateHz");

    parsed.enFaceEnabled = requiredBoolean(config, "enFaceEnabled");
    parsed.enFaceExcludedDepthSamples = requiredCount(config, "enFaceExcludedDepthSamples");

    parsed.c2 = requiredFloat(config, "c2");
    parsed.c3 = requiredFloat(config, "c3");

    parsed.xMinVolts = requiredNumber(config, "xMinVolts");
    parsed.xMaxVolts = requiredNumber(config, "xMaxVolts");
    parsed.xOffsetVolts = requiredNumber(config, "xOffsetVolts");
    parsed.yAmplitudeVolts = requiredNumber(config, "yAmplitudeVolts");
    parsed.yOffsetVolts = requiredNumber(config, "yOffsetVolts");

    return parsed;
}

WebCommand parseWebCommand(const std::string& message) {
    const JsonValue root = parseJson(message);

    if (!root.isObject()) {
        throw ProcessingError("a command must be a JSON object");
    }

    const JsonValue* const command = root.find("command");
    if (command == nullptr) {
        throw ProcessingError("the message has no \"command\"");
    }
    if (!command->isString()) {
        throw ProcessingError("\"command\" must be a string");
    }

    WebCommand parsed;
    const std::string& name = command->string();

    if (name == "stop") {
        parsed.type = WebCommandType::Stop;
        return parsed;
    }

    if (name == "save") {
        parsed.type = WebCommandType::Save;
        return parsed;
    }

    if (name == "estimate") {
        // A form being edited is often incomplete, so a conversion failure
        // is part of the reply, not an error message.
        parsed.type = WebCommandType::Estimate;
        const JsonValue* const estimateConfig = root.find("config");
        if (estimateConfig == nullptr) {
            parsed.configError = "an estimate command needs a \"config\" object";
            return parsed;
        }
        try {
            parsed.config = webSessionConfigFromJson(*estimateConfig);
        } catch (const ProcessingError& e) {
            parsed.configError = e.what();
        }
        return parsed;
    }

    if (name == "enFace") {
        parsed.type = WebCommandType::EnFace;
        const JsonValue* const enabled = root.find("enabled");
        if (enabled == nullptr || !enabled->isBoolean()) {
            throw ProcessingError("an enFace command needs \"enabled\": true or false");
        }
        const JsonValue* const excluded = root.find("excludedDepthSamples");
        if (excluded == nullptr || !excluded->isNumber() || !std::isfinite(excluded->number()) ||
            excluded->number() < 0.0 || std::floor(excluded->number()) != excluded->number() ||
            excluded->number() > 1e15) {
            throw ProcessingError("an enFace command needs \"excludedDepthSamples\": a whole number of "
                                  "depth samples, zero or more");
        }
        parsed.enFaceEnabled = enabled->boolean();
        parsed.enFaceExcludedDepthSamples = static_cast<std::size_t>(excluded->number());
        return parsed;
    }

    if (name != "start") {
        throw ProcessingError("unknown command \"" + jsonEscaped(name) + "\"");
    }

    parsed.type = WebCommandType::Start;

    const JsonValue* const config = root.find("config");
    if (config == nullptr) {
        throw ProcessingError("a start command needs a \"config\" object");
    }

    parsed.config = webSessionConfigFromJson(*config);

    // The same rules the desktop frontend goes through, applied before any
    // session object exists and therefore before any hardware is opened.
    validateOctSessionConfig(parsed.config);

    return parsed;
}

// --- Application state ---------------------------------------------------

const char* octWebAppStateName(OctWebAppState state) {
    switch (state) {
    case OctWebAppState::Idle:
        return "idle";
    case OctWebAppState::Starting:
        return "starting";
    case OctWebAppState::Running:
        return "running";
    case OctWebAppState::Stopping:
        return "stopping";
    case OctWebAppState::Error:
        return "error";
    }

    return "unknown";
}

bool webConfigurationEditable(OctWebAppState state) {
    // Starting, Running, and Stopping all have a session that owns the
    // hardware and was built from one configuration.
    return state == OctWebAppState::Idle || state == OctWebAppState::Error;
}

std::string webCommandRejection(WebCommandType type, OctWebAppState state) {
    switch (type) {
    case WebCommandType::Start:
        if (!webConfigurationEditable(state)) {
            return std::string("a session is already ") + octWebAppStateName(state) +
                "; stop it before starting another";
        }
        return std::string();

    case WebCommandType::Stop:
        if (state != OctWebAppState::Starting && state != OctWebAppState::Running) {
            return "there is no running session to stop";
        }
        return std::string();

    case WebCommandType::Save:
        if (state != OctWebAppState::Running) {
            return "a capture can only be armed while a session is running";
        }
        return std::string();

    case WebCommandType::Estimate:
        // Pure arithmetic; touches no session or hardware.
        return std::string();

    case WebCommandType::EnFace:
        // A live display setting of the running session. Before a run the
        // browser sends it with Start instead.
        if (state != OctWebAppState::Starting && state != OctWebAppState::Running) {
            return "en face can only be changed live while a session is running; "
                   "it is applied with Start otherwise";
        }
        return std::string();
    }

    return "unknown command";
}

std::string webSaveRejection(const OctSessionConfig& config) {
    if (!rawCaptureEnabled(config)) {
        return "this session was started with 0 volumes to save, so there is no "
               "capture to arm. Stop, set the volumes and an output directory, then start again.";
    }

    return std::string();
}

// --- Published messages --------------------------------------------------

namespace {

std::string stringMember(const char* key, const std::string& value) {
    return quoted(key) + ":\"" + jsonEscaped(value) + "\"";
}

std::string countMember(const char* key, std::uint64_t value) {
    return quoted(key) + ":" + std::to_string(value);
}

std::string numberMember(const char* key, double value, int decimals = 6) {
    return quoted(key) + ":" + jsonNumber(value, decimals);
}

std::string boolMember(const char* key, bool value) {
    return quoted(key) + ":" + (value ? "true" : "false");
}

} // namespace

std::string webStateMessage(OctWebAppState state) {
    return "{\"type\":\"state\"," + stringMember("state", octWebAppStateName(state)) + "}";
}

std::string webConfigMessage(const OctSessionConfig& config, OctWebAppState state) {
    std::string json = "{\"type\":\"config\",";
    json += stringMember("state", octWebAppStateName(state)) + ",";
    json += boolMember("editable", webConfigurationEditable(state)) + ",";

    // The keys are exactly the ones a start command carries, so the browser
    // can round-trip this object straight back.
    json += "\"config\":{";
    json += stringMember("calibrationPath", config.calibrationPath) + ",";
    json += countMember("spectralSamples", config.spectralSamples) + ",";
    json += countMember("activeLines", config.activeLines) + ",";
    json += numberMember("aLineRateKHz", config.aLineRateHz / kWebALineRateHzPerKHz, 3) + ",";
    json += countMember("leadInSamples", config.leadInSamples) + ",";
    json += countMember("flybackSamples", config.flybackSamples) + ",";
    json += numberMember("c2", static_cast<double>(config.c2)) + ",";
    json += numberMember("c3", static_cast<double>(config.c3)) + ",";
    json += numberMember("xMinVolts", config.xMinVolts, 3) + ",";
    json += numberMember("xMaxVolts", config.xMaxVolts, 3) + ",";
    json += numberMember("xOffsetVolts", config.xOffsetVolts, 3) + ",";
    json += numberMember("yAmplitudeVolts", config.yAmplitudeVolts, 3) + ",";
    json += numberMember("yOffsetVolts", config.yOffsetVolts, 3) + ",";
    json += countMember("yStepsPerVolume", config.yStepsPerVolume) + ",";
    json += countMember("bScansPerYStep", config.bScansPerYStep) + ",";
    json += numberMember("previewRateHz", config.previewRateHz, 3) + ",";
    json += boolMember("enFaceEnabled", config.enFaceEnabled) + ",";
    json += countMember("enFaceExcludedDepthSamples", config.enFaceExcludedDepthSamples) + ",";
    json += countMember("volumesToSave", config.volumesToSave) + ",";
    json += numberMember("volumeIntervalSeconds", config.volumeIntervalSeconds) + ",";
    json += stringMember("outputDirectory", config.outputDirectory);
    json += "},";

    // The envelope the engine enforces, published so the form's limits are
    // not a second copy of the engine's constants.
    json += "\"limits\":{";
    json += numberMember("xMinVolts", kTestedXMinVolts, 3) + ",";
    json += numberMember("xMaxVolts", kTestedXMaxVolts, 3) + ",";
    json += numberMember("yAmplitudeMaxVolts", kTestedYAmplitudeMaxVolts, 3) + ",";
    json += countMember("diagnosticsEveryNthFrame", kDiagnosticsEveryNthFrame);
    json += "}}";

    return json;
}

std::string webCaptureEstimateMessage(const WebCommand& command) {
    std::string error = command.configError;
    VolumeIntervalSchedule schedule;
    if (error.empty()) {
        try {
            schedule = volumeIntervalScheduleFor(command.config);
        } catch (const std::exception& e) {
            error = e.what();
        }
    }

    std::string json = "{\"type\":\"captureEstimate\",";
    if (!error.empty()) {
        json += boolMember("ok", false) + ",";
        json += stringMember("error", error) + "}";
        return json;
    }

    json += boolMember("ok", true) + ",";
    json += numberMember("bScanDurationSeconds", schedule.bScanDurationSeconds, 9) + ",";
    json += numberMember("volumeDurationSeconds", schedule.volumeDurationSeconds, 9) + ",";
    json += numberMember("requestedIntervalSeconds", schedule.requestedIntervalSeconds, 9) + ",";
    json += numberMember("actualIntervalSeconds", schedule.actualIntervalSeconds, 9) + ",";
    json += countMember("skippedVolumesPerInterval", schedule.skippedVolumesPerInterval) + ",";
    json += countMember("volumes", schedule.volumes) + ",";
    json += numberMember("estimatedTotalSeconds", schedule.estimatedTotalSeconds, 9) + "}";
    return json;
}

std::string webStatsMessage(const OctSessionStats& stats, OctWebAppState state) {
    std::string json = "{\"type\":\"stats\",";
    json += stringMember("state", octWebAppStateName(state)) + ",";

    // Which frames this report covers.
    json += countMember("intervalFrames", stats.intervalFrames) + ",";
    json += boolMember("intervalComplete", stats.intervalComplete) + ",";
    json += countMember("processed", stats.processedFrames) + ",";
    json += countMember("missed", stats.droppedFrames) + ",";

    // Worker-thread wall clock, over the interval's frames.
    json += numberMember("meanMs", stats.processingMeanMs) + ",";
    json += numberMember("cpuCapacityBScansPerSecond",
        stats.cpuProcessingRateBScansPerSecond(), 1) + ",";
    json += numberMember("maxMs", stats.processingMaxMs) + ",";
    json += numberMember("p95Ms", stats.processingP95Ms) + ",";
    json += numberMember("p99Ms", stats.processingP99Ms) + ",";

    // GPU, over the same frames.
    json += numberMember("gpuMeanMs", stats.gpuProcessingMeanMs()) + ",";
    json += numberMember("gpuCapacityBScansPerSecond",
        stats.gpuProcessingRateBScansPerSecond(), 1) + ",";
    json += numberMember("backgroundMeanMs", stats.backgroundMeanMs) + ",";
    json += numberMember("preprocessingMeanMs", stats.spectralPreprocessingMeanMs) + ",";
    json += numberMember("fftMeanMs", stats.fftMeanMs) + ",";
    json += numberMember("imageFormationMeanMs", stats.imageFormationMeanMs) + ",";
    json += numberMember("gpuPipelineMeanMs", stats.gpuPipelineMeanMs) + ",";
    json += numberMember("conversionMeanMs", stats.previewConversionMeanMs) + ",";
    json += numberMember("conversionAmortizedMeanMs", stats.previewConversionAmortizedMeanMs) + ",";

    // Preview.
    json += numberMember("bScanRateHz", stats.nominalBScanRateHz, 2) + ",";
    json += numberMember("previewTargetRateHz", stats.previewTargetRateHz, 2) + ",";
    json += numberMember("previewRateHz", stats.previewRateHz, 2) + ",";
    json += countMember("previews", stats.previewsGenerated) + ",";
    json += countMember("intervalPreviews", stats.intervalPreviews) + ",";
    json += numberMember("d2hMeanMs", stats.previewDownloadMeanMs) + ",";
    json += numberMember("d2hMaxMs", stats.previewDownloadMaxMs) + ",";
    json += numberMember("hostMeanMs", stats.previewHostFrameMeanMs) + ",";
    json += numberMember("hostMaxMs", stats.previewHostFrameMaxMs) + ",";

    // En face.
    json += boolMember("enFaceEnabled", stats.enFaceEnabled) + ",";
    json += countMember("enFaceProjections", stats.enFaceProjections) + ",";
    json += countMember("enFaceDiscarded", stats.enFaceDiscarded) + ",";
    json += countMember("intervalEnFaceBScans", stats.intervalEnFaceBScans) + ",";
    json += numberMember("enFaceMeanMs", stats.enFaceMeanMs) + ",";
    json += numberMember("enFaceAmortizedMeanMs", stats.enFaceAmortizedMeanMs);

    json += "}";
    return json;
}

namespace {

void putLittleEndian32(std::uint8_t* destination, std::uint32_t value) {
    for (int i = 0; i < 4; i++) {
        destination[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
    }
}

void putLittleEndian64(std::uint8_t* destination, std::uint64_t value) {
    for (int i = 0; i < 8; i++) {
        destination[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
    }
}

} // namespace

std::vector<std::uint8_t> webEnFacePacket(const OctEnFaceFrame& frame) {
    const std::size_t maximum32 = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (frame.width == 0 || frame.height == 0 || frame.bytesPerLine < frame.width) {
        return {};
    }

    if (frame.width > maximum32 || frame.height > maximum32 || frame.bytesPerLine > maximum32 ||
        frame.excludedDepthSamples > maximum32) {
        return {};
    }

    if (frame.height > maximum32 / frame.bytesPerLine) {
        return {};
    }

    const std::size_t pixelBytes = frame.bytesPerLine * frame.height;
    if (frame.pixels.size() < pixelBytes) {
        return {};
    }

    std::vector<std::uint8_t> packet(kWebEnFaceHeaderBytes + pixelBytes);
    putLittleEndian32(&packet[0], 0u);
    putLittleEndian32(&packet[4], kWebEnFacePacketKind);
    putLittleEndian32(&packet[8], static_cast<std::uint32_t>(frame.width));
    putLittleEndian32(&packet[12], static_cast<std::uint32_t>(frame.height));
    putLittleEndian32(&packet[16], static_cast<std::uint32_t>(frame.bytesPerLine));
    putLittleEndian64(&packet[20], frame.sequence);
    putLittleEndian32(&packet[28], static_cast<std::uint32_t>(frame.excludedDepthSamples));
    std::memcpy(&packet[kWebEnFaceHeaderBytes], frame.pixels.data(), pixelBytes);
    return packet;
}

std::string webErrorMessage(const std::string& text) {
    return "{\"type\":\"error\"," + stringMember("message", text) + "}";
}

std::string webLogMessage(OctLogLevel level, const std::string& text) {
    const char* const name = (level == OctLogLevel::Warning) ? "warning" : "info";
    return "{\"type\":\"log\"," + stringMember("level", name) + "," +
        stringMember("message", text) + "}";
}

} // namespace oct
