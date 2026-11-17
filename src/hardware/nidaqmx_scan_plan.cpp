#include "oct/nidaqmx_scan_plan.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace oct {

namespace {

// DAQmx takes sample counts, ticks, and delays as int32.
constexpr std::size_t kInt32Max = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

void requireName(const std::string& value, const char* what) {
    if (value.empty()) {
        throw ProcessingError(std::string("NI-DAQmx ") + what + " must not be empty");
    }
    for (const char c : value) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            throw ProcessingError(std::string("NI-DAQmx ") + what + " must not contain whitespace: '" +
                value + "'");
        }
    }
}

// `what` names the value, for example "galvo X sample 12".
void requireInsideChannelRange(const NiDaqmxScanConfig& config, double volts, const std::string& what) {
    if (volts < config.aoMinVolts || volts > config.aoMaxVolts) {
        throw ProcessingError(what + " = " + std::to_string(volts) +
            " V is outside the declared NI-DAQmx channel range " +
            std::to_string(config.aoMinVolts) + " .. " + std::to_string(config.aoMaxVolts) + " V");
    }
}

} // namespace

void validateNiDaqmxScanConfig(const NiDaqmxScanConfig& config) {
    requireName(config.aoXChannel, "X analog output channel");
    requireName(config.aoYChannel, "Y analog output channel");
    requireName(config.sampleClockSource, "sample clock source");
    requireName(config.startTriggerSource, "start trigger source");
    requireName(config.counterChannel, "gate counter channel");
    requireName(config.counterSource, "gate counter source");

    if (config.aoXChannel == config.aoYChannel) {
        throw ProcessingError("NI-DAQmx X and Y analog output channels must differ, both are '" +
            config.aoXChannel + "'");
    }

    if (!std::isfinite(config.aoMinVolts) || !std::isfinite(config.aoMaxVolts)) {
        throw ProcessingError("NI-DAQmx analog output range must be finite");
    }

    if (!(config.aoMinVolts < config.aoMaxVolts)) {
        throw ProcessingError("NI-DAQmx analog output minimum must be below the maximum: " +
            std::to_string(config.aoMinVolts) + " .. " + std::to_string(config.aoMaxVolts) + " V");
    }

    // Parking writes 0 V, so the range has to contain it.
    if (kParkedGalvoVolts < config.aoMinVolts || kParkedGalvoVolts > config.aoMaxVolts) {
        throw ProcessingError("NI-DAQmx analog output range " + std::to_string(config.aoMinVolts) + " .. " +
            std::to_string(config.aoMaxVolts) + " V does not contain the 0 V park position");
    }

    if (static_cast<std::size_t>(config.counterInitialDelayTicks) > kInt32Max) {
        throw ProcessingError("NI-DAQmx gate initial delay does not fit DAQmx's int32 parameter");
    }
}

void validateNiDaqmxCommandVolts(const NiDaqmxScanConfig& config, double xVolts, double yVolts) {
    validateGalvoXCommandVolts(xVolts);
    validateGalvoYCommandVolts(yVolts);
    requireInsideChannelRange(config, xVolts, "galvo X command");
    requireInsideChannelRange(config, yVolts, "galvo Y command");
}

NiDaqmxScanPlan makeNiDaqmxScanPlan(const NiDaqmxScanConfig& config, const GalvoScanParameters& scan,
    const std::vector<double>& xWaveform, const std::vector<double>& yWaveform, double maximumClockRateHz) {
    validateNiDaqmxScanConfig(config);
    validateGalvoScanParameters(scan);

    if (!std::isfinite(maximumClockRateHz) || !(maximumClockRateHz > 0.0)) {
        throw ProcessingError("NI-DAQmx sample clock rate must be finite and greater than zero");
    }

    NiDaqmxScanPlan plan;
    plan.samplesPerVolume = volumeSampleCount(scan);

    if (plan.samplesPerVolume > kInt32Max) {
        throw ProcessingError("one volume is " + std::to_string(plan.samplesPerVolume) +
            " AO samples, more than DAQmx's int32 sample count can write");
    }

    // The same frame-periodic interleaving the MCC uses, one volume long.
    // This also rejects mismatched lengths and non-finite samples.
    plan.interleaved = buildInterleavedScanBuffer(plan.samplesPerVolume, xWaveform, yWaveform, 1);

    for (std::size_t i = 0; i < plan.samplesPerVolume; i++) {
        validateGalvoXCommandVolts(xWaveform[i]);
        validateGalvoYCommandVolts(yWaveform[i]);
        requireInsideChannelRange(config, xWaveform[i], "galvo X sample " + std::to_string(i));
        requireInsideChannelRange(config, yWaveform[i], "galvo Y sample " + std::to_string(i));
    }

    plan.xStartVolts = xWaveform.front();

    const std::size_t highTicks = scan.leadInSamples + scan.activeLines;
    const std::size_t lowTicks = scan.flybackSamples;

    if (highTicks < kNiDaqmxMinimumPulseTicks || lowTicks < kNiDaqmxMinimumPulseTicks) {
        throw ProcessingError("the NI-DAQmx gate needs at least " + std::to_string(kNiDaqmxMinimumPulseTicks) +
            " ticks high (lead-in + active = " + std::to_string(highTicks) + ") and low (flyback = " +
            std::to_string(lowTicks) + ")");
    }

    if (highTicks > kInt32Max || lowTicks > kInt32Max) {
        throw ProcessingError("NI-DAQmx gate ticks do not fit DAQmx's int32 parameters");
    }

    plan.gateHighTicks = static_cast<std::uint32_t>(highTicks);
    plan.gateLowTicks = static_cast<std::uint32_t>(lowTicks);
    plan.gateInitialDelayTicks = config.counterInitialDelayTicks;
    plan.maximumClockRateHz = maximumClockRateHz;
    return plan;
}

} // namespace oct
