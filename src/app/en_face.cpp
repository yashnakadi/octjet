// Live en face projection: position tracking and reference arithmetic.

#include "oct/en_face.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace oct {

void validateEnFaceExcludedDepthSamples(std::size_t excludedDepthSamples, std::size_t depthBins) {
    if (depthBins == 0) {
        throw ProcessingError("the reconstructed depth must contain at least one sample");
    }

    if (excludedDepthSamples >= depthBins) {
        throw ProcessingError("excluded depth samples must be smaller than the reconstructed depth (" +
            std::to_string(depthBins) + " samples), got " + std::to_string(excludedDepthSamples));
    }
}

std::size_t validateEnFaceGeometry(const EnFaceGeometry& geometry) {
    if (geometry.width == 0 || geometry.yStepsPerVolume == 0 || geometry.bScansPerYStep == 0 ||
        geometry.depthBins == 0) {
        throw ProcessingError("en face geometry dimensions must be non-zero");
    }

    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (geometry.width > maximum / geometry.yStepsPerVolume) {
        throw ProcessingError("en face image size overflows");
    }

    if (geometry.yStepsPerVolume > maximum / geometry.bScansPerYStep) {
        throw ProcessingError("en face B-scans per volume overflows");
    }

    return geometry.yStepsPerVolume * geometry.bScansPerYStep;
}

std::uint64_t packEnFaceControl(const EnFaceControl& control) {
    // Bit 0 is the switch; the excluded depth fills the rest.
    const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() >> 1;
    const std::uint64_t excluded = (static_cast<std::uint64_t>(control.excludedDepthSamples) > limit)
        ? limit
        : static_cast<std::uint64_t>(control.excludedDepthSamples);
    return (excluded << 1) | (control.enabled ? 1u : 0u);
}

EnFaceControl unpackEnFaceControl(std::uint64_t packed) {
    EnFaceControl control;
    control.enabled = (packed & 1u) != 0;
    const std::uint64_t excluded = packed >> 1;
    control.excludedDepthSamples = (excluded > std::numeric_limits<std::size_t>::max())
        ? std::numeric_limits<std::size_t>::max()
        : static_cast<std::size_t>(excluded);
    return control;
}

const char* enFaceStateName(EnFaceState state) {
    switch (state) {
    case EnFaceState::Off:
        return "off";
    case EnFaceState::WaitingForBoundary:
        return "waiting for the next volume boundary";
    case EnFaceState::Assembling:
        return "assembling";
    }

    return "unknown";
}

EnFaceAssembler::EnFaceAssembler(const EnFaceGeometry& geometry)
    : geometry_(geometry),
    bScansPerVolume_(validateEnFaceGeometry(geometry)),
    state_(EnFaceState::Off),
    excludedDepthSamples_(0),
    havePrevious_(false),
    previousIndex_(0),
    inProgress_(false),
    volumeStartIndex_(0),
    lastCompletedStartIndex_(0),
    completed_(0),
    discarded_(0) {}

void EnFaceAssembler::discardIfInProgress() {
    if (inProgress_) {
        discarded_++;
        inProgress_ = false;
    }
}

EnFaceFrameStep EnFaceAssembler::next(std::uint64_t physicalIndex, const EnFaceControl& control) {
    if (havePrevious_ && physicalIndex <= previousIndex_) {
        throw ProcessingError("en face: physical B-scan indices must strictly increase");
    }

    const bool gap = havePrevious_ && physicalIndex != previousIndex_ + 1;
    havePrevious_ = true;
    previousIndex_ = physicalIndex;

    EnFaceFrameStep step;

    if (!control.enabled) {
        discardIfInProgress();
        state_ = EnFaceState::Off;
        return step;
    }

    validateEnFaceExcludedDepthSamples(control.excludedDepthSamples, geometry_.depthBins);

    if (state_ == EnFaceState::Assembling &&
        (gap || control.excludedDepthSamples != excludedDepthSamples_)) {
        // A missing B-scan would leave a row short, and a new depth setting
        // would mix two projections in one image: start over at the next
        // boundary.
        discardIfInProgress();
        state_ = EnFaceState::WaitingForBoundary;
    }

    if (state_ == EnFaceState::Off) {
        state_ = EnFaceState::WaitingForBoundary;
    }

    excludedDepthSamples_ = control.excludedDepthSamples;

    const std::size_t position = static_cast<std::size_t>(physicalIndex % bScansPerVolume_);

    if (state_ == EnFaceState::WaitingForBoundary) {
        if (position != 0) {
            return step;
        }
        state_ = EnFaceState::Assembling;
    }

    if (position == 0) {
        volumeStartIndex_ = physicalIndex;
    }

    step.project = true;
    step.yStep = position / geometry_.bScansPerYStep;
    step.repeat = position % geometry_.bScansPerYStep;
    step.firstRepeat = (step.repeat == 0);
    step.completesVolume = (position == bScansPerVolume_ - 1);
    step.excludedDepthSamples = excludedDepthSamples_;

    if (step.completesVolume) {
        completed_++;
        lastCompletedStartIndex_ = volumeStartIndex_;
        inProgress_ = false;
    } else {
        inProgress_ = true;
    }

    return step;
}

std::shared_ptr<const OctEnFaceFrame> makeOctEnFaceFrame(const std::uint8_t* source,
    std::size_t width, std::size_t height, std::uint64_t sequence, std::uint64_t firstPhysicalBScan,
    std::size_t excludedDepthSamples, std::size_t bScansPerYStep) {
    if (source == nullptr) {
        throw ProcessingError("en face source must not be null");
    }

    if (width == 0 || height == 0) {
        throw ProcessingError("en face dimensions must be non-zero");
    }

    if (width > std::numeric_limits<std::size_t>::max() / height) {
        throw ProcessingError("en face image size overflows");
    }

    auto frame = std::make_shared<OctEnFaceFrame>();
    frame->width = width;
    frame->height = height;
    frame->bytesPerLine = width;
    frame->pixels.resize(width * height);
    std::memcpy(frame->pixels.data(), source, frame->pixels.size());
    frame->sequence = sequence;
    frame->firstPhysicalBScan = firstPhysicalBScan;
    frame->excludedDepthSamples = excludedDepthSamples;
    frame->bScansPerYStep = bScansPerYStep;
    return frame;
}

float enFaceIntensityDb(float meanIntensity, float magnitudeEpsilon) {
    // fmax returns the non-NaN operand, as fmaxf does on the GPU.
    const float floorIntensity = magnitudeEpsilon * magnitudeEpsilon;
    const float safeIntensity = std::fmax(meanIntensity, floorIntensity);
    return 10.0f * std::log10(safeIntensity);
}

std::uint8_t enFacePixelFromIntensity(float meanIntensity, float magnitudeEpsilon, float minDb, float maxDb) {
    const float scale = 255.0f / (maxDb - minDb);
    float normalized = (enFaceIntensityDb(meanIntensity, magnitudeEpsilon) - minDb) * scale;
    if (!(normalized > 0.0f)) {
        normalized = 0.0f;
    }
    if (normalized > 255.0f) {
        normalized = 255.0f;
    }
    return static_cast<std::uint8_t>(normalized);
}

} // namespace oct
