#include "oct/preview_scheduler.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace oct {

namespace {

using Clock = std::chrono::steady_clock;
using Tick = Clock::duration::period;

// The shortest and longest periods steady_clock can hold, in seconds. A
// period below one tick would round to zero and the schedule could never
// advance; a period above the longest would not survive the conversion.
constexpr double kTickSeconds =
    static_cast<double>(Tick::num) / static_cast<double>(Tick::den);

double longestPeriodSeconds() {
    return static_cast<double>(Clock::duration::max().count()) * kTickSeconds;
}

std::string toString(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%g", value);
    return std::string(text);
}

} // namespace

void validatePreviewRateHz(double previewRateHz) {
    if (!std::isfinite(previewRateHz)) {
        throw ProcessingError("previewRateHz must be finite");
    }

    if (previewRateHz <= 0.0) {
        throw ProcessingError("previewRateHz must be greater than zero, got " + toString(previewRateHz));
    }

    const double periodSeconds = 1.0 / previewRateHz;

    if (periodSeconds < kTickSeconds) {
        throw ProcessingError("previewRateHz is too high for the steady clock: " +
            toString(previewRateHz) + " Hz is one period every " + toString(periodSeconds) +
            " s, below the clock's " + toString(kTickSeconds) + " s tick");
    }

    if (periodSeconds > longestPeriodSeconds()) {
        throw ProcessingError("previewRateHz is too low for the steady clock: " +
            toString(previewRateHz) + " Hz is one period every " + toString(periodSeconds) +
            " s, beyond the clock's " + toString(longestPeriodSeconds()) + " s range");
    }
}

Clock::duration previewPeriodFor(double previewRateHz) {
    validatePreviewRateHz(previewRateHz);
    const std::chrono::duration<double> seconds(1.0 / previewRateHz);
    const Clock::duration period = std::chrono::duration_cast<Clock::duration>(seconds);

    if (period <= Clock::duration::zero()) {
        throw ProcessingError("the preview period for " + toString(previewRateHz) +
            " Hz rounded to zero on this steady clock");
    }

    return period;
}

double previewPeriodMs(Clock::duration period) {
    return std::chrono::duration<double, std::milli>(period).count();
}

PreviewScheduler::PreviewScheduler(double previewRateHz)
    : period_(previewPeriodFor(previewRateHz)),
    nextDeadline_(),
    started_(false) {}

void PreviewScheduler::start(Clock::time_point now) {
    // `now` is the first deadline, so the first processed B-scan is due.
    nextDeadline_ = now;
    started_ = true;
}

bool PreviewScheduler::due(Clock::time_point now) {
    if (!started_) {
        start(now);
    }

    if (now < nextDeadline_) {
        return false;
    }

    const Clock::duration elapsed = now - nextDeadline_;
    const Clock::rep periods = (elapsed / period_) + 1;
    nextDeadline_ += period_ * periods;

    return true;
}

} // namespace oct
