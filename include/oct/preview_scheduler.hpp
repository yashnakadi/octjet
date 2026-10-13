#pragma once

// Time-based live preview scheduling.

#include "oct/processing_error.hpp"

#include <chrono>

namespace oct {

// The live preview target, not the acquisition rate.
constexpr double kDefaultPreviewRateHz = 60.0;

void validatePreviewRateHz(double previewRateHz);

// One preview period as a steady_clock duration. Computed through a
// floating-point seconds duration so 60 Hz becomes 16.666666 ms rather than
// being truncated to a whole millisecond. Validates the rate first.
std::chrono::steady_clock::duration previewPeriodFor(double previewRateHz);

// Milliseconds in one period.
double previewPeriodMs(std::chrono::steady_clock::duration period);

// Owned by the thread running the acquisition loop.
class PreviewScheduler {
private:
    std::chrono::steady_clock::duration period_;
    std::chrono::steady_clock::time_point nextDeadline_;
    bool started_;

public:
    explicit PreviewScheduler(double previewRateHz = kDefaultPreviewRateHz);

    std::chrono::steady_clock::duration period() const noexcept { return period_; }
    double periodMs() const noexcept { return previewPeriodMs(period_); }
    bool started() const noexcept { return started_; }

    // The deadline the next due() compares against. Only meaningful after start().
    std::chrono::steady_clock::time_point nextDeadline() const noexcept { return nextDeadline_; }

    // Begins a schedule at `now`, which is also the first deadline: the first
    // processed B-scan is due immediately rather than one period late.
    void start(std::chrono::steady_clock::time_point now);

    // True at most once per call, so one B-scan can never produce more than
    // one preview attempt. Deadlines already in the past are skipped, never
    // caught up on, and the schedule advances whether or not the caller acts
    // on the answer. Never blocks, sleeps, or waits.
    bool due(std::chrono::steady_clock::time_point now);
};

} // namespace oct
