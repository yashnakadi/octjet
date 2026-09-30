#pragma once

// A small QPainter plot of one raw camera spectrum.

#include <QWidget>

#include <cstddef>
#include <cstdint>
#include <vector>

// The camera runs in 10-bit mode, so a raw sample spans 0..1023 even though
// it is stored in a uint16_t. The plot uses that as a fixed vertical range
// rather than autoscaling, so the trace height means the same thing from one
// frame to the next and a saturating spectrum is obvious.
//
// Only drawing coordinates are clamped to this range. The stored samples and
// the reported peak are always the real values, so a sample above 1023 shows
// up as a wrong peak instead of being hidden.
constexpr std::uint16_t kRawSpectrumMin = 0;
constexpr std::uint16_t kRawSpectrumMax = 1023;

// Vertical drawing position for one raw sample, on a fixed 0..1023 scale.
//   kRawSpectrumMin -> plotBottom
//   kRawSpectrumMax -> plotTop
// Samples above kRawSpectrumMax clamp to plotTop. This affects the drawing
// coordinate only; the caller's sample is passed by value and untouched.
inline double rawSpectrumPlotY(std::uint16_t sample, double plotTop, double plotBottom) {
    const double range = static_cast<double>(kRawSpectrumMax - kRawSpectrumMin);

    double drawValue = static_cast<double>(sample);
    if (drawValue > static_cast<double>(kRawSpectrumMax)) {
        drawValue = static_cast<double>(kRawSpectrumMax);
    }

    const double fraction = (drawValue - static_cast<double>(kRawSpectrumMin)) / range;
    return plotBottom - fraction * (plotBottom - plotTop);
}

class SpectrumPlotWidget : public QWidget {
    Q_OBJECT

public:
    explicit SpectrumPlotWidget(QWidget* parent = nullptr);

    void setSpectrum(const std::vector<std::uint16_t>& samples, std::size_t aLine);

    void clear();

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::vector<std::uint16_t> samples_;
    std::size_t aLine_ = 0;
    bool hasData_ = false;
};
