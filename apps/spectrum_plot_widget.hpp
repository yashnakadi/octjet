#pragma once

// A small QPainter plot of one raw camera spectrum.

#include <QWidget>

#include <cstddef>
#include <cstdint>
#include <vector>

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
