#include "spectrum_plot_widget.hpp"

#include <QPainter>
#include <QPaintEvent>
#include <QPen>
#include <QPolygonF>

namespace {

const QColor kBackground(0x10, 0x10, 0x10);
const QColor kText(0x80, 0x80, 0x80);
const QColor kBorder(0x40, 0x40, 0x40);
const QColor kTrace(0x40, 0xC0, 0x60);

constexpr int kMarginLeft = 8;
constexpr int kMarginRight = 8;
constexpr int kMarginTop = 44;
constexpr int kMarginBottom = 26;

constexpr int kMinimumWidth = 220;
constexpr int kMinimumHeight = 200;

} // namespace

SpectrumPlotWidget::SpectrumPlotWidget(QWidget* parent) : QWidget(parent) {
    setMinimumSize(kMinimumWidth, kMinimumHeight);
    setAutoFillBackground(false);
}

void SpectrumPlotWidget::setSpectrum(const std::vector<std::uint16_t>& samples, std::size_t aLine) {
    samples_ = samples;
    aLine_ = aLine;
    hasData_ = !samples_.empty();
    update();
}

void SpectrumPlotWidget::clear() {
    samples_.clear();
    aLine_ = 0;
    hasData_ = false;
    update();
}

void SpectrumPlotWidget::paintEvent(QPaintEvent* event) {
    Q_UNUSED(event);

    QPainter painter(this);
    painter.fillRect(rect(), kBackground);

    painter.setPen(QPen(kBorder, 1));
    painter.drawRect(rect().adjusted(0, 0, -1, -1));

    if (!hasData_) {
        painter.setPen(kText);
        painter.drawText(rect(), Qt::AlignCenter, QStringLiteral("Waiting for preview..."));
        return;
    }

    // Autoscaled to this spectrum.
    std::uint16_t maximum = 0;
    for (std::size_t i = 0; i < samples_.size(); i++) {
        if (samples_[i] > maximum) {
            maximum = samples_[i];
        }
    }

    // A little headroom
    const double scaleMaximum = (maximum == 0) ? 1.0 : static_cast<double>(maximum) * 1.05;

    painter.setPen(kText);
    painter.drawText(QRect(kMarginLeft, 4, width() - kMarginLeft - kMarginRight, 16),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Raw spectrum — A-line %1").arg(aLine_));
    painter.drawText(QRect(kMarginLeft, 21, width() - kMarginLeft - kMarginRight, 16),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Raw intensity, peak %1").arg(maximum));

    const QRect plotArea(kMarginLeft, kMarginTop,
        width() - kMarginLeft - kMarginRight, height() - kMarginTop - kMarginBottom);
    if (plotArea.width() <= 1 || plotArea.height() <= 1) {
        return;
    }

    painter.setPen(QPen(kBorder, 1));
    painter.drawRect(plotArea);

    painter.setPen(kText);
    painter.drawText(QRect(kMarginLeft, plotArea.bottom() + 4,
        plotArea.width(), kMarginBottom - 6),
        Qt::AlignHCenter | Qt::AlignTop,
        QStringLiteral("Spectral pixel  0 – %1").arg(samples_.size() - 1));

    const double lastIndex = (samples_.size() > 1) ? static_cast<double>(samples_.size() - 1) : 1.0;
    const double plotLeft = plotArea.left();
    const double plotBottom = plotArea.bottom();
    const double plotWidth = plotArea.width();
    const double plotHeight = plotArea.height();

    QPolygonF trace;
    trace.reserve(static_cast<int>(samples_.size()));
    for (std::size_t i = 0; i < samples_.size(); i++) {
        const double x = plotLeft + (static_cast<double>(i) / lastIndex) * plotWidth;
        const double y = plotBottom - (static_cast<double>(samples_[i]) / scaleMaximum) * plotHeight;
        trace.append(QPointF(x, y));
    }

    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setPen(QPen(kTrace, 1));
    painter.drawPolyline(trace);
}
