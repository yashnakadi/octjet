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
constexpr int kMarginTop = 62;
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

    // The real peak reported as measured not clamped to 1023.
    std::uint16_t maximum = 0;
    for (std::size_t i = 0; i < samples_.size(); i++) {
        if (samples_[i] > maximum) {
            maximum = samples_[i];
        }
    }

    const int textWidth = width() - kMarginLeft - kMarginRight;
    painter.setPen(kText);
    painter.drawText(QRect(kMarginLeft, 4, textWidth, 16),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Raw spectrum — A-line %1").arg(aLine_));
    painter.drawText(QRect(kMarginLeft, 21, textWidth, 16),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Raw camera value (10-bit)"));
    painter.drawText(QRect(kMarginLeft, 38, textWidth, 16),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Peak %1 / %2").arg(maximum).arg(kRawSpectrumMax));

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
    const double plotTop = plotArea.top();
    const double plotBottom = plotArea.bottom();
    const double plotWidth = plotArea.width();

    QPolygonF trace;
    trace.reserve(static_cast<int>(samples_.size()));
    for (std::size_t i = 0; i < samples_.size(); i++) {
        const double x = plotLeft + (static_cast<double>(i) / lastIndex) * plotWidth;
        const double y = rawSpectrumPlotY(samples_[i], plotTop, plotBottom);
        trace.append(QPointF(x, y));
    }

    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setPen(QPen(kTrace, 1));
    painter.drawPolyline(trace);
}
