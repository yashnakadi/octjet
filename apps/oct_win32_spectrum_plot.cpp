#include "oct_win32_spectrum_plot.hpp"

#include "oct_win32_gui_model.hpp"

#include <cmath>
#include <string>

namespace {

constexpr const wchar_t* kClassName = L"OctWin32SpectrumPlot";

// The Qt SpectrumPlotWidget colors.
const COLORREF kBackground = RGB(0x10, 0x10, 0x10);
const COLORREF kText = RGB(0x80, 0x80, 0x80);
const COLORREF kBorder = RGB(0x40, 0x40, 0x40);
const COLORREF kTrace = RGB(0x40, 0xC0, 0x60);

// Its margins and text rows, at 96 DPI.
constexpr int kMarginLeft = 8;
constexpr int kMarginRight = 8;
constexpr int kMarginTop = 62;
constexpr int kMarginBottom = 26;
constexpr int kTextRowHeight = 16;
constexpr int kTitleTop = 4;
constexpr int kAxisTop = 21;
constexpr int kPeakTop = 38;

// Draws `text` left-aligned and vertically centered in one text row.
void drawTextRow(HDC dc, const std::wstring& text, int left, int top, int width, int height) {
    RECT row{left, top, left + width, top + height};
    DrawTextW(dc, text.c_str(), static_cast<int>(text.size()), &row,
        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
}

// A one-pixel outline, like QPainter::drawRect with a 1-pixel pen.
void drawOutline(HDC dc, const RECT& rect, COLORREF color) {
    HBRUSH brush = CreateSolidBrush(color);
    FrameRect(dc, &rect, brush);
    DeleteObject(brush);
}

} // namespace

bool OctWin32SpectrumPlot::registerClass(HINSTANCE instance) {
    WNDCLASSEXW windowClass{};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.style = CS_HREDRAW | CS_VREDRAW;
    windowClass.lpfnWndProc = &OctWin32SpectrumPlot::windowProc;
    windowClass.hInstance = instance;
    windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    windowClass.hbrBackground = nullptr;
    windowClass.lpszClassName = kClassName;
    return RegisterClassExW(&windowClass) != 0 || GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

HWND OctWin32SpectrumPlot::create(HWND parent, int controlId, HINSTANCE instance) {
    hwnd_ = CreateWindowExW(0, kClassName, L"", WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS,
        0, 0, 0, 0, parent, reinterpret_cast<HMENU>(static_cast<INT_PTR>(controlId)), instance, this);
    return hwnd_;
}

void OctWin32SpectrumPlot::setSpectrum(const std::vector<std::uint16_t>& samples, std::size_t aLine) {
    samples_ = samples;
    aLine_ = aLine;
    hasData_ = !samples_.empty();
    if (hwnd_ != nullptr) {
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
}

void OctWin32SpectrumPlot::clear() {
    samples_.clear();
    aLine_ = 0;
    hasData_ = false;
    if (hwnd_ != nullptr) {
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
}

int OctWin32SpectrumPlot::scaled(int pixelsAt96Dpi) const noexcept {
    return MulDiv(pixelsAt96Dpi, dpi_, 96);
}

void OctWin32SpectrumPlot::paint(HDC target, const RECT& client) {
    const int width = static_cast<int>(client.right - client.left);
    const int height = static_cast<int>(client.bottom - client.top);
    if (width <= 0 || height <= 0) {
        return;
    }

    HDC dc = CreateCompatibleDC(target);
    HBITMAP surface = CreateCompatibleBitmap(target, width, height);
    if (dc == nullptr || surface == nullptr) {
        if (surface != nullptr) {
            DeleteObject(surface);
        }
        if (dc != nullptr) {
            DeleteDC(dc);
        }
        return;
    }
    HGDIOBJ previousBitmap = SelectObject(dc, surface);
    HGDIOBJ previousFont = (font_ != nullptr) ? SelectObject(dc, font_) : nullptr;

    HBRUSH background = CreateSolidBrush(kBackground);
    FillRect(dc, &client, background);
    DeleteObject(background);
    drawOutline(dc, client, kBorder);

    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, kText);

    if (!hasData_) {
        RECT textRect = client;
        const std::wstring waiting = oct_win32::spectrumWaitingText();
        DrawTextW(dc, waiting.c_str(), static_cast<int>(waiting.size()), &textRect,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    } else {
        const int marginLeft = scaled(kMarginLeft);
        const int marginRight = scaled(kMarginRight);
        const int marginTop = scaled(kMarginTop);
        const int marginBottom = scaled(kMarginBottom);
        const int rowHeight = scaled(kTextRowHeight);
        const int textWidth = width - marginLeft - marginRight;

        drawTextRow(dc, oct_win32::spectrumTitleText(aLine_), marginLeft, scaled(kTitleTop), textWidth, rowHeight);
        drawTextRow(dc, oct_win32::spectrumAxisText(), marginLeft, scaled(kAxisTop), textWidth, rowHeight);
        drawTextRow(dc, oct_win32::spectrumPeakText(oct_win32::rawSpectrumPeak(samples_)),
            marginLeft, scaled(kPeakTop), textWidth, rowHeight);

        const int plotWidth = width - marginLeft - marginRight;
        const int plotHeight = height - marginTop - marginBottom;
        if (plotWidth > 1 && plotHeight > 1) {
            const RECT plotArea{marginLeft, marginTop, marginLeft + plotWidth, marginTop + plotHeight};
            drawOutline(dc, plotArea, kBorder);

            RECT rangeRect{marginLeft, plotArea.bottom + scaled(4), marginLeft + plotWidth,
                plotArea.bottom + marginBottom - scaled(2)};
            const std::wstring range = oct_win32::spectrumRangeText(samples_.size());
            DrawTextW(dc, range.c_str(), static_cast<int>(range.size()), &rangeRect,
                DT_CENTER | DT_TOP | DT_SINGLELINE | DT_NOPREFIX);

            // Same mapping as the Qt widget: index across the plot width,
            // fixed 0..1023 vertically, drawing coordinate clamped only.
            const double lastIndex =
                (samples_.size() > 1) ? static_cast<double>(samples_.size() - 1) : 1.0;
            const double plotLeft = static_cast<double>(plotArea.left);
            const double plotTop = static_cast<double>(plotArea.top);
            const double plotBottom = static_cast<double>(plotArea.bottom - 1);
            const double drawWidth = static_cast<double>(plotWidth - 1);

            trace_.resize(samples_.size());
            for (std::size_t i = 0; i < samples_.size(); i++) {
                const double x = plotLeft + (static_cast<double>(i) / lastIndex) * drawWidth;
                const double y = oct_win32::rawSpectrumPlotY(samples_[i], plotTop, plotBottom);
                trace_[i].x = static_cast<LONG>(std::lround(x));
                trace_[i].y = static_cast<LONG>(std::lround(y));
            }

            HPEN pen = CreatePen(PS_SOLID, 1, kTrace);
            HGDIOBJ previousPen = SelectObject(dc, pen);
            if (trace_.size() > 1) {
                Polyline(dc, trace_.data(), static_cast<int>(trace_.size()));
            } else if (trace_.size() == 1) {
                SetPixel(dc, static_cast<int>(trace_[0].x), static_cast<int>(trace_[0].y), kTrace);
            }
            SelectObject(dc, previousPen);
            DeleteObject(pen);
        }
    }

    BitBlt(target, 0, 0, width, height, dc, 0, 0, SRCCOPY);

    if (previousFont != nullptr) {
        SelectObject(dc, previousFont);
    }
    SelectObject(dc, previousBitmap);
    DeleteObject(surface);
    DeleteDC(dc);
}

LRESULT CALLBACK OctWin32SpectrumPlot::windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    if (message == WM_NCCREATE) {
        const CREATESTRUCTW* const create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
    }

    OctWin32SpectrumPlot* const plot =
        reinterpret_cast<OctWin32SpectrumPlot*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    switch (message) {
    case WM_ERASEBKGND:
        return 1;

    case WM_PAINT: {
        PAINTSTRUCT paintStruct;
        HDC dc = BeginPaint(hwnd, &paintStruct);
        if (plot != nullptr) {
            RECT client;
            GetClientRect(hwnd, &client);
            plot->paint(dc, client);
        }
        EndPaint(hwnd, &paintStruct);
        return 0;
    }

    case WM_NCDESTROY:
        if (plot != nullptr) {
            plot->hwnd_ = nullptr;
        }
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        break;

    default:
        break;
    }

    return DefWindowProcW(hwnd, message, wParam, lParam);
}
