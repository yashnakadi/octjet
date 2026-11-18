#pragma once

// The raw-spectrum plot of oct_gui_win32: a GDI reproduction of the Qt
// SpectrumPlotWidget (dark background, green trace, fixed 0..1023 scale,
// the A-line, the unclamped peak, and the spectral-pixel range). UI thread
// only.

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <vector>

class OctWin32SpectrumPlot {
public:
    OctWin32SpectrumPlot() = default;
    ~OctWin32SpectrumPlot() = default;
    OctWin32SpectrumPlot(const OctWin32SpectrumPlot&) = delete;
    OctWin32SpectrumPlot& operator=(const OctWin32SpectrumPlot&) = delete;

    static bool registerClass(HINSTANCE instance);

    HWND create(HWND parent, int controlId, HINSTANCE instance);
    HWND hwnd() const noexcept { return hwnd_; }

    void setSpectrum(const std::vector<std::uint16_t>& samples, std::size_t aLine);
    void clear();

    void setFont(HFONT font) noexcept { font_ = font; }

    // Pixels at 96 DPI are multiplied by dpi / 96.
    void setDpi(int dpi) noexcept { dpi_ = dpi; }

private:
    HWND hwnd_ = nullptr;
    HFONT font_ = nullptr;
    int dpi_ = 96;

    std::vector<std::uint16_t> samples_;
    std::size_t aLine_ = 0;
    bool hasData_ = false;

    // Reused between paints.
    std::vector<POINT> trace_;

    int scaled(int pixelsAt96Dpi) const noexcept;
    void paint(HDC target, const RECT& client);

    static LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam);
};
