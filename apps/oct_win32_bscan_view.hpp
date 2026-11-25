#pragma once

// The live B-scan display of oct_gui_win32: a child window that draws the
// latest OctSession preview as an 8-bit grayscale image with GDI, scaled to
// fit with its aspect ratio preserved. UI thread only.

#include "oct/oct_preview.hpp"

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <vector>

class OctWin32BScanView {
public:
    OctWin32BScanView() = default;
    ~OctWin32BScanView() = default;
    OctWin32BScanView(const OctWin32BScanView&) = delete;
    OctWin32BScanView& operator=(const OctWin32BScanView&) = delete;

    // Registers the window class once per process.
    static bool registerClass(HINSTANCE instance);

    HWND create(HWND parent, int controlId, HINSTANCE instance);
    HWND hwnd() const noexcept { return hwnd_; }

    // Copies the frame's pixels, honoring width, height, and bytesPerLine,
    // so the caller may release the frame as soon as this returns.
    void setFrame(const oct::OctPreviewFrame& frame);

    void setFont(HFONT font) noexcept { font_ = font; }

    // Switches the layout and repaints at once, with the images already held.
    void setEnFaceMode(bool enabled);
    bool enFaceMode() const noexcept { return enFaceMode_; }

    // Copies the image if its sequence is new; returns whether it was.
    bool setEnFace(const oct::OctEnFaceFrame& frame);
    // Back to "waiting for a complete volume", e.g. after the settings or
    // the run changed.
    void clearEnFace();

private:
    HWND hwnd_ = nullptr;
    HFONT font_ = nullptr;

    // Rows padded to the 4-byte DIB stride, top row first.
    std::vector<std::uint8_t> pixels_;
    int width_ = 0;
    int height_ = 0;
    bool hasImage_ = false;

    // BITMAPINFOHEADER followed by a 256-entry grayscale palette.
    struct GrayscaleBitmapInfo {
        BITMAPINFOHEADER header;
        RGBQUAD colors[256];
    };
    GrayscaleBitmapInfo bitmapInfo_{};

    bool enFaceMode_ = false;
    std::vector<std::uint8_t> enFacePixels_;
    int enFaceWidth_ = 0;
    int enFaceHeight_ = 0;
    bool hasEnFace_ = false;
    std::uint64_t enFaceSequence_ = 0;
    GrayscaleBitmapInfo enFaceBitmapInfo_{};

    void paint(HDC target, const RECT& client);
    void paintEnFaceMode(HDC memory, int clientWidth, int clientHeight);
    void drawLabel(HDC memory, int left, int top, const wchar_t* text);
    void drawCenteredText(HDC memory, RECT area, const wchar_t* text);

    static LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam);
};
