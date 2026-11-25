#include "oct_win32_bscan_view.hpp"

#include "oct_win32_gui_model.hpp"

#include <cstring>
#include <limits>

namespace {

constexpr const wchar_t* kClassName = L"OctWin32BScanView";

// The Qt image label: #101010 background, #808080 text.
const COLORREF kBackground = RGB(0x10, 0x10, 0x10);
const COLORREF kText = RGB(0x80, 0x80, 0x80);

// En face mode: the section labels and the line between the halves.
const COLORREF kLabelText = RGB(0xE0, 0xE0, 0xE0);
const COLORREF kLabelBackground = RGB(0x00, 0x00, 0x00);
const COLORREF kDivider = RGB(0x60, 0x60, 0x60);

void fillGrayscalePalette(RGBQUAD* colors) {
    for (int i = 0; i < 256; i++) {
        const BYTE level = static_cast<BYTE>(i);
        colors[i].rgbRed = level;
        colors[i].rgbGreen = level;
        colors[i].rgbBlue = level;
        colors[i].rgbReserved = 0;
    }
}

} // namespace

bool OctWin32BScanView::registerClass(HINSTANCE instance) {
    WNDCLASSEXW windowClass{};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.style = CS_HREDRAW | CS_VREDRAW;
    windowClass.lpfnWndProc = &OctWin32BScanView::windowProc;
    windowClass.hInstance = instance;
    windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    // Painted entirely in WM_PAINT, so no background brush (no flicker).
    windowClass.hbrBackground = nullptr;
    windowClass.lpszClassName = kClassName;
    return RegisterClassExW(&windowClass) != 0 || GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

HWND OctWin32BScanView::create(HWND parent, int controlId, HINSTANCE instance) {
    bitmapInfo_.header.biSize = sizeof(BITMAPINFOHEADER);
    bitmapInfo_.header.biPlanes = 1;
    bitmapInfo_.header.biBitCount = 8;
    bitmapInfo_.header.biCompression = BI_RGB;
    bitmapInfo_.header.biClrUsed = 256;
    fillGrayscalePalette(bitmapInfo_.colors);

    enFaceBitmapInfo_.header.biSize = sizeof(BITMAPINFOHEADER);
    enFaceBitmapInfo_.header.biPlanes = 1;
    enFaceBitmapInfo_.header.biBitCount = 8;
    enFaceBitmapInfo_.header.biCompression = BI_RGB;
    enFaceBitmapInfo_.header.biClrUsed = 256;
    fillGrayscalePalette(enFaceBitmapInfo_.colors);

    hwnd_ = CreateWindowExW(0, kClassName, L"", WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS,
        0, 0, 0, 0, parent, reinterpret_cast<HMENU>(static_cast<INT_PTR>(controlId)), instance, this);
    return hwnd_;
}

void OctWin32BScanView::setFrame(const oct::OctPreviewFrame& frame) {
    const std::size_t maximumSide = static_cast<std::size_t>(std::numeric_limits<int>::max() / 4);
    if (frame.width == 0 || frame.height == 0 || frame.width > maximumSide || frame.height > maximumSide ||
        frame.bytesPerLine < frame.width) {
        return;
    }

    if (frame.height > frame.pixels.size() / frame.bytesPerLine) {
        return;
    }

    const std::size_t stride = (frame.width + 3u) & ~static_cast<std::size_t>(3u);
    pixels_.resize(stride * frame.height);
    for (std::size_t row = 0; row < frame.height; row++) {
        std::memcpy(&pixels_[row * stride], &frame.pixels[row * frame.bytesPerLine], frame.width);
    }

    width_ = static_cast<int>(frame.width);
    height_ = static_cast<int>(frame.height);
    hasImage_ = true;

    bitmapInfo_.header.biWidth = width_;
    // Negative: a top-down DIB, the preview's own row order.
    bitmapInfo_.header.biHeight = -height_;
    bitmapInfo_.header.biSizeImage = static_cast<DWORD>(pixels_.size());

    if (hwnd_ != nullptr) {
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
}

void OctWin32BScanView::setEnFaceMode(bool enabled) {
    if (enFaceMode_ == enabled) {
        return;
    }
    enFaceMode_ = enabled;
    if (hwnd_ != nullptr) {
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
}

bool OctWin32BScanView::setEnFace(const oct::OctEnFaceFrame& frame) {
    if (hasEnFace_ && frame.sequence == enFaceSequence_) {
        return false;
    }

    const std::size_t maximumSide = static_cast<std::size_t>(std::numeric_limits<int>::max() / 4);
    if (frame.width == 0 || frame.height == 0 || frame.width > maximumSide || frame.height > maximumSide ||
        frame.bytesPerLine < frame.width || frame.height > frame.pixels.size() / frame.bytesPerLine) {
        return false;
    }

    const std::size_t stride = (frame.width + 3u) & ~static_cast<std::size_t>(3u);
    enFacePixels_.resize(stride * frame.height);
    for (std::size_t row = 0; row < frame.height; row++) {
        std::memcpy(&enFacePixels_[row * stride], &frame.pixels[row * frame.bytesPerLine], frame.width);
    }

    enFaceWidth_ = static_cast<int>(frame.width);
    enFaceHeight_ = static_cast<int>(frame.height);
    enFaceSequence_ = frame.sequence;
    hasEnFace_ = true;

    enFaceBitmapInfo_.header.biWidth = enFaceWidth_;
    // Top-down: Y step 0 is the top row.
    enFaceBitmapInfo_.header.biHeight = -enFaceHeight_;
    enFaceBitmapInfo_.header.biSizeImage = static_cast<DWORD>(enFacePixels_.size());

    if (hwnd_ != nullptr && enFaceMode_) {
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
    return true;
}

void OctWin32BScanView::clearEnFace() {
    if (!hasEnFace_) {
        return;
    }
    hasEnFace_ = false;
    enFaceSequence_ = 0;
    if (hwnd_ != nullptr && enFaceMode_) {
        InvalidateRect(hwnd_, nullptr, FALSE);
    }
}

void OctWin32BScanView::drawCenteredText(HDC memory, RECT area, const wchar_t* text) {
    HGDIOBJ previousFont = (font_ != nullptr) ? SelectObject(memory, font_) : nullptr;
    SetBkMode(memory, TRANSPARENT);
    SetTextColor(memory, kText);
    DrawTextW(memory, text, -1, &area, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    if (previousFont != nullptr) {
        SelectObject(memory, previousFont);
    }
}

void OctWin32BScanView::drawLabel(HDC memory, int left, int top, const wchar_t* text) {
    HGDIOBJ previousFont = (font_ != nullptr) ? SelectObject(memory, font_) : nullptr;

    RECT measured{0, 0, 0, 0};
    DrawTextW(memory, text, -1, &measured, DT_CALCRECT | DT_SINGLELINE | DT_NOPREFIX);
    const int padding = 4;
    RECT box{left, top, left + static_cast<int>(measured.right - measured.left) + 2 * padding,
        top + static_cast<int>(measured.bottom - measured.top) + 2};

    HBRUSH background = CreateSolidBrush(kLabelBackground);
    FillRect(memory, &box, background);
    DeleteObject(background);

    SetBkMode(memory, TRANSPARENT);
    SetTextColor(memory, kLabelText);
    RECT textRect{box.left + padding, box.top + 1, box.right - padding, box.bottom - 1};
    DrawTextW(memory, text, -1, &textRect, DT_LEFT | DT_TOP | DT_SINGLELINE | DT_NOPREFIX);

    if (previousFont != nullptr) {
        SelectObject(memory, previousFont);
    }
}

void OctWin32BScanView::paintEnFaceMode(HDC memory, int clientWidth, int clientHeight) {
    const oct_win32::EnFaceSplitLayout layout = oct_win32::enFaceSplitLayout(
        hasImage_ ? width_ : 0, hasImage_ ? height_ : 0,
        hasEnFace_ ? enFaceWidth_ : 0, hasEnFace_ ? enFaceHeight_ : 0, clientWidth, clientHeight);

    const oct_win32::Rect& upper = layout.bScanSection;
    const oct_win32::Rect& lower = layout.enFaceSection;
    SetStretchBltMode(memory, COLORONCOLOR);

    // Upper half: the B-scan exactly where the full view puts it, clipped at
    // the midline, so its lower half is cropped rather than compressed.
    if (hasImage_ && layout.bScanImage.width > 0 && layout.bScanImage.height > 0) {
        const int saved = SaveDC(memory);
        IntersectClipRect(memory, upper.left, upper.top, upper.left + upper.width, upper.top + upper.height);
        StretchDIBits(memory, layout.bScanImage.left, layout.bScanImage.top, layout.bScanImage.width,
            layout.bScanImage.height, 0, 0, width_, height_, pixels_.data(),
            reinterpret_cast<const BITMAPINFO*>(&bitmapInfo_), DIB_RGB_COLORS, SRCCOPY);
        RestoreDC(memory, saved);
    } else {
        drawCenteredText(memory, RECT{upper.left, upper.top, upper.left + upper.width, upper.top + upper.height},
            L"Live B-scan");
    }

    // Lower half: the en face, with its own aspect ratio.
    if (hasEnFace_ && layout.enFaceImage.width > 0 && layout.enFaceImage.height > 0) {
        StretchDIBits(memory, layout.enFaceImage.left, layout.enFaceImage.top, layout.enFaceImage.width,
            layout.enFaceImage.height, 0, 0, enFaceWidth_, enFaceHeight_, enFacePixels_.data(),
            reinterpret_cast<const BITMAPINFO*>(&enFaceBitmapInfo_), DIB_RGB_COLORS, SRCCOPY);
    } else {
        drawCenteredText(memory, RECT{lower.left, lower.top, lower.left + lower.width, lower.top + lower.height},
            oct_win32::enFaceWaitingText().c_str());
    }

    RECT divider{0, lower.top, clientWidth, lower.top + 1};
    HBRUSH dividerBrush = CreateSolidBrush(kDivider);
    FillRect(memory, &divider, dividerBrush);
    DeleteObject(dividerBrush);

    drawLabel(memory, upper.left + 4, upper.top + 4, oct_win32::bScanSectionLabel().c_str());
    drawLabel(memory, lower.left + 4, lower.top + 5, oct_win32::enFaceSectionLabel().c_str());
}

void OctWin32BScanView::paint(HDC target, const RECT& client) {
    const int clientWidth = static_cast<int>(client.right - client.left);
    const int clientHeight = static_cast<int>(client.bottom - client.top);
    if (clientWidth <= 0 || clientHeight <= 0) {
        return;
    }

    // Drawn off screen, then copied once, so resizing does not flicker.
    HDC memory = CreateCompatibleDC(target);
    HBITMAP surface = CreateCompatibleBitmap(target, clientWidth, clientHeight);
    if (memory == nullptr || surface == nullptr) {
        if (surface != nullptr) {
            DeleteObject(surface);
        }
        if (memory != nullptr) {
            DeleteDC(memory);
        }
        return;
    }
    HGDIOBJ previousBitmap = SelectObject(memory, surface);

    HBRUSH background = CreateSolidBrush(kBackground);
    FillRect(memory, &client, background);
    DeleteObject(background);

    if (enFaceMode_) {
        paintEnFaceMode(memory, clientWidth, clientHeight);
    } else if (hasImage_) {
        const oct_win32::Rect fitted =
            oct_win32::fitPreservingAspect(width_, height_, clientWidth, clientHeight);
        if (fitted.width > 0 && fitted.height > 0) {
            // Nearest-neighbor, like Qt::FastTransformation.
            SetStretchBltMode(memory, COLORONCOLOR);
            StretchDIBits(memory, fitted.left, fitted.top, fitted.width, fitted.height,
                0, 0, width_, height_, pixels_.data(),
                reinterpret_cast<const BITMAPINFO*>(&bitmapInfo_), DIB_RGB_COLORS, SRCCOPY);
        }
    } else {
        HGDIOBJ previousFont = (font_ != nullptr) ? SelectObject(memory, font_) : nullptr;
        SetBkMode(memory, TRANSPARENT);
        SetTextColor(memory, kText);
        RECT textRect = client;
        DrawTextW(memory, L"Live B-scan", -1, &textRect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        if (previousFont != nullptr) {
            SelectObject(memory, previousFont);
        }
    }

    BitBlt(target, 0, 0, clientWidth, clientHeight, memory, 0, 0, SRCCOPY);

    SelectObject(memory, previousBitmap);
    DeleteObject(surface);
    DeleteDC(memory);
}

LRESULT CALLBACK OctWin32BScanView::windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    if (message == WM_NCCREATE) {
        const CREATESTRUCTW* const create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
    }

    OctWin32BScanView* const view =
        reinterpret_cast<OctWin32BScanView*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    switch (message) {
    case WM_ERASEBKGND:
        // WM_PAINT covers every pixel.
        return 1;

    case WM_PAINT: {
        PAINTSTRUCT paintStruct;
        HDC dc = BeginPaint(hwnd, &paintStruct);
        if (view != nullptr) {
            RECT client;
            GetClientRect(hwnd, &client);
            view->paint(dc, client);
        }
        EndPaint(hwnd, &paintStruct);
        return 0;
    }

    case WM_NCDESTROY:
        if (view != nullptr) {
            view->hwnd_ = nullptr;
        }
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        break;

    default:
        break;
    }

    return DefWindowProcW(hwnd, message, wParam, lParam);
}
