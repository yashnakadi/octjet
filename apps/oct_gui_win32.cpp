// oct_gui_win32: the native Windows OCT control and display application.

#include "oct_win32_main_window.hpp"

#include <windows.h>
#include <commctrl.h>
#include <objbase.h>

#if defined(_MSC_VER)
#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' " \
    "version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE /*previous*/, PWSTR /*commandLine*/, int showCommand) {
    // System-DPI aware: the window scales its layout and font itself instead
    // of being bitmap-stretched by Windows.
    SetProcessDPIAware();

    INITCOMMONCONTROLSEX controls{};
    controls.dwSize = sizeof(controls);
    controls.dwICC = ICC_STANDARD_CLASSES | ICC_WIN95_CLASSES;
    InitCommonControlsEx(&controls);

    // The folder dialog is a COM object, used on this (UI) thread only.
    const HRESULT comResult = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    int exitCode = 0;
    {
        // Outlives the message loop, so it outlives every window message and
        // the worker thread, which it joins before its window is destroyed.
        OctWin32MainWindow window;
        if (!window.create(instance, showCommand)) {
            MessageBoxW(nullptr, L"The OCT Control window could not be created.", L"OCT Control",
                MB_OK | MB_ICONERROR);
            exitCode = 1;
        } else {
            MSG message;
            BOOL result = 0;
            while ((result = GetMessageW(&message, nullptr, 0, 0)) != 0) {
                if (result == -1) {
                    exitCode = 1;
                    break;
                }

                // Tab between controls, and Enter/Escape as IDOK/IDCANCEL.
                const HWND main = window.hwnd();
                if (main != nullptr && IsDialogMessageW(main, &message)) {
                    continue;
                }

                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            if (result == 0) {
                exitCode = static_cast<int>(message.wParam);
            }
        }
    }

    if (SUCCEEDED(comResult)) {
        CoUninitialize();
    }
    return exitCode;
}
