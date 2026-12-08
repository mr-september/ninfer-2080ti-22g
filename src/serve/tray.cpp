#include "serve/tray.h"

#if defined(_WIN32)

#    include <windows.h>
#    include <shellapi.h>

#    include <atomic>
#    include <chrono>
#    include <cmath>
#    include <cstdint>
#    include <cstdio>
#    include <exception>
#    include <string>
#    include <future>
#    include <stdexcept>
#    include <thread>
#    include <utility>

namespace ninfer::serve {
namespace {

constexpr UINT kTrayMessage = WM_APP + 1;
constexpr UINT_PTR kTimerId = 1;
constexpr UINT kMenuOpen    = 1;
constexpr UINT kMenuQuit    = 2;
constexpr UINT kMenuStatus  = 3;

HICON make_dot_icon(BYTE red, BYTE green, BYTE blue) {
    const int size = GetSystemMetrics(SM_CXSMICON) > 0 ? GetSystemMetrics(SM_CXSMICON) : 16;
    BITMAPV5HEADER header{};
    header.bV5Size        = sizeof(header);
    header.bV5Width       = size;
    header.bV5Height      = -size; // top-down
    header.bV5Planes      = 1;
    header.bV5BitCount    = 32;
    header.bV5Compression = BI_BITFIELDS;
    header.bV5RedMask     = 0x00FF0000;
    header.bV5GreenMask   = 0x0000FF00;
    header.bV5BlueMask    = 0x000000FF;
    header.bV5AlphaMask   = 0xFF000000;

    void* bits       = nullptr;
    HDC screen       = GetDC(nullptr);
    HBITMAP color    = CreateDIBSection(screen, reinterpret_cast<BITMAPINFO*>(&header),
                                        DIB_RGB_COLORS, &bits, nullptr, 0);
    HBITMAP mask     = CreateBitmap(size, size, 1, 1, nullptr);
    ReleaseDC(nullptr, screen);
    if (color == nullptr || mask == nullptr || bits == nullptr) {
        if (color != nullptr) { DeleteObject(color); }
        if (mask != nullptr) { DeleteObject(mask); }
        return nullptr;
    }

    // Anti-aliased disc with a one-pixel edge: alpha from signed distance to the radius.
    auto* pixels       = static_cast<std::uint32_t*>(bits);
    const float centre = (size - 1) / 2.0f;
    const float radius = size / 2.0f - 1.0f;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float dx       = x - centre, dy = y - centre;
            const float distance = std::sqrt(dx * dx + dy * dy);
            float coverage       = radius + 0.5f - distance;
            coverage             = coverage < 0.0f ? 0.0f : coverage > 1.0f ? 1.0f : coverage;
            const auto alpha     = static_cast<std::uint32_t>(coverage * 255.0f);
            // Premultiplied alpha.
            const std::uint32_t r = red * alpha / 255, g = green * alpha / 255,
                                b = blue * alpha / 255;
            pixels[y * size + x] = (alpha << 24) | (r << 16) | (g << 8) | b;
        }
    }

    ICONINFO info{};
    info.fIcon    = TRUE;
    info.hbmColor = color;
    info.hbmMask  = mask;
    HICON icon    = CreateIconIndirect(&info);
    DeleteObject(color);
    DeleteObject(mask);
    return icon;
}

std::wstring widen(const std::string& text) {
    if (text.empty()) { return {}; }
    const int count = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                          nullptr, 0);
    std::wstring out(static_cast<std::size_t>(count), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), count);
    return out;
}

} // namespace

struct Tray::Impl {
    TrayConfig config;
    std::wstring url;
    std::thread thread;
    std::atomic<HWND> window{nullptr};

    HICON idle_icon = nullptr;
    HICON busy_icon = nullptr;
    NOTIFYICONDATAW icon_data{};
    UINT taskbar_created = 0;
    bool busy            = false;
    std::wstring tooltip;
    ninfer::RuntimeStats previous;
    std::chrono::steady_clock::time_point previous_time;

    void fill_icon_data() {
        icon_data.cbSize           = sizeof(icon_data);
        icon_data.hWnd             = window.load();
        icon_data.uID              = 1;
        icon_data.uFlags           = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        icon_data.uCallbackMessage = kTrayMessage;
        icon_data.hIcon            = busy ? busy_icon : idle_icon;
        wcsncpy_s(icon_data.szTip, tooltip.c_str(), _TRUNCATE);
    }

    void add_icon() {
        fill_icon_data();
        Shell_NotifyIconW(NIM_ADD, &icon_data);
    }

    void refresh() {
        const ninfer::RuntimeStats current = config.runtime_stats();
        const auto now                     = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - previous_time).count();
        const double decode_rate =
            seconds > 0.0
                ? static_cast<double>(current.committed_decode_tokens -
                                      previous.committed_decode_tokens) /
                      seconds
                : 0.0;
        const bool active = current.running_requests > 0 || current.waiting_requests > 0;

        wchar_t text[128];
        if (!active) {
            swprintf(text, 128, L"ninfer - idle");
        } else if (decode_rate > 0.0) {
            swprintf(text, 128, L"ninfer - %.1f tok/s - %u running, %u waiting", decode_rate,
                     current.running_requests, current.waiting_requests);
        } else {
            swprintf(text, 128, L"ninfer - prefill - %u running, %u waiting",
                     current.running_requests, current.waiting_requests);
        }
        previous      = current;
        previous_time = now;

        if (busy == active && tooltip == text) { return; }
        busy    = active;
        tooltip = text;
        fill_icon_data();
        Shell_NotifyIconW(NIM_MODIFY, &icon_data);
    }

    void open_dashboard() const {
        ShellExecuteW(nullptr, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }

    void show_menu(HWND hwnd) const {
        HMENU menu = CreatePopupMenu();
        AppendMenuW(menu, MF_STRING, kMenuOpen, L"Open dashboard");
        AppendMenuW(menu, MF_STRING | MF_DISABLED | MF_GRAYED, kMenuStatus, tooltip.c_str());
        AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(menu, MF_STRING, kMenuQuit, L"Quit ninfer-serve");
        SetMenuDefaultItem(menu, kMenuOpen, FALSE);
        POINT cursor;
        GetCursorPos(&cursor);
        // Required so the menu dismisses when the user clicks elsewhere.
        SetForegroundWindow(hwnd);
        const UINT choice = static_cast<UINT>(TrackPopupMenu(
            menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, cursor.x, cursor.y, 0, hwnd, nullptr));
        PostMessageW(hwnd, WM_NULL, 0, 0);
        DestroyMenu(menu);
        if (choice == kMenuOpen) {
            open_dashboard();
        } else if (choice == kMenuQuit && config.quit) {
            config.quit();
        }
    }

    static LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
        auto* self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (message == WM_NCCREATE) {
            const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lparam);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
            return DefWindowProcW(hwnd, message, wparam, lparam);
        }
        if (self == nullptr) { return DefWindowProcW(hwnd, message, wparam, lparam); }
        if (message == kTrayMessage) {
            switch (LOWORD(lparam)) {
            case WM_LBUTTONUP:
                self->open_dashboard();
                break;
            case WM_RBUTTONUP:
            case WM_CONTEXTMENU:
                self->show_menu(hwnd);
                break;
            default:
                break;
            }
            return 0;
        }
        if (message == WM_TIMER && wparam == kTimerId) {
            try {
                self->refresh();
            } catch (const std::exception&) {
                // The stats source may be shutting down; the next tick retries.
            }
            return 0;
        }
        if (message == self->taskbar_created && message != 0) {
            // Explorer restarted; its notification area is empty.
            self->add_icon();
            return 0;
        }
        if (message == WM_CLOSE) {
            DestroyWindow(hwnd);
            return 0;
        }
        if (message == WM_DESTROY) {
            KillTimer(hwnd, kTimerId);
            self->fill_icon_data();
            Shell_NotifyIconW(NIM_DELETE, &self->icon_data);
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(hwnd, message, wparam, lparam);
    }

    void run(std::promise<void>& ready) {
        try {
            idle_icon = make_dot_icon(46, 160, 67);
            busy_icon = make_dot_icon(240, 160, 20);
            if (idle_icon == nullptr || busy_icon == nullptr) {
                throw std::runtime_error("tray icon creation failed");
            }
            taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");

            WNDCLASSW window_class{};
            window_class.lpfnWndProc   = &Impl::window_proc;
            window_class.hInstance     = GetModuleHandleW(nullptr);
            window_class.lpszClassName = L"NinferServeTray";
            RegisterClassW(&window_class);
            HWND hwnd = CreateWindowExW(WS_EX_TOOLWINDOW, window_class.lpszClassName, L"ninfer",
                                        WS_POPUP, 0, 0, 0, 0, nullptr, nullptr,
                                        window_class.hInstance, this);
            if (hwnd == nullptr) { throw std::runtime_error("tray window creation failed"); }
            window.store(hwnd);

            previous      = config.runtime_stats();
            previous_time = std::chrono::steady_clock::now();
            tooltip       = L"ninfer - idle";
            add_icon();
            SetTimer(hwnd, kTimerId, 1000, nullptr);
            ready.set_value();
        } catch (...) {
            ready.set_exception(std::current_exception());
            return;
        }

        MSG message;
        while (GetMessageW(&message, nullptr, 0, 0) > 0) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if (idle_icon != nullptr) { DestroyIcon(idle_icon); }
        if (busy_icon != nullptr) { DestroyIcon(busy_icon); }
    }
};

Tray::Tray(TrayConfig config) : impl_(std::make_unique<Impl>()) {
    impl_->config = std::move(config);
    impl_->url    = widen(impl_->config.dashboard_url);
    std::promise<void> ready;
    std::future<void> started = ready.get_future();
    impl_->thread             = std::thread([impl = impl_.get(), &ready] { impl->run(ready); });
    try {
        started.get();
    } catch (...) {
        impl_->thread.join();
        throw;
    }
}

Tray::~Tray() {
    if (impl_ == nullptr) { return; }
    if (HWND hwnd = impl_->window.load(); hwnd != nullptr) { PostMessageW(hwnd, WM_CLOSE, 0, 0); }
    if (impl_->thread.joinable()) { impl_->thread.join(); }
}

} // namespace ninfer::serve

#else

#    include <stdexcept>

namespace ninfer::serve {

struct Tray::Impl {};

Tray::Tray(TrayConfig) { throw std::runtime_error("the tray icon is only available on Windows"); }
Tray::~Tray() = default;

} // namespace ninfer::serve

#endif
