#pragma once

#include "ninfer/types.h"

#include <functional>
#include <memory>
#include <string>

namespace ninfer::serve {

struct TrayConfig {
    std::string dashboard_url;
    // Called from the tray thread about once per second.
    std::function<ninfer::RuntimeStats()> runtime_stats;
    // Called from the tray thread when the user chooses Quit.
    std::function<void()> quit;
};

// Windows notification-area icon that shows server activity and opens the dashboard. The icon is
// green when idle and amber while requests are resident; the tooltip carries the live decode rate.
// The destructor removes the icon and joins the tray thread.
class Tray {
public:
    static constexpr bool supported =
#if defined(_WIN32)
        true;
#else
        false;
#endif

    explicit Tray(TrayConfig config);
    ~Tray();
    Tray(const Tray&)            = delete;
    Tray& operator=(const Tray&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::serve
