#pragma once

#include <string_view>

namespace ninfer::serve {

// Static single-page dashboard served at GET /dashboard. It polls GET /dashboard/stats.
[[nodiscard]] std::string_view dashboard_html();

} // namespace ninfer::serve
