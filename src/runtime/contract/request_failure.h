#pragma once

#include <stdexcept>

namespace ninfer::runtime {

// A failure of a Program call that belongs to the request the call was serving, not to the Program:
// the call changed nothing the Program owns, so its sequence can still be aborted and the next
// request runs normally. The Engine settles that request with an error and keeps serving; any other
// exception from a Program call fails the Engine.
class RequestScopedFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace ninfer::runtime
