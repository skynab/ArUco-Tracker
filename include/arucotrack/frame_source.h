#pragma once

#include <cstdint>

#include "arucotrack/types.h"

namespace arucotrack {

struct Frame {
    ImageView image;  ///< Valid until the next grab() or the source is destroyed.
    std::uint64_t index = 0;
    double timestampSeconds = 0;  ///< Monotonic; the epoch depends on the source.
};

enum class GrabResult {
    Ok,
    NotReady,  ///< No new frame yet; call again. Suits polled SDKs.
    End,       ///< Finished or disconnected; no more frames will come.
};

/// Where images come from. Implement this to support another camera.
class IFrameSource {
public:
    virtual ~IFrameSource() = default;
    virtual GrabResult grab(Frame& frame) = 0;
};

}  // namespace arucotrack
