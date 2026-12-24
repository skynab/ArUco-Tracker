#pragma once

#include <memory>

#include "arucotrack/frame_source.h"

namespace arucotrack {

struct WebcamConfig {
    int deviceIndex = 0;
    int width = 1280;  ///< Requested; the camera may choose another size.
    int height = 720;
};

class WebcamSource final : public IFrameSource {
public:
    /// Throws std::runtime_error if the camera cannot be opened.
    explicit WebcamSource(const WebcamConfig& config);
    ~WebcamSource() override;

    /// Blocks until the next frame.
    GrabResult grab(Frame& frame) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace arucotrack
