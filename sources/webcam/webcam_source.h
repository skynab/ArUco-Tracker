#pragma once

#include <memory>
#include <optional>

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

    /// Exposure time as a power of two in seconds (-7 is 1/128 s), or nullopt for automatic
    /// exposure. Shorter exposures blur less when markers move, but need more light or gain.
    /// Returns false if the camera refuses. Tested only with Media Foundation on Windows.
    bool setExposure(std::optional<double> log2Seconds);

    /// Gain in the camera's own units, or nullopt for the value it had when opened.
    /// Returns false if the camera refuses.
    bool setGain(std::optional<double> gain);

    /// The gain the camera had when opened.
    double initialGain() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace arucotrack
