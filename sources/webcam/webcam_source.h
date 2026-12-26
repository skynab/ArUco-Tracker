#pragma once

#include <memory>
#include <optional>

#include "arucotrack/frame_source.h"

namespace arucotrack {

struct WebcamConfig {
    int deviceIndex = 0;
    int width = 1280;  ///< Requested; the camera may choose another size.
    int height = 720;

    /// How long reads may keep failing before grab() reports End. Cameras drop the odd read, as
    /// on a USB hiccup or while starting up, then carry on. 0 ends at the first failed read.
    double retrySeconds = 2;
};

class WebcamSource final : public IFrameSource {
public:
    /// Throws std::invalid_argument if retrySeconds is negative, and std::runtime_error if the
    /// camera cannot be opened.
    explicit WebcamSource(const WebcamConfig& config);
    ~WebcamSource() override;

    /// Blocks until the next frame. After a failed read it returns NotReady, and End once reads
    /// have kept failing for WebcamConfig::retrySeconds.
    ///
    /// Timestamps are seconds on std::chrono::steady_clock's clock: when the camera captured the
    /// frame, where its driver says so on that clock (as Media Foundation does), and otherwise
    /// when the frame arrived, before decoding. See capture_clock.h.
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

    /// Whether the last frame's timestamp came from the camera rather than its arrival.
    bool usingCameraTimes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace arucotrack
