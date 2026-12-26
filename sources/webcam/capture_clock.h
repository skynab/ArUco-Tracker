#pragma once

#include <optional>

namespace arucotrack {

/// Chooses each webcam frame's timestamp. Camera drivers that report when they captured a frame
/// can do so on the same monotonic clock as std::chrono::steady_clock (Media Foundation on
/// Windows, and usually V4L2 on Linux). Those times are far steadier than the times frames reach
/// the program, which come in bursts, and they leave out the delay of getting the frame there.
///
/// The camera's times are used while they look like that clock: after zero, no later than the
/// frame's arrival and at most a second before it, and always increasing. From the first frame
/// whose time does not, arrival times are used for the rest of the stream, so the times stay on
/// one clock and never go back. Kept apart from WebcamSource so that it can be tested without a
/// camera.
class CaptureClock {
public:
    static constexpr double kMaxDelaySeconds = 1;

    /// arrivalSeconds: steady_clock time just after the frame arrived, before it is decoded.
    /// cameraSeconds: the driver's time for the frame, or 0 or less if it gives none.
    double stamp(double arrivalSeconds, double cameraSeconds) {
        if (useCamera_) {
            const double delay = arrivalSeconds - cameraSeconds;
            useCamera_ = cameraSeconds > 0 && delay >= 0 && delay <= kMaxDelaySeconds &&
                         (!last_ || cameraSeconds > *last_);
        }
        last_ = useCamera_ ? cameraSeconds : arrivalSeconds;
        return *last_;
    }

    /// Whether the last stamp came from the camera.
    bool usingCameraTimes() const { return useCamera_ && last_; }

private:
    bool useCamera_ = true;
    std::optional<double> last_;
};

}  // namespace arucotrack
