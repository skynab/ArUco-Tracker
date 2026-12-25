#pragma once

#include <optional>

namespace arucotrack {

/// Tells a failed webcam read worth waiting out from the end of the stream: reads count as
/// finished only once they have kept failing for a time limit. Kept apart from WebcamSource so
/// that it can be tested without a camera.
class ReadRetry {
public:
    explicit ReadRetry(double limitSeconds) : limitSeconds_(limitSeconds) {}

    void succeeded() { failingSince_.reset(); }

    /// Call after each failed read, with a monotonic time in seconds. Returns true while reads
    /// have been failing for less than the limit.
    bool keepTrying(double nowSeconds) {
        if (!failingSince_) failingSince_ = nowSeconds;
        return nowSeconds - *failingSince_ < limitSeconds_;
    }

private:
    double limitSeconds_;
    std::optional<double> failingSince_;
};

}  // namespace arucotrack
