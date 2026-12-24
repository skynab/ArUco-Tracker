#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "arucotrack/camera_model.h"
#include "arucotrack/types.h"

namespace arucotrack {

enum class Dictionary {
    Aruco4x4_50,
    Aruco4x4_100,
    Aruco4x4_250,
    Aruco5x5_50,
    Aruco5x5_100,
    Aruco5x5_250,
    Aruco6x6_50,
    Aruco6x6_100,
    Aruco6x6_250,
    AprilTag36h11,
};

/// Names look like "4x4_50" and "apriltag_36h11".
std::optional<Dictionary> parseDictionary(const std::string& name);
std::string toString(Dictionary dictionary);

struct TrackerConfig {
    Dictionary dictionary = Dictionary::Aruco4x4_50;

    /// Side of the printed black square, excluding the white margin.
    double markerSizeMeters = 0.05;

    /// The two candidate poses count as ambiguous when the worse error is below
    /// ambiguityRatio times the better one, or below ambiguityFloorPx. Keep the
    /// floor above the corner noise, or noise alone can flip a small marker.
    double ambiguityRatio = 2.0;
    double ambiguityFloorPx = 0.5;

    /// How many consecutive missed frames a marker's history survives.
    int historyFrames = 15;
};

/// Detects markers and estimates their poses. Not thread-safe; use one per camera.
class MarkerTracker {
public:
    /// Throws std::invalid_argument on an invalid configuration.
    explicit MarkerTracker(const TrackerConfig& config);
    ~MarkerTracker();
    MarkerTracker(MarkerTracker&&) noexcept;
    MarkerTracker& operator=(MarkerTracker&&) noexcept;

    /// Processes the next frame. Throws std::invalid_argument on a malformed image.
    std::vector<MarkerObservation> process(const ImageView& image, const ICameraModel& camera);

    /// Forgets the history used to resolve ambiguous poses.
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace arucotrack
