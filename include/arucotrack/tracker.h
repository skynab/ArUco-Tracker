#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "arucotrack/camera_model.h"
#include "arucotrack/types.h"

namespace arucotrack {

/// Marker families: every predefined dictionary in OpenCV. https://chev.me/arucogen/ makes
/// printable markers for all of them.
enum class Dictionary {
    Aruco4x4_50,
    Aruco4x4_100,
    Aruco4x4_250,
    Aruco4x4_1000,
    Aruco5x5_50,
    Aruco5x5_100,
    Aruco5x5_250,
    Aruco5x5_1000,
    Aruco6x6_50,
    Aruco6x6_100,
    Aruco6x6_250,
    Aruco6x6_1000,
    Aruco7x7_50,
    Aruco7x7_100,
    Aruco7x7_250,
    Aruco7x7_1000,
    ArucoOriginal,
    ArucoMip36h12,
    AprilTag16h5,
    AprilTag25h9,
    AprilTag36h10,
    AprilTag36h11,
};

/// Names are OpenCV's DICT_ names in lower case without the prefix, such as "4x4_50",
/// "aruco_original" and "apriltag_36h11".
std::optional<Dictionary> parseDictionary(const std::string& name);
std::string toString(Dictionary dictionary);
/// Every name parseDictionary accepts, in the order of the enum.
std::vector<std::string> dictionaryNames();

/// How the detector refines corner positions once it has decoded a marker.
enum class CornerRefinement {
    None,
    Subpixel,  ///< Fast and precise on sharp images.
    Contour,   ///< Fits lines to the edges; copes better with blur and lens distortion.
    AprilTag,  ///< AprilTag's method; slowest.
};

struct TrackerConfig {
    Dictionary dictionary = Dictionary::Aruco4x4_50;

    /// Side of the printed black square, excluding the white margin.
    double markerSizeMeters = 0.05;

    CornerRefinement cornerRefinement = CornerRefinement::Subpixel;

    /// Largest adaptive-threshold window in pixels, at least 3; windows run from 3 up to it in
    /// steps of 10. Larger windows find more blurred and very large markers, at some cost in
    /// time. OpenCV's default is 23.
    int thresholdWindowMax = 23;

    /// For how many frames a marker that stops decoding, as under motion blur, is followed
    /// through undecoded outlines near where it was heading. 0 turns this off. See
    /// MarkerObservation::recovered.
    int recoveryFrames = 10;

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

    /// Forgets the history used to resolve ambiguous poses and recover markers.
    void reset();

    /// Quadrilaterals found in the last frame that did not decode as markers, in pixels.
    /// Useful for showing why a marker is missed.
    const std::vector<std::array<Point2, 4>>& rejectedCandidates() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace arucotrack
