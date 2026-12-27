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

/// How the detector refines corner positions once it has decoded a marker. Motion blur shifts the
/// corners that these find, so except with None, a marker that has moved since the frame before
/// then has its pattern, smeared by that motion, fitted to the image.
enum class CornerRefinement {
    None,
    Subpixel,  ///< Fast and precise on sharp images.
    Contour,   ///< Fits lines to the edges; copes better with blur and lens distortion.
    AprilTag,  ///< AprilTag's method; slowest.
};

/// Several markers fixed to one rigid object, such as a flat board or a cube, at known places on
/// it. Together they give the object one pose, more precise than any single marker's, and once
/// they are spread out, free of the two-pose ambiguity of a single flat marker.
struct RigidBody {
    int id = 0;

    struct Marker {
        int id = -1;
        /// Marker-to-body transform: the marker's centre and axes in the body's frame, in
        /// metres. The body's frame is the user's choice.
        Pose pose;
    };
    /// Each marker has the side TrackerConfig::markerSizeMeters.
    std::vector<Marker> markers;
};

struct BodyObservation {
    int id = -1;
    Pose pose;  ///< Body-to-camera, in metres.
    double reprojectionErrorPx = 0;  ///< RMS over the corners of the markers used.

    /// The markers the pose comes from, in ascending order. A marker whose ID appears twice in
    /// the image is left out.
    std::vector<int> markerIds;

    /// Markers of the body that were seen but did not fit the others, so were left out too:
    /// one that came loose, say, or another object's marker with the same ID. See
    /// TrackerConfig::bodyOutlierFraction.
    std::vector<int> outlierMarkerIds;

    /// As in MarkerObservation: a second pose that fits nearly as well, and whether the image
    /// alone cannot tell the two apart. Markers spread over the body rarely leave one.
    std::optional<Pose> alternatePose;
    double alternateReprojectionErrorPx = 0;
    bool ambiguous = false;

    /// True when no marker of the body decoded and the pose comes from recovered ones, which
    /// are less precise. Recovered markers are used only then.
    bool recovered = false;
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

    /// Smallest marker side to look for, in pixels; 0 looks for markers of every size. From 58
    /// up, markers are looked for in a copy of the image shrunk so that a marker this size is 40
    /// pixels across (OpenCV's ArUco3 method). That is several times faster for large images,
    /// with corners as accurate as before, and markers smaller than this may be missed. Below 58
    /// it changes nothing: shrinking the image to more than 0.69 of its size misplaces corners
    /// by 1-2 pixels in OpenCV 4.14.
    double minMarkerSidePx = 0;

    /// Every how many frames to look for markers in the whole image; 1 looks everywhere in
    /// every frame. Above 1, the frames in between look only around the markers found in the
    /// frame before, or still followed by recovery, and where the image changed since, as it does
    /// when a marker comes into view. That is much faster when these cover a small part of the
    /// image. If a marker found in the frame before is not there, the whole image is searched in
    /// the same frame, and in the next if it is still missing. While no marker is tracked, every
    /// frame searches the whole image. rejectedCandidates() holds only the outlines found where the
    /// tracker looked.
    int searchWholeImageEvery = 5;

    /// For how many frames a marker that stops decoding, as under motion blur, is followed by
    /// looking for its pattern, smeared by motion, near where it was heading. Every frame must
    /// show the pattern, so a marker that has gone is dropped. 0 turns this off. See
    /// MarkerObservation::recovered.
    int recoveryFrames = 90;

    /// The two candidate poses count as ambiguous when the worse error is below
    /// ambiguityRatio times the better one, or below ambiguityFloorPx. Keep the
    /// floor above the corner noise, or noise alone can flip a small marker.
    double ambiguityRatio = 2.0;
    double ambiguityFloorPx = 0.5;

    /// How many consecutive missed frames a marker's history survives.
    int historyFrames = 15;

    /// Objects to track as a whole. A marker belongs to at most one body, and is still
    /// reported on its own as well. See MarkerTracker::bodyObservations().
    std::vector<RigidBody> bodies;

    /// A body's pose comes from the markers that most of them agree on. A marker counts as
    /// agreeing when its corners lie within this share of its side in the image, RMS, of where
    /// the body puts them, or within 2 pixels; the others are BodyObservation::outlierMarkerIds.
    /// When no two of a body's markers agree, the body is found only if it was seen within
    /// historyFrames, from the marker nearest where it was. Infinity keeps every marker.
    double bodyOutlierFraction = 0.25;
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

    /// The configured bodies found in the last frame, from the markers process() returned.
    const std::vector<BodyObservation>& bodyObservations() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// YAML/XML/JSON, chosen by file extension, as `make_target --grid` writes them. Both throw
/// std::runtime_error on failure.
void saveBodies(const std::string& path, const std::vector<RigidBody>& bodies);
std::vector<RigidBody> loadBodies(const std::string& path);

}  // namespace arucotrack
