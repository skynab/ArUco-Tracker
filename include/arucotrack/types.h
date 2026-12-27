#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace arucotrack {

enum class PixelFormat { Gray8, Bgr8 };

/// Non-owning view of an 8-bit image. The caller keeps the pixels alive.
struct ImageView {
    const std::uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    std::size_t strideBytes = 0;  ///< Bytes from one row to the next.
    PixelFormat format = PixelFormat::Gray8;
};

/// Pixel coordinates; integer values are pixel centres (OpenCV convention).
struct Point2 {
    double x = 0, y = 0;
};

struct Vec3 {
    double x = 0, y = 0, z = 0;
};

/// Unit quaternion.
struct Quaternion {
    double w = 1, x = 0, y = 0, z = 0;
};

/// Marker-to-camera transform: p_camera = rotation * p_marker + position.
///
/// Camera axes: +X right, +Y down, +Z forward, out of the lens.
/// Marker axes: origin at the centre, +X right and +Y up on the upright printed
/// marker, +Z out of its face. Both frames are right-handed.
struct Pose {
    Vec3 position;  ///< Metres.
    Quaternion rotation;
};

struct MarkerObservation {
    int id = -1;

    /// Raw (still distorted) image corners in pixels: the marker's own top-left,
    /// top-right, bottom-right, bottom-left. Use these for multi-camera
    /// triangulation.
    std::array<Point2, 4> corners{};

    Pose pose;
    double reprojectionErrorPx = 0;  ///< RMS corner distance.

    /// A flat marker seen by one camera generally has a second candidate pose.
    std::optional<Pose> alternatePose;
    double alternateReprojectionErrorPx = 0;

    /// True when the image alone cannot reliably separate `pose` from
    /// `alternatePose`. The choice then relied on tracking history, if any, or for a marker on
    /// a rigid body that was found unambiguously, on the body's pose.
    bool ambiguous = false;

    /// True when the marker could not be decoded in this frame, typically because of motion
    /// blur, and was found instead by its pattern, smeared by motion, near where it was
    /// heading. Its ID comes from earlier frames, and its corners, which are where it was
    /// halfway through the exposure, are less precise than a sharp marker's.
    bool recovered = false;
};

Vec3 rotate(const Quaternion& q, const Vec3& v);
Vec3 transform(const Pose& pose, const Vec3& pointInMarker);

/// The transform that applies `inner`, then `outer`. For example, a marker's place on a body
/// composed with the body's pose gives the marker's pose.
Pose compose(const Pose& outer, const Pose& inner);
/// The reverse transform.
Pose inverse(const Pose& pose);

/// Smallest rotation between two orientations, in radians.
double angleBetween(const Quaternion& a, const Quaternion& b);

}  // namespace arucotrack
