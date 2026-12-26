#pragma once

// Pose refinement shared by the library's sources; not part of the public interface.

#include <cstddef>
#include <optional>

#include "arucotrack/types.h"

namespace arucotrack {

/// A point seen in the image, in normalised coordinates: x/z and y/z in the camera's frame.
struct ImagePoint {
    double x = 0, y = 0;
};

/// Refines `start` to the least-squares fit of `count` points: `object` in the pose's frame,
/// seen at `image`. It minimises the same sum of squared normalised errors as OpenCV's
/// solvePnPRefineLM, by Levenberg-Marquardt, from the same start to the same minimum, and takes
/// about 2.5 microseconds for a marker's four corners, where OpenCV's takes about 90. Returns
/// nothing if the result is not finite or a point is behind the camera at the start.
std::optional<Pose> refinePose(const Pose& start, const Vec3* object, const ImagePoint* image,
                               std::size_t count);

}  // namespace arucotrack
