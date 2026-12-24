#pragma once

#include <string>

#include "arucotrack/types.h"

namespace arucotrack {

/// Everything the tracker needs to know about a lens.
///
/// It asks only for the distorted-to-undistorted direction, so it suits both
/// OpenCV-style models and models that directly parameterise the inverse, such
/// as the one in OptiTrack .mcal files.
class ICameraModel {
public:
    virtual ~ICameraModel() = default;

    /// Maps an image pixel to undistorted normalised coordinates: the (x, y) of
    /// the viewing ray (x, y, 1), with +X right, +Y down and +Z forward.
    virtual Point2 pixelToNormalized(const Point2& pixel) const = 0;

    /// Approximate focal length, used only to express errors in pixels.
    virtual double focalLengthPx() const = 0;
};

/// Pinhole intrinsics with OpenCV's (k1, k2, p1, p2, k3) distortion.
struct StandardIntrinsics {
    int width = 0, height = 0;  ///< Resolution the calibration applies to.
    double fx = 0, fy = 0, cx = 0, cy = 0;
    double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
    double rmsErrorPx = 0;  ///< Calibration residual, informational.
};

class StandardCameraModel final : public ICameraModel {
public:
    /// Throws std::invalid_argument if a focal length is not positive.
    explicit StandardCameraModel(const StandardIntrinsics& intrinsics);

    Point2 pixelToNormalized(const Point2& pixel) const override;
    double focalLengthPx() const override;

    /// Projects a camera-space point (z > 0) to a distorted pixel.
    Point2 project(const Vec3& pointInCamera) const;

    const StandardIntrinsics& intrinsics() const { return intrinsics_; }

private:
    StandardIntrinsics intrinsics_;
};

/// YAML/XML/JSON, chosen by file extension. Both throw std::runtime_error on failure.
void saveIntrinsics(const std::string& path, const StandardIntrinsics& intrinsics);
StandardIntrinsics loadIntrinsics(const std::string& path);

}  // namespace arucotrack
