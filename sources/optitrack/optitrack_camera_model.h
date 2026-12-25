#pragma once

#include <string>
#include <vector>

#include "arucotrack/camera_model.h"

namespace arucotrack {

/// Values of the IntrinsicStandardCameraModel element in a Motive .mcal file.
///
/// These coefficients map distorted to undistorted points, the reverse of
/// OpenCV's, so they must not be used as StandardIntrinsics.
struct OptiTrackIntrinsics {
    double lensCenterX = 0, lensCenterY = 0;                      ///< Pixels.
    double horizontalFocalLength = 0, verticalFocalLength = 0;  ///< Pixels.
    double k1 = 0, k2 = 0, k3 = 0;
    double tangentialX = 0, tangentialY = 0;
};

/// Implements the formula published at
/// https://docs.optitrack.com/motive/calibration/.mcal-xml-calibration-files
///
/// Two assumptions to confirm on real hardware: the horizontal focal length
/// belongs to image X (the page's text and field names disagree), and integer
/// coordinates are pixel centres, as in OpenCV.
class OptiTrackCameraModel final : public ICameraModel {
public:
    /// Throws std::invalid_argument if a focal length is not positive.
    explicit OptiTrackCameraModel(const OptiTrackIntrinsics& intrinsics);

    Point2 pixelToNormalized(const Point2& pixel) const override;
    double focalLengthPx() const override;

    /// Projects a camera-space point (z > 0) to a distorted pixel, by inverting the published
    /// formula numerically.
    Point2 project(const Vec3& pointInCamera) const;

    const OptiTrackIntrinsics& intrinsics() const { return intrinsics_; }

private:
    OptiTrackIntrinsics intrinsics_;
};

/// One camera of a Motive calibration.
struct OptiTrackCamera {
    std::string serial;         ///< The Camera element's Serial, such as "M21614".
    int width = 0, height = 0;  ///< ImagerPixelWidth and ImagerPixelHeight; 0 if absent.
    OptiTrackIntrinsics intrinsics;
};

/// Reads every camera of a Motive .mcal calibration file, in file order, each with its
/// IntrinsicStandardCameraModel. The camera positions in the file are not read: OptiTrack's
/// documentation gives neither their units nor their direction. Throws std::runtime_error if the
/// file cannot be read, is not well-formed XML in UTF-8, has no cameras, or has a camera without
/// a complete IntrinsicStandardCameraModel.
std::vector<OptiTrackCamera> loadMcal(const std::string& path);

}  // namespace arucotrack
