#pragma once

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

private:
    OptiTrackIntrinsics intrinsics_;
};

}  // namespace arucotrack
