#include "optitrack_camera_model.h"

#include <cmath>
#include <stdexcept>

namespace arucotrack {

OptiTrackCameraModel::OptiTrackCameraModel(const OptiTrackIntrinsics& intrinsics)
    : intrinsics_(intrinsics) {
    const double fx = intrinsics.horizontalFocalLength, fy = intrinsics.verticalFocalLength;
    if (!std::isfinite(fx) || !std::isfinite(fy) || fx <= 0 || fy <= 0)
        throw std::invalid_argument("focal lengths must be positive");
}

Point2 OptiTrackCameraModel::pixelToNormalized(const Point2& pixel) const {
    const OptiTrackIntrinsics& i = intrinsics_;
    const double x = (pixel.x - i.lensCenterX) / i.horizontalFocalLength;
    const double y = (pixel.y - i.lensCenterY) / i.verticalFocalLength;
    const double r2 = x * x + y * y;
    const double radial = 1 + r2 * (i.k1 + r2 * (i.k2 + r2 * i.k3));
    const double tx = i.tangentialX, ty = i.tangentialY;
    // The tangential terms differ from OpenCV's; they follow the published sample.
    return {x * radial + 2 * tx * x * y + ty * (r2 + x * x),
            y * radial + 2 * ty * x * y + tx * (r2 + y * y)};
}

double OptiTrackCameraModel::focalLengthPx() const {
    return 0.5 * (intrinsics_.horizontalFocalLength + intrinsics_.verticalFocalLength);
}

}  // namespace arucotrack
