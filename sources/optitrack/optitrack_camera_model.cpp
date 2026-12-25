#include "optitrack_camera_model.h"

#include <cmath>
#include <stdexcept>

namespace arucotrack {
namespace {

// The published formula: distorted to undistorted normalised coordinates. With `jacobian`, also
// its derivatives d(out.x, out.y) / d(x, y), row by row.
Point2 undistort(const OptiTrackIntrinsics& i, double x, double y, double* jacobian = nullptr) {
    const double r2 = x * x + y * y;
    const double radial = 1 + r2 * (i.k1 + r2 * (i.k2 + r2 * i.k3));
    const double tx = i.tangentialX, ty = i.tangentialY;
    if (jacobian) {
        const double dRadial = 2 * (i.k1 + r2 * (2 * i.k2 + 3 * r2 * i.k3));  // per x or y
        jacobian[0] = radial + x * x * dRadial + 2 * tx * y + 4 * ty * x;
        jacobian[1] = x * y * dRadial + 2 * tx * x + 2 * ty * y;
        jacobian[2] = x * y * dRadial + 2 * ty * y + 2 * tx * x;
        jacobian[3] = radial + y * y * dRadial + 2 * ty * x + 4 * tx * y;
    }
    // The tangential terms differ from OpenCV's; they follow the published sample.
    return {x * radial + 2 * tx * x * y + ty * (r2 + x * x),
            y * radial + 2 * ty * x * y + tx * (r2 + y * y)};
}

}  // namespace

OptiTrackCameraModel::OptiTrackCameraModel(const OptiTrackIntrinsics& intrinsics)
    : intrinsics_(intrinsics) {
    const double fx = intrinsics.horizontalFocalLength, fy = intrinsics.verticalFocalLength;
    if (!std::isfinite(fx) || !std::isfinite(fy) || fx <= 0 || fy <= 0)
        throw std::invalid_argument("focal lengths must be positive");
}

Point2 OptiTrackCameraModel::pixelToNormalized(const Point2& pixel) const {
    const OptiTrackIntrinsics& i = intrinsics_;
    return undistort(i, (pixel.x - i.lensCenterX) / i.horizontalFocalLength,
                     (pixel.y - i.lensCenterY) / i.verticalFocalLength);
}

double OptiTrackCameraModel::focalLengthPx() const {
    return 0.5 * (intrinsics_.horizontalFocalLength + intrinsics_.verticalFocalLength);
}

Point2 OptiTrackCameraModel::project(const Vec3& p) const {
    const OptiTrackIntrinsics& i = intrinsics_;
    // Newton's method on the published formula, from the undistorted point: the distortion of a
    // calibrated lens is small enough for it to converge in a few steps.
    const double ux = p.x / p.z, uy = p.y / p.z;
    double x = ux, y = uy;
    for (int step = 0; step < 20; ++step) {
        double j[4];
        const Point2 u = undistort(i, x, y, j);
        const double ex = u.x - ux, ey = u.y - uy;
        const double det = j[0] * j[3] - j[1] * j[2];
        if (std::abs(det) < 1e-12) break;
        const double dx = (j[3] * ex - j[1] * ey) / det, dy = (j[0] * ey - j[2] * ex) / det;
        x -= dx;
        y -= dy;
        if (std::abs(dx) + std::abs(dy) < 1e-15) break;
    }
    return {x * i.horizontalFocalLength + i.lensCenterX, y * i.verticalFocalLength + i.lensCenterY};
}

}  // namespace arucotrack
