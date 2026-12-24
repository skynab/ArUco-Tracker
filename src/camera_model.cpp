#include "arucotrack/camera_model.h"

#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <vector>

namespace arucotrack {
namespace {

cv::Matx33d cameraMatrix(const StandardIntrinsics& i) {
    return {i.fx, 0, i.cx, 0, i.fy, i.cy, 0, 0, 1};
}

cv::Vec<double, 5> distortion(const StandardIntrinsics& i) {
    return {i.k1, i.k2, i.p1, i.p2, i.k3};
}

bool valid(const StandardIntrinsics& i) {
    return std::isfinite(i.fx) && std::isfinite(i.fy) && i.fx > 0 && i.fy > 0;
}

}  // namespace

StandardCameraModel::StandardCameraModel(const StandardIntrinsics& intrinsics)
    : intrinsics_(intrinsics) {
    if (!valid(intrinsics)) throw std::invalid_argument("focal lengths must be positive");
}

Point2 StandardCameraModel::pixelToNormalized(const Point2& pixel) const {
    const std::vector<cv::Point2d> in{{pixel.x, pixel.y}};
    std::vector<cv::Point2d> out;
    // The default five iterations leave visible error with wide-angle lenses.
    cv::undistortPoints(in, out, cameraMatrix(intrinsics_), distortion(intrinsics_), cv::noArray(),
                        cv::noArray(),
                        {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 1e-6});
    return {out[0].x, out[0].y};
}

double StandardCameraModel::focalLengthPx() const {
    return 0.5 * (intrinsics_.fx + intrinsics_.fy);
}

Point2 StandardCameraModel::project(const Vec3& p) const {
    const std::vector<cv::Point3d> in{{p.x, p.y, p.z}};
    std::vector<cv::Point2d> out;
    cv::projectPoints(in, cv::Vec3d(), cv::Vec3d(), cameraMatrix(intrinsics_),
                      distortion(intrinsics_), out);
    return {out[0].x, out[0].y};
}

void saveIntrinsics(const std::string& path, const StandardIntrinsics& i) {
    try {
        cv::FileStorage file(path, cv::FileStorage::WRITE);
        if (!file.isOpened()) throw std::runtime_error("cannot write calibration file: " + path);
        file << "width" << i.width << "height" << i.height;
        file << "fx" << i.fx << "fy" << i.fy << "cx" << i.cx << "cy" << i.cy;
        file << "k1" << i.k1 << "k2" << i.k2 << "p1" << i.p1 << "p2" << i.p2 << "k3" << i.k3;
        file << "rms_error_px" << i.rmsErrorPx;
    } catch (const cv::Exception& e) {
        throw std::runtime_error("cannot write calibration file " + path + ": " + e.what());
    }
}

StandardIntrinsics loadIntrinsics(const std::string& path) {
    try {
        cv::FileStorage file(path, cv::FileStorage::READ);
        if (!file.isOpened()) throw std::runtime_error("cannot read calibration file: " + path);
        const auto number = [&](const char* key) {
            const cv::FileNode node = file[key];
            if (!node.isReal() && !node.isInt())
                throw std::runtime_error("calibration file " + path + " has no number '" + key + "'");
            return static_cast<double>(node);
        };
        StandardIntrinsics i;
        i.width = static_cast<int>(number("width"));
        i.height = static_cast<int>(number("height"));
        i.fx = number("fx");
        i.fy = number("fy");
        i.cx = number("cx");
        i.cy = number("cy");
        i.k1 = number("k1");
        i.k2 = number("k2");
        i.p1 = number("p1");
        i.p2 = number("p2");
        i.k3 = number("k3");
        i.rmsErrorPx = number("rms_error_px");
        if (!valid(i)) throw std::runtime_error("calibration file " + path + " is invalid");
        return i;
    } catch (const cv::Exception& e) {
        throw std::runtime_error("cannot read calibration file " + path + ": " + e.what());
    }
}

}  // namespace arucotrack
