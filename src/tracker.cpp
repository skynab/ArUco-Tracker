#include "arucotrack/tracker.h"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <stdexcept>
#include <unordered_map>

#include "dictionary.h"

namespace arucotrack {
namespace {

using Corners = std::array<cv::Point2d, 4>;

struct Candidate {
    Pose pose;
    double errorPx = 0;
};

// Wraps the caller's pixels without copying them.
cv::Mat wrap(const ImageView& image) {
    const int channels = image.format == PixelFormat::Bgr8 ? 3 : 1;
    if (!image.data || image.width <= 0 || image.height <= 0 ||
        image.strideBytes < static_cast<std::size_t>(image.width) * channels)
        throw std::invalid_argument("malformed image");
    return cv::Mat(image.height, image.width, CV_8UC(channels),
                   const_cast<std::uint8_t*>(image.data), image.strideBytes);
}

Quaternion toQuaternion(const cv::Vec3d& rvec) {
    const double angle = cv::norm(rvec);
    if (angle < 1e-12) return {};
    const double s = std::sin(angle / 2) / angle;
    return {std::cos(angle / 2), rvec[0] * s, rvec[1] * s, rvec[2] * s};
}

// Corner order matches both ArucoDetector's output and SOLVEPNP_IPPE_SQUARE.
std::array<cv::Point3d, 4> markerCorners(double size) {
    const double h = size / 2;
    return {{{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}}};
}

// Solves in normalised coordinates with an identity camera matrix, so any lens
// model works. Returns up to two candidates, best first.
std::vector<Candidate> solve(const Corners& normalized, double markerSize, double focalPx) {
    const auto object = markerCorners(markerSize);
    const std::vector<cv::Point3d> objectPoints(object.begin(), object.end());
    const std::vector<cv::Point2d> imagePoints(normalized.begin(), normalized.end());
    const cv::Matx33d identity = cv::Matx33d::eye();

    std::vector<cv::Mat> rvecs, tvecs;
    cv::solvePnPGeneric(objectPoints, imagePoints, identity, cv::noArray(), rvecs, tvecs, false,
                        cv::SOLVEPNP_IPPE_SQUARE);

    std::vector<Candidate> candidates;
    for (std::size_t i = 0; i < rvecs.size(); ++i) {
        // IPPE is closed-form; refine to the actual reprojection minimum.
        cv::solvePnPRefineLM(objectPoints, imagePoints, identity, cv::noArray(), rvecs[i], tvecs[i]);
        const cv::Vec3d r(rvecs[i].ptr<double>()), t(tvecs[i].ptr<double>());

        Candidate c;
        c.pose = {{t[0], t[1], t[2]}, toQuaternion(r)};
        double sum = 0;
        bool usable = std::isfinite(cv::norm(r)) && std::isfinite(cv::norm(t));
        for (std::size_t k = 0; usable && k < 4; ++k) {
            const Vec3 p = transform(c.pose, {object[k].x, object[k].y, object[k].z});
            usable = p.z > 0;  // Reject solutions behind the camera.
            const double dx = p.x / p.z - normalized[k].x, dy = p.y / p.z - normalized[k].y;
            sum += dx * dx + dy * dy;
        }
        if (!usable) continue;
        c.errorPx = std::sqrt(sum / 4) * focalPx;
        candidates.push_back(c);
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.errorPx < b.errorPx; });
    return candidates;
}

}  // namespace

Vec3 rotate(const Quaternion& q, const Vec3& v) {
    const Vec3 t{2 * (q.y * v.z - q.z * v.y), 2 * (q.z * v.x - q.x * v.z),
                 2 * (q.x * v.y - q.y * v.x)};
    return {v.x + q.w * t.x + q.y * t.z - q.z * t.y, v.y + q.w * t.y + q.z * t.x - q.x * t.z,
            v.z + q.w * t.z + q.x * t.y - q.y * t.x};
}

Vec3 transform(const Pose& pose, const Vec3& p) {
    const Vec3 r = rotate(pose.rotation, p);
    return {r.x + pose.position.x, r.y + pose.position.y, r.z + pose.position.z};
}

double angleBetween(const Quaternion& a, const Quaternion& b) {
    // atan2 stays accurate at small angles, where acos does not.
    const double w = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    const double x = a.w * b.x - a.x * b.w - a.y * b.z + a.z * b.y;
    const double y = a.w * b.y + a.x * b.z - a.y * b.w - a.z * b.x;
    const double z = a.w * b.z - a.x * b.y + a.y * b.x - a.z * b.w;
    return 2 * std::atan2(std::sqrt(x * x + y * y + z * z), std::abs(w));
}

struct MarkerTracker::Impl {
    struct History {
        Quaternion rotation;
        std::uint64_t frame = 0;
    };

    TrackerConfig config;
    cv::aruco::ArucoDetector detector;
    std::unordered_map<int, History> history;
    std::uint64_t frame = 0;
};

MarkerTracker::MarkerTracker(const TrackerConfig& config) : impl_(std::make_unique<Impl>()) {
    if (!std::isfinite(config.markerSizeMeters) || config.markerSizeMeters <= 0)
        throw std::invalid_argument("marker size must be positive");
    if (!(config.ambiguityRatio >= 1) || !(config.ambiguityFloorPx >= 0) || config.historyFrames < 0)
        throw std::invalid_argument("invalid ambiguity settings");
    cv::aruco::DetectorParameters parameters;
    parameters.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    impl_->config = config;
    impl_->detector = cv::aruco::ArucoDetector(toOpenCv(config.dictionary), parameters);
}

MarkerTracker::~MarkerTracker() = default;
MarkerTracker::MarkerTracker(MarkerTracker&&) noexcept = default;
MarkerTracker& MarkerTracker::operator=(MarkerTracker&&) noexcept = default;

void MarkerTracker::reset() { impl_->history.clear(); }

std::vector<MarkerObservation> MarkerTracker::process(const ImageView& image,
                                                      const ICameraModel& camera) {
    const TrackerConfig& config = impl_->config;
    auto& history = impl_->history;

    cv::Mat gray = wrap(image);
    if (gray.channels() == 3) {
        cv::Mat converted;
        cv::cvtColor(gray, converted, cv::COLOR_BGR2GRAY);
        gray = converted;
    }

    ++impl_->frame;
    for (auto it = history.begin(); it != history.end();) {
        const std::uint64_t missed = impl_->frame - it->second.frame - 1;
        it = missed > static_cast<std::uint64_t>(config.historyFrames) ? history.erase(it)
                                                                       : std::next(it);
    }

    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    impl_->detector.detectMarkers(gray, corners, ids);

    std::vector<MarkerObservation> observations;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        MarkerObservation o;
        o.id = ids[i];
        Corners normalized;
        for (std::size_t k = 0; k < 4; ++k) {
            o.corners[k] = {corners[i][k].x, corners[i][k].y};
            const Point2 n = camera.pixelToNormalized(o.corners[k]);
            normalized[k] = {n.x, n.y};
        }

        auto candidates = solve(normalized, config.markerSizeMeters, camera.focalLengthPx());
        if (candidates.empty()) continue;

        // Two markers sharing an ID cannot be told apart, so history is useless.
        const bool unique = std::count(ids.begin(), ids.end(), o.id) == 1;
        if (candidates.size() > 1) {
            o.ambiguous = candidates[1].errorPx <= std::max(config.ambiguityFloorPx,
                                                            config.ambiguityRatio * candidates[0].errorPx);
            const auto previous = history.find(o.id);
            if (o.ambiguous && unique && previous != history.end()) {
                const Quaternion& last = previous->second.rotation;
                if (angleBetween(candidates[1].pose.rotation, last) <
                    angleBetween(candidates[0].pose.rotation, last))
                    std::swap(candidates[0], candidates[1]);
            }
            o.alternatePose = candidates[1].pose;
            o.alternateReprojectionErrorPx = candidates[1].errorPx;
        }
        o.pose = candidates[0].pose;
        o.reprojectionErrorPx = candidates[0].errorPx;

        if (unique)
            history[o.id] = {o.pose.rotation, impl_->frame};
        else
            history.erase(o.id);
        observations.push_back(o);
    }
    return observations;
}

}  // namespace arucotrack
