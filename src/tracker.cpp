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

namespace {

using Quad = std::array<Point2, 4>;

Point2 centre(const Quad& q) {
    return {(q[0].x + q[1].x + q[2].x + q[3].x) / 4, (q[0].y + q[1].y + q[2].y + q[3].y) / 4};
}

double distance(const Point2& a, const Point2& b) { return std::hypot(a.x - b.x, a.y - b.y); }

double meanEdge(const Quad& q) {
    double sum = 0;
    for (int k = 0; k < 4; ++k) sum += distance(q[k], q[(k + 1) % 4]);
    return sum / 4;
}

Quad toQuad(const std::vector<cv::Point2f>& corners) {
    Quad q;
    for (int k = 0; k < 4; ++k) q[k] = {corners[k].x, corners[k].y};
    return q;
}

bool inside(const Point2& p, const Quad& q) {
    const std::vector<cv::Point2f> polygon = {{float(q[0].x), float(q[0].y)}, {float(q[1].x), float(q[1].y)},
                                              {float(q[2].x), float(q[2].y)}, {float(q[3].x), float(q[3].y)}};
    return cv::pointPolygonTest(polygon, cv::Point2f(float(p.x), float(p.y)), false) >= 0;
}

// The corner order of `candidate`, among its rotations and both windings, that lies closest
// to `expected`; also returns the mean corner distance.
std::pair<Quad, double> align(const Quad& candidate, const Quad& expected) {
    Quad best{};
    double bestError = std::numeric_limits<double>::infinity();
    for (int direction : {1, -1})
        for (int start = 0; start < 4; ++start) {
            Quad q;
            double error = 0;
            for (int k = 0; k < 4; ++k) {
                q[k] = candidate[((start + direction * k) % 4 + 4) % 4];
                error += distance(q[k], expected[k]);
            }
            if (error < bestError) {
                bestError = error;
                best = q;
            }
        }
    return {best, bestError / 4};
}

int toOpenCv(CornerRefinement refinement) {
    switch (refinement) {
        case CornerRefinement::None: return cv::aruco::CORNER_REFINE_NONE;
        case CornerRefinement::Subpixel: return cv::aruco::CORNER_REFINE_SUBPIX;
        case CornerRefinement::Contour: return cv::aruco::CORNER_REFINE_CONTOUR;
        case CornerRefinement::AprilTag: return cv::aruco::CORNER_REFINE_APRILTAG;
    }
    throw std::invalid_argument("unknown corner refinement");
}

// A recovered marker may have been missed for at most this many frames in a row.
constexpr std::uint64_t kMaxRecoveryGap = 3;

}  // namespace

struct MarkerTracker::Impl {
    struct History {
        Quaternion rotation;
        Quad corners{};
        Point2 velocity;  ///< Pixels per frame, of the centre.
        std::uint64_t frame = 0;         ///< Last frame seen, decoded or recovered.
        std::uint64_t decodedFrame = 0;  ///< Last frame decoded.
    };

    TrackerConfig config;
    cv::aruco::ArucoDetector detector;
    std::unordered_map<int, History> history;
    std::vector<Quad> rejected;
    std::uint64_t frame = 0;

    std::optional<MarkerObservation> observe(int id, const Quad& corners, bool unique,
                                             bool recovered, const ICameraModel& camera);
    void recover(const std::vector<int>& decodedIds, std::vector<MarkerObservation>& observations,
                 const ICameraModel& camera);
};

MarkerTracker::MarkerTracker(const TrackerConfig& config) : impl_(std::make_unique<Impl>()) {
    if (!std::isfinite(config.markerSizeMeters) || config.markerSizeMeters <= 0)
        throw std::invalid_argument("marker size must be positive");
    if (!(config.ambiguityRatio >= 1) || !(config.ambiguityFloorPx >= 0) || config.historyFrames < 0)
        throw std::invalid_argument("invalid ambiguity settings");
    if (config.thresholdWindowMax < 3)
        throw std::invalid_argument("the largest threshold window must be at least 3 pixels");
    if (config.recoveryFrames < 0)
        throw std::invalid_argument("recovery frames cannot be negative");
    cv::aruco::DetectorParameters parameters;
    parameters.cornerRefinementMethod = toOpenCv(config.cornerRefinement);
    parameters.adaptiveThreshWinSizeMax = config.thresholdWindowMax;
    // OpenCV merges outlines whose corners are closer than this share of the perimeter and
    // reports only the largest. At its default of 0.125, a marker's outline merges with that of
    // a white margin with dark surroundings (a phone screen in its bezel, say), so a blurred
    // marker shows up only as the margin and cannot be recovered. 0.05 was OpenCV's old default.
    parameters.minMarkerDistanceRate = 0.05;
    impl_->config = config;
    impl_->detector = cv::aruco::ArucoDetector(toOpenCv(config.dictionary), parameters);
}

MarkerTracker::~MarkerTracker() = default;
MarkerTracker::MarkerTracker(MarkerTracker&&) noexcept = default;
MarkerTracker& MarkerTracker::operator=(MarkerTracker&&) noexcept = default;

void MarkerTracker::reset() { impl_->history.clear(); }

const std::vector<std::array<Point2, 4>>& MarkerTracker::rejectedCandidates() const {
    return impl_->rejected;
}

std::optional<MarkerObservation> MarkerTracker::Impl::observe(int id, const Quad& corners,
                                                              bool unique, bool recovered,
                                                              const ICameraModel& camera) {
    MarkerObservation o;
    o.id = id;
    o.corners = corners;
    o.recovered = recovered;
    Corners normalized;
    for (std::size_t k = 0; k < 4; ++k) {
        const Point2 n = camera.pixelToNormalized(corners[k]);
        normalized[k] = {n.x, n.y};
    }

    auto candidates = solve(normalized, config.markerSizeMeters, camera.focalLengthPx());
    if (candidates.empty()) return std::nullopt;

    if (candidates.size() > 1) {
        o.ambiguous = candidates[1].errorPx <= std::max(config.ambiguityFloorPx,
                                                        config.ambiguityRatio * candidates[0].errorPx);
        const auto previous = history.find(id);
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

    // Two markers sharing an ID cannot be told apart, so history is useless.
    if (!unique) {
        history.erase(id);
        return o;
    }
    History& h = history[id];
    const Point2 now = centre(corners);
    if (h.frame != 0) {
        const Point2 before = centre(h.corners);
        const double frames = static_cast<double>(frame - h.frame);
        h.velocity = {(now.x - before.x) / frames, (now.y - before.y) / frames};
    }
    h.rotation = o.pose.rotation;
    h.corners = corners;
    h.frame = frame;
    if (!recovered) h.decodedFrame = frame;
    return o;
}

void MarkerTracker::Impl::recover(const std::vector<int>& decodedIds,
                                  std::vector<MarkerObservation>& observations,
                                  const ICameraModel& camera) {
    std::vector<int> missing;
    for (const auto& [id, h] : history)
        if (std::find(decodedIds.begin(), decodedIds.end(), id) == decodedIds.end() &&
            frame - h.frame <= kMaxRecoveryGap &&
            frame - h.decodedFrame <= static_cast<std::uint64_t>(config.recoveryFrames))
            missing.push_back(id);

    std::vector<bool> used(rejected.size(), false);
    for (const int id : missing) {
        const History& h = history.at(id);
        const double gap = static_cast<double>(frame - h.frame);
        Quad expected;
        for (int k = 0; k < 4; ++k)
            expected[k] = {h.corners[k].x + h.velocity.x * gap, h.corners[k].y + h.velocity.y * gap};
        const double side = meanEdge(h.corners);
        const Point2 target = centre(expected);
        const double radius = 0.5 * side + 0.5 * std::hypot(h.velocity.x, h.velocity.y) * gap;
        // Of the outlines near the expected place, take the one whose corners fit best. Blur
        // widens a marker's outline by less than 30%; a larger one is usually the white margin
        // around it, which would make the marker look much nearer than it is.
        int best = -1;
        Quad bestCorners{};
        double bestError = 0.5 * side;
        for (std::size_t j = 0; j < rejected.size(); ++j) {
            if (used[j]) continue;
            const Point2 c = centre(rejected[j]);
            const double edge = meanEdge(rejected[j]);
            if (distance(c, target) >= radius || edge < 0.7 * side || edge > 1.3 * side) continue;
            const bool onAnother = std::any_of(observations.begin(), observations.end(),
                                               [&](const MarkerObservation& o) { return inside(c, o.corners); });
            if (onAnother) continue;
            const auto [corners, error] = align(rejected[j], expected);
            if (error >= bestError) continue;
            bestError = error;
            bestCorners = corners;
            best = static_cast<int>(j);
        }
        if (best < 0) continue;
        used[best] = true;
        if (auto o = observe(id, bestCorners, true, true, camera)) observations.push_back(*o);
    }
}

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

    std::vector<std::vector<cv::Point2f>> corners, rejected;
    std::vector<int> ids;
    impl_->detector.detectMarkers(gray, corners, ids, rejected);
    impl_->rejected.clear();
    for (const auto& quad : rejected) impl_->rejected.push_back(toQuad(quad));

    std::vector<MarkerObservation> observations;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const bool unique = std::count(ids.begin(), ids.end(), ids[i]) == 1;
        if (auto o = impl_->observe(ids[i], toQuad(corners[i]), unique, false, camera))
            observations.push_back(*o);
    }
    if (config.recoveryFrames > 0) impl_->recover(ids, observations, camera);
    return observations;
}

}  // namespace arucotrack
