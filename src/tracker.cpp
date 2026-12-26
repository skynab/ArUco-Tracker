#include "arucotrack/tracker.h"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <limits>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "dictionary.h"
#include "refine_pose.h"
#include "rotation.h"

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

Quaternion toQuaternion(const cv::Vec3d& rvec) { return fromRotationVector({rvec[0], rvec[1], rvec[2]}); }

// Corner order matches both ArucoDetector's output and SOLVEPNP_IPPE_SQUARE.
std::array<cv::Point3d, 4> markerCorners(double size) {
    const double h = size / 2;
    return {{{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}}};
}

// Points in a pose's frame and where they are seen, in normalised coordinates.
struct PointMatches {
    std::vector<Vec3> object;
    std::vector<ImagePoint> image;
};

// Refines a starting pose to the least-squares fit of all the points, and gives its RMS error
// in pixels; nothing if it is not finite or puts a point behind the camera.
std::optional<Candidate> refine(const Pose& start, const PointMatches& points, double focalPx) {
    const auto pose = refinePose(start, points.object.data(), points.image.data(),
                                 points.object.size());
    if (!pose) return std::nullopt;
    Candidate c{*pose, 0};
    double sum = 0;
    for (std::size_t k = 0; k < points.object.size(); ++k) {
        const Vec3 p = transform(c.pose, points.object[k]);
        if (p.z <= 0) return std::nullopt;
        const double dx = p.x / p.z - points.image[k].x, dy = p.y / p.z - points.image[k].y;
        sum += dx * dx + dy * dy;
    }
    c.errorPx = std::sqrt(sum / static_cast<double>(points.object.size())) * focalPx;
    return c;
}

bool byError(const Candidate& a, const Candidate& b) { return a.errorPx < b.errorPx; }

// Whether two solutions are the same, as when different starting points end in one minimum.
bool samePose(const Pose& a, const Pose& b) {
    const Vec3 &p = a.position, &q = b.position;
    return angleBetween(a.rotation, b.rotation) < 1e-3 &&
           std::hypot(p.x - q.x, p.y - q.y, p.z - q.z) < 1e-4;
}

// IPPE fails on some squares that face the camera squarely, such as one centred on the
// principal point's row: both its poses come back wrong or not finite. Then SQPNP, which is
// slower, joins in. Detected corners fit their pose far better than this.
constexpr double kFallbackPx = 1.0;

// Solves in normalised coordinates with an identity camera matrix, so any lens
// model works. Returns up to two candidates, best first.
std::vector<Candidate> solve(const Corners& normalized, double markerSize, double focalPx) {
    const auto object = markerCorners(markerSize);
    const std::vector<cv::Point3d> objectPoints(object.begin(), object.end());
    const std::vector<cv::Point2d> imagePoints(normalized.begin(), normalized.end());
    const cv::Matx33d identity = cv::Matx33d::eye();

    PointMatches points;
    for (int k = 0; k < 4; ++k) {
        points.object.push_back({object[k].x, object[k].y, object[k].z});
        points.image.push_back({normalized[k].x, normalized[k].y});
    }

    std::vector<Candidate> candidates;
    // A fallback solution that one of IPPE's already is would make the marker look ambiguous.
    const auto add = [&](cv::SolvePnPMethod method, bool skipKnown) {
        std::vector<cv::Mat> rvecs, tvecs;
        cv::solvePnPGeneric(objectPoints, imagePoints, identity, cv::noArray(), rvecs, tvecs, false,
                            method);
        for (std::size_t i = 0; i < rvecs.size(); ++i) {
            const cv::Vec3d r(rvecs[i].ptr<double>()), t(tvecs[i].ptr<double>());
            if (!std::isfinite(cv::norm(r)) || !std::isfinite(cv::norm(t))) continue;
            // Refine to the actual reprojection minimum.
            const auto c = refine({{t[0], t[1], t[2]}, toQuaternion(r)}, points, focalPx);
            if (!c) continue;
            if (skipKnown && std::any_of(candidates.begin(), candidates.end(), [&](const Candidate& d) {
                    return samePose(c->pose, d.pose);
                }))
                continue;
            candidates.push_back(*c);
        }
        std::sort(candidates.begin(), candidates.end(), byError);
    };
    add(cv::SOLVEPNP_IPPE_SQUARE, false);
    if (candidates.empty() || candidates[0].errorPx > kFallbackPx) add(cv::SOLVEPNP_SQPNP, true);
    return candidates;
}

// Copies the bodies with their rotations normalised; throws if they are inconsistent.
std::vector<RigidBody> checkedBodies(std::vector<RigidBody> bodies) {
    std::unordered_set<int> bodyIds, markerIds;
    for (RigidBody& body : bodies) {
        const std::string name = "body " + std::to_string(body.id);
        if (!bodyIds.insert(body.id).second)
            throw std::invalid_argument("two bodies have the ID " + std::to_string(body.id));
        if (body.markers.empty()) throw std::invalid_argument(name + " has no markers");
        for (RigidBody::Marker& m : body.markers) {
            if (m.id < 0) throw std::invalid_argument(name + " has a negative marker ID");
            if (!markerIds.insert(m.id).second)
                throw std::invalid_argument("marker " + std::to_string(m.id) +
                                            " is listed twice, on one body or on two");
            Quaternion& q = m.pose.rotation;
            const Vec3& p = m.pose.position;
            const double norm = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
            if (!(norm > 1e-9) || !std::isfinite(norm) || !std::isfinite(p.x + p.y + p.z))
                throw std::invalid_argument(name + ": marker " + std::to_string(m.id) +
                                            " has an invalid pose");
            q = {q.w / norm, q.x / norm, q.y / norm, q.z / norm};
        }
    }
    return bodies;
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

Pose compose(const Pose& outer, const Pose& inner) {
    return {transform(outer, inner.position), product(outer.rotation, inner.rotation)};
}

Pose inverse(const Pose& pose) {
    const Quaternion back = conjugate(pose.rotation);
    const Vec3 t = rotate(back, pose.position);
    return {{-t.x, -t.y, -t.z}, back};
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

// A body's marker always fits within this RMS error, however small it looks.
constexpr double kOutlierFloorPx = 2;

// With TrackerConfig::minMarkerSidePx, the smallest marker wanted is shrunk to this side. ArUco3
// needs it shrunk to at least kCanonicalSidePx (OpenCV's minSideLengthCanonicalImg) and misses
// some at exactly that, so this leaves a margin.
constexpr double kShrunkSidePx = 40;
constexpr int kCanonicalSidePx = 32;
// ArUco3 refines corners from pyramid level round(log2(1 / shrink)), and from level 0, at a
// shrink above 1/sqrt(2), its corners were 1.3 to 2.2 px off at every marker size tried (48 to
// 256 px, in OpenCV 4.14). From 0.7 down they were as accurate as at full size.
constexpr double kMaxShrink = 0.69;

}  // namespace

struct MarkerTracker::Impl {
    struct History {
        Quaternion rotation;
        Quad corners{};
        Point2 velocity;  ///< Pixels per frame, of the centre.
        std::uint64_t frame = 0;         ///< Last frame seen, decoded or recovered.
        std::uint64_t decodedFrame = 0;  ///< Last frame decoded.
    };

    struct BodyHistory {
        Quaternion rotation;
        Vec3 position;
        std::uint64_t frame = 0;  ///< Last frame seen.
    };

    TrackerConfig config;
    cv::aruco::ArucoDetector detector;
    int detectorLongestSide = -1;  ///< Image size the detector's shrinking was set for.
    float shrink = 1;              ///< How much ArUco3 shrinks images of that size.
    std::unordered_map<int, History> history;
    std::unordered_map<int, BodyHistory> bodyHistory;
    std::vector<Quad> rejected;
    std::vector<BodyObservation> bodies;
    std::uint64_t frame = 0;
    std::uint64_t wholeImageFrame = 0;  ///< Last frame whose whole image was searched.
    bool searchWholeImage = true;       ///< Whether the next frame must search the whole image.

    // Finds markers in an image or part of one, in its own pixels.
    void detect(const cv::Mat& gray, std::vector<std::vector<cv::Point2f>>& corners,
                std::vector<int>& ids, std::vector<std::vector<cv::Point2f>>& outlines);
    // The parts of an image this size to search in this frame, without overlaps.
    std::vector<cv::Rect> searchRegions(cv::Size size) const;

    std::optional<MarkerObservation> observe(int id, const Quad& corners, bool unique,
                                             bool recovered, const ICameraModel& camera);
    void recover(const std::vector<int>& decodedIds, std::vector<MarkerObservation>& observations,
                 const ICameraModel& camera);
    void solveBodies(std::vector<MarkerObservation>& observations, const ICameraModel& camera);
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
    if (!std::isfinite(config.minMarkerSidePx) || config.minMarkerSidePx < 0)
        throw std::invalid_argument("the smallest marker side cannot be negative");
    if (!(config.bodyOutlierFraction > 0))
        throw std::invalid_argument("the body outlier fraction must be positive");
    if (config.searchWholeImageEvery < 1)
        throw std::invalid_argument("the whole image must be searched every 1 or more frames");
    cv::aruco::DetectorParameters parameters;
    parameters.cornerRefinementMethod = toOpenCv(config.cornerRefinement);
    parameters.adaptiveThreshWinSizeMax = config.thresholdWindowMax;
    // OpenCV merges outlines whose corners are closer than this share of the perimeter and
    // reports only the largest. At its default of 0.125, a marker's outline merges with that of
    // a white margin with dark surroundings (a phone screen in its bezel, say), so a blurred
    // marker shows up only as the margin and cannot be recovered. 0.05 was OpenCV's old default.
    parameters.minMarkerDistanceRate = 0.05;
    impl_->config = config;
    impl_->config.bodies = checkedBodies(config.bodies);
    impl_->detector = cv::aruco::ArucoDetector(toOpenCv(config.dictionary), parameters);
}

MarkerTracker::~MarkerTracker() = default;
MarkerTracker::MarkerTracker(MarkerTracker&&) noexcept = default;
MarkerTracker& MarkerTracker::operator=(MarkerTracker&&) noexcept = default;

void MarkerTracker::reset() {
    impl_->history.clear();
    impl_->bodyHistory.clear();
    impl_->searchWholeImage = true;
}

const std::vector<std::array<Point2, 4>>& MarkerTracker::rejectedCandidates() const {
    return impl_->rejected;
}

const std::vector<BodyObservation>& MarkerTracker::bodyObservations() const {
    return impl_->bodies;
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
    struct Match {
        double error;  // mean corner distance from where the marker was heading
        int id;
        std::size_t outline;
        Quad corners;
    };
    std::vector<Match> matches;
    const auto onDecoded = [&](const Point2& p) {
        return std::any_of(observations.begin(), observations.end(),
                           [&](const MarkerObservation& o) { return inside(p, o.corners); });
    };
    for (const auto& [id, h] : history) {
        if (std::find(decodedIds.begin(), decodedIds.end(), id) != decodedIds.end() ||
            frame - h.frame > kMaxRecoveryGap ||
            frame - h.decodedFrame > static_cast<std::uint64_t>(config.recoveryFrames))
            continue;
        const double gap = static_cast<double>(frame - h.frame);
        Quad expected;
        for (int k = 0; k < 4; ++k)
            expected[k] = {h.corners[k].x + h.velocity.x * gap, h.corners[k].y + h.velocity.y * gap};
        const double side = meanEdge(h.corners);
        const Point2 target = centre(expected);
        const double radius = 0.5 * side + 0.5 * std::hypot(h.velocity.x, h.velocity.y) * gap;
        // Outlines near the expected place whose corners fit. Blur widens a marker's outline by
        // less than 30%; a larger one is usually the white margin around it, which would make
        // the marker look much nearer than it is.
        for (std::size_t j = 0; j < rejected.size(); ++j) {
            const Point2 c = centre(rejected[j]);
            const double edge = meanEdge(rejected[j]);
            if (distance(c, target) >= radius || edge < 0.7 * side || edge > 1.3 * side) continue;
            if (onDecoded(c)) continue;
            const auto [corners, error] = align(rejected[j], expected);
            if (error < 0.5 * side) matches.push_back({error, id, j, corners});
        }
    }

    // Best fits first, each marker and outline at most once, so that the result does not depend
    // on the order of the history.
    std::sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
        return std::tie(a.error, a.id, a.outline) < std::tie(b.error, b.id, b.outline);
    });
    const std::size_t decodedCount = observations.size();
    std::vector<bool> used(rejected.size(), false);
    std::unordered_set<int> placed;
    for (const Match& m : matches) {
        if (used[m.outline] || placed.count(m.id)) continue;
        const Point2 c = centre(rejected[m.outline]);
        const bool onRecovered =
            std::any_of(observations.begin() + static_cast<std::ptrdiff_t>(decodedCount),
                        observations.end(),
                        [&](const MarkerObservation& o) { return inside(c, o.corners); });
        if (onRecovered) continue;
        used[m.outline] = true;
        placed.insert(m.id);
        if (auto o = observe(m.id, m.corners, true, true, camera)) observations.push_back(*o);
    }
}

void MarkerTracker::Impl::solveBodies(std::vector<MarkerObservation>& observations,
                                      const ICameraModel& camera) {
    bodies.clear();
    if (config.bodies.empty()) return;
    // Where each ID is in `observations`, or -1 for an ID seen twice, which cannot be placed.
    std::unordered_map<int, int> index;
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const auto [it, added] = index.emplace(observations[i].id, static_cast<int>(i));
        if (!added) it->second = -1;
    }
    const auto corners = markerCorners(config.markerSizeMeters);
    const double focalPx = camera.focalLengthPx();

    for (const RigidBody& body : config.bodies) {
        struct Member {
            MarkerObservation* observation;
            const Pose* place;                      // marker-to-body
            std::array<cv::Point3d, 4> object;      // its corners in the body's frame
            std::array<cv::Point2d, 4> normalized;  // where they were seen
            double limitPx;                         // the largest error that still fits
        };
        std::vector<Member> members;
        bool decoded = false;
        for (const RigidBody::Marker& m : body.markers) {
            const auto it = index.find(m.id);
            if (it == index.end() || it->second < 0) continue;
            MarkerObservation& o = observations[it->second];
            Member member{&o, &m.pose, {}, {},
                          std::max(kOutlierFloorPx, config.bodyOutlierFraction * meanEdge(o.corners))};
            for (int k = 0; k < 4; ++k) {
                const Vec3 p = transform(m.pose, {corners[k].x, corners[k].y, corners[k].z});
                member.object[k] = {p.x, p.y, p.z};
                const Point2 n = camera.pixelToNormalized(o.corners[k]);
                member.normalized[k] = {n.x, n.y};
            }
            members.push_back(member);
            decoded |= !o.recovered;
        }
        // Recovered corners are less precise, so they count only when nothing better is there.
        if (decoded)
            members.erase(std::remove_if(members.begin(), members.end(),
                                         [](const Member& m) { return m.observation->recovered; }),
                          members.end());
        if (members.empty()) continue;

        // RMS distance in pixels between where a body pose puts a marker's corners and where
        // they were seen.
        const auto errorPx = [&](const Pose& pose, const Member& m) {
            double sum = 0;
            for (int k = 0; k < 4; ++k) {
                const Vec3 p = transform(pose, {m.object[k].x, m.object[k].y, m.object[k].z});
                if (p.z <= 0) return std::numeric_limits<double>::infinity();
                const double dx = p.x / p.z - m.normalized[k].x, dy = p.y / p.z - m.normalized[k].y;
                sum += dx * dx + dy * dy;
            }
            return std::sqrt(sum / 4) * focalPx;
        };
        const auto fitting = [&](const Pose& pose) {
            std::vector<bool> fit(members.size());
            for (std::size_t i = 0; i < members.size(); ++i)
                fit[i] = errorPx(pose, members[i]) <= members[i].limitPx;
            return fit;
        };
        const auto count = [](const std::vector<bool>& fit) {
            return std::count(fit.begin(), fit.end(), true);
        };
        const auto points = [&](const std::vector<bool>& fit) {
            PointMatches p;
            for (std::size_t i = 0; i < members.size(); ++i)
                if (fit[i])
                    for (int k = 0; k < 4; ++k) {
                        const cv::Point3d& o = members[i].object[k];
                        p.object.push_back({o.x, o.y, o.z});
                        p.image.push_back({members[i].normalized[k].x, members[i].normalized[k].y});
                    }
            return p;
        };

        // Each pose of each marker is a starting point for the body.
        std::vector<Pose> starts;
        for (const Member& m : members) {
            const Pose toBody = inverse(*m.place);
            starts.push_back(compose(m.observation->pose, toBody));
            if (m.observation->alternatePose)
                starts.push_back(compose(*m.observation->alternatePose, toBody));
        }

        // The markers that fit the start that most of them fit are the body's. One that came
        // loose, or another object's marker with the same ID, is left out.
        std::vector<bool> fit;
        Pose start;
        std::ptrdiff_t fitCount = 0;
        double fitError = std::numeric_limits<double>::infinity();
        for (const Pose& s : starts) {
            const auto f = fitting(s);
            double sum = 0;
            for (std::size_t i = 0; i < members.size(); ++i)
                if (f[i]) sum += errorPx(s, members[i]);
            if (count(f) > fitCount || (count(f) == fitCount && sum < fitError)) {
                fit = f;
                start = s;
                fitCount = count(f);
                fitError = sum;
            }
        }
        if (fitCount == 0) continue;
        const auto previous = bodyHistory.find(body.id);
        if (fitCount == 1 && members.size() > 1) {
            // No two markers agree, so only where the body was last can tell which is on it.
            if (previous == bodyHistory.end()) continue;
            const Vec3& last = previous->second.position;
            const auto away = [&](const Pose& s) {
                const Vec3& p = s.position;
                return std::hypot(p.x - last.x, p.y - last.y, p.z - last.z);
            };
            start = *std::min_element(starts.begin(), starts.end(), [&](const Pose& a, const Pose& b) {
                return away(a) < away(b);
            });
            fit = fitting(start);
            if (count(fit) == 0) continue;
        }
        // A start from one small marker can put the far side of a large body well off, so
        // markers that fit the refined pose join in, until no more do.
        for (int round = 0; round < 3; ++round) {
            const auto refined = refine(start, points(fit), focalPx);
            if (!refined) break;
            const auto again = fitting(refined->pose);
            if (count(again) < count(fit)) break;
            start = refined->pose;
            if (again == fit) break;
            fit = again;
        }
        std::vector<int> outliers;
        for (std::size_t i = 0; i < members.size(); ++i)
            if (!fit[i]) outliers.push_back(members[i].observation->id);
        std::vector<Member> fitted;
        for (std::size_t i = 0; i < members.size(); ++i)
            if (fit[i]) fitted.push_back(members[i]);
        members = std::move(fitted);
        const PointMatches all = points(std::vector<bool>(members.size(), true));

        // Refined over the corners of the markers that fit, the starts end in the best fit, and
        // for a body that is still ambiguous, also in the other one.
        std::vector<Candidate> candidates;
        for (const Member& m : members) {
            const Pose toBody = inverse(*m.place);
            const MarkerObservation& o = *m.observation;
            if (auto c = refine(compose(o.pose, toBody), all, focalPx))
                candidates.push_back(*c);
            if (o.alternatePose)
                if (auto c = refine(compose(*o.alternatePose, toBody), all, focalPx))
                    candidates.push_back(*c);
        }
        if (candidates.empty()) continue;
        std::sort(candidates.begin(), candidates.end(), byError);
        Candidate best = candidates[0];
        std::optional<Candidate> other;
        for (const Candidate& c : candidates)
            if (!samePose(c.pose, best.pose)) {
                other = c;
                break;
            }

        BodyObservation b;
        b.id = body.id;
        b.recovered = !decoded;
        for (const Member& m : members) b.markerIds.push_back(m.observation->id);
        std::sort(b.markerIds.begin(), b.markerIds.end());
        b.outlierMarkerIds = outliers;
        std::sort(b.outlierMarkerIds.begin(), b.outlierMarkerIds.end());
        if (other) {
            b.ambiguous = other->errorPx <= std::max(config.ambiguityFloorPx,
                                                     config.ambiguityRatio * best.errorPx);
            if (b.ambiguous && previous != bodyHistory.end()) {
                const Quaternion& last = previous->second.rotation;
                if (angleBetween(other->pose.rotation, last) < angleBetween(best.pose.rotation, last))
                    std::swap(best, *other);
            }
            b.alternatePose = other->pose;
            b.alternateReprojectionErrorPx = other->errorPx;
        }
        b.pose = best.pose;
        b.reprojectionErrorPx = best.errorPx;
        bodyHistory[body.id] = {b.pose.rotation, b.pose.position, frame};

        // A body found unambiguously from several markers settles which way each faces.
        if (!b.ambiguous && members.size() > 1)
            for (const Member& m : members) {
                MarkerObservation& o = *m.observation;
                if (!o.ambiguous || !o.alternatePose) continue;
                const Quaternion expected = compose(b.pose, *m.place).rotation;
                if (angleBetween(o.alternatePose->rotation, expected) >=
                    angleBetween(o.pose.rotation, expected))
                    continue;
                std::swap(o.pose, *o.alternatePose);
                std::swap(o.reprojectionErrorPx, o.alternateReprojectionErrorPx);
                if (const auto h = history.find(o.id); h != history.end())
                    h->second.rotation = o.pose.rotation;
            }
        bodies.push_back(b);
    }
}

std::vector<MarkerObservation> MarkerTracker::process(const ImageView& image,
                                                      const ICameraModel& camera) {
    const TrackerConfig& config = impl_->config;

    cv::Mat gray = wrap(image);
    if (gray.channels() == 3) {
        cv::Mat converted;
        cv::cvtColor(gray, converted, cv::COLOR_BGR2GRAY);
        gray = converted;
    }

    ++impl_->frame;
    const auto forgetOld = [&](auto& history) {
        for (auto it = history.begin(); it != history.end();) {
            const std::uint64_t missed = impl_->frame - it->second.frame - 1;
            it = missed > static_cast<std::uint64_t>(config.historyFrames) ? history.erase(it)
                                                                           : std::next(it);
        }
    };
    forgetOld(impl_->history);
    forgetOld(impl_->bodyHistory);

    const std::vector<cv::Rect> regions = impl_->searchRegions(gray.size());
    const bool wholeImage = regions.size() == 1 && regions[0].size() == gray.size();
    if (wholeImage) impl_->wholeImageFrame = impl_->frame;
    // The markers found in the frame before, all of which are looked for around where they were.
    std::vector<int> previousIds;
    for (const auto& [id, h] : impl_->history)
        if (h.frame + 1 == impl_->frame) previousIds.push_back(id);

    std::vector<std::vector<cv::Point2f>> corners, rejected;
    std::vector<int> ids;
    for (const cv::Rect& r : regions) {
        std::vector<std::vector<cv::Point2f>> c, j;
        std::vector<int> i;
        impl_->detect(gray(r), c, i, j);
        for (auto* quads : {&c, &j})
            for (auto& quad : *quads)
                for (auto& p : quad)
                    p += cv::Point2f(static_cast<float>(r.x), static_cast<float>(r.y));
        corners.insert(corners.end(), c.begin(), c.end());
        ids.insert(ids.end(), i.begin(), i.end());
        rejected.insert(rejected.end(), j.begin(), j.end());
    }
    impl_->rejected.clear();
    for (const auto& quad : rejected) impl_->rejected.push_back(toQuad(quad));

    std::vector<MarkerObservation> observations;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const bool unique = std::count(ids.begin(), ids.end(), ids[i]) == 1;
        if (auto o = impl_->observe(ids[i], toQuad(corners[i]), unique, false, camera))
            observations.push_back(*o);
    }
    if (config.recoveryFrames > 0) impl_->recover(ids, observations, camera);
    impl_->solveBodies(observations, camera);

    // A marker lost from where it was may have moved further than the search reached.
    impl_->searchWholeImage = std::any_of(previousIds.begin(), previousIds.end(), [&](int id) {
        return std::none_of(observations.begin(), observations.end(),
                            [&](const MarkerObservation& o) { return o.id == id; });
    });
    return observations;
}

std::vector<cv::Rect> MarkerTracker::Impl::searchRegions(cv::Size size) const {
    const cv::Rect whole({0, 0}, size);
    const auto interval = static_cast<std::uint64_t>(config.searchWholeImageEvery);
    if (interval <= 1 || searchWholeImage || frame - wholeImageFrame >= interval) return {whole};

    // Around where each marker found in the frame before, or still followed by recovery, is
    // heading: its side and its moves since further on every side, and the largest threshold
    // window, which must see the margin.
    std::vector<cv::Rect> regions;
    for (const auto& [id, h] : history) {
        const std::uint64_t gap = frame - h.frame;
        const bool recoverable =
            config.recoveryFrames > 0 && gap <= kMaxRecoveryGap &&
            frame - h.decodedFrame <= static_cast<std::uint64_t>(config.recoveryFrames);
        if (gap != 1 && !recoverable) continue;
        const double dx = h.velocity.x * static_cast<double>(gap);
        const double dy = h.velocity.y * static_cast<double>(gap);
        float left = std::numeric_limits<float>::max(), top = left, right = -left, bottom = -left;
        for (const Point2& p : h.corners) {
            left = std::min(left, static_cast<float>(p.x + dx));
            right = std::max(right, static_cast<float>(p.x + dx));
            top = std::min(top, static_cast<float>(p.y + dy));
            bottom = std::max(bottom, static_cast<float>(p.y + dy));
        }
        const double reach = meanEdge(h.corners) + std::hypot(dx, dy) + config.thresholdWindowMax;
        const cv::Rect r(cv::Point(cvFloor(left - reach), cvFloor(top - reach)),
                         cv::Point(cvCeil(right + reach) + 1, cvCeil(bottom + reach) + 1));
        if (!(r & whole).empty()) regions.push_back(r & whole);
    }
    if (regions.empty()) return {whole};
    // Overlapping regions become one, so no marker is found twice.
    for (bool merged = true; merged;) {
        merged = false;
        for (std::size_t i = 0; i < regions.size() && !merged; ++i)
            for (std::size_t j = i + 1; j < regions.size() && !merged; ++j)
                if (!(regions[i] & regions[j]).empty()) {
                    regions[i] |= regions[j];
                    regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(j));
                    merged = true;
                }
    }
    double area = 0;
    for (const cv::Rect& r : regions) area += r.area();
    if (area > 0.5 * whole.area()) return {whole};  // hardly faster than searching everywhere
    // In the same order whatever the history's order, so the results are too.
    std::sort(regions.begin(), regions.end(), [](const cv::Rect& a, const cv::Rect& b) {
        return std::tie(a.y, a.x) < std::tie(b.y, b.x);
    });
    return regions;
}

void MarkerTracker::Impl::detect(const cv::Mat& gray,
                                 std::vector<std::vector<cv::Point2f>>& corners,
                                 std::vector<int>& ids,
                                 std::vector<std::vector<cv::Point2f>>& outlines) {
    // ArUco3's shrinking is a share of the image's longest side, so it changes with the size.
    const int longestSide = std::max(gray.cols, gray.rows);
    if (config.minMarkerSidePx > 0 && longestSide != detectorLongestSide) {
        const double wanted = kShrunkSidePx / config.minMarkerSidePx;
        cv::aruco::DetectorParameters parameters = detector.getDetectorParameters();
        parameters.useAruco3Detection = wanted <= kMaxShrink;
        parameters.minSideLengthCanonicalImg = kCanonicalSidePx;
        // OpenCV shrinks by minSideLengthCanonicalImg / (minSideLengthCanonicalImg +
        // longestSide * minMarkerLengthRatioOriginalImg).
        parameters.minMarkerLengthRatioOriginalImg = static_cast<float>(
            parameters.useAruco3Detection ? kCanonicalSidePx * (1 / wanted - 1) / longestSide : 0);
        detector.setDetectorParameters(parameters);
        detectorLongestSide = longestSide;
        // The same sum as OpenCV's, in float.
        shrink = parameters.useAruco3Detection
                     ? static_cast<float>(parameters.minSideLengthCanonicalImg) /
                           (static_cast<float>(parameters.minSideLengthCanonicalImg) +
                            static_cast<float>(longestSide) *
                                parameters.minMarkerLengthRatioOriginalImg)
                     : 1.f;
    }

    detector.detectMarkers(gray, corners, ids, outlines);
    // ArUco3 gives the outlines it could not decode in the shrunk image's pixels, so scale them
    // back; recovery needs them where the markers are.
    if (config.minMarkerSidePx > 0 && shrink != 1.f) {
        const double sx = static_cast<double>(gray.cols) / cvRound(shrink * gray.cols);
        const double sy = static_cast<double>(gray.rows) / cvRound(shrink * gray.rows);
        for (auto& quad : outlines)
            for (auto& p : quad) p = {float((p.x + 0.5) * sx - 0.5), float((p.y + 0.5) * sy - 0.5)};
    }
}

}  // namespace arucotrack
