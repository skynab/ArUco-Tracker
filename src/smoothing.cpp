#include "arucotrack/smoothing.h"

#include <cmath>
#include <stdexcept>

#include "rotation.h"

namespace arucotrack {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Share of the way from the old value to the new that a first-order low-pass filter with this
// cutoff moves in dt seconds.
double alpha(double cutoffHz, double dt) {
    const double tau = 1 / (2 * kPi * cutoffHz);
    return 1 / (1 + tau / dt);
}

Vec3 lerp(const Vec3& from, const Vec3& to, double a) {
    return {from.x + a * (to.x - from.x), from.y + a * (to.y - from.y),
            from.z + a * (to.z - from.z)};
}

Vec3 scaled(const Vec3& v, double s) { return {v.x * s, v.y * s, v.z * s}; }

double length(const Vec3& v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }

Quaternion normalized(const Quaternion& q) {
    const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

const SmoothingSettings& checked(const SmoothingSettings& s) {
    if (!(s.minCutoffHz > 0) || !(s.speedCutoffHz > 0) || !(s.maxGapSeconds > 0) ||
        !(s.positionBeta >= 0) || !(s.rotationBeta >= 0))
        throw std::invalid_argument("invalid smoothing settings");
    return s;
}

}  // namespace

PoseFilter::PoseFilter(const SmoothingSettings& settings) : settings_(checked(settings)) {}

void PoseFilter::reset() { started_ = false; }

Pose PoseFilter::update(const Pose& pose, double timestampSeconds) {
    const double dt = timestampSeconds - time_;
    if (!started_ || dt > settings_.maxGapSeconds) {
        started_ = true;
        time_ = timestampSeconds;
        pose_ = {pose.position, normalized(pose.rotation)};
        velocity_ = angularVelocity_ = {};
        return pose_;
    }
    if (!(dt > 0)) return pose_;
    time_ = timestampSeconds;
    const double speedAlpha = alpha(settings_.speedCutoffHz, dt);

    // Each part moves towards the new value by a share that grows with its smoothed speed.
    const Vec3& p = pose.position;
    const Vec3 step{p.x - pose_.position.x, p.y - pose_.position.y, p.z - pose_.position.z};
    velocity_ = lerp(velocity_, scaled(step, 1 / dt), speedAlpha);
    const double positionCutoff = settings_.minCutoffHz + settings_.positionBeta * length(velocity_);
    pose_.position = lerp(pose_.position, p, alpha(positionCutoff, dt));

    // The rotation from the smoothed orientation to the new one, as axis times angle; the
    // filter turns along it, the short way round whichever sign the quaternion has.
    const Vec3 turn = rotationVector(product(normalized(pose.rotation), conjugate(pose_.rotation)));
    angularVelocity_ = lerp(angularVelocity_, scaled(turn, 1 / dt), speedAlpha);
    const double rotationCutoff =
        settings_.minCutoffHz + settings_.rotationBeta * length(angularVelocity_);
    pose_.rotation = normalized(
        product(fromRotationVector(scaled(turn, alpha(rotationCutoff, dt))), pose_.rotation));
    return pose_;
}

PoseSmoother::PoseSmoother(const SmoothingSettings& settings) : settings_(checked(settings)) {}

void PoseSmoother::apply(std::vector<MarkerObservation>& markers, double timestampSeconds) {
    for (MarkerObservation& o : markers)
        o.pose = markers_.try_emplace(o.id, settings_).first->second.update(o.pose, timestampSeconds);
}

void PoseSmoother::apply(std::vector<BodyObservation>& bodies, double timestampSeconds) {
    for (BodyObservation& b : bodies)
        b.pose = bodies_.try_emplace(b.id, settings_).first->second.update(b.pose, timestampSeconds);
}

void PoseSmoother::reset() {
    markers_.clear();
    bodies_.clear();
}

}  // namespace arucotrack
