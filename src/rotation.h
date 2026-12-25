#pragma once

// Quaternion arithmetic shared by the library's sources; not part of the public interface.

#include <cmath>

#include "arucotrack/types.h"

namespace arucotrack {

inline Quaternion product(const Quaternion& a, const Quaternion& b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

inline Quaternion conjugate(const Quaternion& q) { return {q.w, -q.x, -q.y, -q.z}; }

/// The rotation's axis times its angle in radians, the angle at most half a turn.
inline Vec3 rotationVector(Quaternion q) {
    if (q.w < 0) q = {-q.w, -q.x, -q.y, -q.z};  // the same rotation
    const double s = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    const double scale = s < 1e-12 ? 2 : 2 * std::atan2(s, q.w) / s;
    return {q.x * scale, q.y * scale, q.z * scale};
}

inline Quaternion fromRotationVector(const Vec3& v) {
    const double angle = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (angle < 1e-12) return {};
    const double s = std::sin(angle / 2) / angle;
    return {std::cos(angle / 2), v.x * s, v.y * s, v.z * s};
}

}  // namespace arucotrack
