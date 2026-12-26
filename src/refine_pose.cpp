#include "refine_pose.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "rotation.h"

namespace arucotrack {
namespace {

using Matrix3 = double[3][3];
using Matrix6 = double[6][6];

void toMatrix(const Quaternion& q, Matrix3 r) {
    const double w = q.w, x = q.x, y = q.y, z = q.z;
    r[0][0] = 1 - 2 * (y * y + z * z), r[0][1] = 2 * (x * y - w * z), r[0][2] = 2 * (x * z + w * y);
    r[1][0] = 2 * (x * y + w * z), r[1][1] = 1 - 2 * (x * x + z * z), r[1][2] = 2 * (y * z - w * x);
    r[2][0] = 2 * (x * z - w * y), r[2][1] = 2 * (y * z + w * x), r[2][2] = 1 - 2 * (x * x + y * y);
}

Vec3 times(const Matrix3 r, const Vec3& v) {
    return {r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
            r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
            r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z};
}

Quaternion normalized(const Quaternion& q) {
    const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

// Sum of squared normalised errors; infinite if a point is not in front of the camera.
double cost(const Pose& pose, const Vec3* object, const ImagePoint* image, std::size_t count) {
    Matrix3 r;
    toMatrix(pose.rotation, r);
    double sum = 0;
    for (std::size_t k = 0; k < count; ++k) {
        const Vec3 v = times(r, object[k]);
        const double z = v.z + pose.position.z;
        if (!(z > 0)) return std::numeric_limits<double>::infinity();
        const double dx = (v.x + pose.position.x) / z - image[k].x;
        const double dy = (v.y + pose.position.y) / z - image[k].y;
        sum += dx * dx + dy * dy;
    }
    return sum;
}

// Solves a * x = b for a symmetric positive definite a, of which only the lower triangle is
// read. Returns false if a is not positive definite.
bool solveCholesky(Matrix6 a, const double b[6], double x[6]) {
    double l[6][6] = {};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = a[i][j];
            for (int k = 0; k < j; ++k) s -= l[i][k] * l[j][k];
            if (i == j) {
                if (!(s > 0)) return false;
                l[i][i] = std::sqrt(s);
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    double y[6];
    for (int i = 0; i < 6; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= l[i][k] * y[k];
        y[i] = s / l[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < 6; ++k) s -= l[k][i] * x[k];
        x[i] = s / l[i][i];
    }
    return true;
}

// Turns the rotation by delta[0..2], a rotation vector in the camera's frame, and moves the
// position by delta[3..5].
Pose step(const Pose& pose, const double delta[6]) {
    const Quaternion turn = fromRotationVector({delta[0], delta[1], delta[2]});
    return {{pose.position.x + delta[3], pose.position.y + delta[4], pose.position.z + delta[5]},
            normalized(product(turn, pose.rotation))};
}

constexpr int kMaxIterations = 100;
constexpr int kMaxDampingTries = 20;

}  // namespace

std::optional<Pose> refinePose(const Pose& start, const Vec3* object, const ImagePoint* image,
                               std::size_t count) {
    Pose pose{start.position, normalized(start.rotation)};
    double current = cost(pose, object, image, count);
    if (!std::isfinite(current)) return std::nullopt;

    double lambda = 1e-3;
    for (int iteration = 0; iteration < kMaxIterations && current > 0; ++iteration) {
        // Gauss-Newton normal equations, a = J'J and g = J'r, for a rotation applied in the
        // camera's frame and a move of the position.
        Matrix3 r;
        toMatrix(pose.rotation, r);
        Matrix6 a = {};
        double g[6] = {};
        for (std::size_t k = 0; k < count; ++k) {
            const Vec3 v = times(r, object[k]);
            const double iz = 1 / (v.z + pose.position.z);
            const double u = (v.x + pose.position.x) * iz, w = (v.y + pose.position.y) * iz;
            const double rows[2][6] = {
                {-u * v.y * iz, (v.z + u * v.x) * iz, -v.y * iz, iz, 0, -u * iz},
                {-(v.z + w * v.y) * iz, w * v.x * iz, v.x * iz, 0, iz, -w * iz}};
            const double residuals[2] = {u - image[k].x, w - image[k].y};
            for (int e = 0; e < 2; ++e)
                for (int i = 0; i < 6; ++i) {
                    g[i] += rows[e][i] * residuals[e];
                    for (int j = 0; j <= i; ++j) a[i][j] += rows[e][i] * rows[e][j];
                }
        }
        double minusG[6];
        for (int i = 0; i < 6; ++i) minusG[i] = -g[i];

        // Levenberg-Marquardt: damp the step until it lowers the cost.
        bool improved = false, converged = false;
        double delta[6] = {};
        for (int tries = 0; tries < kMaxDampingTries && !improved; ++tries) {
            Matrix6 damped;
            std::copy(&a[0][0], &a[0][0] + 36, &damped[0][0]);
            for (int i = 0; i < 6; ++i) damped[i][i] += lambda * std::max(a[i][i], 1e-30);
            if (solveCholesky(damped, minusG, delta)) {
                const Pose next = step(pose, delta);
                const double c = cost(next, object, image, count);
                if (c < current) {
                    const double before = current;
                    pose = next;
                    current = c;
                    improved = true;
                    lambda = std::max(lambda / 10, 1e-12);
                    converged = before - c <= 1e-12 * before;  // the cost has stopped falling
                } else {
                    lambda *= 10;
                }
            } else {
                lambda *= 10;
            }
        }
        if (!improved || converged) break;  // no step lowers the cost: at the minimum
        double largest = 0;
        for (int i = 0; i < 6; ++i) largest = std::max(largest, std::abs(delta[i]));
        if (largest < 1e-14) break;
    }
    const Vec3& p = pose.position;
    if (!std::isfinite(p.x + p.y + p.z + pose.rotation.w + pose.rotation.x + pose.rotation.y +
                       pose.rotation.z))
        return std::nullopt;
    return pose;
}

}  // namespace arucotrack
