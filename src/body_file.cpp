// Reads and writes rigid body definitions, such as `make_target --grid` writes.

#include <opencv2/core.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "arucotrack/tracker.h"

namespace arucotrack {
namespace {

// A sequence of `count` numbers, or nothing if the node is anything else.
std::vector<double> numbers(const cv::FileNode& node, std::size_t count) {
    if (!node.isSeq() || node.size() != count) return {};
    std::vector<double> values;
    for (const cv::FileNode& n : node) {
        if (!n.isReal() && !n.isInt()) return {};
        values.push_back(static_cast<double>(n));
    }
    return values;
}

}  // namespace

void saveBodies(const std::string& path, const std::vector<RigidBody>& bodies) {
    try {
        cv::FileStorage file(path, cv::FileStorage::WRITE);
        if (!file.isOpened()) throw std::runtime_error("cannot write body file: " + path);
        // OpenCV would write the comment into JSON too, which JSON does not allow.
        if (file.getFormat() != cv::FileStorage::FORMAT_JSON)
            file.writeComment("Positions in metres and rotations as quaternions (w, x, y, z) "
                              "place each marker in its body's frame.");
        file << "bodies" << "[";
        for (const RigidBody& body : bodies) {
            file << "{" << "id" << body.id << "markers" << "[";
            for (const RigidBody::Marker& m : body.markers) {
                const Vec3& p = m.pose.position;
                const Quaternion& q = m.pose.rotation;
                file << "{" << "id" << m.id << "position" << std::vector<double>{p.x, p.y, p.z}
                     << "rotation" << std::vector<double>{q.w, q.x, q.y, q.z} << "}";
            }
            file << "]" << "}";
        }
        file << "]";
    } catch (const cv::Exception& e) {
        throw std::runtime_error("cannot write body file " + path + ": " + e.what());
    }
}

std::vector<RigidBody> loadBodies(const std::string& path) {
    try {
        cv::FileStorage file(path, cv::FileStorage::READ);
        if (!file.isOpened()) throw std::runtime_error("cannot read body file: " + path);
        const auto invalid = [&](const std::string& what) {
            return std::runtime_error("body file " + path + ": " + what);
        };
        const cv::FileNode list = file["bodies"];
        if (!list.isSeq()) throw invalid("no list of bodies");
        std::vector<RigidBody> bodies;
        for (const cv::FileNode& b : list) {
            if (!b["id"].isInt()) throw invalid("a body has no integer id");
            RigidBody body;
            body.id = static_cast<int>(b["id"]);
            const std::string name = "body " + std::to_string(body.id);
            if (!b["markers"].isSeq()) throw invalid(name + " has no list of markers");
            for (const cv::FileNode& m : b["markers"]) {
                if (!m["id"].isInt()) throw invalid(name + " has a marker with no integer id");
                RigidBody::Marker marker;
                marker.id = static_cast<int>(m["id"]);
                const auto p = numbers(m["position"], 3), q = numbers(m["rotation"], 4);
                if (p.empty() || q.empty())
                    throw invalid(name + ": marker " + std::to_string(marker.id) +
                                  " needs a position of 3 numbers and a rotation of 4");
                marker.pose = {{p[0], p[1], p[2]}, {q[0], q[1], q[2], q[3]}};
                body.markers.push_back(marker);
            }
            bodies.push_back(body);
        }
        return bodies;
    } catch (const cv::Exception& e) {
        throw std::runtime_error("cannot read body file " + path + ": " + e.what());
    }
}

}  // namespace arucotrack
