// Ray-traces markers at known poses, then checks that the tracker recovers them.

#include "arucotrack/tracker.h"
#include "arucotrack/smoothing.h"

#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

#include "calibration.h"
#include "capture_clock.h"
#include "dictionary.h"
#include "optitrack_camera_model.h"
#include "read_retry.h"
#include "refine_pose.h"
#include "rotation.h"
#ifdef ARUCOTRACK_TEST_IMAGE_SOURCE
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include "image_folder_source.h"
#include "video_file_source.h"
#endif

using namespace arucotrack;

namespace {

int failures = 0;

#define CHECK(condition)                                                    \
    do {                                                                    \
        if (!(condition)) {                                                 \
            ++failures;                                                     \
            std::printf("  FAILED line %d: %s\n", __LINE__, #condition);    \
        }                                                                   \
    } while (0)

template <typename Exception>
bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

constexpr double kPi = 3.14159265358979323846;
constexpr double kSize = 0.05;
constexpr int kWidth = 1280, kHeight = 720;
double degrees(double radians) { return radians * 180 / kPi; }

Quaternion multiply(const Quaternion& a, const Quaternion& b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

Quaternion axisAngle(Vec3 axis, double deg) {
    const double half = deg * kPi / 360, s = std::sin(half);
    return {std::cos(half), axis.x * s, axis.y * s, axis.z * s};
}

// Starts from an upright marker facing the camera, then applies camera-axis rotations.
Pose makePose(Vec3 position, double pitch, double yaw, double roll) {
    Quaternion q = axisAngle({1, 0, 0}, 180);
    q = multiply(axisAngle({0, 0, 1}, roll), q);
    q = multiply(axisAngle({1, 0, 0}, pitch), q);
    q = multiply(axisAngle({0, 1, 0}, yaw), q);
    return {position, q};
}

StandardIntrinsics intrinsics(bool distorted) {
    StandardIntrinsics i;
    i.width = kWidth;
    i.height = kHeight;
    i.fx = 1000;
    i.fy = 1005;
    i.cx = 645;
    i.cy = 355;
    if (distorted) {
        i.k1 = -0.25;
        i.k2 = 0.08;
        i.p1 = 0.001;
        i.p2 = -0.0015;
    }
    return i;
}

struct Marker {
    int id;
    Pose pose;
    double marginCells = 1;  ///< White margin around the black square, in cells.
};

cv::Mat render(const std::vector<Marker>& markers, const ICameraModel& camera, double noise = 0,
               std::uint64_t seed = 1) {
    constexpr int kSamples = 4;
    cv::Mat image(kHeight, kWidth, CV_8UC1, cv::Scalar(120));

    struct Plane {
        cv::Mat bits;
        Vec3 origin, x, y, z;
        double margin;
    };
    std::vector<Plane> planes;
    for (const Marker& m : markers) {
        Plane p;
        cv::aruco::generateImageMarker(toOpenCv(Dictionary::Aruco4x4_50), m.id, 6, p.bits, 1);
        p.origin = m.pose.position;
        p.margin = m.marginCells;
        p.x = rotate(m.pose.rotation, {1, 0, 0});
        p.y = rotate(m.pose.rotation, {0, 1, 0});
        p.z = rotate(m.pose.rotation, {0, 0, 1});
        planes.push_back(p);
    }
    const auto dot = [](const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };

    // Undistorting is slow, so find the tiles near a marker first and trace only those.
    constexpr int kTile = 16;
    cv::Mat nearMarker(kHeight / kTile, kWidth / kTile, CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < nearMarker.rows; ++row) {
        for (int col = 0; col < nearMarker.cols; ++col) {
            const Point2 centre =
                camera.pixelToNormalized({(col + 0.5) * kTile, (row + 0.5) * kTile});
            for (const Plane& p : planes) {
                const double dx = centre.x - p.origin.x / p.origin.z;
                const double dy = centre.y - p.origin.y / p.origin.z;
                // The tile's half diagonal is about 0.012 in normalised units.
                const double reach = std::max(1.2, 1.7 * (0.5 + p.margin / 6)) * kSize;
                if (std::hypot(dx, dy) < reach / p.origin.z + 0.02)
                    nearMarker.at<std::uint8_t>(row, col) = 1;
            }
        }
    }
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            if (!nearMarker.at<std::uint8_t>(row / kTile, col / kTile)) continue;
            double sum = 0;
            for (int s = 0; s < kSamples * kSamples; ++s) {
                const double u = col + ((s % kSamples) + 0.5) / kSamples - 0.5;
                const double v = row + ((s / kSamples) + 0.5) / kSamples - 0.5;
                const Point2 n = camera.pixelToNormalized({u, v});
                const Vec3 ray{n.x, n.y, 1};
                double value = 120;
                for (const Plane& p : planes) {
                    const double depth = dot(p.origin, p.z) / dot(ray, p.z);
                    const Vec3 d{ray.x * depth - p.origin.x, ray.y * depth - p.origin.y,
                                 depth - p.origin.z};
                    const double mx = (dot(d, p.x) / kSize + 0.5) * 6;
                    const double my = (0.5 - dot(d, p.y) / kSize) * 6;
                    if (mx < -p.margin || my < -p.margin || mx >= 6 + p.margin || my >= 6 + p.margin)
                        continue;
                    const bool inside = mx >= 0 && my >= 0 && mx < 6 && my < 6;
                    value = inside && p.bits.at<std::uint8_t>(int(my), int(mx)) == 0 ? 20 : 235;
                }
                sum += value;
            }
            image.at<std::uint8_t>(row, col) =
                cv::saturate_cast<std::uint8_t>(sum / (kSamples * kSamples));
        }
    }
    cv::GaussianBlur(image, image, {3, 3}, 0.6);
    if (noise > 0) {
        cv::RNG rng(seed);
        cv::Mat n(image.size(), CV_16SC1);
        rng.fill(n, cv::RNG::NORMAL, 0, noise);
        cv::add(image, n, image, cv::noArray(), CV_8U);
    }
    return image;
}

ImageView view(const cv::Mat& image) {
    return {image.data, image.cols, image.rows, image.step,
            image.channels() == 3 ? PixelFormat::Bgr8 : PixelFormat::Gray8};
}

double distance(const Vec3& a, const Vec3& b) {
    return std::sqrt(std::pow(a.x - b.x, 2) + std::pow(a.y - b.y, 2) + std::pow(a.z - b.z, 2));
}

void checkPoses(const ICameraModel& camera) {
    const Pose poses[] = {
        makePose({0, 0, 0.4}, 30, 0, 0),       makePose({0.05, -0.03, 0.5}, -35, 20, 45),
        makePose({-0.15, 0.08, 0.5}, 20, -40, 90), makePose({0.2, 0.1, 0.6}, 10, 45, 180),
        makePose({-0.2, -0.12, 0.6}, 50, 10, -120), makePose({0.02, 0.02, 0.3}, 60, 0, 10),
        makePose({0, 0, 0.3}, 0, 0, 0),
    };
    for (const Pose& truth : poses) {
        MarkerTracker tracker{TrackerConfig{}};
        const auto found = tracker.process(view(render({{7, truth}}, camera)), camera);
        CHECK(found.size() == 1);
        if (found.size() != 1) continue;
        const double positionError = distance(found[0].pose.position, truth.position);
        const double angleError = degrees(angleBetween(found[0].pose.rotation, truth.rotation));
        std::printf("  z=%.2f m: position error %.2f mm (%.2f%%), rotation error %.2f deg, "
                    "reprojection %.3f px\n",
                    truth.position.z, positionError * 1000,
                    100 * positionError / truth.position.z, angleError,
                    found[0].reprojectionErrorPx);
        CHECK(found[0].id == 7);
        CHECK(positionError < 0.01 * truth.position.z);
        CHECK(angleError < 2.0);
        CHECK(found[0].reprojectionErrorPx < 0.5);
    }
}

void pinholePoses() { checkPoses(StandardCameraModel(intrinsics(false))); }
void distortedPoses() { checkPoses(StandardCameraModel(intrinsics(true))); }

void optitrackPoses() {
    checkPoses(OptiTrackCameraModel({640, 360, 1000, 1002, 0.2, 0.05, 0, -0.0008, 0.0003}));
}

// Intrinsics are the example in OptiTrack's .mcal documentation; the expected
// values come from evaluating its published formula separately, in Python.
void optitrackFormula() {
    const OptiTrackCameraModel model({637.832275390625, 510.441009521484375, 1201.796875,
                                      1203.6328125, 0.107947303735803, -0.099437290976564,
                                      -0.000059653579376, -0.0008229074672, 0.000262822252969});
    const Point2 cases[][2] = {
        {{0, 0}, {-0.5461041716048538, -0.43663627531294813}},
        {{1279, 0}, {0.5493781203930936, -0.4368957719532033}},
        {{100, 900}, {-0.4577466639174366, 0.33090130360356446}},
        {{637.832275390625, 510.441009521484375}, {0, 0}},
        {{1000, 300}, {0.3050047857400431, -0.1770256819401372}},
    };
    for (const auto& [pixel, expected] : cases) {
        const Point2 actual = model.pixelToNormalized(pixel);
        CHECK(std::hypot(actual.x - expected.x, actual.y - expected.y) < 1e-12);
    }
    // project() inverts the formula, out to the corners of the 1280x1024 imager.
    double worst = 0;
    for (double u = 0; u <= 1280; u += 64)
        for (double v = 0; v <= 1024; v += 64) {
            const Point2 n = model.pixelToNormalized({u, v});
            const Point2 back = model.project({2 * n.x, 2 * n.y, 2});
            worst = std::max(worst, std::hypot(back.x - u, back.y - v));
        }
    CHECK(worst < 1e-6);
    CHECK(throws<std::invalid_argument>([] { OptiTrackCameraModel m(OptiTrackIntrinsics{}); }));
}

// The elements and example values of OptiTrack's .mcal documentation, which shows fragments
// only: the root's name is made up, and TangentialX drops the stray "L75" of the page's value.
const char* const kMcal = R"(<?xml version="1.0" encoding="UTF-8"?>
<!-- <Camera Serial="in a comment"> must be ignored -->
<Calibration>
  <Cameras>
    <Camera Serial="M21614">
      <Properties CameraID="1" ImagerIndex="00" Exposure="250" Threshold="200" Enabled="1"/>
      <Attributes DeviceName="Prime 13 #21614" Revision="31" Model="0" Group="0"
                  ImagerPixelWidth="1280" ImagerPixelHeight="1024" RinglightType="2"
                  RinglightWavelength="-1" FilterSwitchType="1"/>
      <IntrinsicStandardCameraModel LensCenterX="637.832275390625000"
          LensCenterY="510.441009521484375" HorizontalFocalLength="1201.796875000000000"
          VerticalFocalLength="1203.632812500000000" k1="0.107947303735803"
          k2="-0.099437290976564" k3="-0.000059653579376" TangentialX="-0.0008229074672"
          TangentialY="0.000262822252969"/>
      <Extrinsic X="1.221071839332581" Y="1.693764686584473" Z="-0.834836781024933"
          OrientMatrix0="-0.684483869006766" OrientMatrix1="-0.344133882888445"
          OrientMatrix2="0.642692542136324" OrientMatrix3="0.188509695729104"
          OrientMatrix4="0.768044864618728" OrientMatrix5="0.612022205927955"
          OrientMatrix6="-0.704234284656498" OrientMatrix7="0.540073102997105"
          OrientMatrix8="-0.460841746951629"/>
      <CameraHardwareFilters ROIIntrusion="0" ROIGuardBand="0" AspectStep="0"></CameraHardwareFilters>
    </Camera>
    <Camera Serial='M21615'>
      <Attributes DeviceName="Bench &amp; rig &#35;2" ImagerPixelWidth="2048" ImagerPixelHeight="2048"/>
      <IntrinsicStandardCameraModel LensCenterX="1024" LensCenterY="1020.5"
          HorizontalFocalLength="1500" VerticalFocalLength="1501" k1="0" k2="0" k3="0"
          TangentialX="0" TangentialY="0"/>
    </Camera>
  </Cameras>
</Calibration>
)";

std::string writeTemp(const std::string& name, const std::string& text) {
    const auto path = (std::filesystem::temp_directory_path() / name).string();
    std::ofstream(path, std::ios::binary) << text;
    return path;
}

// A Motive calibration file gives each camera's lens, which maps pixels as OptiTrack's published
// formula does; files that are not complete calibrations are refused with a reason.
void mcalFiles() {
    const auto path = writeTemp("arucotrack_test.mcal", "\xEF\xBB\xBF" + std::string(kMcal));
    const auto cameras = loadMcal(path);
    std::filesystem::remove(path);
    CHECK(cameras.size() == 2);
    if (cameras.size() == 2) {
        const OptiTrackCamera &a = cameras[0], &b = cameras[1];
        CHECK(a.serial == "M21614" && a.width == 1280 && a.height == 1024);
        CHECK(b.serial == "M21615" && b.width == 2048 && b.height == 2048);
        const OptiTrackIntrinsics& i = a.intrinsics;
        CHECK(i.lensCenterX == 637.832275390625 && i.lensCenterY == 510.441009521484375);
        CHECK(i.horizontalFocalLength == 1201.796875 && i.verticalFocalLength == 1203.6328125);
        CHECK(std::abs(i.k1 - 0.107947303735803) < 1e-15 && std::abs(i.k2 + 0.099437290976564) < 1e-15);
        CHECK(std::abs(i.k3 + 0.000059653579376) < 1e-15);
        CHECK(std::abs(i.tangentialX + 0.0008229074672) < 1e-15);
        CHECK(std::abs(i.tangentialY - 0.000262822252969) < 1e-15);
        CHECK(b.intrinsics.lensCenterY == 1020.5 && b.intrinsics.verticalFocalLength == 1501);
        // Expected values as in optitrack_formula, from the formula evaluated in Python.
        const OptiTrackCameraModel model(i);
        const Point2 n = model.pixelToNormalized({0, 0});
        CHECK(std::hypot(n.x + 0.5461041716048538, n.y + 0.43663627531294813) < 1e-12);
    }

    const std::string camera = R"(<Camera Serial="M1">)";
    const std::string lens = R"(<IntrinsicStandardCameraModel LensCenterX="1" LensCenterY="1"
        HorizontalFocalLength="900" VerticalFocalLength="900" k1="0" k2="0" k3="0"
        TangentialX="0" TangentialY="0"/>)";
    const auto refuses = [](const std::string& text) {
        const auto file = writeTemp("arucotrack_test_bad.mcal", text);
        const bool refused = throws<std::runtime_error>([&] { loadMcal(file); });
        std::filesystem::remove(file);
        return refused;
    };
    CHECK(!refuses("<C>" + camera + lens + "</Camera></C>"));
    CHECK(refuses("<C/>"));                                             // no cameras
    CHECK(refuses("<C>" + camera + "</Camera></C>"));                   // no lens
    CHECK(refuses("<C>" + camera + lens + "</C>"));                     // Camera never closed
    CHECK(refuses("<C>" + camera + lens));                              // nothing closed
    CHECK(refuses("<C>" + camera + std::string(lens).replace(lens.find("\"900\""), 5, "\"9x0\"") +
                  "</Camera></C>"));                                    // not a number
    CHECK(refuses("<C>" + camera + std::string(lens).replace(lens.find("k3=\"0\""), 6, "") +
                  "</Camera></C>"));                                    // k3 missing
    CHECK(refuses("<C>" + camera + "<Bad attr=1/>" + lens + "</Camera></C>"));  // unquoted
    CHECK(refuses(std::string("\xFF\xFE<\0C\0/\0>\0", 10)));          // UTF-16
    CHECK(throws<std::runtime_error>([] { loadMcal("no_such_file.mcal"); }));
}

// Uses the distortion formula written out by hand, independent of OpenCV.
void cameraModelMatchesFormula() {
    const StandardIntrinsics i = intrinsics(true);
    const StandardCameraModel model(i);
    for (double x = -0.6; x <= 0.6; x += 0.15) {
        for (double y = -0.33; y <= 0.33; y += 0.11) {
            const double r2 = x * x + y * y, k = 1 + i.k1 * r2 + i.k2 * r2 * r2;
            const Point2 pixel{
                i.fx * (x * k + 2 * i.p1 * x * y + i.p2 * (r2 + 2 * x * x)) + i.cx,
                i.fy * (y * k + i.p1 * (r2 + 2 * y * y) + 2 * i.p2 * x * y) + i.cy};
            const Point2 projected = model.project({2 * x, 2 * y, 2});
            const Point2 back = model.pixelToNormalized(pixel);
            CHECK(std::hypot(projected.x - pixel.x, projected.y - pixel.y) < 1e-6);
            CHECK(std::hypot(back.x - x, back.y - y) < 1e-5);
        }
    }
}

void multipleMarkersAndCorners() {
    const StandardCameraModel camera(intrinsics(true));
    const std::vector<Marker> markers{{3, makePose({-0.1, 0, 0.5}, 25, 10, 90)},
                                      {11, makePose({0.1, 0.03, 0.6}, -30, 0, 0)}};
    MarkerTracker tracker{TrackerConfig{}};
    const auto found = tracker.process(view(render(markers, camera)), camera);
    CHECK(found.size() == 2);
    for (const auto& o : found) {
        const Marker& truth = o.id == 3 ? markers[0] : markers[1];
        CHECK(o.id == truth.id);
        const double h = kSize / 2;
        const Vec3 expected[] = {{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}};
        for (int k = 0; k < 4; ++k) {
            const Point2 p = camera.project(transform(truth.pose, expected[k]));
            CHECK(std::hypot(p.x - o.corners[k].x, p.y - o.corners[k].y) < 0.5);
        }
    }
}

void imageFormats() {
    const StandardCameraModel camera(intrinsics(false));
    const cv::Mat gray = render({{1, makePose({0, 0, 0.4}, 30, 10, 0)}}, camera);
    cv::Mat colour, padded(kHeight, kWidth + 37, CV_8UC1, cv::Scalar(0));
    cv::cvtColor(gray, colour, cv::COLOR_GRAY2BGR);
    cv::Mat window = padded(cv::Rect(0, 0, kWidth, kHeight));
    gray.copyTo(window);
    const auto run = [&](const cv::Mat& m) {
        return MarkerTracker{TrackerConfig{}}.process(view(m), camera);
    };
    const auto a = run(gray), b = run(colour), c = run(window);
    CHECK(a.size() == 1 && b.size() == 1 && c.size() == 1);
    if (a.size() == 1 && b.size() == 1 && c.size() == 1) {
        CHECK(distance(a[0].pose.position, b[0].pose.position) < 1e-9);
        CHECK(distance(a[0].pose.position, c[0].pose.position) < 1e-9);
    }
    CHECK(run(cv::Mat(kHeight, kWidth, CV_8UC1, cv::Scalar(128))).empty());
}

// IPPE, the closed-form solver for squares, fails on some markers that face the camera squarely:
// centred on the principal point's row or column, both its poses can come back wrong or not
// finite. The tracker must still find them, at the right pose.
void faceOnMarkers() {
    const StandardCameraModel camera(intrinsics(false));
    int found = 0, wrong = 0, total = 0;
    const Vec3 places[] = {{-0.12, 0, 0.5}, {-0.07, 0, 0.5}, {-0.03, 0, 0.5}, {0.02, 0, 0.5},
                           {0.05, 0, 0.5},  {0.09, 0, 0.5},  {0.13, 0, 0.5},  {0, -0.08, 0.5},
                           {0, 0.04, 0.5},  {0, 0.1, 0.5}};
    for (const Vec3& place : places) {
        ++total;
        const Pose truth = makePose(place, 0, 0, 0);
        MarkerTracker tracker{TrackerConfig{}};
        const auto o = tracker.process(view(render({{4, truth}}, camera)), camera);
        if (o.size() != 1) {
            std::printf("  at (%.2f, %.2f): not found\n", place.x, place.y);
            continue;
        }
        ++found;
        const double error = distance(o[0].pose.position, truth.position);
        if (o[0].reprojectionErrorPx < 0.5 && error < 0.005) continue;
        ++wrong;
        std::printf("  at (%.2f, %.2f): %.1f mm off, reprojection %.1f px\n", place.x, place.y,
                    error * 1000, o[0].reprojectionErrorPx);
    }
    std::printf("  %d/%d found, %d wrong\n", found, total, wrong);
    CHECK(found == total);
    CHECK(wrong == 0);
}

// A small, noisy marker eases from a steep tilt to nearly face-on, where the two
// candidate poses become indistinguishable. History should prevent flips.
void historyPreventsFlips() {
    const StandardCameraModel camera(intrinsics(false));
    MarkerTracker tracked{TrackerConfig{}}, memoryless{TrackerConfig{}};
    int trackedFlips = 0, memorylessFlips = 0, ambiguous = 0, seen = 0;
    for (int f = 0; f < 60; ++f) {
        const double pitch = std::max(15.0, 50.0 - f);
        const Pose truth = makePose({0.02, 0.01, 1.8}, pitch, 0, 20);
        const Pose mirrored = makePose({0.02, 0.01, 1.8}, -pitch, 0, 20);
        const auto flipped = [&](const MarkerObservation& o) {
            return angleBetween(o.pose.rotation, mirrored.rotation) <
                   angleBetween(o.pose.rotation, truth.rotation);
        };
        const cv::Mat image = render({{5, truth}}, camera, 4, 100 + f);
        memoryless.reset();
        const auto a = tracked.process(view(image), camera);
        const auto b = memoryless.process(view(image), camera);
        CHECK(a.size() == b.size());
        if (a.size() != 1 || b.size() != 1) continue;
        ++seen;
        ambiguous += a[0].ambiguous;
        trackedFlips += flipped(a[0]);
        memorylessFlips += flipped(b[0]);
    }
    std::printf("  seen %d/60, ambiguous %d, flips: %d with history, %d without\n", seen, ambiguous,
                trackedFlips, memorylessFlips);
    CHECK(seen >= 55);
    CHECK(ambiguous > 0);
    CHECK(trackedFlips == 0);
    CHECK(memorylessFlips > 0);
}

void duplicateIds() {
    const StandardCameraModel camera(intrinsics(false));
    MarkerTracker tracker{TrackerConfig{}};
    const cv::Mat image = render({{2, makePose({-0.1, 0, 0.5}, 30, 0, 0)},
                                  {2, makePose({0.1, 0, 0.5}, -30, 0, 0)}}, camera);
    CHECK(tracker.process(view(image), camera).size() == 2);
    CHECK(tracker.process(view(image), camera).size() == 2);
}

void calibrationFiles() {
    const auto path = (std::filesystem::temp_directory_path() / "arucotrack_test_calib.yml").string();
    StandardIntrinsics i = intrinsics(true);
    i.k3 = 0.0123;
    i.rmsErrorPx = 0.31;
    saveIntrinsics(path, i);
    const StandardIntrinsics j = loadIntrinsics(path);
    std::filesystem::remove(path);
    CHECK(j.width == i.width && j.height == i.height);
    CHECK(j.fx == i.fx && j.fy == i.fy && j.cx == i.cx && j.cy == i.cy);
    CHECK(j.k1 == i.k1 && j.k2 == i.k2 && j.p1 == i.p1 && j.p2 == i.p2 && j.k3 == i.k3);
    CHECK(j.rmsErrorPx == i.rmsErrorPx);
    CHECK(throws<std::runtime_error>([&] { loadIntrinsics(path); }));
}

void invalidInput() {
    TrackerConfig bad;
    bad.markerSizeMeters = 0;
    CHECK(throws<std::invalid_argument>([&] { MarkerTracker t(bad); }));
    CHECK(throws<std::invalid_argument>([] { StandardCameraModel m(StandardIntrinsics{}); }));
    const StandardCameraModel camera(intrinsics(false));
    MarkerTracker tracker{TrackerConfig{}};
    CHECK(throws<std::invalid_argument>([&] { tracker.process(ImageView{}, camera); }));
    const std::uint8_t pixel = 0;
    CHECK(throws<std::invalid_argument>([&] {
        tracker.process({&pixel, 10, 1, 5, PixelFormat::Gray8}, camera);
    }));
    CHECK(parseDictionary("4x4_50") == Dictionary::Aruco4x4_50);
    CHECK(toString(Dictionary::AprilTag36h11) == "apriltag_36h11");
    CHECK(!parseDictionary("nonsense"));
}

// A marker moving sideways is decoded while sharp, then smeared by motion blur that stops it
// decoding. Recovery follows it for at most recoveryFrames frames and stops once it has gone.
// With a one-cell margin, heavy blur merges the margin with the marker's edge; recovery must
// not take the margin's larger outline for the marker.
void recoversBlurredMarkers() {
    const StandardCameraModel camera(intrinsics(false));
    constexpr int kBlurred = 6;
    std::vector<Vec3> truth;
    std::vector<cv::Mat> wide, narrow;  // margins of 1.5 cells, as make_target prints, and 1
    for (int f = 0; f <= kBlurred; ++f) {
        truth.push_back({-0.09 + 0.012 * f, 0.02, 0.5});  // 24 px per frame
        const Pose pose = makePose(truth.back(), 10, 15, 5);
        wide.push_back(render({{3, pose, 1.5}}, camera));
        narrow.push_back(render({{3, pose, 1.0}}, camera));
    }
    const cv::Mat empty(kHeight, kWidth, CV_8UC1, cv::Scalar(120));

    struct Result {
        int found = 0, recovered = 0, recoveredLate = 0;
        double worstErrorM = 0;
    };
    const auto run = [&](const std::vector<cv::Mat>& sharp, int blurPx, int recoveryFrames) {
        TrackerConfig config;
        config.recoveryFrames = recoveryFrames;
        MarkerTracker tracker(config);
        Result r;
        int lastDecoded = 0;
        for (int f = 0; f <= kBlurred; ++f) {
            cv::Mat image = sharp[f].clone();
            if (f > 0) cv::blur(image, image, {blurPx, 1});  // horizontal smear
            const auto observed = tracker.process(view(image), camera);
            for (const auto& o : observed) {
                if (o.id != 3) continue;
                ++r.found;
                if (!o.recovered) {
                    lastDecoded = f;
                    continue;
                }
                ++r.recovered;
                if (f - lastDecoded > recoveryFrames) ++r.recoveredLate;
                r.worstErrorM = std::max(r.worstErrorM, distance(o.pose.position, truth[f]));
            }
        }
        CHECK(tracker.process(view(empty), camera).empty());
        return r;
    };

    const Result off = run(wide, 16, 0), on = run(wide, 16, 10), limited = run(wide, 16, 2);
    std::printf("  16 px blur: found %d/%d without recovery, %d/%d with (%d recovered, worst %.1f mm)\n",
                off.found, kBlurred + 1, on.found, kBlurred + 1, on.recovered,
                on.worstErrorM * 1000);
    CHECK(off.recovered == 0);
    CHECK(off.found < kBlurred + 1);  // otherwise this test exercises nothing
    CHECK(on.found == kBlurred + 1);
    // Taking the margin's outline for the marker would put it about 150 mm off.
    CHECK(on.worstErrorM < 0.05);
    CHECK(limited.recoveredLate == 0);
    CHECK(limited.found < on.found);

    for (const int blur : {24, 32}) {
        const Result heavy = run(wide, blur, 10);
        std::printf("  %d px blur: found %d/%d (%d recovered, worst %.1f mm)\n", blur, heavy.found,
                    kBlurred + 1, heavy.recovered, heavy.worstErrorM * 1000);
        CHECK(heavy.worstErrorM < 0.05);
    }
    const Result merged = run(narrow, 22, 10);
    std::printf("  one-cell margin, 22 px blur: %d recovered, worst %.1f mm\n", merged.recovered,
                merged.worstErrorM * 1000);
    CHECK(merged.worstErrorM < 0.05);
}

// A marker that starts from rest and keeps moving, smeared by its whole move between frames as in
// a webcam's long exposure, is followed however long it goes without decoding, on a cluttered and
// noisy background, and dropped as soon as it has gone.
void followsLongMotion() {
    const StandardCameraModel camera(intrinsics(false));
    constexpr int kStill = 2, kFrames = 18;
    for (const int speedPx : {28, 40}) {
        cv::RNG rng(static_cast<std::uint64_t>(speedPx));
        cv::Mat clutter(kHeight, kWidth, CV_8UC1, cv::Scalar(120));
        for (int i = 0; i < 60; ++i) {
            const cv::Point at(rng.uniform(0, kWidth), rng.uniform(0, kHeight));
            const cv::Size size(rng.uniform(10, 120), rng.uniform(10, 120));
            cv::rectangle(clutter, {at, size}, cv::Scalar(rng.uniform(15, 240)), cv::FILLED);
        }
        MarkerTracker tracker{TrackerConfig{}};
        int found = 0, decoded = 0;
        double worstPx = 0;
        const auto process = [&](cv::Mat image) {
            cv::Mat noise(image.size(), CV_16SC1);
            rng.fill(noise, cv::RNG::NORMAL, 0, 4);
            cv::add(image, noise, image, cv::noArray(), CV_8U);
            return tracker.process(view(image), camera);
        };
        // 100 px across at 0.5 m; it turns back halfway to stay in the image.
        const auto startPx = [&](int f) {
            const int moved = std::max(0, f - kStill), half = (kFrames - kStill) / 2;
            return -220 + speedPx * std::min(moved, 2 * half - moved);
        };
        for (int f = 0; f < kFrames; ++f) {
            const double middlePx = 0.5 * (startPx(f) + startPx(f + 1));
            const Vec3 truth{middlePx * 0.5 / 1000, 0.02, 0.5};
            const Pose pose = makePose(truth, 10, 15, 5);
            cv::Mat image = render({{3, pose, 1.5}}, camera);
            // Where the marker and its margin are, by the difference from the plain background.
            cv::Mat covered = image != 120;
            cv::morphologyEx(covered, covered, cv::MORPH_CLOSE, cv::Mat::ones(9, 9, CV_8U));
            cv::Mat scene = clutter.clone();
            image.copyTo(scene, covered);
            if (const int smear = std::abs(startPx(f + 1) - startPx(f)); smear > 0) {
                cv::Mat smeared, mask;
                cv::blur(scene, smeared, {smear + 1, 1});
                cv::dilate(covered, mask, cv::Mat::ones(1, smear + 1, CV_8U));
                smeared.copyTo(scene, mask);
            }
            for (const auto& o : process(scene)) {
                CHECK(o.id == 3);
                if (o.id != 3) continue;
                ++found;
                decoded += !o.recovered;
                for (int k = 0; k < 4; ++k) {
                    const double x = (k == 1 || k == 2 ? 0.5 : -0.5) * kSize;
                    const double y = (k < 2 ? 0.5 : -0.5) * kSize;
                    const Point2 p = camera.project(transform(pose, {x, y, 0}));
                    worstPx = std::max(worstPx, std::hypot(p.x - o.corners[k].x, p.y - o.corners[k].y));
                }
            }
        }
        std::printf("  %d px per frame: found %d/%d, %d decoded, worst corner %.1f px\n", speedPx,
                    found, kFrames, decoded, worstPx);
        CHECK(found == kFrames);
        CHECK(worstPx < 0.15 * 100);
        CHECK(decoded < kFrames - 10);  // otherwise this test exercises little
        CHECK(process(clutter.clone()).empty());
    }
}

const MarkerObservation* findId(const std::vector<MarkerObservation>& found, int id) {
    for (const MarkerObservation& o : found)
        if (o.id == id) return &o;
    return nullptr;
}

// A marker that moves slowly enough to decode is still smeared, which shifts the corners that
// OpenCV finds; fitting its pattern, smeared by its motion, puts them right.
void correctsSmearedCorners() {
    const StandardCameraModel camera(intrinsics(false));
    TrackerConfig plain;
    plain.cornerRefinement = CornerRefinement::None;
    MarkerTracker uncorrected{plain}, corrected{TrackerConfig{}};
    double worstBefore = 0, worst = 0;
    int decoded = 0;
    for (int f = 0; f < 6; ++f) {
        constexpr int kSpeedPx = 10;
        const Pose pose = makePose({(-100 + kSpeedPx * f) * 0.5 / 1000, 0.02, 0.5}, 10, 15, 5);
        cv::Mat image = render({{3, pose, 1.5}}, camera, 2, f + 1);
        cv::blur(image, image, {kSpeedPx + 1, 1});
        const auto worstCorner = [&](MarkerTracker& tracker) {
            const auto found = tracker.process(view(image), camera);
            const MarkerObservation* o = findId(found, 3);
            CHECK(o);
            if (!o) return 0.0;
            decoded += !o->recovered;
            double error = 0;
            for (int k = 0; k < 4; ++k) {
                const double x = (k == 1 || k == 2 ? 0.5 : -0.5) * kSize, y = (k < 2 ? 0.5 : -0.5) * kSize;
                const Point2 p = camera.project(transform(pose, {x, y, 0}));
                error = std::max(error, std::hypot(p.x - o->corners[k].x, p.y - o->corners[k].y));
            }
            return error;
        };
        const double before = worstCorner(uncorrected), after = worstCorner(corrected);
        if (f == 0) continue;  // its motion is not known yet
        worstBefore = std::max(worstBefore, before);
        worst = std::max(worst, after);
    }
    std::printf("  worst corner %.2f px, %.2f px uncorrected\n", worst, worstBefore);
    CHECK(decoded == 12);
    CHECK(worst < 0.5);
    CHECK(worstBefore > 2 * worst);
}

// With minMarkerSidePx, markers at least that size are found as accurately as without it, in a
// shrunk image, and recovery still follows them through blur. Below 58 px the setting changes
// nothing.
void smallestMarkerSide() {
    const StandardCameraModel camera(intrinsics(false));
    struct Case {
        Pose truth;
        std::vector<double> sides;
    };
    const Case cases[] = {
        {makePose({0, 0, 0.4}, 30, 0, 0), {50, 60, 80}},             // 125 by 108 px
        {makePose({0.05, -0.03, 0.5}, -35, 20, 45), {50, 60, 80}},   // about 100 by 80 px
        {makePose({-0.12, 0.06, 0.45}, 20, -30, 90), {50, 60, 80}},  // about 110 by 95 px
        {makePose({0.02, 0.02, 0.3}, 0, 0, 10), {80, 150}},          // 167 px
    };
    for (const Case& c : cases) {
        const cv::Mat image = render({{7, c.truth}}, camera, 2, 7);
        MarkerTracker full{TrackerConfig{}};
        const auto reference = full.process(view(image), camera);
        CHECK(reference.size() == 1);
        for (const double side : c.sides) {
            TrackerConfig config;
            config.minMarkerSidePx = side;
            MarkerTracker tracker(config);
            const auto found = tracker.process(view(image), camera);
            CHECK(found.size() == 1);
            if (found.size() != 1 || reference.size() != 1) continue;
            const double z = c.truth.position.z;
            const double positionError = distance(found[0].pose.position, c.truth.position);
            const double fullError = distance(reference[0].pose.position, c.truth.position);
            const double angleError = degrees(angleBetween(found[0].pose.rotation, c.truth.rotation));
            std::printf("  z=%.2f m, from %3.0f px: position error %.2f mm (%.2f at full size), "
                        "rotation error %.2f deg, reprojection %.3f px\n",
                        z, side, positionError * 1000, fullError * 1000, angleError,
                        found[0].reprojectionErrorPx);
            CHECK(found[0].id == 7);
            CHECK(positionError < 0.01 * z);
            CHECK(angleError < 2.0);
            CHECK(found[0].reprojectionErrorPx < 0.5);
            if (side < 58) CHECK(distance(found[0].pose.position, reference[0].pose.position) == 0);
        }
    }

    // A marker about 100 px across, sharp and then smeared by 16 px as it moves.
    TrackerConfig config;
    config.minMarkerSidePx = 60;
    MarkerTracker tracker(config);
    int found = 0, recovered = 0;
    double worst = 0;
    for (int f = 0; f < 3; ++f) {
        const Vec3 truth{-0.09 + 0.012 * f, 0.02, 0.5};
        cv::Mat image = render({{3, makePose(truth, 10, 15, 5), 1.5}}, camera);
        if (f > 0) cv::blur(image, image, {16, 1});
        for (const auto& o : tracker.process(view(image), camera)) {
            if (o.id != 3) continue;
            ++found;
            recovered += o.recovered;
            worst = std::max(worst, distance(o.pose.position, truth));
        }
    }
    std::printf("  through blur from 60 px: found %d/3, %d recovered, worst %.1f mm\n", found,
                recovered, worst * 1000);
    CHECK(found == 3);
    CHECK(recovered == 2);
    CHECK(worst < 0.05);

    for (const double bad : {-1.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
        TrackerConfig c;
        c.minMarkerSidePx = bad;
        CHECK(throws<std::invalid_argument>([&] { MarkerTracker t(c); }));
    }
}

// Every marker type parses by name, and its first and last IDs are found face-on.
void allDictionaries() {
    const StandardCameraModel camera(intrinsics(false));
    const std::vector<std::string> names = dictionaryNames();
    CHECK(names.size() == 22);
    for (const std::string& name : names) {
        const auto dictionary = parseDictionary(name);
        CHECK(dictionary && toString(*dictionary) == name);
        if (!dictionary) continue;
        TrackerConfig config;
        config.dictionary = *dictionary;
        MarkerTracker tracker(config);
        const cv::aruco::Dictionary cvDictionary = toOpenCv(*dictionary);
        for (const int id : {0, cvDictionary.bytesList.rows - 1}) {
            cv::Mat image(kHeight, kWidth, CV_8UC1, cv::Scalar(235));
            cv::Mat marker;
            cv::aruco::generateImageMarker(cvDictionary, id, 252, marker, 1);
            marker.copyTo(image(cv::Rect(514, 234, 252, 252)));
            const auto found = tracker.process(view(image), camera);
            const bool ok = found.size() == 1 && found[0].id == id;
            if (!ok) std::printf("  %s: ID %d not found\n", name.c_str(), id);
            CHECK(ok);
        }
    }
}

// A flat grid of markers centred on the body's origin, cols by rows with centres `pitch` apart
// and IDs from firstId along each row from the top left: the layout of make_target --grid.
RigidBody grid(int id, int firstId, int cols, int rows, double pitch) {
    RigidBody body;
    body.id = id;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            body.markers.push_back(
                {firstId + r * cols + c,
                 {{(c - (cols - 1) / 2.0) * pitch, ((rows - 1) / 2.0 - r) * pitch, 0}, {}}});
    return body;
}

// Two markers on each page of an open book that faces the camera, the pages turned 30 degrees
// either way about the spine (the body's Y axis): markers that are not all in one plane.
RigidBody book(int id, int firstId) {
    RigidBody body;
    body.id = id;
    const double along = 0.05, angle = 30 * kPi / 180;
    for (int page = 0; page < 2; ++page) {
        const double side = page == 0 ? -1 : 1;
        for (int row = 0; row < 2; ++row)
            body.markers.push_back(
                {firstId + 2 * page + row,
                 {{side * along * std::cos(angle), row == 0 ? 0.04 : -0.04, along * std::sin(angle)},
                  axisAngle({0, 1, 0}, -side * 30)}});
    }
    return body;
}

// The markers of `body`, posed as the body is at `pose`, for render().
std::vector<Marker> place(const RigidBody& body, const Pose& pose, double marginCells = 1.5) {
    std::vector<Marker> markers;
    for (const RigidBody::Marker& m : body.markers)
        markers.push_back({m.id, compose(pose, m.pose), marginCells});
    return markers;
}

// Every marker of a body counts towards its pose, which is unambiguous and more accurate than
// any one marker's.
void checkBodyPoses(const RigidBody& body) {
    const StandardCameraModel camera(intrinsics(true));
    const Pose poses[] = {
        makePose({0, 0, 0.5}, 20, 10, 0),          makePose({0.05, -0.03, 0.6}, -35, 20, 45),
        makePose({-0.1, 0.05, 0.7}, 10, -40, 90),  makePose({0.1, 0.05, 0.8}, 45, 15, 170),
        makePose({0, 0, 0.6}, 0, 0, 0),
    };
    TrackerConfig config;
    config.bodies = {body};
    std::vector<int> ids;
    for (const auto& m : body.markers) ids.push_back(m.id);
    for (const Pose& truth : poses) {
        MarkerTracker tracker(config);
        const auto markers = tracker.process(view(render(place(body, truth), camera)), camera);
        const auto& found = tracker.bodyObservations();
        CHECK(markers.size() == body.markers.size());
        CHECK(found.size() == 1);
        if (found.size() != 1) continue;
        const BodyObservation& b = found[0];
        double worstMarkerDeg = 0;
        for (const auto& o : markers)
            for (const auto& m : body.markers)
                if (m.id == o.id)
                    worstMarkerDeg = std::max(
                        worstMarkerDeg,
                        degrees(angleBetween(o.pose.rotation, compose(truth, m.pose).rotation)));
        const double positionError = distance(b.pose.position, truth.position);
        const double angleError = degrees(angleBetween(b.pose.rotation, truth.rotation));
        std::printf("  body %d at z=%.2f m: position error %.2f mm, rotation error %.2f deg "
                    "(markers up to %.2f), reprojection %.3f px\n",
                    b.id, truth.position.z, positionError * 1000, angleError, worstMarkerDeg,
                    b.reprojectionErrorPx);
        CHECK(b.id == body.id);
        CHECK(b.markerIds == ids);
        CHECK(!b.ambiguous && !b.recovered);
        CHECK(positionError < 0.005 * truth.position.z);
        CHECK(angleError < 0.5);
        CHECK(angleError <= worstMarkerDeg);
        CHECK(b.reprojectionErrorPx < 0.5);
    }
}

void flatBodyPoses() { checkBodyPoses(grid(1, 0, 3, 2, 1.5 * kSize)); }
void bookBodyPoses() { checkBodyPoses(book(2, 10)); }

// Far away and nearly face-on, a small marker fits two poses about equally well and, without
// history, often takes the wrong one. A body whose markers are not all in one plane is never
// ambiguous. A flat grid, three times as wide as a marker, still is in its most face-on views,
// less often than its markers; history then keeps it from flipping, as it does for markers.
// Wherever a body is unambiguous it is right, and so are its markers.
void checkBodyAmbiguity(const RigidBody& body, bool flat) {
    const StandardCameraModel camera(intrinsics(false));
    TrackerConfig config;
    config.bodies = {body};
    MarkerTracker tracked(config);
    int seen = 0, markerAmbiguous = 0, bodyAmbiguous = 0, plainFlips = 0;
    int confidentFlips = 0, settledFlips = 0, trackedFlips = 0, outliers = 0;
    std::string ambiguousPitches;
    for (int f = 0; f < 36; ++f) {
        const double pitch = 50.0 - f;
        const Pose truth = makePose({0.02, 0.01, 1.8}, pitch, 0, 20);
        // A flip: the pose not taken was the right one.
        const auto flipped = [](const Pose& pose, const std::optional<Pose>& other,
                                const Quaternion& right) {
            return other && angleBetween(other->rotation, right) < angleBetween(pose.rotation, right);
        };
        const auto markerFlips = [&](const std::vector<MarkerObservation>& observations) {
            int flips = 0;
            for (const auto& o : observations)
                for (const auto& m : body.markers)
                    if (m.id == o.id)
                        flips += flipped(o.pose, o.alternatePose, compose(truth, m.pose).rotation);
            return flips;
        };
        const cv::Mat image = render(place(body, truth), camera, 4, 300 + f);
        // New trackers, so that no history helps.
        MarkerTracker plain{TrackerConfig{}}, withBody(config);
        const auto alone = plain.process(view(image), camera);
        const auto onBody = withBody.process(view(image), camera);
        tracked.process(view(image), camera);
        const auto& found = withBody.bodyObservations();
        const auto& foundTracked = tracked.bodyObservations();
        if (found.size() != 1 || foundTracked.size() != 1) continue;
        ++seen;
        plainFlips += markerFlips(alone);
        for (const auto& o : alone) markerAmbiguous += o.ambiguous;
        const BodyObservation& b = found[0];
        trackedFlips += flipped(foundTracked[0].pose, foundTracked[0].alternatePose, truth.rotation);
        outliers += static_cast<int>(b.outlierMarkerIds.size() + foundTracked[0].outlierMarkerIds.size());
        if (b.ambiguous) {
            ++bodyAmbiguous;
            ambiguousPitches += cv::format(" %.0f", pitch);
            continue;
        }
        confidentFlips += flipped(b.pose, b.alternatePose, truth.rotation);
        settledFlips += markerFlips(onBody);
    }
    std::printf("  body %d: seen %d/36, ambiguous %d (at pitch%s), markers ambiguous %d; "
                "flips: markers alone %d, unambiguous body %d, its markers %d, body with "
                "history %d\n",
                body.id, seen, bodyAmbiguous,
                ambiguousPitches.empty() ? " -" : ambiguousPitches.c_str(), markerAmbiguous,
                plainFlips, confidentFlips, settledFlips, trackedFlips);
    CHECK(seen == 36);
    CHECK(markerAmbiguous > 0);
    CHECK(plainFlips > 0);  // otherwise this test exercises nothing
    CHECK(bodyAmbiguous * 4 <= seen);
    if (!flat) CHECK(bodyAmbiguous == 0);
    CHECK(confidentFlips == 0);
    CHECK(settledFlips == 0);
    CHECK(trackedFlips == 0);
    CHECK(outliers == 0);  // small, noisy markers still all count
}

void flatBodyAmbiguity() { checkBodyAmbiguity(grid(1, 0, 3, 3, 1.5 * kSize), true); }
void bookBodyAmbiguity() { checkBodyAmbiguity(book(2, 10), false); }

// Markers out of view, or seen twice, are left out. One marker alone still gives the body's
// pose, as that marker's pose moved by its place on the body.
void bodyFromSomeMarkers() {
    const StandardCameraModel camera(intrinsics(true));
    TrackerConfig config;
    config.bodies = {grid(1, 0, 3, 2, 1.5 * kSize)};
    const RigidBody& body = config.bodies[0];
    const Pose truth = makePose({0.02, 0, 0.6}, 25, -15, 10);
    const auto markers = place(body, truth);

    MarkerTracker tracker(config);
    tracker.process(view(render({markers[0], markers[4]}, camera)), camera);
    CHECK(tracker.bodyObservations().size() == 1);
    if (tracker.bodyObservations().size() == 1) {
        const BodyObservation& b = tracker.bodyObservations()[0];
        CHECK((b.markerIds == std::vector<int>{0, 4}));
        CHECK(distance(b.pose.position, truth.position) < 0.005 * truth.position.z);
        CHECK(degrees(angleBetween(b.pose.rotation, truth.rotation)) < 1);
    }

    MarkerTracker single(config);
    const auto found = single.process(view(render({markers[5]}, camera)), camera);
    CHECK(found.size() == 1 && single.bodyObservations().size() == 1);
    if (found.size() == 1 && single.bodyObservations().size() == 1) {
        const Pose expected = compose(found[0].pose, inverse(body.markers[5].pose));
        const BodyObservation& b = single.bodyObservations()[0];
        CHECK((b.markerIds == std::vector<int>{5}));
        CHECK(distance(b.pose.position, expected.position) < 1e-6);
        CHECK(angleBetween(b.pose.rotation, expected.rotation) < 1e-5);
    }

    // A second marker 0 elsewhere: neither can be placed on the body.
    MarkerTracker twice(config);
    twice.process(view(render({markers[0], markers[1], {0, makePose({-0.25, 0.15, 0.6}, 0, 0, 0)}},
                              camera)), camera);
    CHECK(twice.bodyObservations().size() == 1);
    if (twice.bodyObservations().size() == 1)
        CHECK((twice.bodyObservations()[0].markerIds == std::vector<int>{1}));
    twice.process(view(cv::Mat(kHeight, kWidth, CV_8UC1, cv::Scalar(120))), camera);
    CHECK(twice.bodyObservations().empty());
}

// A marker with one of a body's IDs that is not on the body, such as another object's, is left
// out of the body's pose, which it would otherwise drag away. When the only two markers in view
// disagree, the body is found only from where it was last seen.
void bodyIgnoresOutliers() {
    const StandardCameraModel camera(intrinsics(true));
    TrackerConfig config;
    config.bodies = {grid(1, 0, 3, 2, 1.5 * kSize)};
    const Pose truth = makePose({0.03, 0, 0.6}, 20, -15, 10);
    auto markers = place(config.bodies[0], truth);
    markers[5].pose = makePose({-0.3, 0.12, 0.7}, -20, 30, 0);  // on something else
    const cv::Mat image = render(markers, camera);

    TrackerConfig trusting = config;
    trusting.bodyOutlierFraction = std::numeric_limits<double>::infinity();
    MarkerTracker tracker(config), naive(trusting);
    tracker.process(view(image), camera);
    naive.process(view(image), camera);
    CHECK(tracker.bodyObservations().size() == 1 && naive.bodyObservations().size() == 1);
    if (tracker.bodyObservations().size() == 1 && naive.bodyObservations().size() == 1) {
        const BodyObservation &b = tracker.bodyObservations()[0], &n = naive.bodyObservations()[0];
        const double error = distance(b.pose.position, truth.position);
        const double naiveError = distance(n.pose.position, truth.position);
        std::printf("  stray marker 5: body %.2f mm off when left out, %.1f mm when counted\n",
                    error * 1000, naiveError * 1000);
        CHECK((b.markerIds == std::vector<int>{0, 1, 2, 3, 4}));
        CHECK((b.outlierMarkerIds == std::vector<int>{5}));
        CHECK(error < 0.005 * truth.position.z);
        CHECK(degrees(angleBetween(b.pose.rotation, truth.rotation)) < 0.5);
        CHECK(n.outlierMarkerIds.empty());
        CHECK(naiveError > 10 * error);  // otherwise this test exercises nothing
    }

    const cv::Mat split = render({markers[0], markers[5]}, camera);
    MarkerTracker fresh(config);
    fresh.process(view(split), camera);
    CHECK(fresh.bodyObservations().empty());
    MarkerTracker seen(config);
    seen.process(view(image), camera);
    seen.process(view(split), camera);
    CHECK(seen.bodyObservations().size() == 1);
    if (seen.bodyObservations().size() == 1) {
        const BodyObservation& b = seen.bodyObservations()[0];
        CHECK((b.markerIds == std::vector<int>{0}));
        CHECK((b.outlierMarkerIds == std::vector<int>{5}));
        CHECK(distance(b.pose.position, truth.position) < 0.01 * truth.position.z);
    }
}

// A grid smeared by motion blur is followed through its recovered markers.
void bodyThroughBlur() {
    const StandardCameraModel camera(intrinsics(false));
    TrackerConfig config;
    config.bodies = {grid(1, 0, 2, 1, 1.5 * kSize)};
    MarkerTracker tracker(config);
    int found = 0, recovered = 0, outliers = 0;
    double worstErrorM = 0;
    for (int f = 0; f <= 4; ++f) {
        const Pose truth = makePose({-0.06 + 0.012 * f, 0.02, 0.5}, 10, 15, 5);
        cv::Mat image = render(place(config.bodies[0], truth), camera);
        if (f > 0) cv::blur(image, image, {16, 1});
        tracker.process(view(image), camera);
        for (const auto& b : tracker.bodyObservations()) {
            ++found;
            recovered += b.recovered;
            outliers += static_cast<int>(b.outlierMarkerIds.size());
            worstErrorM = std::max(worstErrorM, distance(b.pose.position, truth.position));
        }
    }
    std::printf("  found %d/5, %d recovered, worst %.1f mm\n", found, recovered, worstErrorM * 1000);
    CHECK(found == 5);
    CHECK(recovered > 0);
    CHECK(outliers == 0);
    CHECK(worstErrorM < 0.05);
}

void bodyConfigAndFiles() {
    const Pose p = makePose({0.1, -0.2, 0.7}, 20, 30, 40);
    const Pose identity = compose(p, inverse(p));
    CHECK(distance(identity.position, {}) < 1e-12 && angleBetween(identity.rotation, {}) < 1e-9);
    CHECK(distance(transform(inverse(p), transform(p, {1, 2, 3})), {1, 2, 3}) < 1e-12);

    const std::vector<RigidBody> bodies{grid(1, 0, 2, 2, 0.075), book(2, 10)};
    for (const char* extension : {".yml", ".json"}) {
        const auto path =
            (std::filesystem::temp_directory_path() / (std::string("arucotrack_test_bodies") + extension))
                .string();
        saveBodies(path, bodies);
        const auto loaded = loadBodies(path);
        std::filesystem::remove(path);
        CHECK(loaded.size() == bodies.size());
        for (std::size_t i = 0; i < std::min(loaded.size(), bodies.size()); ++i) {
            CHECK(loaded[i].id == bodies[i].id);
            CHECK(loaded[i].markers.size() == bodies[i].markers.size());
            for (std::size_t j = 0; j < std::min(loaded[i].markers.size(), bodies[i].markers.size()); ++j) {
                const auto &a = loaded[i].markers[j], &b = bodies[i].markers[j];
                CHECK(a.id == b.id);
                CHECK(a.pose.position.x == b.pose.position.x && a.pose.position.y == b.pose.position.y &&
                      a.pose.position.z == b.pose.position.z);
                CHECK(a.pose.rotation.w == b.pose.rotation.w && a.pose.rotation.x == b.pose.rotation.x &&
                      a.pose.rotation.y == b.pose.rotation.y && a.pose.rotation.z == b.pose.rotation.z);
            }
        }
        CHECK(throws<std::runtime_error>([&] { loadBodies(path); }));
    }
    const auto calibration = (std::filesystem::temp_directory_path() / "arucotrack_test_nobodies.yml").string();
    saveIntrinsics(calibration, intrinsics(false));
    CHECK(throws<std::runtime_error>([&] { loadBodies(calibration); }));
    std::filesystem::remove(calibration);

    const auto rejects = [](const std::function<void(std::vector<RigidBody>&)>& spoil) {
        std::vector<RigidBody> b{grid(1, 0, 2, 1, 0.075), grid(2, 5, 2, 1, 0.075)};
        spoil(b);
        TrackerConfig config;
        config.bodies = b;
        return throws<std::invalid_argument>([&] { MarkerTracker t(config); });
    };
    CHECK(!rejects([](auto&) {}));
    CHECK(!rejects([](auto& b) { b[0].markers[0].pose.rotation = {2, 0, 0, 0}; }));
    CHECK(rejects([](auto& b) { b[1].id = 1; }));
    CHECK(rejects([](auto& b) { b[1].markers[0].id = 0; }));
    CHECK(rejects([](auto& b) { b[0].markers[1].id = 0; }));
    CHECK(rejects([](auto& b) { b[0].markers.clear(); }));
    CHECK(rejects([](auto& b) { b[0].markers[0].id = -1; }));
    CHECK(rejects([](auto& b) { b[0].markers[0].pose.rotation = {0, 0, 0, 0}; }));
    CHECK(rejects([](auto& b) { b[0].markers[0].pose.position.x = std::nan(""); }));
    TrackerConfig noOutliers;
    noOutliers.bodyOutlierFraction = 0;
    CHECK(throws<std::invalid_argument>([&] { MarkerTracker t(noOutliers); }));
}

// A pose with Gaussian noise: in metres on each axis, and in degrees about a random axis.
Pose noisy(const Pose& truth, double positionSigma, double rotationSigmaDeg, cv::RNG& rng);

// Searching the whole image only every few frames, and in between only around the markers of
// the frame before and where the image changed, finds those as a search of every frame does. A marker
// that comes into view elsewhere is found at once, as it changes the image, one that jumps away is found in the same
// frame, and one blurred by motion is recovered as before.
void searchesNearMarkers() {
    const StandardCameraModel camera(intrinsics(false));
    TrackerConfig sometimes;
    sometimes.searchWholeImageEvery = 4;
    TrackerConfig always;
    always.searchWholeImageEvery = 1;
    MarkerTracker everywhere{always}, near{sometimes};
    double worstCornerPx = 0;
    for (int f = 1; f <= 8; ++f) {  // the tracker's frames 1 to 8; 1 and 5 search everywhere
        // Marker 7 moves 40 pixels a frame; marker 9 comes into view in frame 2, far from it.
        std::vector<Marker> markers{{7, makePose({-0.15 + 0.02 * f, 0.01, 0.5}, 20, -15, 30)}};
        if (f >= 2) markers.push_back({9, makePose({0.2, -0.12, 0.5}, -10, 25, 0)});
        const cv::Mat image = render(markers, camera, 2, f);
        const auto all = everywhere.process(view(image), camera);
        const auto some = near.process(view(image), camera);
        const MarkerObservation *a = findId(all, 7), *b = findId(some, 7);
        CHECK(a && b);
        if (a && b)
            for (int k = 0; k < 4; ++k)
                worstCornerPx = std::max(worstCornerPx, std::hypot(a->corners[k].x - b->corners[k].x,
                                                                   a->corners[k].y - b->corners[k].y));
        CHECK((findId(all, 9) != nullptr) == (f >= 2));
        CHECK((findId(some, 9) != nullptr) == (f >= 2));
    }
    std::printf("  moving marker: corners at most %.2g px from a search of every frame\n",
                worstCornerPx);
    CHECK(worstCornerPx < 1e-3);

    // Marker 7 jumps across the image in frame 4, which finds it there all the same.
    sometimes.searchWholeImageEvery = 10;
    MarkerTracker jumping{sometimes};
    for (int f = 1; f <= 5; ++f) {
        const double x = f < 4 ? -0.1 : 0.15;
        const auto found =
            jumping.process(view(render({{7, makePose({x, 0, 0.5}, 20, 0, 0)}}, camera, 2, f)), camera);
        CHECK(found.size() == 1 && findId(found, 7) != nullptr);
    }

    // Under motion blur, recovery follows the marker as it does with a search of every frame.
    MarkerTracker blurredEverywhere{always}, blurredNear{sometimes};
    int recoveredBoth = 0;
    for (int f = 1; f <= 6; ++f) {
        cv::Mat image = render({{3, makePose({-0.09 + 0.012 * f, 0.02, 0.5}, 10, 15, 5), 1.5}}, camera);
        if (f > 1) cv::blur(image, image, {16, 1});
        const auto all = blurredEverywhere.process(view(image), camera);
        const auto some = blurredNear.process(view(image), camera);
        const MarkerObservation *a = findId(all, 3), *b = findId(some, 3);
        CHECK((a != nullptr) == (b != nullptr));
        if (!a || !b) continue;
        CHECK(a->recovered == b->recovered);
        CHECK(distance(a->pose.position, b->pose.position) < 1e-6);
        recoveredBoth += a->recovered && b->recovered;
    }
    std::printf("  blurred marker: recovered in %d frames with either search\n", recoveredBoth);
    CHECK(recoveredBoth >= 2);

    // Marker 3 is hidden in frames 3 to 7, as behind another, and comes back blurred in frame 8,
    // where it was heading, while marker 9 stays in view. It is recovered either way.
    MarkerTracker hiddenEverywhere{always}, hiddenNear{sometimes};
    for (int f = 1; f <= 8; ++f) {
        std::vector<Marker> markers{{9, makePose({0.2, -0.12, 0.5}, -10, 25, 0)}};
        if (f <= 2 || f == 8)
            markers.push_back({3, makePose({-0.09 + 0.012 * f, 0.02, 0.5}, 10, 15, 5), 1.5});
        cv::Mat image = render(markers, camera);
        if (f == 8) cv::blur(image, image, {16, 1});
        const auto all = hiddenEverywhere.process(view(image), camera);
        const auto some = hiddenNear.process(view(image), camera);
        if (f < 8) continue;
        const MarkerObservation *a = findId(all, 3), *b = findId(some, 3);
        CHECK(a && a->recovered);
        CHECK(b && b->recovered);
        if (a && b) CHECK(distance(a->pose.position, b->pose.position) < 1e-6);
    }

    sometimes.searchWholeImageEvery = 0;
    CHECK(throws<std::invalid_argument>([&] { MarkerTracker t(sometimes); }));
}

// The refinement that replaced OpenCV's solvePnPRefineLM ends where it does, from the same start:
// for a marker's four corners from each of IPPE's two poses, as the tracker starts, and for two
// markers at an angle, as on a body, from a pose a few degrees off. (From such a start, a marker
// far enough away to look nearly flat can end in either of its two fits.)
void poseRefinement() {
    cv::RNG rng(11);
    constexpr double kFocalPx = 1000, kNoisePx = 0.3;
    const double h = kSize / 2;
    double worstPosition = 0, worstAngle = 0, worstCostRatio = 0, oursSeconds = 0, cvSeconds = 0;
    int trials = 0;
    for (int markers = 1; markers <= 2; ++markers) {
        std::vector<Vec3> object = {{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}};
        if (markers == 2) {
            const double x = h + 0.01, z = -0.01;
            object.insert(object.end(),
                          {{x, h, z}, {x, h, z - 2 * h}, {x, -h, z - 2 * h}, {x, -h, z}});
        }
        std::vector<cv::Point3d> objectCv;
        for (const Vec3& o : object) objectCv.emplace_back(o.x, o.y, o.z);
        for (int trial = 0; trial < 500; ++trial) {
            const double z = rng.uniform(0.2, 2.0);
            const Pose truth = makePose({rng.uniform(-0.3, 0.3) * z, rng.uniform(-0.2, 0.2) * z, z},
                                        rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0),
                                        rng.uniform(-180.0, 180.0));
            std::vector<ImagePoint> image;
            std::vector<cv::Point2d> imageCv;
            for (const Vec3& o : object) {
                const Vec3 p = transform(truth, o);
                image.push_back({p.x / p.z + rng.gaussian(kNoisePx / kFocalPx),
                                 p.y / p.z + rng.gaussian(kNoisePx / kFocalPx)});
                imageCv.emplace_back(image.back().x, image.back().y);
            }
            std::vector<Pose> starts;
            if (markers == 1) {
                std::vector<cv::Mat> rvecs, tvecs;
                cv::solvePnPGeneric(objectCv, imageCv, cv::Matx33d::eye(), cv::noArray(), rvecs,
                                    tvecs, false, cv::SOLVEPNP_IPPE_SQUARE);
                for (std::size_t i = 0; i < rvecs.size(); ++i)
                    starts.push_back({{tvecs[i].at<double>(0), tvecs[i].at<double>(1),
                                       tvecs[i].at<double>(2)},
                                      fromRotationVector({rvecs[i].at<double>(0),
                                                          rvecs[i].at<double>(1),
                                                          rvecs[i].at<double>(2)})});
                CHECK(starts.size() == 2);
            } else {
                starts.push_back(noisy(truth, 0.02 * z, 5, rng));
            }
            for (const Pose& start : starts) {
                auto t0 = std::chrono::steady_clock::now();
                const auto ours = refinePose(start, object.data(), image.data(), object.size());
                auto t1 = std::chrono::steady_clock::now();
                oursSeconds += std::chrono::duration<double>(t1 - t0).count();
                CHECK(ours.has_value());
                if (!ours) continue;

                // OpenCV's, timed as the tracker called it, and compared run to the end: its
                // usual 20 iterations can stop short, several degrees from the minimum.
                const auto openCv = [&](const cv::TermCriteria& criteria) {
                    const Vec3 r = rotationVector(start.rotation);
                    const Vec3& t = start.position;
                    cv::Mat rvec(cv::Vec3d(r.x, r.y, r.z), true), tvec(cv::Vec3d(t.x, t.y, t.z), true);
                    cv::solvePnPRefineLM(objectCv, imageCv, cv::Matx33d::eye(), cv::noArray(), rvec,
                                         tvec, criteria);
                    return Pose{{tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2)},
                                fromRotationVector({rvec.at<double>(0), rvec.at<double>(1),
                                                    rvec.at<double>(2)})};
                };
                t0 = std::chrono::steady_clock::now();
                openCv(cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 20,
                                        FLT_EPSILON));
                t1 = std::chrono::steady_clock::now();
                cvSeconds += std::chrono::duration<double>(t1 - t0).count();
                const Pose theirs = openCv(
                    cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 1000, 1e-15));

                const auto cost = [&](const Pose& pose) {
                    double sum = 0;
                    for (std::size_t k = 0; k < object.size(); ++k) {
                        const Vec3 p = transform(pose, object[k]);
                        sum += std::pow(p.x / p.z - image[k].x, 2) + std::pow(p.y / p.z - image[k].y, 2);
                    }
                    return sum;
                };
                worstCostRatio = std::max(worstCostRatio, cost(*ours) / cost(theirs));
                worstPosition = std::max(worstPosition, distance(ours->position, theirs.position) / z);
                worstAngle = std::max(worstAngle, degrees(angleBetween(ours->rotation, theirs.rotation)));
                ++trials;
            }
        }
    }
    std::printf("  %d starts: worst cost %.12f of OpenCV's, positions %.2g of the distance apart, "
                "rotations %.2g deg; %.2f us a call, OpenCV %.2f us\n",
                trials, worstCostRatio, worstPosition, worstAngle, 1e6 * oursSeconds / trials,
                1e6 * cvSeconds / trials);
    CHECK(trials == 1500);
    CHECK(worstCostRatio < 1 + 1e-9);
    CHECK(worstPosition < 1e-6);
    CHECK(worstAngle < 1e-4);

    // Starts with a point behind the camera are refused.
    const Vec3 corners[4] = {{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}};
    const ImagePoint seen[4] = {};
    CHECK(!refinePose(makePose({0, 0, 0.01}, 80, 0, 0), corners, seen, 4));
}

Pose noisy(const Pose& truth, double positionSigma, double rotationSigmaDeg, cv::RNG& rng) {
    const Vec3& p = truth.position;
    Vec3 axis{rng.gaussian(1), rng.gaussian(1), rng.gaussian(1)};
    const double n = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
    axis = {axis.x / n, axis.y / n, axis.z / n};
    return {{p.x + rng.gaussian(positionSigma), p.y + rng.gaussian(positionSigma),
             p.z + rng.gaussian(positionSigma)},
            multiply(axisAngle(axis, rng.gaussian(rotationSigmaDeg)), truth.rotation)};
}

bool samePose(const Pose& a, const Pose& b) {
    return distance(a.position, b.position) < 1e-12 && angleBetween(a.rotation, b.rotation) < 1e-9;
}

// A pose that is still, with the noise of a marker about a metre away, loses most of its jitter.
void smoothingReducesJitter() {
    const Pose truth = makePose({0.05, -0.02, 0.8}, 20, 10, 30);
    PoseFilter filter;
    cv::RNG rng(7);
    double raw[2] = {0, 0}, smooth[2] = {0, 0};  // squared errors: mm, then degrees
    for (int f = 0; f < 150; ++f) {
        const Pose measured = noisy(truth, 0.001, 0.5, rng);
        const Pose smoothed = filter.update(measured, f / 30.0);
        if (f < 30) continue;  // a second to settle
        raw[0] += std::pow(1000 * distance(measured.position, truth.position), 2);
        smooth[0] += std::pow(1000 * distance(smoothed.position, truth.position), 2);
        raw[1] += std::pow(degrees(angleBetween(measured.rotation, truth.rotation)), 2);
        smooth[1] += std::pow(degrees(angleBetween(smoothed.rotation, truth.rotation)), 2);
    }
    const auto rms = [](double sum) { return std::sqrt(sum / 120); };
    std::printf("  still: position jitter %.2f mm raw, %.2f smoothed; rotation %.2f deg raw, "
                "%.2f smoothed\n",
                rms(raw[0]), rms(smooth[0]), rms(raw[1]), rms(smooth[1]));
    CHECK(smooth[0] * 4 < raw[0]);  // RMS halved at least
    CHECK(smooth[1] * 4 < raw[1]);
}

// A pose moving at 0.5 m/s and 90 deg/s lags only a little, and settles once it stops.
void smoothingFollowsMotion() {
    PoseFilter filter;
    cv::RNG rng(11);
    const Quaternion start = makePose({}, 0, 0, 0).rotation;
    double lagM = 0, lagDeg = 0, settledM = 0, settledDeg = 0;
    for (int f = 0; f < 120; ++f) {
        const double t = f / 30.0, moved = std::min(t, 2.0);  // stops after 2 s
        const Pose truth{{-0.5 + 0.5 * moved, 0, 1}, multiply(axisAngle({0, 0, 1}, 90 * moved), start)};
        const Pose smoothed = filter.update(noisy(truth, 0.0005, 0.2, rng), t);
        const double m = distance(smoothed.position, truth.position);
        const double deg = degrees(angleBetween(smoothed.rotation, truth.rotation));
        if (t > 0.5 && t <= 2) {
            lagM = std::max(lagM, m);
            lagDeg = std::max(lagDeg, deg);
        }
        if (t > 3) {
            settledM = std::max(settledM, m);
            settledDeg = std::max(settledDeg, deg);
        }
    }
    std::printf("  moving: lags up to %.1f mm and %.2f deg; a second after stopping, %.2f mm and "
                "%.2f deg\n",
                lagM * 1000, lagDeg, settledM * 1000, settledDeg);
    CHECK(lagM < 0.008);
    CHECK(lagDeg < 2);
    CHECK(settledM < 0.001);
    CHECK(settledDeg < 0.3);
}

// A gap or a reset starts afresh, a repeated time changes nothing, and the sign of a quaternion
// does not matter. Each marker ID and each body has a filter of its own.
void poseSmoother() {
    const Pose a = makePose({0, 0, 1}, 10, 0, 0), b = makePose({0.1, 0, 1}, -10, 20, 0);
    PoseFilter filter;
    CHECK(samePose(filter.update(a, 0), a));
    const Pose moved = filter.update(b, 1.0 / 30);
    CHECK(!samePose(moved, a) && !samePose(moved, b));
    CHECK(samePose(filter.update(a, 1.0 / 30), moved));  // the same time again
    CHECK(!samePose(filter.update(a, 0.5), moved));
    CHECK(samePose(filter.update(b, 1.1), b));  // more than maxGapSeconds later
    filter.reset();
    CHECK(samePose(filter.update(a, 1.2), a));
    const Pose flipped{a.position, {-a.rotation.w, -a.rotation.x, -a.rotation.y, -a.rotation.z}};
    for (int f = 1; f <= 10; ++f)
        CHECK(angleBetween(filter.update(f % 2 ? flipped : a, 1.2 + f / 30.0).rotation, a.rotation) < 1e-9);

    SmoothingSettings bad;
    bad.minCutoffHz = 0;
    CHECK(throws<std::invalid_argument>([&] { PoseFilter f(bad); }));
    bad = {};
    bad.positionBeta = -1;
    CHECK(throws<std::invalid_argument>([&] { PoseSmoother s(bad); }));

    PoseSmoother smoother;
    std::vector<MarkerObservation> markers(2);
    markers[0].id = 1;
    markers[0].pose = a;
    markers[1].id = 2;
    markers[1].pose = b;
    std::vector<BodyObservation> bodies(1);
    bodies[0].id = 1;
    bodies[0].pose = b;
    for (int f = 0; f < 3; ++f) {
        smoother.apply(markers, f / 30.0);
        smoother.apply(bodies, f / 30.0);
    }
    CHECK(samePose(markers[0].pose, a) && samePose(markers[1].pose, b) && samePose(bodies[0].pose, b));
}

// Views of the printed calibration board through a lens: each pixel looks along its ray, through
// the lens's distortion, to where it meets the paper. A pose places the paper (X right and Y down
// along the print, in metres, from its top-left corner) in the camera's frame.
std::vector<cv::Mat> boardViews(const StandardIntrinsics& lens, const std::vector<Pose>& poses,
                                double square) {
    constexpr int kPxPerSquare = 100;
    cv::Mat paper;
    app::makeBoard(square).generateImage(
        {kPxPerSquare * app::kBoardColumns, kPxPerSquare * app::kBoardRows}, paper, 0, 1);
    std::vector<cv::Point2d> pixels, rays;
    for (int v = 0; v < kHeight; ++v)
        for (int u = 0; u < kWidth; ++u) pixels.emplace_back(u, v);
    const cv::Matx33d camera(lens.fx, 0, lens.cx, 0, lens.fy, lens.cy, 0, 0, 1);
    const cv::Vec<double, 5> distortion(lens.k1, lens.k2, lens.p1, lens.p2, lens.k3);
    cv::undistortPoints(pixels, rays, camera, distortion, cv::noArray(), cv::noArray(),
                        {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 1e-9});
    const double scale = kPxPerSquare / square;  // paper pixels per metre
    std::vector<cv::Mat> views;
    for (const Pose& pose : poses) {
        const Vec3 x = rotate(pose.rotation, {1, 0, 0}), y = rotate(pose.rotation, {0, 1, 0});
        const Vec3& t = pose.position;
        // Paper to normalised image coordinates, then back to paper pixels (centres at integers).
        const cv::Matx33d toImage(x.x, y.x, t.x, x.y, y.y, t.y, x.z, y.z, t.z);
        const cv::Matx33d toPaper = cv::Matx33d(scale, 0, -0.5, 0, scale, -0.5, 0, 0, 1) * toImage.inv();
        std::vector<cv::Point2d> onPaper;
        cv::perspectiveTransform(rays, onPaper, toPaper);
        cv::Mat mapX(kHeight, kWidth, CV_32F), mapY(kHeight, kWidth, CV_32F);
        for (int k = 0; k < kHeight * kWidth; ++k) {
            mapX.at<float>(k) = static_cast<float>(onPaper[k].x);
            mapY.at<float>(k) = static_cast<float>(onPaper[k].y);
        }
        cv::Mat view;
        cv::remap(paper, view, mapX, mapY, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(120));
        cv::GaussianBlur(view, view, {3, 3}, 0.6);
        views.push_back(view);
    }
    return views;
}

// Calibrating from ray-traced views of the board finds the lens they were made with. Views that
// reach the edges and corners of the image pin the distortion down better than views in the
// middle only, though not in every set of views, so this compares four sets. A view whose corners
// are off is left out.
void calibrationFindsLens() {
    const StandardIntrinsics lens = intrinsics(true);
    const double square = 0.035, width = square * app::kBoardColumns, height = square * app::kBoardRows;
    const cv::aruco::CharucoDetector detector(app::makeBoard(square));
    const cv::Size size(kWidth, kHeight);
    const auto viewsOf = [&](const std::vector<Pose>& poses, const StandardIntrinsics& through) {
        std::vector<app::CalibrationView> views;
        for (const cv::Mat& image : boardViews(through, poses, square)) {
            const auto d = app::detectBoard(detector, image);
            if (d.usable) views.push_back(d.view);
        }
        return views;
    };
    const auto report = [&](const char* name, const std::vector<app::CalibrationView>& v,
                            const app::CalibrationResult& r) {
        const StandardIntrinsics& i = r.intrinsics;
        std::printf("    %s, %zu views covering %.0f%%: fx %.1f +- %.1f, fy %.1f, cx %.1f, cy %.1f, "
                    "k1 %.3f, k2 %.3f; RMS %.3f px\n",
                    name, v.size(), 100 * app::coverage(v, size), i.fx, r.fxStd, i.fy, i.cx, i.cy,
                    i.k1, i.k2, i.rmsErrorPx);
    };
    std::printf("  true lens: fx %.0f, fy %.0f, cx %.0f, cy %.0f, k1 %.3f, k2 %.3f\n", lens.fx,
                lens.fy, lens.cx, lens.cy, lens.k1, lens.k2);

    double centredK2Error = 0, fullK2Error = 0;
    std::vector<app::CalibrationView> views, first, odd;
    for (int seed = 1; seed <= 4; ++seed) {
        cv::RNG rng(seed);
        // The board's centre at a place in the camera's frame, tilted at random. One draw at a
        // time: the order in which a call's arguments are evaluated is unspecified.
        const auto pose = [&](double x, double y, double z) {
            const double yaw = rng.uniform(-40.0, 40.0), pitch = rng.uniform(-40.0, 40.0);
            const Quaternion q = multiply(axisAngle({0, 1, 0}, yaw),
                                          multiply(axisAngle({1, 0, 0}, pitch),
                                                   axisAngle({0, 0, 1}, rng.uniform(-25.0, 25.0))));
            const Vec3 half = rotate(q, {width / 2, height / 2, 0});
            return Pose{{x - half.x, y - half.y, z - half.z}, q};
        };
        std::vector<Pose> middle, edges;
        for (int v = 0; v < 20; ++v) {
            const double x = rng.uniform(-0.12, 0.12), y = rng.uniform(-0.07, 0.07);
            middle.push_back(pose(x, y, rng.uniform(0.45, 0.7)));
        }
        for (const auto& [x, y] : {std::pair{-0.21, -0.12}, {0.21, -0.12}, {-0.21, 0.12}, {0.21, 0.12},
                                   {-0.24, 0.0}, {0.24, 0.0}, {0.0, -0.14}, {0.0, 0.14}})
            edges.push_back(pose(x, y, rng.uniform(0.45, 0.6)));
        const auto centred = viewsOf(middle, lens);
        views = centred;
        for (const auto& v : viewsOf(edges, lens)) views.push_back(v);
        if (seed == 1) {
            // One more view, through a lens with other distortion.
            StandardIntrinsics other = lens;
            other.k1 = 0.05;
            other.k2 = 0;
            first = views;
            odd = viewsOf({pose(0.15, 0.08, 0.5)}, other);
        }

        std::printf("  views %d:\n", seed);
        const auto partial = app::calibrateViews(centred, size);
        report("middle only", centred, partial);
        const auto result = app::calibrateViews(views, size);
        report("with edges ", views, result);
        centredK2Error += std::abs(partial.intrinsics.k2 - lens.k2) / 4;
        fullK2Error += std::abs(result.intrinsics.k2 - lens.k2) / 4;
        const StandardIntrinsics& i = result.intrinsics;
        CHECK(centred.size() >= 16 && views.size() >= centred.size() + 6);
        CHECK(app::coverage(centred, size) < 0.6);
        CHECK(app::coverage(views, size) > 0.85);
        CHECK(result.dropped.empty());
        CHECK(std::abs(i.fx - lens.fx) < 0.006 * lens.fx && std::abs(i.fy - lens.fy) < 0.006 * lens.fy);
        CHECK(std::abs(i.cx - lens.cx) < 4 && std::abs(i.cy - lens.cy) < 4);
        CHECK(std::abs(i.k1 - lens.k1) < 0.01 && std::abs(i.k2 - lens.k2) < 0.02);
        CHECK(i.rmsErrorPx < 0.3);
        CHECK(result.fxStd > 0 && result.fxStd < 5);
    }
    std::printf("  mean k2 error: %.4f from the middle only, %.4f with edges\n", centredK2Error,
                fullK2Error);
    CHECK(fullK2Error < 0.5 * centredK2Error);

    // One bad view: half its corners off, as a blurred capture's might be, or seen through
    // another lens. Only that view goes, however much it skews the first fit, and with it the
    // other views' errors.
    CHECK(odd.size() == 1);
    std::vector<std::pair<std::vector<app::CalibrationView>, std::size_t>> cases;
    for (const cv::Point2f offset : {cv::Point2f(3, -2), cv::Point2f(8, -6)}) {
        auto spoiled = views;
        for (std::size_t k = 0; k < spoiled[3].image.size(); k += 2) spoiled[3].image[k] += offset;
        cases.emplace_back(spoiled, 3);
    }
    cases.emplace_back(first, first.size());
    cases.back().first.insert(cases.back().first.end(), odd.begin(), odd.end());
    for (const auto& [spoiled, bad] : cases) {
        const auto cleaned = app::calibrateViews(spoiled, size);
        const auto trusting = app::calibrateViews(spoiled, size, false);
        std::printf("  view %zu bad (%.2f px): views", bad, trusting.viewErrorsPx[bad]);
        for (const std::size_t v : cleaned.dropped) std::printf(" %zu", v);
        std::printf(" left out; RMS %.3f px, or %.3f px kept; fx %.1f, or %.1f kept; coverage %.0f%%\n",
                    cleaned.intrinsics.rmsErrorPx, trusting.intrinsics.rmsErrorPx,
                    cleaned.intrinsics.fx, trusting.intrinsics.fx,
                    100 * app::coverage(spoiled, size));
        CHECK((cleaned.dropped == std::vector<std::size_t>{bad}));
        CHECK(cleaned.intrinsics.rmsErrorPx < trusting.intrinsics.rmsErrorPx);
        CHECK(std::abs(cleaned.intrinsics.fx - lens.fx) < 0.006 * lens.fx);
    }

    app::CalibrationView small;  // corners in a patch in the middle of the image
    for (int k = 0; k < 20; ++k) small.image.emplace_back(560.0f + 8 * k, 300.0f + 5 * k);
    CHECK(app::coverage({small}, size) < 0.15);
    CHECK(throws<std::runtime_error>([&] {
        app::calibrateViews(std::vector<app::CalibrationView>(views.begin(), views.begin() + 5), size);
    }));
}

#ifdef ARUCOTRACK_TEST_IMAGE_SOURCE
// Plays a folder's images in name order, numbers by value, at the given rate, and passes over
// other files. Refuses a folder without images, and an image it cannot decode.
void imageFolderSource() {
    namespace fs = std::filesystem;
    const fs::path folder = fs::temp_directory_path() / "arucotrack_test_frames";
    fs::remove_all(folder);
    fs::create_directories(folder);
    // Written out of order. In plain text order frame_002 would come first and frame_9 last.
    const std::pair<const char*, int> files[] = {
        {"frame_10.png", 40}, {"frame_9.jpg", 30}, {"frame_002.png", 20}, {"frame_1.BMP", 10}};
    for (const auto& [name, value] : files)
        cv::imwrite((folder / name).string(), cv::Mat(30, 40, CV_8UC3, cv::Scalar::all(value)));
    std::ofstream(folder / "notes.txt") << "not an image";

    ImageFolderSource source(folder.string(), 10);
    Frame frame;
    std::vector<int> values;
    std::vector<double> times;
    std::vector<std::uint64_t> indices;
    while (source.grab(frame) == GrabResult::Ok) {
        CHECK(frame.image.format == PixelFormat::Bgr8);
        CHECK(frame.image.width == 40 && frame.image.height == 30);
        values.push_back(frame.image.data[0]);
        times.push_back(frame.timestampSeconds);
        indices.push_back(frame.index);
    }
    CHECK(source.grab(frame) == GrabResult::End);
    CHECK(values.size() == 4);
    for (std::size_t k = 0; k < values.size(); ++k) {
        CHECK(std::abs(values[k] - 10 * static_cast<int>(k + 1)) <= 2);  // JPEG may shift one
        CHECK(std::abs(times[k] - 0.1 * static_cast<double>(k)) < 1e-12);
        CHECK(indices[k] == k);
    }

    CHECK(throws<std::runtime_error>([&] { ImageFolderSource s((folder / "missing").string()); }));
    fs::create_directories(folder / "empty");
    std::ofstream(folder / "empty" / "readme.txt") << "no images here";
    CHECK(throws<std::runtime_error>([&] { ImageFolderSource s((folder / "empty").string()); }));
    fs::create_directories(folder / "broken");
    std::ofstream(folder / "broken" / "frame.png") << "not a PNG";
    ImageFolderSource broken((folder / "broken").string());
    CHECK(throws<std::runtime_error>([&] { broken.grab(frame); }));
    fs::remove_all(folder);
}

// A video file plays back frame by frame, in order and timed by the file, and markers in it are
// tracked. Motion JPEG AVI files are written and read by OpenCV itself everywhere; MP4 is tried
// where OpenCV has a writer for it. Files that are missing or not videos are refused.
void videoFileSource() {
    namespace fs = std::filesystem;
    const StandardCameraModel camera(intrinsics(false));
    constexpr int kFrames = 6;
    constexpr double kFps = 25;
    std::vector<Pose> truth;
    std::vector<cv::Mat> frames;
    for (int f = 0; f < kFrames; ++f) {
        truth.push_back(makePose({-0.06 + 0.02 * f, 0.01, 0.5}, 20, -10, 15));
        cv::Mat bgr;
        cv::cvtColor(render({{7, truth.back()}}, camera), bgr, cv::COLOR_GRAY2BGR);
        frames.push_back(bgr);
    }
    struct Format {
        const char* name;
        int api;
        int fourcc;
        bool required;
        const char* reader;  // a backend to read with, or "" for the first that can
    };
    // OpenCV's own Motion JPEG reader times frames differently from the others, so it is tried
    // by name, as well as with whichever backend comes first.
    const int mjpg = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    const Format formats[] = {
        {"arucotrack_test.avi", cv::CAP_OPENCV_MJPEG, mjpg, true, ""},
        {"arucotrack_test.avi", cv::CAP_OPENCV_MJPEG, mjpg, true, "CV_MJPEG"},
        {"arucotrack_test.mp4", cv::CAP_ANY, cv::VideoWriter::fourcc('a', 'v', 'c', '1'), false, ""},
    };
    for (const Format& format : formats) {
        const fs::path path = fs::temp_directory_path() / format.name;
        {
            cv::VideoWriter writer(path.string(), format.api, format.fourcc, kFps,
                                   {kWidth, kHeight});
            CHECK(writer.isOpened() || !format.required);
            if (!writer.isOpened()) {
                std::printf("  %s: this OpenCV cannot write it, skipped\n", format.name);
                continue;
            }
            for (const cv::Mat& f : frames) writer.write(f);
        }
        int count = 0;
        double worstMm = 0;
        {  // closed before the file is removed, which Windows refuses while it is open
            VideoFileSource source(path.string(), format.reader);
            CHECK(std::abs(source.framesPerSecond() - kFps) < 1e-6);
            MarkerTracker tracker{TrackerConfig{}};
            Frame frame;
            while (source.grab(frame) == GrabResult::Ok) {
                CHECK(frame.index == static_cast<std::uint64_t>(count));
                CHECK(std::abs(frame.timestampSeconds - count / kFps) < 1e-6);
                CHECK(frame.image.width == kWidth && frame.image.height == kHeight);
                const auto found = tracker.process(frame.image, camera);
                CHECK(found.size() == 1);
                if (found.size() == 1 && count < kFrames)
                    worstMm = std::max(worstMm, 1000 * distance(found[0].pose.position,
                                                                truth[count].position));
                ++count;
            }
            CHECK(source.grab(frame) == GrabResult::End);
            std::printf("  %s read by %s: %d frames, positions at most %.2f mm off\n",
                        format.name, source.backendName().c_str(), count, worstMm);
        }
        CHECK(count == kFrames);
        CHECK(worstMm < 5);  // 1% of the distance, as the pose tests allow
        fs::remove(path);
    }

    const fs::path dir = fs::temp_directory_path();
    CHECK(throws<std::runtime_error>([&] { VideoFileSource s((dir / "arucotrack_missing.avi").string()); }));
    const fs::path image = dir / "arucotrack_test_still.png";
    cv::imwrite(image.string(), frames[0]);
    CHECK(throws<std::runtime_error>([&] { VideoFileSource s(image.string()); }));
    fs::remove(image);
    const fs::path text = dir / "arucotrack_test_text.avi";
    std::ofstream(text) << "not a video";
    CHECK(throws<std::runtime_error>([&] { VideoFileSource s(text.string()); }));
    CHECK(throws<std::runtime_error>([&] { VideoFileSource s(text.string(), "NO_SUCH_BACKEND"); }));
    fs::remove(text);
}
#endif

// The webcam waits out failed reads for its retry time, counted from the first failure since
// the last good read, so a long pause between reads does not count. A limit of 0 ends at once.
void webcamReadRetry() {
    ReadRetry retry(2);
    CHECK(retry.keepTrying(10));
    CHECK(retry.keepTrying(11.9));
    CHECK(!retry.keepTrying(12));
    CHECK(!retry.keepTrying(13));
    retry.succeeded();
    CHECK(retry.keepTrying(100));
    CHECK(retry.keepTrying(101.5));
    retry.succeeded();
    CHECK(retry.keepTrying(101.9));
    CHECK(retry.keepTrying(103.8));

    ReadRetry never(0);
    CHECK(!never.keepTrying(5));
}

// Webcam frames take the camera's own times while those are on the steady clock, before each
// frame's arrival, and increasing; from the first that is not, arrival times for good.
void webcamCaptureClock() {
    CaptureClock clock;
    CHECK(!clock.usingCameraTimes());
    // Frames arriving in bursts, as from a Logitech BRIO: the camera's times stay 1/30 s apart.
    CHECK(clock.stamp(100.070, 100.000) == 100.000);
    CHECK(clock.usingCameraTimes());
    CHECK(clock.stamp(100.077, 100.033) == 100.033);
    CHECK(clock.stamp(100.135, 100.067) == 100.067);
    // The camera's time goes back: arrival times from then on, even once the camera's look fine.
    CHECK(clock.stamp(100.170, 100.050) == 100.170);
    CHECK(!clock.usingCameraTimes());
    CHECK(clock.stamp(100.210, 100.133) == 100.210);
    CHECK(!clock.usingCameraTimes());

    const auto first = [](double arrival, double camera) {
        CaptureClock c;
        const double t = c.stamp(arrival, camera);
        return std::make_pair(t, c.usingCameraTimes());
    };
    CHECK(first(5, 4.5) == std::make_pair(4.5, true));
    CHECK(first(5, 0) == std::make_pair(5.0, false));       // no time from the camera
    CHECK(first(5, -1) == std::make_pair(5.0, false));
    CHECK(first(5, 5.01) == std::make_pair(5.0, false));    // after it arrived: another clock
    CHECK(first(5, 3.9) == std::make_pair(5.0, false));     // over a second before: another clock
    CHECK(first(5, 1.7e9) == std::make_pair(5.0, false));   // wall-clock time
    CHECK(first(5, std::nan("")) == std::make_pair(5.0, false));

    // Arrival times after camera times still increase, since each camera time came before its
    // frame's arrival.
    CaptureClock later;
    double last = later.stamp(10.10, 10.00);
    for (const auto& [arrival, camera] :
         std::vector<std::pair<double, double>>{{10.11, 10.03}, {10.12, 10.25}, {10.15, 10.10}}) {
        const double t = later.stamp(arrival, camera);
        CHECK(t > last);
        last = t;
    }
}

}  // namespace

// Usage: tracker_test [name]. Without a name, runs everything.
int main(int argc, char** argv) {
    const std::pair<std::string, void (*)()> tests[] = {
        {"pinhole_poses", pinholePoses},
        {"distorted_poses", distortedPoses},
        {"optitrack_poses", optitrackPoses},
        {"optitrack_formula", optitrackFormula},
        {"mcal_files", mcalFiles},
        {"camera_model_formula", cameraModelMatchesFormula},
        {"multiple_markers", multipleMarkersAndCorners},
        {"image_formats", imageFormats},
        {"face_on_markers", faceOnMarkers},
        {"history_prevents_flips", historyPreventsFlips},
        {"duplicate_ids", duplicateIds},
        {"calibration_files", calibrationFiles},
        {"invalid_input", invalidInput},
        {"all_dictionaries", allDictionaries},
        {"recovers_blurred_markers", recoversBlurredMarkers},
        {"follows_long_motion", followsLongMotion},
        {"corrects_smeared_corners", correctsSmearedCorners},
        {"webcam_read_retry", webcamReadRetry},
        {"webcam_capture_clock", webcamCaptureClock},
        {"smallest_marker_side", smallestMarkerSide},
        {"pose_refinement", poseRefinement},
        {"searches_near_markers", searchesNearMarkers},
        {"flat_body_poses", flatBodyPoses},
        {"book_body_poses", bookBodyPoses},
        {"flat_body_ambiguity", flatBodyAmbiguity},
        {"book_body_ambiguity", bookBodyAmbiguity},
        {"body_from_some_markers", bodyFromSomeMarkers},
        {"body_ignores_outliers", bodyIgnoresOutliers},
        {"body_through_blur", bodyThroughBlur},
        {"body_config_and_files", bodyConfigAndFiles},
        {"smoothing_reduces_jitter", smoothingReducesJitter},
        {"smoothing_follows_motion", smoothingFollowsMotion},
        {"pose_smoother", poseSmoother},
        {"calibration_finds_lens", calibrationFindsLens},
#ifdef ARUCOTRACK_TEST_IMAGE_SOURCE
        {"image_folder_source", imageFolderSource},
        {"video_file_source", videoFileSource},
#endif
    };
    int ran = 0;
    for (const auto& [name, test] : tests) {
        if (argc > 1 && name != argv[1]) continue;
        std::printf("%s\n", name.c_str());
        test();
        ++ran;
    }
    std::printf("%d failure(s)\n", failures);
    return failures || !ran ? 1 : 0;
}
