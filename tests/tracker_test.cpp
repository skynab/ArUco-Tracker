// Ray-traces markers at known poses, then checks that the tracker recovers them.

#include "arucotrack/tracker.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <stdexcept>
#include <vector>

#include "dictionary.h"
#include "optitrack_camera_model.h"
#include "read_retry.h"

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
    CHECK(throws<std::invalid_argument>([] { OptiTrackCameraModel m(OptiTrackIntrinsics{}); }));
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
// then find nothing rather than take the margin's larger outline for the marker.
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
    // Blur widens the outline, so recovered markers look nearer; taking the margin's outline
    // instead would put them about 150 mm off.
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

}  // namespace

// Usage: tracker_test [name]. Without a name, runs everything.
int main(int argc, char** argv) {
    const std::pair<std::string, void (*)()> tests[] = {
        {"pinhole_poses", pinholePoses},
        {"distorted_poses", distortedPoses},
        {"optitrack_poses", optitrackPoses},
        {"optitrack_formula", optitrackFormula},
        {"camera_model_formula", cameraModelMatchesFormula},
        {"multiple_markers", multipleMarkersAndCorners},
        {"image_formats", imageFormats},
        {"history_prevents_flips", historyPreventsFlips},
        {"duplicate_ids", duplicateIds},
        {"calibration_files", calibrationFiles},
        {"invalid_input", invalidInput},
        {"all_dictionaries", allDictionaries},
        {"recovers_blurred_markers", recoversBlurredMarkers},
        {"webcam_read_retry", webcamReadRetry},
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
