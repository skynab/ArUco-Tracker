// Tracks markers from a webcam or image folder, drawing and printing their poses.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app_common.h"
#include "arucotrack/tracker.h"

using namespace arucotrack;

namespace {

// Without a calibration, assume a 60 degree horizontal field of view.
StandardIntrinsics guessIntrinsics(int width, int height) {
    StandardIntrinsics i;
    i.width = width;
    i.height = height;
    i.fx = i.fy = width / 2.0 / std::tan(30 * CV_PI / 180);
    i.cx = (width - 1) / 2.0;
    i.cy = (height - 1) / 2.0;
    return i;
}

// Rotations about the camera's X, Y and Z axes (R = Rz * Ry * Rx), in degrees.
Vec3 eulerDegrees(const Quaternion& q) {
    const double toDegrees = 180 / CV_PI;
    return {toDegrees * std::atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y)),
            toDegrees * std::asin(std::clamp(2 * (q.w * q.y - q.z * q.x), -1.0, 1.0)),
            toDegrees * std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))};
}

void draw(cv::Mat& image, const MarkerObservation& o, const StandardCameraModel& camera,
          double size) {
    const auto pixel = [](const Point2& p) {
        return cv::Point(cvRound(p.x), cvRound(p.y));
    };
    for (int k = 0; k < 4; ++k)
        cv::line(image, pixel(o.corners[k]), pixel(o.corners[(k + 1) % 4]), {0, 255, 255}, 2);

    const Vec3 tips[] = {{size / 2, 0, 0}, {0, size / 2, 0}, {0, 0, size / 2}};
    const cv::Scalar colours[] = {{0, 0, 255}, {0, 255, 0}, {255, 0, 0}};
    for (int axis = 0; axis < 3; ++axis) {
        const Vec3 tip = transform(o.pose, tips[axis]);
        if (tip.z > 0)
            cv::line(image, pixel(camera.project(o.pose.position)), pixel(camera.project(tip)),
                     colours[axis], 3);
    }

    const Vec3& p = o.pose.position;
    const Vec3 r = eulerDegrees(o.pose.rotation);
    const std::string lines[] = {
        cv::format("ID %d%s", o.id, o.ambiguous ? " (ambiguous)" : ""),
        cv::format("pos %.1f %.1f %.1f mm", p.x * 1000, p.y * 1000, p.z * 1000),
        cv::format("rot %.1f %.1f %.1f deg", r.x, r.y, r.z)};
    cv::Point at = pixel(o.corners[0]) + cv::Point(0, -50);
    for (const std::string& line : lines) {
        cv::putText(image, line, at, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 4);
        cv::putText(image, line, at, cv::FONT_HERSHEY_SIMPLEX, 0.55, {255, 255, 255}, 1);
        at.y += 20;
    }
}

}  // namespace

int main(int argc, char** argv) try {
    cv::CommandLineParser args(argc, argv,
                               std::string("{help h | | show this help }") + app::kSourceKeys +
                                   app::dictionaryKey() +
                                   "{calib    |        | calibration file from the calibrate app }"
                                   "{size-mm  | 50     | measured marker side length }"
                                   "{headless |        | print CSV instead of opening a window }"
                                   "{save     |        | write annotated frames to this existing folder }");
    args.about("Track ArUco markers. Esc or q quits.");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const auto dictionaryName = args.get<std::string>("dict");
    const bool headless = args.has("headless");
    const bool save = args.has("save");
    const bool calibrated = args.has("calib");
    TrackerConfig config;
    config.markerSizeMeters = args.get<double>("size-mm") / 1000;
    config.dictionary = app::parseDictionaryArg(dictionaryName);  // before the slow camera open
    const auto source = app::makeSource(args);
    app::checkArgs(args);

    std::optional<StandardCameraModel> camera;
    if (calibrated)
        camera.emplace(loadIntrinsics(args.get<std::string>("calib")));
    else
        std::fprintf(stderr, "warning: no --calib file; distances are only rough estimates\n");

    MarkerTracker tracker(config);
    if (headless)
        std::printf("frame,time_s,id,x_m,y_m,z_m,qw,qx,qy,qz,reprojection_px,ambiguous\n");

    Frame frame;
    for (;;) {
        const GrabResult result = source->grab(frame);
        if (result == GrabResult::End) break;
        if (result == GrabResult::NotReady) {
            if (!headless) cv::waitKey(1);
            continue;
        }
        if (!camera) camera.emplace(guessIntrinsics(frame.image.width, frame.image.height));
        const StandardIntrinsics& i = camera->intrinsics();
        if (i.width != frame.image.width || i.height != frame.image.height)
            throw std::runtime_error(cv::format(
                "the calibration is for %dx%d but the images are %dx%d", i.width, i.height,
                frame.image.width, frame.image.height));

        const auto observations = tracker.process(frame.image, *camera);
        if (headless) {
            for (const auto& o : observations) {
                const Vec3& p = o.pose.position;
                const Quaternion& q = o.pose.rotation;
                std::printf("%llu,%.4f,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.3f,%d\n",
                            static_cast<unsigned long long>(frame.index), frame.timestampSeconds,
                            o.id, p.x, p.y, p.z, q.w, q.x, q.y, q.z, o.reprojectionErrorPx,
                            o.ambiguous ? 1 : 0);
            }
            std::fflush(stdout);
        }
        if (headless && !save) continue;

        cv::Mat preview;
        const cv::Mat image = app::toMat(frame.image);
        if (image.channels() == 1)
            cv::cvtColor(image, preview, cv::COLOR_GRAY2BGR);
        else
            preview = image.clone();
        for (const auto& o : observations) draw(preview, o, *camera, config.markerSizeMeters);
        if (!calibrated)
            cv::putText(preview, "UNCALIBRATED", {20, 40}, cv::FONT_HERSHEY_SIMPLEX, 1, {0, 0, 255}, 2);
        const std::string markerType = "markers: " + dictionaryName;
        const cv::Point corner(20, preview.rows - 20);
        cv::putText(preview, markerType, corner, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 0, 0}, 4);
        cv::putText(preview, markerType, corner, cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 2);
        if (save) {
            const auto path = args.get<std::string>("save") +
                              cv::format("/frame_%06llu.png",
                                         static_cast<unsigned long long>(frame.index));
            if (!cv::imwrite(path, preview)) throw std::runtime_error("cannot write " + path);
        }
        if (!headless) {
            cv::imshow("track_demo", preview);
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q') break;
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
