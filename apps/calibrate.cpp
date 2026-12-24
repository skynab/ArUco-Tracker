// Calibrates a camera from views of the ChArUco board written by `make_target --board`.

#include <cstdio>
#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "app_common.h"
#include "arucotrack/camera_model.h"

namespace {
constexpr int kMinCorners = 8;
constexpr std::size_t kMinViews = 8;
constexpr std::size_t kGoodViews = 15;
}  // namespace

int main(int argc, char** argv) try {
    cv::CommandLineParser args(argc, argv,
                               std::string("{help h | | show this help }") + app::kSourceKeys +
                                   "{square-mm | 35         | measured board square side }"
                                   "{out       | camera.yml | calibration file to write }");
    args.about("Calibrate a camera. Space captures a view, Enter finishes, Esc cancels.\n"
               "With --images, every image is used and no window opens.");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const double squareMm = args.get<double>("square-mm");
    const auto out = args.get<std::string>("out");
    const bool interactive = !args.has("images");
    const auto source = app::makeSource(args);
    app::checkArgs(args);
    if (squareMm <= 0) throw std::runtime_error("the square size must be positive");

    const cv::aruco::CharucoBoard board = app::makeBoard(squareMm / 1000);
    const cv::aruco::CharucoDetector detector(board);
    std::vector<std::vector<cv::Point3f>> objectPoints;
    std::vector<std::vector<cv::Point2f>> imagePoints;
    cv::Size size;

    arucotrack::Frame frame;
    for (bool done = false; !done;) {
        const auto result = source->grab(frame);
        if (result == arucotrack::GrabResult::End) break;
        if (result == arucotrack::GrabResult::NotReady) {
            if (interactive && cv::waitKey(1) == 27) return 1;
            continue;
        }
        const cv::Mat image = app::toMat(frame.image);
        if (size.empty()) size = image.size();
        if (size != image.size()) throw std::runtime_error("the image size changed");

        cv::Mat corners, ids;
        detector.detectBoard(image, corners, ids);
        std::vector<cv::Point3f> object;
        std::vector<cv::Point2f> points;
        if (ids.total() >= kMinCorners) board.matchImagePoints(corners, ids, object, points);
        const bool usable = object.size() >= kMinCorners;

        bool capture = !interactive;
        if (interactive) {
            cv::Mat preview;
            if (image.channels() == 1)
                cv::cvtColor(image, preview, cv::COLOR_GRAY2BGR);
            else
                preview = image.clone();
            if (ids.total() > 0) cv::aruco::drawDetectedCornersCharuco(preview, corners, ids);
            const std::string status = std::to_string(objectPoints.size()) + "/" +
                                       std::to_string(kGoodViews) +
                                       (usable ? " views - Space: capture" : " views - show the board") +
                                       ", Enter: finish";
            cv::putText(preview, status, {20, 40}, cv::FONT_HERSHEY_SIMPLEX, 0.9,
                        usable ? cv::Scalar(0, 200, 0) : cv::Scalar(0, 0, 255), 2);
            cv::imshow("calibrate", preview);
            const int key = cv::waitKey(1);
            if (key == 27) return 1;
            capture = key == ' ';
            done = key == 13 || key == 10;
        }
        if (capture && usable) {
            objectPoints.push_back(object);
            imagePoints.push_back(points);
            std::printf("view %zu: %zu corners\n", objectPoints.size(), object.size());
        } else if (capture) {
            std::printf("frame %llu skipped: too little of the board is visible\n",
                        static_cast<unsigned long long>(frame.index));
        }
    }
    if (objectPoints.size() < kMinViews)
        throw std::runtime_error("only " + std::to_string(objectPoints.size()) +
                                 " usable views; at least " + std::to_string(kMinViews) +
                                 " are needed");

    cv::Mat matrix, distortion;
    std::vector<cv::Mat> rvecs, tvecs;
    // k3 is poorly constrained by a handful of views, so leave it at zero.
    const double rms = cv::calibrateCamera(objectPoints, imagePoints, size, matrix, distortion,
                                           rvecs, tvecs, cv::CALIB_FIX_K3);
    distortion = distortion.reshape(1, 1);
    arucotrack::StandardIntrinsics i;
    i.width = size.width;
    i.height = size.height;
    i.fx = matrix.at<double>(0, 0);
    i.fy = matrix.at<double>(1, 1);
    i.cx = matrix.at<double>(0, 2);
    i.cy = matrix.at<double>(1, 2);
    i.k1 = distortion.at<double>(0);
    i.k2 = distortion.at<double>(1);
    i.p1 = distortion.at<double>(2);
    i.p2 = distortion.at<double>(3);
    i.rmsErrorPx = rms;
    arucotrack::saveIntrinsics(out, i);

    std::printf("fx %.1f  fy %.1f  cx %.1f  cy %.1f  k1 %.4f  k2 %.4f\n", i.fx, i.fy, i.cx, i.cy,
                i.k1, i.k2);
    std::printf("RMS error %.3f px over %zu views. Wrote %s\n", rms, objectPoints.size(), out.c_str());
    if (rms > 0.5)
        std::printf("The error is high. Retry with a flat board, sharper images and varied tilts.\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
