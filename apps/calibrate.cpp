// Calibrates a camera from views of the ChArUco board written by `make_target --board`.

#include <cstdio>
#include <limits>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "app_common.h"
#include "arucotrack/camera_model.h"

namespace {
constexpr std::size_t kGoodViews = 15;
// With less of the image covered, the distortion near its edges is poorly known.
constexpr double kGoodCoverage = 0.75;
}  // namespace

int main(int argc, char** argv) try {
    cv::CommandLineParser args(argc, argv,
                               std::string("{help h | | show this help }") + app::kSourceKeys +
                                   "{square-mm | 35         | measured board square side }"
                                   "{video-step | 0.5       | with --video, the least time in seconds between views used }"
                                   "{out       | camera.yml | calibration file to write }");
    args.about("Calibrate a camera. Space captures a view, Enter finishes, Esc or closing the\n"
               "window cancels.\n"
               "The window shades in green the parts of the image the captured views cover;\n"
               "fill the rest, edges and corners included. With --images, every image is used\n"
               "and no window opens; with --video, a frame every --video-step seconds.");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const double squareMm = args.get<double>("square-mm");
    const auto out = args.get<std::string>("out");
    const bool fromVideo = args.has("video");
    const double videoStep = args.get<double>("video-step");
    const bool interactive = !args.has("images") && !fromVideo;
    const auto source = app::makeSource(args);
    app::checkArgs(args);
    if (squareMm <= 0) throw std::runtime_error("the square size must be positive");
    if (!(videoStep >= 0)) throw std::runtime_error("the video step cannot be negative");
    // When the last view came from the video; none yet.
    double lastViewSeconds = -std::numeric_limits<double>::infinity();

    const cv::aruco::CharucoDetector detector(app::makeBoard(squareMm / 1000));
    std::vector<app::CalibrationView> views;
    cv::Size size;

    // Closing the window cancels, as Esc does.
    app::WindowWatch window("calibrate");
    arucotrack::Frame frame;
    for (bool done = false; !done;) {
        const auto result = source->grab(frame);
        if (result == arucotrack::GrabResult::End) break;
        if (result == arucotrack::GrabResult::NotReady) {
            if (interactive && (cv::waitKey(1) == 27 || window.closed())) return 1;
            continue;
        }
        const cv::Mat image = app::toMat(frame.image);
        if (size.empty()) size = image.size();
        if (size != image.size()) throw std::runtime_error("the image size changed");
        const app::BoardDetection board = app::detectBoard(detector, image);

        // Frames of a video close together are nearly the same view.
        bool capture =
            !interactive && (!fromVideo || frame.timestampSeconds - lastViewSeconds >= videoStep);
        if (interactive) {
            cv::Mat preview;
            if (image.channels() == 1)
                cv::cvtColor(image, preview, cv::COLOR_GRAY2BGR);
            else
                preview = image.clone();
            // Green where captured corners already are, so that what is missing stands out.
            for (const cv::Rect& cell : app::coveredCells(views, size)) {
                cv::Mat area = preview(cell);
                cv::addWeighted(area, 0.65, cv::Mat(area.size(), area.type(), cv::Scalar(0, 180, 0)),
                                0.35, 0, area);
            }
            if (board.ids.total() > 0)
                cv::aruco::drawDetectedCornersCharuco(preview, board.corners, board.ids);
            const std::string status =
                cv::format("%zu/%zu views, %.0f%% covered - ", views.size(), kGoodViews,
                           100 * app::coverage(views, size)) +
                (board.usable ? "Space: capture" : "show the board") + ", Enter: finish";
            cv::putText(preview, status, {20, 40}, cv::FONT_HERSHEY_SIMPLEX, 0.8, {0, 0, 0}, 5);
            cv::putText(preview, status, {20, 40}, cv::FONT_HERSHEY_SIMPLEX, 0.8,
                        board.usable ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 0, 255), 2);
            cv::imshow("calibrate", preview);
            const int key = cv::waitKey(1);
            if (key == 27 || window.closed()) return 1;
            capture = key == ' ';
            done = key == 13 || key == 10;
        }
        if (capture && board.usable) {
            views.push_back(board.view);
            lastViewSeconds = frame.timestampSeconds;
            if (fromVideo)
                std::printf("view %zu at %.2f s: %zu corners\n", views.size(),
                            frame.timestampSeconds, board.view.object.size());
            else
                std::printf("view %zu: %zu corners\n", views.size(), board.view.object.size());
        } else if (capture && !fromVideo) {  // a video often shows no board for a while
            std::printf("frame %llu skipped: too little of the board is visible\n",
                        static_cast<unsigned long long>(frame.index));
        }
    }

    const app::CalibrationResult result = app::calibrateViews(views, size);
    const arucotrack::StandardIntrinsics& i = result.intrinsics;
    arucotrack::saveIntrinsics(out, i);

    std::printf("fx %.1f +- %.1f  fy %.1f +- %.1f  cx %.1f +- %.1f  cy %.1f +- %.1f  k1 %.4f  k2 %.4f\n",
                i.fx, result.fxStd, i.fy, result.fyStd, i.cx, result.cxStd, i.cy, result.cyStd,
                i.k1, i.k2);
    std::vector<app::CalibrationView> kept;
    std::string dropped;
    for (std::size_t v = 0; v < views.size(); ++v) {
        if (std::find(result.dropped.begin(), result.dropped.end(), v) == result.dropped.end())
            kept.push_back(views[v]);
        else
            dropped += cv::format("%s%zu (%.2f px)", dropped.empty() ? "" : ", ", v + 1,
                                  result.viewErrorsPx[v]);
    }
    if (!dropped.empty())
        std::printf("Left out views that fit far worse than the rest, perhaps blurred: %s\n",
                    dropped.c_str());
    std::printf("RMS error %.3f px over %zu views. Wrote %s\n", i.rmsErrorPx, kept.size(), out.c_str());
    const double covered = app::coverage(kept, size);
    std::printf("The views' corners reach %.0f%% of the image.\n", 100 * covered);
    if (covered < kGoodCoverage)
        std::printf("Add views with the board near the edges and corners of the image, where the "
                    "distortion is otherwise poorly known.\n");
    if (i.rmsErrorPx > 0.5)
        std::printf("The error is high. Retry with a flat board, sharper images and varied tilts.\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
