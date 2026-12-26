// Times MarkerTracker::process on generated images at several resolutions.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <vector>

#include "app_common.h"
#include "arucotrack/tracker.h"
#include "dictionary.h"

using namespace arucotrack;

namespace {

// Markers in a grid over random shapes, which give the detector false candidates.
cv::Mat makeScene(cv::Size size, int markers, bool clutter) {
    cv::RNG rng(1);
    cv::Mat image(size, CV_8UC1, cv::Scalar(120));
    for (int i = 0; clutter && i < 300; ++i) {
        const cv::RotatedRect box(
            cv::Point2f(rng.uniform(0.f, float(size.width)), rng.uniform(0.f, float(size.height))),
            cv::Size2f(rng.uniform(10.f, 120.f), rng.uniform(10.f, 120.f)), rng.uniform(0.f, 90.f));
        cv::Point2f corners[4];
        box.points(corners);
        const std::vector<cv::Point> polygon(corners, corners + 4);
        cv::fillConvexPoly(image, polygon, cv::Scalar(rng.uniform(0, 256)));
    }
    constexpr int kColumns = 5, kRows = 2, kSide = 90, kMargin = 20;
    for (int id = 0; id < markers; ++id) {
        cv::Mat marker;
        cv::aruco::generateImageMarker(toOpenCv(Dictionary::Aruco4x4_50), id, kSide, marker);
        cv::copyMakeBorder(marker, marker, kMargin, kMargin, kMargin, kMargin, cv::BORDER_CONSTANT,
                           235);
        const cv::Point at(size.width * (id % kColumns) / kColumns + 20,
                           size.height * (id / kColumns) / kRows + 20);
        marker.copyTo(image(cv::Rect(at, marker.size())));
    }
    cv::GaussianBlur(image, image, {3, 3}, 0.6);
    cv::Mat noise(size, CV_16SC1);
    rng.fill(noise, cv::RNG::NORMAL, 0, 3);
    cv::add(image, noise, image, cv::noArray(), CV_8U);
    return image;
}

}  // namespace

int main(int argc, char** argv) try {
    cv::CommandLineParser args(argc, argv,
                               "{help h  |     | show this help }"
                               "{frames  | 100 | timed frames per case }"
                               "{threads | 0   | OpenCV threads; 0 uses its default }"
                               "{min-side | 0  | smallest marker side to look for, in pixels (TrackerConfig::minMarkerSidePx); the markers are 90 }"
                               "{search-every | 1 | search the whole image every this many frames (TrackerConfig::searchWholeImageEvery); the markers stand still }");
    args.about("Time the tracker on generated images. Use a Release build.");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const int frames = args.get<int>("frames");
    const int threads = args.get<int>("threads");
    TrackerConfig config;
    config.minMarkerSidePx = args.get<double>("min-side");
    config.searchWholeImageEvery = args.get<int>("search-every");
    app::checkArgs(args);
    if (frames < 1 || threads < 0) throw std::runtime_error("invalid frame or thread count");
    if (threads > 0) cv::setNumThreads(threads);

    std::printf("OpenCV %s, %d thread(s), %d frames per case, markers from %g px, whole image every "
                "%d frame(s)\n",
                CV_VERSION, cv::getNumThreads(), frames, config.minMarkerSidePx,
                config.searchWholeImageEvery);
    std::printf("%-11s %-8s %7s %10s %10s %10s %14s\n", "size", "scene", "markers", "median ms",
                "mean ms", "p95 ms", "fps at mean");
    for (const cv::Size size : {cv::Size(1280, 720), cv::Size(1920, 1080), cv::Size(2048, 2048)}) {
        for (const bool clutter : {false, true}) {
            for (const int markers : {1, 10}) {
                const cv::Mat image = makeScene(size, markers, clutter);
                StandardIntrinsics i;
                i.width = size.width;
                i.height = size.height;
                i.fx = i.fy = size.width;
                i.cx = size.width / 2.0;
                i.cy = size.height / 2.0;
                const StandardCameraModel camera(i);
                const ImageView view{image.data, image.cols, image.rows, image.step,
                                     PixelFormat::Gray8};
                MarkerTracker tracker(config);
                std::vector<double> times;
                std::size_t found = SIZE_MAX;  // the fewest in any timed frame
                for (int f = -10; f < frames; ++f) {  // The first ten are warm-up.
                    const auto start = std::chrono::steady_clock::now();
                    const std::size_t n = tracker.process(view, camera).size();
                    const std::chrono::duration<double, std::milli> elapsed =
                        std::chrono::steady_clock::now() - start;
                    if (f >= 0) {
                        times.push_back(elapsed.count());
                        found = std::min(found, n);
                    }
                }
                std::sort(times.begin(), times.end());
                const double median = times[times.size() / 2];
                double mean = 0;
                for (const double t : times) mean += t / static_cast<double>(times.size());
                std::printf("%4dx%-6d %-8s %4zu/%-2d %10.2f %10.2f %10.2f %14.0f\n", size.width,
                            size.height, clutter ? "clutter" : "plain", found, markers, median, mean,
                            times[times.size() * 95 / 100], 1000 / mean);
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
