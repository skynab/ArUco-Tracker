#include "video_file_source.h"

#include <cmath>
#include <filesystem>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/videoio/registry.hpp>
#include <stdexcept>

namespace arucotrack {

struct VideoFileSource::Impl {
    cv::VideoCapture capture;
    cv::Mat image;
    double framesPerSecond = 0;
    // OpenCV's own Motion JPEG reader gives the time of the next frame after a read, where the
    // others give that of the frame just read.
    bool timeBeforeRead = false;
    std::uint64_t next = 0;
    double lastTime = 0;
};

VideoFileSource::VideoFileSource(const std::string& path, const std::string& backend)
    : impl_(std::make_unique<Impl>()) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error))
        throw std::runtime_error("no video file " + path);
    cv::VideoCapture& capture = impl_->capture;
    // In OpenCV's order of preference, but not its image reader, which would open a single
    // image as a sequence of one, and warns on files that are not images.
    std::vector<cv::VideoCaptureAPIs> apis;
    std::string names;
    for (const cv::VideoCaptureAPIs api : cv::videoio_registry::getStreamBackends()) {
        if (api == cv::CAP_IMAGES) continue;
        const std::string name = cv::videoio_registry::getBackendName(api);
        names += (names.empty() ? "" : ", ") + name;
        if (backend.empty() || name == backend) apis.push_back(api);
    }
    if (apis.empty())
        throw std::runtime_error("this OpenCV has no video backend " + backend + "; it has " +
                                 names);
    // Each backend that cannot read the file warns; the error below says it better.
    const auto logLevel = cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);
    bool opened = false;
    for (const cv::VideoCaptureAPIs api : apis)
        if (capture.open(path, api)) {
            opened = true;
            break;
        }
    cv::utils::logging::setLogLevel(logLevel);
    if (!opened)
        throw std::runtime_error("cannot read video " + path + " with " +
                                 (backend.empty() ? "any of " + names : backend));
    const double fps = capture.get(cv::CAP_PROP_FPS);
    impl_->framesPerSecond = std::isfinite(fps) && fps > 0 ? fps : 0;
    impl_->timeBeforeRead = capture.getBackendName() == "CV_MJPEG";
}

VideoFileSource::~VideoFileSource() = default;

double VideoFileSource::framesPerSecond() const { return impl_->framesPerSecond; }

std::string VideoFileSource::backendName() const { return impl_->capture.getBackendName(); }

GrabResult VideoFileSource::grab(Frame& frame) {
    Impl& s = *impl_;
    double time = s.timeBeforeRead ? s.capture.get(cv::CAP_PROP_POS_MSEC) / 1000 : 0;
    if (!s.capture.read(s.image) || s.image.empty()) return GrabResult::End;
    if (s.image.type() != CV_8UC3 && s.image.type() != CV_8UC1) return GrabResult::End;
    if (!s.timeBeforeRead) time = s.capture.get(cv::CAP_PROP_POS_MSEC) / 1000;
    const double period = 1 / (s.framesPerSecond > 0 ? s.framesPerSecond : 30);
    if (!std::isfinite(time) || (s.next > 0 && time <= s.lastTime))
        time = s.next > 0 ? s.lastTime + period : 0;
    s.lastTime = time;
    frame.image = {s.image.data, s.image.cols, s.image.rows, s.image.step,
                   s.image.channels() == 3 ? PixelFormat::Bgr8 : PixelFormat::Gray8};
    frame.index = s.next++;
    frame.timestampSeconds = time;
    return GrabResult::Ok;
}

}  // namespace arucotrack
