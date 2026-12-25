#include "webcam_source.h"

#include <chrono>
#include <cstdlib>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <string>

#ifdef __APPLE__
#include "camera_permission_macos.h"
#endif

namespace arucotrack {

struct WebcamSource::Impl {
    cv::VideoCapture capture;
    cv::Mat image;
    std::uint64_t next = 0;
};

WebcamSource::WebcamSource(const WebcamConfig& config) : impl_(std::make_unique<Impl>()) {
#if defined(_WIN32)
    const int backend = cv::CAP_MSMF;
    // With Media Foundation's hardware transforms, open() can hang for good (seen with a Logitech
    // BRIO on Intel HD Graphics 630). OpenCV reads this variable at every open; a value the user
    // has set is kept.
    const char* hwTransforms = "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS";
    std::size_t length = 0;
    if (getenv_s(&length, nullptr, 0, hwTransforms) == 0 && length == 0)
        _putenv_s(hwTransforms, "0");
#elif defined(__APPLE__)
    const int backend = cv::CAP_AVFOUNDATION;
    requireCameraPermission();
#else
    const int backend = cv::CAP_ANY;
#endif
    if (!impl_->capture.open(config.deviceIndex, backend))
        throw std::runtime_error("cannot open camera " + std::to_string(config.deviceIndex) +
                                 " (is it connected, and is camera access allowed?)");
    impl_->capture.set(cv::CAP_PROP_FRAME_WIDTH, config.width);
    impl_->capture.set(cv::CAP_PROP_FRAME_HEIGHT, config.height);
}

WebcamSource::~WebcamSource() = default;

GrabResult WebcamSource::grab(Frame& frame) {
    if (!impl_->capture.read(impl_->image) || impl_->image.empty()) return GrabResult::End;
    const cv::Mat& image = impl_->image;
    if (image.type() != CV_8UC3 && image.type() != CV_8UC1)
        throw std::runtime_error("the camera returned an unsupported pixel format");
    const std::chrono::duration<double> now = std::chrono::steady_clock::now().time_since_epoch();
    frame.image = {image.data, image.cols, image.rows, image.step,
                   image.channels() == 3 ? PixelFormat::Bgr8 : PixelFormat::Gray8};
    frame.index = impl_->next++;
    frame.timestampSeconds = now.count();
    return GrabResult::Ok;
}

}  // namespace arucotrack
