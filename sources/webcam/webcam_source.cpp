#include "webcam_source.h"

#include <chrono>
#include <cstdlib>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <string>
#include <thread>

#include "capture_clock.h"
#include "read_retry.h"

#ifdef __APPLE__
#include "camera_permission_macos.h"
#endif

namespace arucotrack {
namespace {

double secondsNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

struct WebcamSource::Impl {
    cv::VideoCapture capture;
    cv::Mat image;
    std::uint64_t next = 0;
    double initialGain = 0;
    bool manualExposure = false, gainChanged = false;
    ReadRetry retry{0};
    CaptureClock clock;
};

WebcamSource::WebcamSource(const WebcamConfig& config) : impl_(std::make_unique<Impl>()) {
    if (!(config.retrySeconds >= 0))
        throw std::invalid_argument("the webcam's retry time cannot be negative");
    impl_->retry = ReadRetry(config.retrySeconds);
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
    impl_->initialGain = impl_->capture.get(cv::CAP_PROP_GAIN);
}

// Some cameras keep manual settings after the program exits, so put them back.
WebcamSource::~WebcamSource() {
    if (impl_->manualExposure) impl_->capture.set(cv::CAP_PROP_AUTO_EXPOSURE, 1);
    if (impl_->gainChanged) impl_->capture.set(cv::CAP_PROP_GAIN, impl_->initialGain);
}

bool WebcamSource::setExposure(std::optional<double> log2Seconds) {
    if (!log2Seconds) {
        if (!impl_->capture.set(cv::CAP_PROP_AUTO_EXPOSURE, 1)) return false;
        impl_->manualExposure = false;
        return true;
    }
    if (!impl_->capture.set(cv::CAP_PROP_EXPOSURE, *log2Seconds)) return false;
    impl_->manualExposure = true;
    return true;
}

bool WebcamSource::setGain(std::optional<double> gain) {
    if (!impl_->capture.set(cv::CAP_PROP_GAIN, gain.value_or(impl_->initialGain))) return false;
    impl_->gainChanged = gain.has_value();
    return true;
}

double WebcamSource::initialGain() const { return impl_->initialGain; }

bool WebcamSource::usingCameraTimes() const { return impl_->clock.usingCameraTimes(); }

GrabResult WebcamSource::grab(Frame& frame) {
    // Grabbing and decoding apart lets the frame be timed before the decoding, which takes
    // several milliseconds for compressed video.
    const bool grabbed = impl_->capture.grab();
    const double arrival = secondsNow();
    if (!grabbed || !impl_->capture.retrieve(impl_->image) || impl_->image.empty()) {
        if (!impl_->retry.keepTrying(secondsNow())) return GrabResult::End;
        // A camera that has gone fails every read at once; pause rather than spin meanwhile.
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return GrabResult::NotReady;
    }
    impl_->retry.succeeded();
    const cv::Mat& image = impl_->image;
    if (image.type() != CV_8UC3 && image.type() != CV_8UC1)
        throw std::runtime_error("the camera returned an unsupported pixel format");
    frame.image = {image.data, image.cols, image.rows, image.step,
                   image.channels() == 3 ? PixelFormat::Bgr8 : PixelFormat::Gray8};
    frame.index = impl_->next++;
    frame.timestampSeconds =
        impl_->clock.stamp(arrival, impl_->capture.get(cv::CAP_PROP_POS_MSEC) / 1000);
    return GrabResult::Ok;
}

}  // namespace arucotrack
