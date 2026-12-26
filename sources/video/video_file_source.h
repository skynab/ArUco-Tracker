#pragma once

#include <memory>
#include <string>

#include "arucotrack/frame_source.h"

namespace arucotrack {

/// Plays back a video file through OpenCV, as fast as frames are asked for. Each frame is timed
/// by the file, so a recording keeps its real spacing between frames for smoothing; a frame
/// without a time of its own, later than the one before, is timed one frame period after it.
///
/// Which files open depends on OpenCV's video backends: with this project's vcpkg build, MP4
/// and the like through Media Foundation on Windows and AVFoundation on macOS, and everywhere
/// Motion JPEG AVI files, which OpenCV reads itself.
class VideoFileSource final : public IFrameSource {
public:
    /// Reads with `backend`, an OpenCV backend name such as MSMF, AVFOUNDATION, FFMPEG or
    /// CV_MJPEG, or if it is empty, with the first that can. Throws std::runtime_error if the
    /// file is missing, or the backend is unknown or cannot read it.
    explicit VideoFileSource(const std::string& path, const std::string& backend = "");
    ~VideoFileSource() override;

    /// Returns End after the last frame, or at a frame that cannot be decoded.
    GrabResult grab(Frame& frame) override;

    /// As the file states it; 0 if it does not.
    double framesPerSecond() const;
    /// The OpenCV backend reading the file.
    std::string backendName() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace arucotrack
