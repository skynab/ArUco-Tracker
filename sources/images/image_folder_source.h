#pragma once

#include <memory>
#include <string>

#include "arucotrack/frame_source.h"

namespace arucotrack {

/// Plays back the PNG, JPEG and BMP files in a folder, in name order with numbers compared by
/// value, so that frame_2.png comes before frame_10.png.
class ImageFolderSource final : public IFrameSource {
public:
    /// Throws std::runtime_error if the folder is unreadable or has no images.
    explicit ImageFolderSource(const std::string& folder, double framesPerSecond = 30);
    ~ImageFolderSource() override;

    /// Throws std::runtime_error if an image cannot be decoded.
    GrabResult grab(Frame& frame) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace arucotrack
