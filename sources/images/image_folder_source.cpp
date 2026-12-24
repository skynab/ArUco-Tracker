#include "image_folder_source.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <vector>

namespace arucotrack {

struct ImageFolderSource::Impl {
    std::vector<std::string> paths;
    double framesPerSecond = 30;
    cv::Mat image;
    std::size_t next = 0;
};

ImageFolderSource::ImageFolderSource(const std::string& folder, double framesPerSecond)
    : impl_(std::make_unique<Impl>()) {
    impl_->framesPerSecond = framesPerSecond;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(folder, error)) {
        std::string extension = entry.path().extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (extension == ".png" || extension == ".jpg" || extension == ".jpeg" ||
            extension == ".bmp")
            impl_->paths.push_back(entry.path().string());
    }
    if (error) throw std::runtime_error("cannot read folder " + folder + ": " + error.message());
    if (impl_->paths.empty()) throw std::runtime_error("no images in folder " + folder);
    std::sort(impl_->paths.begin(), impl_->paths.end());
}

ImageFolderSource::~ImageFolderSource() = default;

GrabResult ImageFolderSource::grab(Frame& frame) {
    if (impl_->next == impl_->paths.size()) return GrabResult::End;
    const std::string& path = impl_->paths[impl_->next];
    impl_->image = cv::imread(path, cv::IMREAD_COLOR);
    if (impl_->image.empty()) throw std::runtime_error("cannot decode image " + path);
    const cv::Mat& image = impl_->image;
    frame.image = {image.data, image.cols, image.rows, image.step, PixelFormat::Bgr8};
    frame.index = impl_->next;
    frame.timestampSeconds = static_cast<double>(impl_->next) / impl_->framesPerSecond;
    ++impl_->next;
    return GrabResult::Ok;
}

}  // namespace arucotrack
