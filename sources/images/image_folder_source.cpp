#include "image_folder_source.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <vector>

namespace arucotrack {
namespace {

bool isDigit(char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }

// Name order, with each run of digits compared by its value, so that frame_2 comes before
// frame_10, as it would in a file browser.
bool naturalLess(const std::string& a, const std::string& b) {
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (!isDigit(a[i]) || !isDigit(b[j])) {
            if (a[i] != b[j]) return a[i] < b[j];
            ++i;
            ++j;
            continue;
        }
        std::size_t endA = i, endB = j;
        while (endA < a.size() && isDigit(a[endA])) ++endA;
        while (endB < b.size() && isDigit(b[endB])) ++endB;
        std::size_t startA = i, startB = j;  // past leading zeros
        while (startA + 1 < endA && a[startA] == '0') ++startA;
        while (startB + 1 < endB && b[startB] == '0') ++startB;
        if (endA - startA != endB - startB) return endA - startA < endB - startB;
        if (const int c = a.compare(startA, endA - startA, b, startB, endB - startB); c != 0)
            return c < 0;
        i = endA;
        j = endB;
    }
    if (a.size() - i != b.size() - j) return a.size() - i < b.size() - j;
    return a < b;  // the same but for leading zeros
}

}  // namespace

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
    std::sort(impl_->paths.begin(), impl_->paths.end(), naturalLess);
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
