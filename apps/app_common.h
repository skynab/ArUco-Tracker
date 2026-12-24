#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/objdetect/charuco_detector.hpp>
#include <stdexcept>
#include <string>

#include "image_folder_source.h"
#include "webcam_source.h"

namespace app {

inline const char* kSourceKeys =
    "{camera  | 0    | webcam index }"
    "{width   | 1280 | requested webcam width }"
    "{height  | 720  | requested webcam height }"
    "{images  |      | read images from this folder instead of a webcam }";

/// The only place the apps choose a camera. Add new sources here.
inline std::unique_ptr<arucotrack::IFrameSource> makeSource(const cv::CommandLineParser& args) {
    if (args.has("images"))
        return std::make_unique<arucotrack::ImageFolderSource>(args.get<std::string>("images"));
    arucotrack::WebcamConfig config;
    config.deviceIndex = args.get<int>("camera");
    config.width = args.get<int>("width");
    config.height = args.get<int>("height");
    return std::make_unique<arucotrack::WebcamSource>(config);
}

/// Throws if any argument failed to parse. Call after reading them all.
inline void checkArgs(const cv::CommandLineParser& args) {
    if (args.check()) return;
    args.printErrors();
    throw std::runtime_error("invalid arguments; see --help");
}

/// View of a frame's pixels; valid as long as the frame is.
inline cv::Mat toMat(const arucotrack::ImageView& v) {
    const int type = v.format == arucotrack::PixelFormat::Bgr8 ? CV_8UC3 : CV_8UC1;
    return cv::Mat(v.height, v.width, type, const_cast<std::uint8_t*>(v.data), v.strideBytes);
}

// The calibration board, shared by make_target and calibrate.
constexpr int kBoardColumns = 7, kBoardRows = 5;
constexpr double kMarkerToSquare = 0.75;

inline cv::aruco::CharucoBoard makeBoard(double squareMeters) {
    return cv::aruco::CharucoBoard({kBoardColumns, kBoardRows}, static_cast<float>(squareMeters),
                                   static_cast<float>(squareMeters * kMarkerToSquare),
                                   cv::aruco::getPredefinedDictionary(cv::aruco::DICT_5X5_100));
}

}  // namespace app
