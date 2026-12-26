#pragma once

// The calibration board and the computation behind the calibrate app, apart from its window and
// camera so that tests can run them on synthetic views.

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/objdetect/charuco_detector.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "arucotrack/camera_model.h"

namespace app {

// The calibration board, shared by make_target and calibrate.
constexpr int kBoardColumns = 7, kBoardRows = 5;
constexpr double kMarkerToSquare = 0.75;

inline cv::aruco::CharucoBoard makeBoard(double squareMeters) {
    return cv::aruco::CharucoBoard({kBoardColumns, kBoardRows}, static_cast<float>(squareMeters),
                                   static_cast<float>(squareMeters * kMarkerToSquare),
                                   cv::aruco::getPredefinedDictionary(cv::aruco::DICT_5X5_100));
}

/// A view needs this many board corners, and a calibration this many views.
constexpr int kMinCorners = 8;
constexpr std::size_t kMinViews = 8;

/// The board corners seen in one image: where they are on the board, in metres, and in the image.
struct CalibrationView {
    std::vector<cv::Point3f> object;
    std::vector<cv::Point2f> image;
};

struct BoardDetection {
    cv::Mat corners, ids;  ///< As CharucoDetector gives them, for drawing.
    CalibrationView view;
    bool usable = false;  ///< At least kMinCorners corners.
};

inline BoardDetection detectBoard(const cv::aruco::CharucoDetector& detector, const cv::Mat& image) {
    BoardDetection d;
    detector.detectBoard(image, d.corners, d.ids);
    if (d.ids.total() >= static_cast<std::size_t>(kMinCorners))
        detector.getBoard().matchImagePoints(d.corners, d.ids, d.view.object, d.view.image);
    d.usable = d.view.object.size() >= static_cast<std::size_t>(kMinCorners);
    return d;
}

struct CalibrationResult {
    arucotrack::StandardIntrinsics intrinsics;
    /// Standard deviations of fx, fy, cx and cy as the fit estimates them, in pixels.
    double fxStd = 0, fyStd = 0, cxStd = 0, cyStd = 0;
    /// Each view's RMS error in pixels, in the calibration it last took part in.
    std::vector<double> viewErrorsPx;
    /// Views left out for fitting far worse than the rest, in ascending order.
    std::vector<std::size_t> dropped;
};

/// Calibrates from the views. While the worst view's RMS error is over 1 px and three times the
/// median, as a blurred view's might be, it is left out and the rest calibrated again, as long as
/// more than kMinViews remain. Throws std::runtime_error with fewer than kMinViews views.
inline CalibrationResult calibrateViews(const std::vector<CalibrationView>& views, cv::Size size,
                                        bool dropBadViews = true) {
    if (views.size() < kMinViews)
        throw std::runtime_error("only " + std::to_string(views.size()) +
                                 " usable views; at least " + std::to_string(kMinViews) +
                                 " are needed");
    CalibrationResult result;
    result.viewErrorsPx.assign(views.size(), 0);
    const auto run = [&](const std::vector<std::size_t>& use) {
        std::vector<std::vector<cv::Point3f>> object;
        std::vector<std::vector<cv::Point2f>> image;
        for (const std::size_t i : use) {
            object.push_back(views[i].object);
            image.push_back(views[i].image);
        }
        cv::Mat matrix, distortion, stdIntrinsics, stdExtrinsics, perView;
        std::vector<cv::Mat> rvecs, tvecs;
        // k3 is poorly constrained by a handful of views, so leave it at zero.
        const double rms =
            cv::calibrateCamera(object, image, size, matrix, distortion, rvecs, tvecs, stdIntrinsics,
                                stdExtrinsics, perView, cv::CALIB_FIX_K3);
        distortion = distortion.reshape(1, 1);
        arucotrack::StandardIntrinsics& i = result.intrinsics;
        i.width = size.width;
        i.height = size.height;
        i.fx = matrix.at<double>(0, 0);
        i.fy = matrix.at<double>(1, 1);
        i.cx = matrix.at<double>(0, 2);
        i.cy = matrix.at<double>(1, 2);
        i.k1 = distortion.at<double>(0);
        i.k2 = distortion.at<double>(1);
        i.p1 = distortion.at<double>(2);
        i.p2 = distortion.at<double>(3);
        i.k3 = 0;
        i.rmsErrorPx = rms;
        result.fxStd = stdIntrinsics.at<double>(0);
        result.fyStd = stdIntrinsics.at<double>(1);
        result.cxStd = stdIntrinsics.at<double>(2);
        result.cyStd = stdIntrinsics.at<double>(3);
        for (std::size_t k = 0; k < use.size(); ++k)
            result.viewErrorsPx[use[k]] = perView.at<double>(static_cast<int>(k));
    };

    std::vector<std::size_t> kept(views.size());
    for (std::size_t i = 0; i < kept.size(); ++i) kept[i] = i;
    run(kept);
    // One view at a time, worst first: a bad view skews the fit, which raises the other views'
    // errors too, so judging them all at once would throw good views out with it.
    while (dropBadViews && kept.size() > kMinViews) {
        std::vector<double> errors;
        for (const std::size_t i : kept) errors.push_back(result.viewErrorsPx[i]);
        std::nth_element(errors.begin(), errors.begin() + errors.size() / 2, errors.end());
        const double limit = std::max(1.0, 3 * errors[errors.size() / 2]);
        const auto worst = std::max_element(kept.begin(), kept.end(), [&](std::size_t a, std::size_t b) {
            return result.viewErrorsPx[a] < result.viewErrorsPx[b];
        });
        if (result.viewErrorsPx[*worst] <= limit) break;
        result.dropped.push_back(*worst);
        kept.erase(worst);
        run(kept);
    }
    std::sort(result.dropped.begin(), result.dropped.end());
    return result;
}

/// Of a grid of 8 by 6 cells over the image, those that at least one of the views' corners falls
/// in. Corners near the edges and corners of the image pin the lens's distortion down best.
inline std::vector<cv::Rect> coveredCells(const std::vector<CalibrationView>& views, cv::Size size) {
    constexpr int kColumns = 8, kRows = 6;
    bool covered[kRows][kColumns] = {};
    for (const CalibrationView& v : views)
        for (const cv::Point2f& p : v.image) {
            const int c = std::clamp(static_cast<int>(p.x * kColumns / size.width), 0, kColumns - 1);
            const int r = std::clamp(static_cast<int>(p.y * kRows / size.height), 0, kRows - 1);
            covered[r][c] = true;
        }
    std::vector<cv::Rect> cells;
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kColumns; ++c)
            if (covered[r][c]) {
                const cv::Point from(c * size.width / kColumns, r * size.height / kRows);
                const cv::Point to((c + 1) * size.width / kColumns, (r + 1) * size.height / kRows);
                cells.emplace_back(from, to);
            }
    return cells;
}

/// The share of the grid's cells that coveredCells() finds.
inline double coverage(const std::vector<CalibrationView>& views, cv::Size size) {
    return static_cast<double>(coveredCells(views, size).size()) / (8 * 6);
}

}  // namespace app
