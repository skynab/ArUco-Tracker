#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <opencv2/objdetect/aruco_dictionary.hpp>
#include <optional>

#include "arucotrack/types.h"

namespace arucotrack {

/// What a marker of a known ID looks like when sharp, to compare with images of it. Lengths are
/// in cells of its grid, from the black square's top left corner.
struct MarkerPattern {
    MarkerPattern(const cv::aruco::Dictionary& dictionary, int id);

    int cells;      ///< Along a side of the black square.
    cv::Mat value;  ///< CV_32FC3: brightness, 0 black to 1 white, and its slope in x and y.
};

/// Where a marker is expected.
struct MarkerGuess {
    std::array<Point2, 4> corners;  ///< Already moved to where the marker was heading.
    Point2 moved;                   ///< How far that is from where it was last seen, in pixels.
    Point2 blur;                    ///< Its motion blur when last seen, in pixels.
    double contrast = 0;            ///< White minus black when last decoded, in grey levels.
    /// Whether to look around the expected place too, or, for a marker that decoded, only to fit
    /// it where it is.
    bool searchAround = true;
};

struct MarkerAlignment {
    std::array<Point2, 4> corners;  ///< Halfway through the exposure.
    Point2 blur;                    ///< How far the marker moved during the exposure, in pixels.
};

/// White minus black of a sharp marker at these corners, in grey levels.
double markerContrast(const cv::Mat& gray, const MarkerPattern& pattern,
                      const std::array<Point2, 4>& corners);

/// Finds a marker of known ID too blurred by motion to decode, near where it is expected, by
/// fitting its pattern, smeared along a straight line, to the image. Nothing if no place there
/// looks enough like the marker.
std::optional<MarkerAlignment> alignMarker(const cv::Mat& gray, const MarkerPattern& pattern,
                                           const MarkerGuess& guess);

}  // namespace arucotrack
