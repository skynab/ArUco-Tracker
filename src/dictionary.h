#pragma once

#include <opencv2/objdetect/aruco_dictionary.hpp>

#include "arucotrack/tracker.h"

namespace arucotrack {

cv::aruco::Dictionary toOpenCv(Dictionary dictionary);

}  // namespace arucotrack
