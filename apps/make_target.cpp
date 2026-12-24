// Writes a printable tracking marker or calibration board as a PNG.

#include <cmath>
#include <cstdio>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>

#include "app_common.h"
#include "dictionary.h"

int main(int argc, char** argv) try {
    cv::CommandLineParser args(argc, argv,
                               "{help h    |            | show this help }"
                               "{board     |            | write the calibration board, not a marker }"
                               "{id        | 0          | marker ID }"
                               "{dict      | 4x4_50     | marker dictionary }"
                               "{size-mm   | 50         | marker side length }"
                               "{square-mm | 35         | calibration board square side }"
                               "{dpi       | 300        | print resolution }"
                               "{out       | target.png | output file }");
    args.about("Write a printable marker or calibration board.");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const bool board = args.has("board");
    const int id = args.get<int>("id");
    const auto dictionaryName = args.get<std::string>("dict");
    const double sizeMm = args.get<double>(board ? "square-mm" : "size-mm");
    const double dpi = args.get<double>("dpi");
    const auto out = args.get<std::string>("out");
    app::checkArgs(args);
    if (sizeMm <= 0 || dpi <= 0) throw std::runtime_error("sizes and DPI must be positive");
    const int side = static_cast<int>(std::lround(sizeMm / 25.4 * dpi));

    cv::Mat image;
    if (board) {
        app::makeBoard(sizeMm / 1000)
            .generateImage({side * app::kBoardColumns, side * app::kBoardRows}, image, 0, 1);
    } else {
        const auto dictionary = arucotrack::parseDictionary(dictionaryName);
        if (!dictionary) throw std::runtime_error("unknown dictionary " + dictionaryName);
        const auto cvDictionary = arucotrack::toOpenCv(*dictionary);
        if (id < 0 || id >= cvDictionary.bytesList.rows)
            throw std::runtime_error("the ID is not in this dictionary");
        cv::aruco::generateImageMarker(cvDictionary, id, side, image, 1);
    }
    // Detection needs a white margin.
    const int margin = side / 4;
    cv::copyMakeBorder(image, image, margin, margin, margin, margin, cv::BORDER_CONSTANT, 255);
    if (!cv::imwrite(out, image)) throw std::runtime_error("cannot write " + out);

    std::printf("Wrote %s. Print it %.1f mm wide (%.0f dpi, no page scaling).\n", out.c_str(),
                image.cols / dpi * 25.4, dpi);
    std::printf("Then measure the printed %s side (intended %.1f mm) and use the measured value.\n",
                board ? "square" : "marker", sizeMm);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
