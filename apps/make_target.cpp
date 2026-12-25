// Writes a printable tracking marker, grid of markers or calibration board as a PNG. A grid
// comes with a body file, so that track_demo --bodies can track it as one object.

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <string>
#include <utility>

#include "app_common.h"
#include "dictionary.h"

namespace {

// "3x2" as 3 columns and 2 rows.
std::pair<int, int> parseGrid(const std::string& text) {
    const std::size_t x = text.find('x');
    int columns = 0, rows = 0;
    std::size_t usedColumns = 0, usedRows = 0;
    if (x != std::string::npos) {
        try {
            columns = std::stoi(text.substr(0, x), &usedColumns);
            rows = std::stoi(text.substr(x + 1), &usedRows);
        } catch (const std::exception&) {
        }
    }
    if (x == std::string::npos || usedColumns != x || usedRows != text.size() - x - 1 ||
        columns < 1 || rows < 1 || columns * rows < 2)
        throw std::runtime_error("--grid takes columns x rows, such as 3x2");
    return {columns, rows};
}

}  // namespace

int main(int argc, char** argv) try {
    cv::CommandLineParser args(argc, argv,
                               std::string("{help h    |            | show this help }") +
                               "{board     |            | write the calibration board, not a marker }"
                               "{grid      |            | write a grid of markers, such as 3x2, and its body file }"
                               "{id        | 0          | marker ID; the first, for a grid }" +
                               app::dictionaryKey() +
                               "{size-mm   | 50         | marker side length }"
                               "{gap-mm    |            | space between a grid's markers; default half the marker side }"
                               "{body      |            | body file for --grid; default the output's name with .yml }"
                               "{body-id   | 0          | ID of the body that --grid writes }"
                               "{square-mm | 35         | calibration board square side }"
                               "{dpi       | 300        | print resolution }"
                               "{out       | target.png | output file }");
    args.about("Write a printable marker, grid of markers or calibration board.");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const bool board = args.has("board");
    const bool grid = args.has("grid");
    const auto gridText = grid ? args.get<std::string>("grid") : std::string();
    const int id = args.get<int>("id");
    const auto dictionaryName = args.get<std::string>("dict");
    const double sizeMm = args.get<double>(board ? "square-mm" : "size-mm");
    const bool gapGiven = args.has("gap-mm");
    const double gapMm = gapGiven ? args.get<double>("gap-mm") : sizeMm / 2;
    const auto bodyPath = args.has("body") ? args.get<std::string>("body") : std::string();
    const int bodyId = args.get<int>("body-id");
    const double dpi = args.get<double>("dpi");
    const auto out = args.get<std::string>("out");
    app::checkArgs(args);
    if (board && grid) throw std::runtime_error("choose --board or --grid, not both");
    if (sizeMm <= 0 || dpi <= 0) throw std::runtime_error("sizes and DPI must be positive");
    const int side = static_cast<int>(std::lround(sizeMm / 25.4 * dpi));

    cv::Mat image;
    std::string written = out;
    double pitchMm = 0;  // between a grid's marker centres
    if (board) {
        app::makeBoard(sizeMm / 1000)
            .generateImage({side * app::kBoardColumns, side * app::kBoardRows}, image, 0, 1);
    } else {
        const auto [columns, rows] = grid ? parseGrid(gridText) : std::pair{1, 1};
        const auto cvDictionary = arucotrack::toOpenCv(app::parseDictionaryArg(dictionaryName));
        const int count = cvDictionary.bytesList.rows, last = id + columns * rows - 1;
        if (id < 0 || last >= count)
            throw std::runtime_error(cv::format("%s has IDs 0 to %d, not %d%s",
                                                dictionaryName.c_str(), count - 1,
                                                id < 0 ? id : last, grid ? " for this grid" : ""));
        // Recovery of blurred markers needs a white margin of a quarter of the side.
        if (grid && gapMm < sizeMm / 4)
            throw std::runtime_error(cv::format(
                "the gap must be at least a quarter of the marker side, %.1f mm", sizeMm / 4));
        const int gap = static_cast<int>(std::lround(gapMm / 25.4 * dpi));
        image = cv::Mat(rows * side + (rows - 1) * gap, columns * side + (columns - 1) * gap,
                        CV_8UC1, cv::Scalar(255));
        arucotrack::RigidBody body;
        body.id = bodyId;
        // The body's frame is a marker's: origin at the grid's centre, +X right, +Y up, +Z out
        // of the page. Distances come from the pixels, as they will be printed.
        pitchMm = (side + gap) / dpi * 25.4;
        const double pitch = pitchMm / 1000;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < columns; ++c) {
                const int markerId = id + r * columns + c;
                cv::Mat marker;
                cv::aruco::generateImageMarker(cvDictionary, markerId, side, marker, 1);
                marker.copyTo(image(cv::Rect(c * (side + gap), r * (side + gap), side, side)));
                body.markers.push_back({markerId,
                                        {{(c - (columns - 1) / 2.0) * pitch,
                                          ((rows - 1) / 2.0 - r) * pitch, 0},
                                         {}}});
            }
        if (grid) {
            const std::string path =
                bodyPath.empty() ? std::filesystem::path(out).replace_extension(".yml").string()
                                 : bodyPath;
            if (path == out) throw std::runtime_error("the body file would overwrite the image");
            arucotrack::saveBodies(path, {body});
            written = cv::format("%s, markers %d to %d in %d columns and %d rows, and its body "
                                 "file %s (body %d)",
                                 out.c_str(), id, last, columns, rows, path.c_str(), bodyId);
        }
    }
    // Detection needs a white margin.
    const int margin = side / 4;
    cv::copyMakeBorder(image, image, margin, margin, margin, margin, cv::BORDER_CONSTANT, 255);
    if (!cv::imwrite(out, image)) throw std::runtime_error("cannot write " + out);

    std::printf("Wrote %s. Print it %.1f mm wide (%.0f dpi, no page scaling).\n", written.c_str(),
                image.cols / dpi * 25.4, dpi);
    std::printf("Then measure the printed %s side (intended %.1f mm) and use the measured value.\n",
                board ? "square" : "marker", sizeMm);
    if (grid)
        std::printf("The body file puts neighbouring marker centres %.1f mm apart. If the print "
                    "came out at another scale, print it again.\n",
                    pitchMm);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
