#include "dictionary.h"

#include <stdexcept>

namespace arucotrack {
namespace {

struct Entry {
    Dictionary value;
    const char* name;
    cv::aruco::PredefinedDictionaryType type;
};

constexpr Entry kEntries[] = {
    {Dictionary::Aruco4x4_50, "4x4_50", cv::aruco::DICT_4X4_50},
    {Dictionary::Aruco4x4_100, "4x4_100", cv::aruco::DICT_4X4_100},
    {Dictionary::Aruco4x4_250, "4x4_250", cv::aruco::DICT_4X4_250},
    {Dictionary::Aruco4x4_1000, "4x4_1000", cv::aruco::DICT_4X4_1000},
    {Dictionary::Aruco5x5_50, "5x5_50", cv::aruco::DICT_5X5_50},
    {Dictionary::Aruco5x5_100, "5x5_100", cv::aruco::DICT_5X5_100},
    {Dictionary::Aruco5x5_250, "5x5_250", cv::aruco::DICT_5X5_250},
    {Dictionary::Aruco5x5_1000, "5x5_1000", cv::aruco::DICT_5X5_1000},
    {Dictionary::Aruco6x6_50, "6x6_50", cv::aruco::DICT_6X6_50},
    {Dictionary::Aruco6x6_100, "6x6_100", cv::aruco::DICT_6X6_100},
    {Dictionary::Aruco6x6_250, "6x6_250", cv::aruco::DICT_6X6_250},
    {Dictionary::Aruco6x6_1000, "6x6_1000", cv::aruco::DICT_6X6_1000},
    {Dictionary::Aruco7x7_50, "7x7_50", cv::aruco::DICT_7X7_50},
    {Dictionary::Aruco7x7_100, "7x7_100", cv::aruco::DICT_7X7_100},
    {Dictionary::Aruco7x7_250, "7x7_250", cv::aruco::DICT_7X7_250},
    {Dictionary::Aruco7x7_1000, "7x7_1000", cv::aruco::DICT_7X7_1000},
    {Dictionary::ArucoOriginal, "aruco_original", cv::aruco::DICT_ARUCO_ORIGINAL},
    {Dictionary::ArucoMip36h12, "aruco_mip_36h12", cv::aruco::DICT_ARUCO_MIP_36h12},
    {Dictionary::AprilTag16h5, "apriltag_16h5", cv::aruco::DICT_APRILTAG_16h5},
    {Dictionary::AprilTag25h9, "apriltag_25h9", cv::aruco::DICT_APRILTAG_25h9},
    {Dictionary::AprilTag36h10, "apriltag_36h10", cv::aruco::DICT_APRILTAG_36h10},
    {Dictionary::AprilTag36h11, "apriltag_36h11", cv::aruco::DICT_APRILTAG_36h11},
};

const Entry& find(Dictionary dictionary) {
    for (const Entry& entry : kEntries)
        if (entry.value == dictionary) return entry;
    throw std::invalid_argument("unknown marker dictionary");
}

}  // namespace

std::optional<Dictionary> parseDictionary(const std::string& name) {
    for (const Entry& entry : kEntries)
        if (name == entry.name) return entry.value;
    return std::nullopt;
}

std::string toString(Dictionary dictionary) { return find(dictionary).name; }

std::vector<std::string> dictionaryNames() {
    std::vector<std::string> names;
    for (const Entry& entry : kEntries) names.push_back(entry.name);
    return names;
}

cv::aruco::Dictionary toOpenCv(Dictionary dictionary) {
    return cv::aruco::getPredefinedDictionary(find(dictionary).type);
}

}  // namespace arucotrack
