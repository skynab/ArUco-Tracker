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
    {Dictionary::Aruco5x5_50, "5x5_50", cv::aruco::DICT_5X5_50},
    {Dictionary::Aruco5x5_100, "5x5_100", cv::aruco::DICT_5X5_100},
    {Dictionary::Aruco5x5_250, "5x5_250", cv::aruco::DICT_5X5_250},
    {Dictionary::Aruco6x6_50, "6x6_50", cv::aruco::DICT_6X6_50},
    {Dictionary::Aruco6x6_100, "6x6_100", cv::aruco::DICT_6X6_100},
    {Dictionary::Aruco6x6_250, "6x6_250", cv::aruco::DICT_6X6_250},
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

cv::aruco::Dictionary toOpenCv(Dictionary dictionary) {
    return cv::aruco::getPredefinedDictionary(find(dictionary).type);
}

}  // namespace arucotrack
